//! Real zero-mock integration tests for `nsh-onnx`.

mod onnx_builder;

use std::collections::BTreeMap;
use std::io::Write;
use std::sync::Arc;

use half::f16;
use nsh_llm_common::{
    AcceleratorConfig, AcceleratorPolicy, ExecutionProvider, LlmError, MAX_INFERENCE_THREADS,
    compiled_onnx_eps,
};
use nsh_onnx::{
    EmbeddingConfig, EmbeddingModel, OnnxRuntimeConfig, OnnxSession, OnnxSessionConfig, PoolingStrategy,
    TensorDType, TensorData, TensorValue, available_providers, collect_external_data_locations,
    cosine_similarity, init_runtime,
};
use tempfile::NamedTempFile;

use crate::onnx_builder::{
    EMBEDDING_DIM, ONNX_TYPE_BOOL, ONNX_TYPE_FLOAT16, ONNX_TYPE_INT32, ONNX_TYPE_INT64, build_add_f32_model,
    build_bare_wordpiece_tokenizer_json, build_bare_wordpiece_tokenizer_with_truncation,
    build_dynamic_seq_dim_unmasked_embedding_model, build_embedding_model_with_unsupported_aux_output,
    build_external_bias_add_model, build_external_subgraph_model,
    build_fixed_batch_and_seq_prepooled_unmasked_embedding_model,
    build_fixed_batch_prepooled_unmasked_embedding_model, build_fixed_batch_rank3_cross_token_unmasked_model,
    build_fixed_batch_row_biased_unmasked_embedding_model, build_fixed_batch_unmasked_embedding_model,
    build_fixed_seq_shape_probe_embedding_model, build_gather_embedding_model, build_identity_model,
    build_optional_input_model, build_parallel_branches_f32_model, build_prepooled_unmasked_embedding_model,
    build_sparse_external_bias_add_model, build_unmasked_nonzero_pad_embedding_model,
    build_wordpiece_tokenizer_json, embedding_table_rows,
};

#[test]
fn runtime_init_is_idempotent_and_rejects_conflicting_or_remote_paths() {
    let env_first = init_runtime(&OnnxRuntimeConfig::default()).expect("default runtime init");
    let env_second = init_runtime(&OnnxRuntimeConfig {
        library_path: None,
        allow_env_override: false,
    })
    .expect("idempotent init with library_path: None");
    assert!(std::ptr::eq(env_first, env_second));

    let providers = available_providers().expect("available_providers");
    assert!(
        providers.iter().any(|p| p == "CPUExecutionProvider"),
        "expected CPUExecutionProvider in {providers:?}"
    );

    if let Ok(ort_path) = std::env::var("ORT_DYLIB_PATH")
        && !ort_path.is_empty()
    {
        let env_same = init_runtime(&OnnxRuntimeConfig {
            library_path: Some(ort_path.into()),
            allow_env_override: true,
        })
        .expect("idempotent init with matching ORT_DYLIB_PATH");
        assert!(std::ptr::eq(env_first, env_same));
    }

    let other_file = NamedTempFile::new().expect("temp file");
    let conflict = init_runtime(&OnnxRuntimeConfig {
        library_path: Some(other_file.path().to_path_buf()),
        allow_env_override: true,
    });
    assert!(
        matches!(conflict, Err(LlmError::ModelLoad { .. })),
        "expected ModelLoad on conflicting library path, got {conflict:?}"
    );

    let remote = init_runtime(&OnnxRuntimeConfig {
        library_path: Some("https://example.com/libonnxruntime.so".into()),
        allow_env_override: true,
    });
    assert!(
        matches!(remote, Err(LlmError::OfflinePolicyViolation { .. })),
        "expected OfflinePolicyViolation for remote URL, got {remote:?}"
    );
}

#[test]
fn onnx_add_load_bytes_and_file_metadata_and_run() {
    let model_bytes = build_add_f32_model();
    let mut session =
        OnnxSession::load_bytes(&model_bytes, OnnxSessionConfig::default()).expect("load_bytes");

    let meta = session.metadata();
    assert!(compiled_onnx_eps().contains(&meta.active_provider));
    assert_eq!(meta.requested_provider, ExecutionProvider::Auto);
    assert_eq!(meta.producer.as_deref(), Some("nsh-onnx-test"));
    assert_eq!(meta.graph_name.as_deref(), Some("add_graph"));
    assert_eq!(meta.inputs.len(), 2);
    assert_eq!(meta.inputs[0].name, "a");
    assert_eq!(meta.inputs[0].dtype, Some(TensorDType::F32));
    assert_eq!(meta.inputs[0].dimensions, vec![None, Some(3)]);
    assert!(!meta.inputs[0].optional);
    assert_eq!(meta.outputs.len(), 1);
    assert_eq!(meta.outputs[0].name, "sum");
    assert!(!meta.outputs[0].optional);

    // Batch size 2
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "a".to_owned(),
        TensorValue::new(vec![2, 3], TensorData::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])).unwrap(),
    );
    inputs.insert(
        "b".to_owned(),
        TensorValue::new(vec![2, 3], TensorData::F32(vec![10.0, 20.0, 30.0, -1.0, -2.0, -3.0])).unwrap(),
    );

    let outputs = session.run(inputs).expect("run batch 2");
    let sum = outputs.get("sum").expect("sum output");
    assert_eq!(sum.shape(), &[2, 3]);
    assert_eq!(sum.data(), &TensorData::F32(vec![11.0, 22.0, 33.0, 3.0, 3.0, 3.0]));

    // Load from file via NamedTempFile and run with batch size 1
    let mut file = NamedTempFile::new().expect("temp onnx file");
    file.write_all(&model_bytes).expect("write onnx bytes");
    file.flush().expect("flush");

    let mut file_session =
        OnnxSession::load_file(file.path(), OnnxSessionConfig::default()).expect("load_file");
    let mut single_inputs = BTreeMap::new();
    single_inputs.insert(
        "a".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![0.5, 1.5, 2.5])).unwrap(),
    );
    single_inputs.insert(
        "b".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![1.5, 2.5, 3.5])).unwrap(),
    );
    let single_out = file_session.run(single_inputs).expect("run batch 1");
    assert_eq!(single_out.get("sum").unwrap().data(), &TensorData::F32(vec![2.0, 4.0, 6.0]));
}

#[test]
fn onnx_input_validation_and_offline_rejections() {
    let model_bytes = build_add_f32_model();
    let mut session =
        OnnxSession::load_bytes(&model_bytes, OnnxSessionConfig::default()).expect("load_bytes");

    // Missing input
    let mut missing = BTreeMap::new();
    missing.insert(
        "a".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
    );
    assert!(matches!(session.run(missing), Err(LlmError::InvalidInput { .. })));

    // Extra unexpected input
    let mut extra = BTreeMap::new();
    extra.insert(
        "a".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
    );
    extra.insert(
        "b".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
    );
    extra.insert(
        "c".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
    );
    assert!(matches!(session.run(extra), Err(LlmError::InvalidInput { .. })));

    // Wrong dtype
    let mut bad_dtype = BTreeMap::new();
    bad_dtype.insert(
        "a".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::I32(vec![1, 2, 3])).unwrap(),
    );
    bad_dtype.insert(
        "b".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
    );
    assert!(matches!(session.run(bad_dtype), Err(LlmError::DTypeMismatch { .. })));

    // Wrong rank
    let mut bad_rank = BTreeMap::new();
    bad_rank.insert(
        "a".to_owned(),
        TensorValue::new(vec![3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
    );
    bad_rank.insert(
        "b".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
    );
    assert!(matches!(session.run(bad_rank), Err(LlmError::ShapeMismatch { .. })));

    // Wrong fixed dimension
    let mut bad_dim = BTreeMap::new();
    bad_dim.insert(
        "a".to_owned(),
        TensorValue::new(vec![1, 4], TensorData::F32(vec![1.0, 2.0, 3.0, 4.0])).unwrap(),
    );
    bad_dim.insert(
        "b".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
    );
    assert!(matches!(session.run(bad_dim), Err(LlmError::ShapeMismatch { .. })));

    // TensorValue shape overflow and element count mismatch
    assert!(matches!(
        TensorValue::new(vec![usize::MAX, 2], TensorData::F32(vec![])),
        Err(LlmError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        TensorValue::new(vec![2, 2], TensorData::F32(vec![1.0, 2.0])),
        Err(LlmError::ShapeMismatch { .. })
    ));

    // Empty model bytes
    assert!(matches!(
        OnnxSession::load_bytes(&[], OnnxSessionConfig::default()),
        Err(LlmError::ModelLoad { .. })
    ));

    // Offline URI rejection
    assert!(matches!(
        OnnxSession::load_file("https://example.com/model.onnx", OnnxSessionConfig::default()),
        Err(LlmError::OfflinePolicyViolation { .. })
    ));
}

#[test]
fn onnx_execution_provider_strict_vs_fallback() {
    let model_bytes = build_add_f32_model();

    let strict_cfg = OnnxSessionConfig {
        accelerator: AcceleratorConfig {
            provider: ExecutionProvider::Vulkan,
            policy: AcceleratorPolicy::Strict,
            device_id: None,
            num_threads: Some(1),
        },
        ..OnnxSessionConfig::default()
    };
    let strict_err = OnnxSession::load_bytes(&model_bytes, strict_cfg);
    assert!(
        matches!(
            strict_err,
            Err(LlmError::AcceleratorUnavailable {
                requested: ExecutionProvider::Vulkan,
                ..
            })
        ),
        "expected AcceleratorUnavailable, got {strict_err:?}"
    );

    let fallback_cfg = OnnxSessionConfig {
        accelerator: AcceleratorConfig {
            provider: ExecutionProvider::Vulkan,
            policy: AcceleratorPolicy::Fallback,
            device_id: None,
            num_threads: Some(1),
        },
        ..OnnxSessionConfig::default()
    };
    let mut fallback_session = OnnxSession::load_bytes(&model_bytes, fallback_cfg).expect("fallback");
    assert_eq!(fallback_session.metadata().active_provider, ExecutionProvider::Cpu);
    assert_eq!(fallback_session.metadata().requested_provider, ExecutionProvider::Vulkan);

    let mut inputs = BTreeMap::new();
    inputs.insert(
        "a".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
    );
    inputs.insert(
        "b".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![4.0, 5.0, 6.0])).unwrap(),
    );
    let out = fallback_session.run(inputs).expect("run after fallback");
    assert_eq!(out.get("sum").unwrap().data(), &TensorData::F32(vec![5.0, 7.0, 9.0]));
}

#[test]
fn tensor_multi_dtype_roundtrip() {
    let cases = [
        (
            ONNX_TYPE_INT64,
            TensorDType::I64,
            vec![Some(2), Some(2)],
            TensorValue::new(vec![2, 2], TensorData::I64(vec![10, -20, 30, 40])).unwrap(),
        ),
        (
            ONNX_TYPE_INT32,
            TensorDType::I32,
            vec![Some(3)],
            TensorValue::new(vec![3], TensorData::I32(vec![-1, 0, 99])).unwrap(),
        ),
        (
            ONNX_TYPE_BOOL,
            TensorDType::Bool,
            vec![Some(3)],
            TensorValue::new(vec![3], TensorData::Bool(vec![true, false, true])).unwrap(),
        ),
        (
            ONNX_TYPE_FLOAT16,
            TensorDType::F16,
            vec![Some(2)],
            TensorValue::new(
                vec![2],
                TensorData::F16(vec![f16::from_f32(1.5).to_bits(), f16::from_f32(-2.25).to_bits()]),
            )
            .unwrap(),
        ),
    ];

    for (onnx_ty, expected_dtype, dims, input_val) in cases {
        let model = build_identity_model(onnx_ty, dims);
        let mut session =
            OnnxSession::load_bytes(&model, OnnxSessionConfig::default()).expect("identity load");
        assert_eq!(session.metadata().inputs[0].dtype, Some(expected_dtype));

        let mut inputs = BTreeMap::new();
        inputs.insert("x".to_owned(), input_val.clone());
        let outputs = session.run(inputs).expect("identity run");
        assert_eq!(outputs.get("y").unwrap(), &input_val);
    }
}

#[test]
fn embedding_pooling_normalization_truncation_and_similarity() {
    let model_bytes = build_gather_embedding_model(false, false);
    let tok_bytes = build_wordpiece_tokenizer_json();
    let table = embedding_table_rows();

    // Mean pooling without normalization -> exact average of [CLS](2), hello(4), [SEP](3)
    // and padded batch item ["hello", "hello world rust"]
    let mut mean_model = EmbeddingModel::load_bytes(
        &model_bytes,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::Mean,
            normalize: false,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load mean model");
    assert_eq!(mean_model.dimension(), Some(EMBEDDING_DIM));
    assert!(compiled_onnx_eps().contains(&mean_model.active_provider()));

    // Empty slice shortcut
    let empty_out = mean_model.embed(&[]).expect("empty embed");
    assert!(empty_out.embeddings.is_empty());
    assert!(empty_out.token_counts.is_empty());
    assert_eq!(empty_out.dimension, EMBEDDING_DIM);

    let batch_out = mean_model
        .embed(&["hello", "hello world rust"])
        .expect("batch embed");
    assert_eq!(batch_out.dimension, EMBEDDING_DIM);
    assert_eq!(batch_out.token_counts, vec![3, 5]);
    assert_eq!(batch_out.embeddings.len(), 2);

    // "hello" -> [CLS](2), hello(4), [SEP](3)
    let expected_hello_mean = mean_rows(&table, &[2, 4, 3]);
    assert_vec_close(&batch_out.embeddings[0], &expected_hello_mean, 1e-5);

    // "hello world rust" -> [CLS](2), hello(4), world(5), rust(6), [SEP](3)
    let expected_long_mean = mean_rows(&table, &[2, 4, 5, 6, 3]);
    assert_vec_close(&batch_out.embeddings[1], &expected_long_mean, 1e-5);

    // Cls pooling without normalization -> [CLS] row (id 2)
    let mut cls_model = EmbeddingModel::load_bytes(
        &model_bytes,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::Cls,
            normalize: false,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load cls model");
    let cls_vec = cls_model.embed_one("hello").expect("cls embed_one");
    assert_vec_close(&cls_vec, &table[2], 1e-5);

    // LastToken pooling without normalization on padded batch -> [SEP] row (id 3) for both!
    let mut last_model = EmbeddingModel::load_bytes(
        &model_bytes,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::LastToken,
            normalize: false,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load last_token model");
    let last_out = last_model
        .embed(&["hello", "hello world rust"])
        .expect("last_token embed");
    assert_vec_close(&last_out.embeddings[0], &table[3], 1e-5);
    assert_vec_close(&last_out.embeddings[1], &table[3], 1e-5);

    // Normalized embeddings -> unit L2 norm + cosine similarity
    let mut norm_model = EmbeddingModel::load_bytes(&model_bytes, &tok_bytes, EmbeddingConfig::default())
        .expect("load normalized model");
    let v1 = norm_model.embed_one("hello world").expect("norm embed_one 1");
    let v2 = norm_model.embed_one("hello world").expect("norm embed_one 2");
    let v3 = norm_model.embed_one("rust onnx").expect("norm embed_one 3");
    let norm1 = v1.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm1 - 1.0).abs() < 1e-5);
    let sim_same = cosine_similarity(&v1, &v2).expect("cosine same");
    let sim_diff = cosine_similarity(&v1, &v3).expect("cosine diff");
    assert!((sim_same - 1.0).abs() < 1e-5);
    assert!(sim_diff < sim_same);

    // Truncation to max_length = 4: "hello world rust onnx" (6 tokens w/ CLS/SEP) -> truncated to 4
    let mut trunc_model = EmbeddingModel::load_bytes(
        &model_bytes,
        &tok_bytes,
        EmbeddingConfig {
            max_length: 4,
            pooling: PoolingStrategy::Mean,
            normalize: false,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load truncated model");
    let trunc_out = trunc_model
        .embed(&["hello world rust onnx"])
        .expect("truncated embed");
    assert_eq!(trunc_out.token_counts, vec![4]);
    let expected_trunc_mean = mean_rows(&table, &[2, 4, 5, 3]);
    assert_vec_close(&trunc_out.embeddings[0], &expected_trunc_mean, 1e-5);

    // PoolingStrategy::None on rank-3 model -> ShapeMismatch
    let mut none_rank3_model = EmbeddingModel::load_bytes(
        &model_bytes,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load none pooling on rank3");
    assert!(matches!(
        none_rank3_model.embed(&["hello"]),
        Err(LlmError::ShapeMismatch { .. })
    ));
}

#[test]
fn embedding_load_files_token_type_ids_rank2_and_offline_checks() {
    let model_tti = build_gather_embedding_model(true, false);
    let model_rank2 = build_gather_embedding_model(false, true);
    let tok_bytes = build_wordpiece_tokenizer_json();

    let mut model_file = NamedTempFile::new().expect("temp model");
    model_file.write_all(&model_tti).expect("write model");
    model_file.flush().expect("flush model");

    let mut tok_file = NamedTempFile::new().expect("temp tok");
    tok_file.write_all(&tok_bytes).expect("write tok");
    tok_file.flush().expect("flush tok");

    let mut file_model =
        EmbeddingModel::load_files(model_file.path(), tok_file.path(), EmbeddingConfig::default())
            .expect("load_files with token_type_ids");
    let vec = file_model.embed_one("hello rust").expect("embed_one tti");
    assert_eq!(vec.len(), EMBEDDING_DIM);

    // Rank-2 sentence_embedding output with PoolingStrategy::None
    let mut rank2_model = EmbeddingModel::load_bytes(
        &model_rank2,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: true,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load rank2 model");
    let rank2_out = rank2_model.embed(&["hello", "local"]).expect("rank2 embed");
    assert_eq!(rank2_out.embeddings.len(), 2);
    assert_eq!(rank2_out.dimension, EMBEDDING_DIM);
    let norm = rank2_out.embeddings[0].iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5);

    // cosine_similarity edge cases
    assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 2.0]).unwrap(), 0.0);
    assert_eq!(cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).unwrap(), 0.0);
    assert!(matches!(cosine_similarity(&[], &[1.0]), Err(LlmError::ShapeMismatch { .. })));
    assert!(matches!(
        cosine_similarity(&[1.0, 2.0], &[1.0]),
        Err(LlmError::ShapeMismatch { .. })
    ));

    // Offline URI rejections
    assert!(matches!(
        EmbeddingModel::load_files(
            "https://example.com/model.onnx",
            tok_file.path(),
            EmbeddingConfig::default(),
        ),
        Err(LlmError::OfflinePolicyViolation { .. })
    ));
    assert!(matches!(
        EmbeddingModel::load_files(
            model_file.path(),
            "http://example.com/tokenizer.json",
            EmbeddingConfig::default(),
        ),
        Err(LlmError::OfflinePolicyViolation { .. })
    ));
}

#[test]
fn embedding_rejects_duplicate_input_names_and_runs_valid_configs() {
    let two_input_model = build_gather_embedding_model(false, false);
    let three_input_model = build_gather_embedding_model(true, false);
    let tok_bytes = build_wordpiece_tokenizer_json();

    // Duplicate token_type_ids_name == attention_mask must fail at load time.
    let dup_tti_mask = EmbeddingModel::load_bytes(
        &two_input_model,
        &tok_bytes,
        EmbeddingConfig {
            token_type_ids_name: Some("attention_mask".to_owned()),
            ..EmbeddingConfig::default()
        },
    );
    assert!(matches!(dup_tti_mask, Err(LlmError::InvalidInput { .. })));

    // Duplicate token_type_ids_name == input_ids must fail at load time.
    let dup_tti_ids = EmbeddingModel::load_bytes(
        &two_input_model,
        &tok_bytes,
        EmbeddingConfig {
            token_type_ids_name: Some("input_ids".to_owned()),
            ..EmbeddingConfig::default()
        },
    );
    assert!(matches!(dup_tti_ids, Err(LlmError::InvalidInput { .. })));

    // Duplicate attention_mask_name == input_ids must fail at load time.
    let dup_mask_ids = EmbeddingModel::load_bytes(
        &two_input_model,
        &tok_bytes,
        EmbeddingConfig {
            attention_mask_name: "input_ids".to_owned(),
            ..EmbeddingConfig::default()
        },
    );
    assert!(matches!(dup_mask_ids, Err(LlmError::InvalidInput { .. })));

    // Blank token_type_ids_name must fail at load time.
    let blank_tti = EmbeddingModel::load_bytes(
        &two_input_model,
        &tok_bytes,
        EmbeddingConfig {
            token_type_ids_name: Some("   ".to_owned()),
            ..EmbeddingConfig::default()
        },
    );
    assert!(matches!(blank_tti, Err(LlmError::InvalidInput { .. })));

    // Default config on two-input model produces expected non-zero embedding for "hello".
    let mut default_model =
        EmbeddingModel::load_bytes(&two_input_model, &tok_bytes, EmbeddingConfig::default())
            .expect("load two-input model");
    let vec = default_model.embed_one("hello").expect("embed hello");
    assert!(vec.iter().any(|&v| v != 0.0), "expected non-zero embedding");

    // Three-input model with distinct explicit token_type_ids succeeds cleanly.
    let mut tti_model = EmbeddingModel::load_bytes(
        &three_input_model,
        &tok_bytes,
        EmbeddingConfig {
            token_type_ids_name: Some("token_type_ids".to_owned()),
            ..EmbeddingConfig::default()
        },
    )
    .expect("load three-input model");
    let vec_tti = tti_model.embed_one("hello").expect("embed hello with tti");
    assert_vec_close(&vec, &vec_tti, 1e-5);
}

#[test]
fn onnx_optional_tensor_input_metadata_omission_provision_and_validation() {
    let model_bytes = build_optional_input_model();
    let mut session =
        OnnxSession::load_bytes(&model_bytes, OnnxSessionConfig::default()).expect("load optional model");

    let meta = session.metadata();
    assert_eq!(meta.inputs.len(), 2);
    assert_eq!(meta.inputs[0].name, "x");
    assert_eq!(meta.inputs[0].dtype, Some(TensorDType::F32));
    assert_eq!(meta.inputs[0].dimensions, vec![Some(1), Some(3)]);
    assert!(!meta.inputs[0].optional);

    assert_eq!(meta.inputs[1].name, "opt_bias");
    assert_eq!(meta.inputs[1].dtype, Some(TensorDType::F32));
    assert_eq!(meta.inputs[1].dimensions, vec![Some(1), Some(3)]);
    assert!(meta.inputs[1].optional);

    // 1. Omitting optional input succeeds and OptionalHasElement reports false.
    let mut omitted_inputs = BTreeMap::new();
    omitted_inputs.insert(
        "x".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
    );
    let out_omitted = session.run(omitted_inputs).expect("run omitting optional input");
    assert_eq!(out_omitted.get("out_x").unwrap().data(), &TensorData::F32(vec![1.0, 2.0, 3.0]));
    assert_eq!(out_omitted.get("has_opt").unwrap().data(), &TensorData::Bool(vec![false]));

    // 2. Providing valid optional tensor succeeds and OptionalHasElement reports true.
    let mut present_inputs = BTreeMap::new();
    present_inputs.insert(
        "x".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![4.0, 5.0, 6.0])).unwrap(),
    );
    present_inputs.insert(
        "opt_bias".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![0.5, 0.5, 0.5])).unwrap(),
    );
    let out_present = session.run(present_inputs).expect("run providing optional input");
    assert_eq!(out_present.get("out_x").unwrap().data(), &TensorData::F32(vec![4.0, 5.0, 6.0]));
    assert_eq!(out_present.get("has_opt").unwrap().data(), &TensorData::Bool(vec![true]));

    // 3. Wrong dtype on optional input is still rejected.
    let mut bad_dtype = BTreeMap::new();
    bad_dtype.insert(
        "x".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
    );
    bad_dtype.insert(
        "opt_bias".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::I32(vec![1, 2, 3])).unwrap(),
    );
    assert!(matches!(session.run(bad_dtype), Err(LlmError::DTypeMismatch { .. })));

    // 4. Wrong shape on optional input is still rejected.
    let mut bad_shape = BTreeMap::new();
    bad_shape.insert(
        "x".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
    );
    bad_shape.insert(
        "opt_bias".to_owned(),
        TensorValue::new(vec![1, 4], TensorData::F32(vec![1.0, 2.0, 3.0, 4.0])).unwrap(),
    );
    assert!(matches!(session.run(bad_shape), Err(LlmError::ShapeMismatch { .. })));

    // 5. Missing required input is still rejected.
    let mut missing_req = BTreeMap::new();
    missing_req.insert(
        "opt_bias".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
    );
    assert!(matches!(session.run(missing_req), Err(LlmError::InvalidInput { .. })));
}

#[test]
fn onnx_inter_op_threads_sequential_and_parallel_execution_agree() {
    let model_bytes = build_parallel_branches_f32_model();

    let zero_inter = OnnxSession::load_bytes(
        &model_bytes,
        OnnxSessionConfig {
            inter_op_threads: Some(0),
            ..OnnxSessionConfig::default()
        },
    );
    assert!(matches!(zero_inter, Err(LlmError::InvalidInput { .. })));

    let configs = [
        OnnxSessionConfig::default(),
        OnnxSessionConfig {
            intra_op_threads: Some(1),
            inter_op_threads: Some(1),
            ..OnnxSessionConfig::default()
        },
        OnnxSessionConfig {
            intra_op_threads: Some(1),
            inter_op_threads: Some(4),
            ..OnnxSessionConfig::default()
        },
    ];

    // Expected: (a + b) + (a * b) for a=[1,2,3,4], b=[2,3,4,5] -> [3+2, 5+6, 7+12, 9+20] = [5, 11, 19, 29]
    let expected = TensorData::F32(vec![5.0, 11.0, 19.0, 29.0]);
    for cfg in configs {
        let mut sess = OnnxSession::load_bytes(&model_bytes, cfg).expect("load multi-branch session");
        let mut inputs = BTreeMap::new();
        inputs.insert(
            "a".to_owned(),
            TensorValue::new(vec![1, 4], TensorData::F32(vec![1.0, 2.0, 3.0, 4.0])).unwrap(),
        );
        inputs.insert(
            "b".to_owned(),
            TensorValue::new(vec![1, 4], TensorData::F32(vec![2.0, 3.0, 4.0, 5.0])).unwrap(),
        );
        let outputs = sess.run(inputs).expect("run multi-branch session");
        assert_eq!(outputs.get("combined").unwrap().data(), &expected);
    }

    // Thread counts exceeding MAX_INFERENCE_THREADS and negative device_id must be rejected with InvalidInput.
    let overflow_u32 = (i32::MAX as u32) + 1;
    let over_max = MAX_INFERENCE_THREADS + 1;
    for bad_cfg in [
        OnnxSessionConfig {
            intra_op_threads: Some(over_max),
            ..OnnxSessionConfig::default()
        },
        OnnxSessionConfig {
            inter_op_threads: Some(over_max),
            ..OnnxSessionConfig::default()
        },
        OnnxSessionConfig {
            accelerator: AcceleratorConfig {
                num_threads: Some(over_max),
                ..AcceleratorConfig::default()
            },
            ..OnnxSessionConfig::default()
        },
        OnnxSessionConfig {
            intra_op_threads: Some(overflow_u32),
            ..OnnxSessionConfig::default()
        },
        OnnxSessionConfig {
            inter_op_threads: Some(overflow_u32),
            ..OnnxSessionConfig::default()
        },
        OnnxSessionConfig {
            accelerator: AcceleratorConfig {
                num_threads: Some(overflow_u32),
                ..AcceleratorConfig::default()
            },
            ..OnnxSessionConfig::default()
        },
        OnnxSessionConfig {
            accelerator: AcceleratorConfig {
                device_id: Some(-1),
                ..AcceleratorConfig::default()
            },
            ..OnnxSessionConfig::default()
        },
    ] {
        assert!(
            matches!(
                OnnxSession::load_bytes(&model_bytes, bad_cfg),
                Err(LlmError::InvalidInput { .. })
            ),
            "expected InvalidInput for out-of-range thread/device config"
        );
    }
}

#[test]
fn embedding_zero_mask_never_leaks_nonzero_padding_and_ignores_unrelated_aux_outputs() {
    let bare_tok = br###"{
  "version": "2.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": null, "lowercase": true},
  "pre_tokenizer": {"type": "BertPreTokenizer"},
  "post_processor": null,
  "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "hello": 4, "world": 5}
  }
}"###;
    let unmasked_model = build_unmasked_nonzero_pad_embedding_model();
    let table = embedding_table_rows();

    for pooling in [
        PoolingStrategy::Mean,
        PoolingStrategy::Cls,
        PoolingStrategy::LastToken,
    ] {
        for normalize in [false, true] {
            let mut model = EmbeddingModel::load_bytes(
                &unmasked_model,
                bare_tok,
                EmbeddingConfig {
                    pooling,
                    normalize,
                    ..EmbeddingConfig::default()
                },
            )
            .expect("load unmasked non-zero pad model");

            // Empty string has all-zero attention mask while padded alongside "hello world".
            let out = model.embed(&["", "hello world"]).expect("embed batch");
            assert_eq!(out.token_counts, vec![0, 2]);
            assert_eq!(
                out.embeddings[0],
                vec![0.0, 0.0, 0.0, 0.0],
                "all-zero mask leaked padding vector for pooling={pooling:?}, normalize={normalize}"
            );
            if !normalize {
                let expected = match pooling {
                    PoolingStrategy::Mean => mean_rows(&table, &[4, 5]),
                    PoolingStrategy::Cls => table[4].to_vec(),
                    PoolingStrategy::LastToken => table[5].to_vec(),
                    PoolingStrategy::None => unreachable!(),
                };
                assert_vec_close(&out.embeddings[1], &expected, 1e-5);
            }
        }
    }

    // Explicit non-default attention_mask_name missing from graph must fail at load time.
    let bad_mask_name = EmbeddingModel::load_bytes(
        &unmasked_model,
        bare_tok,
        EmbeddingConfig {
            attention_mask_name: "missing_mask".to_owned(),
            ..EmbeddingConfig::default()
        },
    );
    assert!(matches!(bad_mask_name, Err(LlmError::InvalidInput { .. })));

    // Model with valid `sentence_embedding` + unsupported `aux_u16` output:
    // selecting `sentence_embedding` must succeed while selecting `aux_u16` must fail with DTypeMismatch.
    let aux_model_bytes = build_embedding_model_with_unsupported_aux_output();
    let tok_bytes = build_wordpiece_tokenizer_json();
    let mut valid_out_model = EmbeddingModel::load_bytes(
        &aux_model_bytes,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load model with unsupported aux output");
    let vec = valid_out_model
        .embed_one("hello world")
        .expect("embedding must ignore unrelated aux_u16 output");
    assert_eq!(vec.len(), EMBEDDING_DIM);

    let mut bad_out_model = EmbeddingModel::load_bytes(
        &aux_model_bytes,
        &tok_bytes,
        EmbeddingConfig {
            output_name: Some("aux_u16".to_owned()),
            ..EmbeddingConfig::default()
        },
    )
    .expect("load selecting aux_u16");
    assert!(matches!(bad_out_model.embed_one("hello"), Err(LlmError::DTypeMismatch { .. })));

    // cosine_similarity must reject non-finite inputs with InvalidInput rather than returning 0.0.
    for (a, b) in [
        ([f32::NAN, 1.0], [1.0, 0.0]),
        ([1.0, 0.0], [f32::INFINITY, 1.0]),
        ([f32::NEG_INFINITY, 1.0], [1.0, 1.0]),
    ] {
        assert!(
            matches!(cosine_similarity(&a, &b), Err(LlmError::InvalidInput { .. })),
            "expected InvalidInput for non-finite cosine_similarity({a:?}, {b:?})"
        );
    }
}

#[test]
fn embedding_unmasked_grouped_batch_honors_fixed_and_multiple_of_tokenizer_padding() {
    let model_bytes = build_prepooled_unmasked_embedding_model(true);
    let tokenizer_variants = [
        (
            "fixed_8",
            br###"{
  "version": "2.0",
  "truncation": null,
  "padding": {"strategy": {"Fixed": 8}, "direction": "Right", "pad_to_multiple_of": null, "pad_id": 0, "pad_type_id": 0, "pad_token": "[PAD]"},
  "added_tokens": [
    {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": null, "lowercase": true},
  "pre_tokenizer": {"type": "BertPreTokenizer"},
  "post_processor": null,
  "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "hello": 4, "world": 5}
  }
}"###
                .as_slice(),
        ),
        (
            "multiple_of_8",
            br###"{
  "version": "2.0",
  "truncation": null,
  "padding": {"strategy": "BatchLongest", "direction": "Left", "pad_to_multiple_of": 8, "pad_id": 0, "pad_type_id": 0, "pad_token": "[PAD]"},
  "added_tokens": [
    {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": null, "lowercase": true},
  "pre_tokenizer": {"type": "BertPreTokenizer"},
  "post_processor": null,
  "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "hello": 4, "world": 5}
  }
}"###
                .as_slice(),
        ),
    ];

    for (label, tok_bytes) in tokenizer_variants {
        let mut model = EmbeddingModel::load_bytes(
            &model_bytes,
            tok_bytes,
            EmbeddingConfig {
                pooling: PoolingStrategy::None,
                normalize: false,
                ..EmbeddingConfig::default()
            },
        )
        .unwrap_or_else(|e| panic!("load {label} model: {e:?}"));

        let single_a = model.embed_one("hello").expect("embed single a");
        let single_b = model.embed_one("hello world").expect("embed single b");
        let batch = model.embed(&["hello", "hello world"]).expect("embed batch");

        assert_eq!(batch.token_counts, vec![1, 2], "token counts for {label}");
        assert_vec_close(&batch.embeddings[0], &single_a, 1e-5);
        assert_vec_close(&batch.embeddings[1], &single_b, 1e-5);
    }
}

#[test]
fn embedding_unmasked_prepooled_mixed_length_batches_match_single_inference() {
    let tok_bytes = build_wordpiece_tokenizer_json();
    let models = [
        ("aux_zero_pad", build_embedding_model_with_unsupported_aux_output()),
        ("zero_pad", build_prepooled_unmasked_embedding_model(false)),
        ("nonzero_pad", build_prepooled_unmasked_embedding_model(true)),
    ];

    for (label, model_bytes) in models {
        for normalize in [false, true] {
            let mut model = EmbeddingModel::load_bytes(
                &model_bytes,
                &tok_bytes,
                EmbeddingConfig {
                    pooling: PoolingStrategy::None,
                    normalize,
                    ..EmbeddingConfig::default()
                },
            )
            .unwrap_or_else(|err| panic!("load {label} (normalize={normalize}) failed: {err:?}"));

            let single_hello = model.embed_one("hello").expect("embed_one hello");
            let single_world = model.embed_one("world").expect("embed_one world");
            let single_hw = model.embed_one("hello world").expect("embed_one hello world");
            let single_long = model
                .embed_one("hello world rust")
                .expect("embed_one hello world rust");

            // Equal-length batch must match single-item inference.
            let eq_batch = model.embed(&["hello", "world"]).expect("equal-length batch");
            assert_eq!(eq_batch.token_counts, vec![3, 3]);
            assert_eq!(eq_batch.dimension, EMBEDDING_DIM);
            assert_vec_close(&eq_batch.embeddings[0], &single_hello, 1e-6);
            assert_vec_close(&eq_batch.embeddings[1], &single_world, 1e-6);

            // Mixed-length batch (interleaved lengths 4, 3, 5, 3) must match single-item inference
            // in exact original order without padding dilution or direction skew.
            let mixed = model
                .embed(&["hello world", "hello", "hello world rust", "world"])
                .expect("mixed-length batch");
            assert_eq!(mixed.token_counts, vec![4, 3, 5, 3]);
            assert_eq!(mixed.dimension, EMBEDDING_DIM);
            assert_vec_close(&mixed.embeddings[0], &single_hw, 1e-6);
            assert_vec_close(&mixed.embeddings[1], &single_hello, 1e-6);
            assert_vec_close(&mixed.embeddings[2], &single_long, 1e-6);
            assert_vec_close(&mixed.embeddings[3], &single_world, 1e-6);
        }
    }
}

#[test]
fn embedding_fixed_batch_unmasked_and_grouped_dimension_cache_atomicity() {
    let tok_bytes = build_wordpiece_tokenizer_json();
    let table = embedding_table_rows();

    // 1. Fixed-batch [2, seq] model without attention_mask must not split mixed-length pairs into batch-1 runs.
    let fixed_batch_model_bytes = build_fixed_batch_unmasked_embedding_model(2);
    let mut fixed_model = EmbeddingModel::load_bytes(
        &fixed_batch_model_bytes,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::Mean,
            normalize: false,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load fixed-batch unmasked model");

    let mixed_pair = fixed_model
        .embed(&["hello", "hello world rust"])
        .expect("fixed-batch [2, seq] unmasked model should handle mixed-length pair");
    assert_eq!(mixed_pair.token_counts, vec![3, 5]);
    assert_eq!(mixed_pair.dimension, EMBEDDING_DIM);
    assert_vec_close(&mixed_pair.embeddings[0], &mean_rows(&table, &[2, 4, 3]), 1e-5);
    assert_vec_close(&mixed_pair.embeddings[1], &mean_rows(&table, &[2, 4, 5, 6, 3]), 1e-5);

    // Passing batch size != 2 still returns ShapeMismatch.
    assert!(matches!(fixed_model.embed(&["hello"]), Err(LlmError::ShapeMismatch { .. })));

    // 2. Grouped dynamic-dimension mismatch must fail WITHOUT mutating cached `dimension()`.
    let dyn_dim_bytes = build_dynamic_seq_dim_unmasked_embedding_model();
    let mut dyn_model = EmbeddingModel::load_bytes(
        &dyn_dim_bytes,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load dynamic-dimension unmasked model");
    assert_eq!(dyn_model.dimension(), None);

    // "hello" -> 3 tokens -> output dim 3; "hello world" -> 4 tokens -> output dim 4 -> ShapeMismatch.
    let mismatch = dyn_model.embed(&["hello", "hello world"]);
    assert!(matches!(mismatch, Err(LlmError::ShapeMismatch { .. })));
    assert_eq!(
        dyn_model.dimension(),
        None,
        "failed grouped embed must not pollute cached_dimension"
    );
    assert_eq!(dyn_model.embed(&[]).expect("empty embed").dimension, 0);

    // Equal-length batch succeeds and caches dimension 3 cleanly.
    let ok_batch = dyn_model
        .embed(&["hello", "world"])
        .expect("equal-length batch should succeed");
    assert_eq!(ok_batch.dimension, 3);
    assert_eq!(dyn_model.dimension(), Some(3));
}

#[test]
fn embedding_fixed_batch_prepooled_unmasked_is_batch_invariant() {
    let tok_bytes = build_wordpiece_tokenizer_json();
    for nonzero_pad in [false, true] {
        let model_bytes = build_fixed_batch_prepooled_unmasked_embedding_model(2, nonzero_pad);
        for normalize in [false, true] {
            let mut model = EmbeddingModel::load_bytes(
                &model_bytes,
                &tok_bytes,
                EmbeddingConfig {
                    pooling: PoolingStrategy::None,
                    normalize,
                    ..EmbeddingConfig::default()
                },
            )
            .unwrap_or_else(|err| {
                panic!(
                    "load fixed-batch prepooled (nonzero_pad={nonzero_pad}, normalize={normalize}): {err:?}"
                )
            });

            let ref_short = model.embed(&["hello", "hello"]).expect("equal-length short pair");
            let ref_long = model
                .embed(&["hello world rust", "hello world rust"])
                .expect("equal-length long pair");

            // Mixed-length pair must match equal-length references without PAD token dilution/skew.
            let mixed = model
                .embed(&["hello", "hello world rust"])
                .expect("mixed-length pair on fixed-batch [2, seq] prepooled model");
            assert_eq!(mixed.token_counts, vec![3, 5]);
            assert_eq!(mixed.dimension, EMBEDDING_DIM);
            assert_vec_close(&mixed.embeddings[0], &ref_short.embeddings[0], 1e-6);
            assert_vec_close(&mixed.embeddings[1], &ref_long.embeddings[0], 1e-6);

            // Reversed order must also match exactly.
            let reversed = model
                .embed(&["hello world rust", "hello"])
                .expect("reversed mixed-length pair");
            assert_eq!(reversed.token_counts, vec![5, 3]);
            assert_vec_close(&reversed.embeddings[0], &ref_long.embeddings[0], 1e-6);
            assert_vec_close(&reversed.embeddings[1], &ref_short.embeddings[0], 1e-6);

            // Wrong batch size still returns ShapeMismatch.
            assert!(matches!(model.embed(&["hello"]), Err(LlmError::ShapeMismatch { .. })));
        }
    }

    // Fixed-batch AND fixed-seq [2, 5] unmasked prepooled model must pad mixed-length pair (3 & 5 tokens)
    // to [2, 5] in a single batch rather than splitting into [2, 3].
    let fixed_bs_bytes = build_fixed_batch_and_seq_prepooled_unmasked_embedding_model(2, 5);
    let mut fixed_bs_model = EmbeddingModel::load_bytes(
        &fixed_bs_bytes,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load fixed [2, 5] prepooled unmasked model");
    let bs_out = fixed_bs_model
        .embed(&["hello", "hello world rust"])
        .expect("mixed 3-token and 5-token pair should satisfy fixed [2, 5] input shape");
    assert_eq!(bs_out.token_counts, vec![3, 5]);
    assert_eq!(bs_out.dimension, EMBEDDING_DIM);
    let table = embedding_table_rows();
    assert_vec_close(&bs_out.embeddings[0], &mean_rows(&table, &[2, 4, 3, 0, 0]), 1e-5);
    assert_vec_close(&bs_out.embeddings[1], &mean_rows(&table, &[2, 4, 5, 6, 3]), 1e-5);
}

#[test]
fn embedding_grouped_zero_vs_nonzero_dim_returns_shape_mismatch() {
    let bare_tok = build_bare_wordpiece_tokenizer_json();
    let dyn_dim_bytes = build_dynamic_seq_dim_unmasked_embedding_model();
    let mut model = EmbeddingModel::load_bytes(
        &dyn_dim_bytes,
        &bare_tok,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load dynamic-dimension unmasked model with bare tokenizer");
    assert_eq!(model.dimension(), None);

    // "" encodes to 0 tokens (output dim 0), "hello" encodes to 1 token (output dim 1).
    // Both orders must fail with ShapeMismatch without mutating cached `dimension()`.
    for batch in [&["", "hello"][..], &["hello", ""][..]] {
        let err = model
            .embed(batch)
            .expect_err("zero-dim vs non-zero-dim grouped output must return ShapeMismatch");
        assert!(matches!(err, LlmError::ShapeMismatch { .. }), "batch={batch:?}, got {err:?}");
        assert_eq!(
            model.dimension(),
            None,
            "failed grouped embed for {batch:?} must not cache dimension"
        );
    }

    // Equal non-empty length batch succeeds cleanly and caches dimension 1.
    let ok = model.embed(&["hello", "world"]).expect("equal-length batch");
    assert_eq!(ok.dimension, 1);
    assert_eq!(ok.embeddings, vec![vec![4.0], vec![5.0]]);
    assert_eq!(model.dimension(), Some(1));
}

#[test]
fn embedding_fixed_batch_rank3_cross_token_unmasked_is_batch_invariant() {
    let bare_tok = build_bare_wordpiece_tokenizer_json();
    let model_bytes = build_fixed_batch_rank3_cross_token_unmasked_model(2);

    for normalize in [false, true] {
        let mut model = EmbeddingModel::load_bytes(
            &model_bytes,
            &bare_tok,
            EmbeddingConfig {
                pooling: PoolingStrategy::Mean,
                normalize,
                ..EmbeddingConfig::default()
            },
        )
        .unwrap_or_else(|err| panic!("load fixed-batch rank-3 cross-token (normalize={normalize}): {err:?}"));

        let ref_short = model.embed(&["hello", "hello"]).expect("equal-length short pair");
        let ref_long = model
            .embed(&["hello world", "hello world"])
            .expect("equal-length long pair");
        if !normalize {
            assert_vec_close(&ref_short.embeddings[0], &[4.0, 4.0], 1e-6);
            assert_vec_close(&ref_long.embeddings[0], &[4.5, 4.5], 1e-6);
        }

        let mixed = model
            .embed(&["hello", "hello world"])
            .expect("mixed-length pair on fixed-batch rank-3 cross-token model");
        assert_eq!(mixed.token_counts, vec![1, 2]);
        assert_eq!(mixed.dimension, 2);
        assert_vec_close(&mixed.embeddings[0], &ref_short.embeddings[0], 1e-6);
        assert_vec_close(&mixed.embeddings[1], &ref_long.embeddings[0], 1e-6);

        let reversed = model
            .embed(&["hello world", "hello"])
            .expect("reversed mixed-length pair");
        assert_eq!(reversed.token_counts, vec![2, 1]);
        assert_vec_close(&reversed.embeddings[0], &ref_long.embeddings[0], 1e-6);
        assert_vec_close(&reversed.embeddings[1], &ref_short.embeddings[0], 1e-6);

        // Wrong batch size still returns ShapeMismatch.
        assert!(matches!(model.embed(&["hello"]), Err(LlmError::ShapeMismatch { .. })));
    }
}

#[test]
fn embedding_fixed_seq_len_pads_short_batches_and_single_item_models() {
    let tok_bytes = build_wordpiece_tokenizer_json();
    let table = embedding_table_rows();

    // [2, 5] fixed-batch and fixed-seq model must pad all-short batches ([3, 3], [3, 4], [3, 5])
    // and truncate over-length texts to 5 tokens.
    let fixed_2x5 = build_fixed_batch_and_seq_prepooled_unmasked_embedding_model(2, 5);
    let mut model_2x5 = EmbeddingModel::load_bytes(
        &fixed_2x5,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load fixed [2, 5] model");

    let short_3_3 = model_2x5
        .embed(&["hello", "world"])
        .expect("all-short [3, 3] batch should pad to [2, 5]");
    assert_eq!(short_3_3.token_counts, vec![3, 3]);
    assert_eq!(short_3_3.dimension, EMBEDDING_DIM);
    assert_vec_close(&short_3_3.embeddings[0], &mean_rows(&table, &[2, 4, 3, 0, 0]), 1e-5);
    assert_vec_close(&short_3_3.embeddings[1], &mean_rows(&table, &[2, 5, 3, 0, 0]), 1e-5);

    let short_3_4 = model_2x5
        .embed(&["hello", "hello world"])
        .expect("short [3, 4] batch should pad to [2, 5]");
    assert_eq!(short_3_4.token_counts, vec![3, 4]);
    assert_vec_close(&short_3_4.embeddings[0], &mean_rows(&table, &[2, 4, 3, 0, 0]), 1e-5);
    assert_vec_close(&short_3_4.embeddings[1], &mean_rows(&table, &[2, 4, 5, 3, 0]), 1e-5);

    let full_3_5 = model_2x5
        .embed(&["hello", "hello world rust"])
        .expect("[3, 5] batch should match [2, 5]");
    assert_eq!(full_3_5.token_counts, vec![3, 5]);
    assert_vec_close(&full_3_5.embeddings[0], &mean_rows(&table, &[2, 4, 3, 0, 0]), 1e-5);
    assert_vec_close(&full_3_5.embeddings[1], &mean_rows(&table, &[2, 4, 5, 6, 3]), 1e-5);

    let over_len = model_2x5
        .embed(&["hello world rust onnx local", "hello"])
        .expect("over-length text should truncate to fixed seq 5");
    assert_eq!(over_len.token_counts, vec![5, 3]);

    // [1, 5] fixed-batch and fixed-seq single-item model must work with `embed_one`.
    let fixed_1x5 = build_fixed_batch_and_seq_prepooled_unmasked_embedding_model(1, 5);
    let mut model_1x5 = EmbeddingModel::load_bytes(
        &fixed_1x5,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load fixed [1, 5] model");
    let single = model_1x5
        .embed_one("hello")
        .expect("embed_one on fixed [1, 5] model should pad to 5");
    assert_vec_close(&single, &mean_rows(&table, &[2, 4, 3, 0, 0]), 1e-5);
}

#[test]
fn embedding_preserves_tokenizer_truncation_direction_in_normal_and_grouped_paths() {
    let model_bytes = build_dynamic_seq_dim_unmasked_embedding_model();

    for (direction, expected) in [("Left", vec![5.0, 6.0]), ("Right", vec![4.0, 5.0])] {
        let tok_bytes = build_bare_wordpiece_tokenizer_with_truncation(direction, 2);
        let mut model = EmbeddingModel::load_bytes(
            &model_bytes,
            &tok_bytes,
            EmbeddingConfig {
                pooling: PoolingStrategy::None,
                normalize: false,
                max_length: 2,
                ..EmbeddingConfig::default()
            },
        )
        .unwrap_or_else(|err| panic!("load {direction}-truncation model: {err:?}"));

        // Normal path (`encode_batch` via `embed_one`).
        let single = model
            .embed_one("hello world rust")
            .unwrap_or_else(|err| panic!("embed_one ({direction}): {err:?}"));
        assert_eq!(single, expected, "normal path must preserve {direction} truncation");

        // Grouped path (`embed_grouped_by_length` via multi-item unmasked batch).
        let grouped = model
            .embed(&["hello world rust", "world rust"])
            .unwrap_or_else(|err| panic!("grouped embed ({direction}): {err:?}"));
        assert_eq!(grouped.token_counts, vec![2, 2]);
        assert_eq!(
            grouped.embeddings[0], expected,
            "grouped path must preserve {direction} truncation"
        );
        assert_eq!(grouped.embeddings[1], vec![5.0, 6.0]);
    }
}

#[test]
fn embedding_enforces_effective_token_budget_across_fixed_dynamic_and_grouped_paths() {
    let tok_bytes = build_wordpiece_tokenizer_json();
    let bare_tok_bytes = build_bare_wordpiece_tokenizer_json();
    let table = embedding_table_rows();

    let fixed_1x5 = build_fixed_batch_and_seq_prepooled_unmasked_embedding_model(1, 5);
    let dyn_masked = build_gather_embedding_model(true, false);
    let dyn_unmasked = build_prepooled_unmasked_embedding_model(false);
    let fixed_batch_unmasked = build_fixed_batch_prepooled_unmasked_embedding_model(2, false);

    // 1. max_length = 1 with WordPiece ([CLS] + [SEP] = 2 special tokens):
    // fixed, dynamic, and grouped paths must consistently reject the insufficient token budget.
    let mut fixed_m1 = EmbeddingModel::load_bytes(
        &fixed_1x5,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            max_length: 1,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load fixed [1, 5] model with max_length=1");
    assert!(matches!(fixed_m1.embed(&["hello"]), Err(LlmError::InvalidInput { .. })));

    let mut dyn_masked_m1 = EmbeddingModel::load_bytes(
        &dyn_masked,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::Mean,
            normalize: false,
            max_length: 1,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load dynamic masked model with max_length=1");
    assert!(matches!(dyn_masked_m1.embed(&["hello"]), Err(LlmError::InvalidInput { .. })));

    let mut grouped_m1 = EmbeddingModel::load_bytes(
        &dyn_unmasked,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            max_length: 1,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load grouped unmasked model with max_length=1");
    assert!(matches!(
        grouped_m1.embed(&["hello", "hello world"]),
        Err(LlmError::InvalidInput { .. })
    ));

    let mut fixed_batch_grouped_m1 = EmbeddingModel::load_bytes(
        &fixed_batch_unmasked,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            max_length: 1,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load fixed-batch grouped model with max_length=1");
    assert!(matches!(
        fixed_batch_grouped_m1.embed(&["hello", "hello world"]),
        Err(LlmError::InvalidInput { .. })
    ));

    // 2. max_length = 2 allows [CLS, SEP] with token_counts = [2] across all paths.
    let mut fixed_m2 = EmbeddingModel::load_bytes(
        &fixed_1x5,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            max_length: 2,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load fixed [1, 5] with max_length=2");
    let fixed_m2_out = fixed_m2.embed(&["hello"]).expect("max_length=2 fixed embed");
    assert_eq!(fixed_m2_out.token_counts, vec![2]);
    assert_vec_close(&fixed_m2_out.embeddings[0], &mean_rows(&table, &[2, 3, 0, 0, 0]), 1e-5);

    let mut dyn_masked_m2 = EmbeddingModel::load_bytes(
        &dyn_masked,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::Mean,
            normalize: false,
            max_length: 2,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load dynamic masked with max_length=2");
    let dyn_m2_out = dyn_masked_m2
        .embed(&["hello"])
        .expect("max_length=2 dynamic embed");
    assert_eq!(dyn_m2_out.token_counts, vec![2]);
    assert_vec_close(&dyn_m2_out.embeddings[0], &mean_rows(&table, &[2, 3]), 1e-5);

    let mut grouped_m2 = EmbeddingModel::load_bytes(
        &dyn_unmasked,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            max_length: 2,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load grouped unmasked with max_length=2");
    let grouped_m2_out = grouped_m2
        .embed(&["hello", "hello world"])
        .expect("max_length=2 grouped embed");
    assert_eq!(grouped_m2_out.token_counts, vec![2, 2]);
    assert_vec_close(&grouped_m2_out.embeddings[0], &mean_rows(&table, &[2, 3]), 1e-5);

    // 3. max_length = 3 allows [CLS, hello, SEP] with token_counts = [3] across all paths.
    let mut fixed_m3 = EmbeddingModel::load_bytes(
        &fixed_1x5,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            max_length: 3,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load fixed [1, 5] with max_length=3");
    let fixed_m3_out = fixed_m3
        .embed(&["hello world"])
        .expect("max_length=3 fixed embed");
    assert_eq!(fixed_m3_out.token_counts, vec![3]);
    assert_vec_close(&fixed_m3_out.embeddings[0], &mean_rows(&table, &[2, 4, 3, 0, 0]), 1e-5);

    let mut dyn_masked_m3 = EmbeddingModel::load_bytes(
        &dyn_masked,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::Mean,
            normalize: false,
            max_length: 3,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load dynamic masked with max_length=3");
    let dyn_m3_out = dyn_masked_m3
        .embed(&["hello world"])
        .expect("max_length=3 dynamic embed");
    assert_eq!(dyn_m3_out.token_counts, vec![3]);
    assert_vec_close(&dyn_m3_out.embeddings[0], &mean_rows(&table, &[2, 4, 3]), 1e-5);

    // 4. Bare WordPiece tokenizer (no special tokens) continues to work with max_length = 1.
    let mut bare_fixed = EmbeddingModel::load_bytes(
        &fixed_1x5,
        &bare_tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            max_length: 1,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load fixed [1, 5] with bare tokenizer and max_length=1");
    let bare_fixed_out = bare_fixed
        .embed(&["hello world"])
        .expect("bare tokenizer max_length=1 fixed embed");
    assert_eq!(bare_fixed_out.token_counts, vec![1]);
    assert_vec_close(&bare_fixed_out.embeddings[0], &mean_rows(&table, &[4, 0, 0, 0, 0]), 1e-5);

    let mut bare_grouped = EmbeddingModel::load_bytes(
        &dyn_unmasked,
        &bare_tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            max_length: 1,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load grouped unmasked with bare tokenizer and max_length=1");
    let bare_grouped_out = bare_grouped
        .embed(&["hello world", "world rust"])
        .expect("bare tokenizer max_length=1 grouped embed");
    assert_eq!(bare_grouped_out.token_counts, vec![1, 1]);
    assert_vec_close(&bare_grouped_out.embeddings[0], &mean_rows(&table, &[4]), 1e-5);
    assert_vec_close(&bare_grouped_out.embeddings[1], &mean_rows(&table, &[5]), 1e-5);
}

#[test]
fn embedding_publishes_zero_dimension_and_preserves_cache_on_failure() {
    let bare_tok = build_bare_wordpiece_tokenizer_json();
    let dyn_dim_bytes = build_dynamic_seq_dim_unmasked_embedding_model();
    let mut model = EmbeddingModel::load_bytes(
        &dyn_dim_bytes,
        &bare_tok,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load dynamic-dimension unmasked model with bare tokenizer");

    // Initially unknown.
    assert_eq!(model.dimension(), None);
    assert_eq!(model.embed(&[]).expect("pre-inference empty batch").dimension, 0);
    assert_eq!(model.dimension(), None);

    // 1 -> dim 1
    let d1 = model.embed(&["hello"]).expect("dim-1 inference");
    assert_eq!(d1.dimension, 1);
    assert_eq!(d1.embeddings, vec![vec![4.0]]);
    assert_eq!(model.dimension(), Some(1));

    // 1 -> 0 (single empty string produces valid zero-dim vector; dimension must update to Some(0))
    let d0 = model.embed(&[""]).expect("dim-0 inference");
    assert_eq!(d0.dimension, 0);
    assert_eq!(d0.embeddings, vec![Vec::<f32>::new()]);
    assert_eq!(model.dimension(), Some(0));

    // Subsequent empty batch reflects observed dim 0.
    let empty_after_zero = model.embed(&[]).expect("empty batch after dim-0");
    assert_eq!(empty_after_zero.dimension, 0);
    assert_eq!(model.dimension(), Some(0));

    // Failed mixed-dimension batch must NOT overwrite cached dimension Some(0).
    assert!(matches!(model.embed(&["hello", ""]), Err(LlmError::ShapeMismatch { .. })));
    assert_eq!(model.dimension(), Some(0));

    // 0 -> 2
    let d2 = model.embed(&["hello world"]).expect("dim-2 inference");
    assert_eq!(d2.dimension, 2);
    assert_eq!(d2.embeddings, vec![vec![4.0, 5.0]]);
    assert_eq!(model.dimension(), Some(2));

    // Failed mixed-dimension batch must preserve Some(2).
    assert!(matches!(
        model.embed(&["hello", "hello world"]),
        Err(LlmError::ShapeMismatch { .. })
    ));
    assert_eq!(model.dimension(), Some(2));

    // All-empty grouped batch must publish Some(0).
    let all_empty_grouped = model.embed(&["", ""]).expect("all-empty grouped batch");
    assert_eq!(all_empty_grouped.dimension, 0);
    assert_eq!(all_empty_grouped.embeddings, vec![Vec::<f32>::new(), Vec::<f32>::new()]);
    assert_eq!(model.dimension(), Some(0));
}

#[test]
fn onnx_unsupported_input_dtype_returns_dtype_mismatch() {
    const ONNX_TYPE_UINT16: i32 = 4;

    // Model declares a valid ONNX Runtime tensor type (UINT16) not representable in `TensorData`.
    let u16_model = build_identity_model(ONNX_TYPE_UINT16, vec![Some(1)]);
    let mut u16_session =
        OnnxSession::load_bytes(&u16_model, OnnxSessionConfig::default()).expect("load UINT16 identity");
    assert_eq!(u16_session.metadata().inputs[0].dtype, None);

    let mut inputs = BTreeMap::new();
    inputs.insert(
        "x".to_owned(),
        TensorValue::new(vec![1], TensorData::I32(vec![1])).expect("i32 tensor"),
    );
    let err = u16_session
        .run(inputs)
        .expect_err("submitting i32 to UINT16 model input must return DTypeMismatch");
    assert!(matches!(err, LlmError::DTypeMismatch { .. }), "got {err:?}");
    assert_eq!(err.domain_code(), Some(nsh_llm_common::codes::ERR_LLM_DTYPE_MISMATCH));

    // Control: supported i32 identity model succeeds cleanly.
    let i32_model = build_identity_model(ONNX_TYPE_INT32, vec![Some(1)]);
    let mut i32_session =
        OnnxSession::load_bytes(&i32_model, OnnxSessionConfig::default()).expect("load INT32 identity");
    let mut ok_inputs = BTreeMap::new();
    ok_inputs.insert(
        "x".to_owned(),
        TensorValue::new(vec![1], TensorData::I32(vec![42])).expect("i32 tensor"),
    );
    let out = i32_session.run(ok_inputs).expect("INT32 identity run");
    assert_eq!(out["y"].data(), &TensorData::I32(vec![42]));
}

#[test]
fn onnx_external_data_scanner_and_authorized_in_memory_loading() {
    // Inline model has no external data locations.
    let add_bytes = build_add_f32_model();
    assert!(collect_external_data_locations(&add_bytes).unwrap().is_empty());

    // Top-level external initializer model.
    let (ext_model, ext_weights) = build_external_bias_add_model("weights.bin", [10.0, 20.0, 30.0]);
    assert_eq!(
        collect_external_data_locations(&ext_model).unwrap(),
        vec!["weights.bin".to_owned()]
    );

    // Nested subgraph (`If` then_branch) external initializer model.
    let (sub_model, sub_weights) = build_external_subgraph_model("nested/sub_weights.bin");
    assert_eq!(
        collect_external_data_locations(&sub_model).unwrap(),
        vec!["nested/sub_weights.bin".to_owned()]
    );

    // Pure `load_bytes` rejects models referencing external files on disk.
    let err = OnnxSession::load_bytes(&ext_model, OnnxSessionConfig::default())
        .expect_err("load_bytes must reject external data references");
    assert!(matches!(err, LlmError::ModelLoad { .. }), "got {err:?}");

    // `load_authorized_file_bytes` rejects missing, duplicate, and NUL-containing external keys.
    let missing_err = OnnxSession::load_authorized_file_bytes(&ext_model, &[], OnnxSessionConfig::default())
        .expect_err("missing external buffer must fail");
    assert!(matches!(missing_err, LlmError::ModelLoad { .. }));

    let dup_bufs = vec![
        ("weights.bin".to_owned(), Arc::<[u8]>::from(ext_weights.as_slice())),
        ("weights.bin".to_owned(), Arc::<[u8]>::from(ext_weights.as_slice())),
    ];
    let dup_err =
        OnnxSession::load_authorized_file_bytes(&ext_model, &dup_bufs, OnnxSessionConfig::default())
            .expect_err("duplicate external buffer key must fail");
    assert!(matches!(dup_err, LlmError::InvalidInput { .. }), "got {dup_err:?}");

    let nul_bufs = vec![
        ("weights.bin\0extra".to_owned(), Arc::<[u8]>::from(ext_weights.as_slice())),
        ("weights.bin".to_owned(), Arc::<[u8]>::from(ext_weights.as_slice())),
    ];
    let nul_err =
        OnnxSession::load_authorized_file_bytes(&ext_model, &nul_bufs, OnnxSessionConfig::default())
            .expect_err("NUL in external buffer key must fail");
    assert!(matches!(nul_err, LlmError::InvalidInput { .. }), "got {nul_err:?}");

    // `load_authorized_file_bytes` succeeds strictly in memory when authorized buffers are supplied.
    let ext_bufs = vec![("weights.bin".to_owned(), Arc::<[u8]>::from(ext_weights.as_slice()))];
    let mut mem_session =
        OnnxSession::load_authorized_file_bytes(&ext_model, &ext_bufs, OnnxSessionConfig::default())
            .expect("authorized in-memory external data load should succeed");
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "x".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
    );
    let out = mem_session.run(inputs).expect("run external-bias model");
    assert_eq!(out["y"].data(), &TensorData::F32(vec![11.0, 22.0, 33.0]));

    // Nested subgraph external initializers are detected by the scanner, rejected in pure
    // `load_bytes` and `load_authorized_file_bytes` (ORT only maps top-level in-memory external
    // initializers), and run cleanly from disk via `load_file`.
    assert!(matches!(
        OnnxSession::load_bytes(&sub_model, OnnxSessionConfig::default()),
        Err(LlmError::ModelLoad { .. })
    ));
    let sub_bufs = vec![("nested/sub_weights.bin".to_owned(), Arc::<[u8]>::from(sub_weights.as_slice()))];
    assert!(matches!(
        OnnxSession::load_authorized_file_bytes(&sub_model, &sub_bufs, OnnxSessionConfig::default()),
        Err(LlmError::ModelLoad { .. })
    ));

    let dir = tempfile::tempdir().expect("create tempdir");
    let nested_dir = dir.path().join("nested");
    std::fs::create_dir_all(&nested_dir).expect("create nested dir");
    let sub_model_path = dir.path().join("sub_ext.onnx");
    std::fs::write(&sub_model_path, &sub_model).expect("write subgraph external model");
    std::fs::write(nested_dir.join("sub_weights.bin"), &sub_weights).expect("write subgraph weights");
    let mut sub_session = OnnxSession::load_file(&sub_model_path, OnnxSessionConfig::default())
        .expect("load_file subgraph external model");
    let mut sub_in = BTreeMap::new();
    sub_in.insert(
        "cond".to_owned(),
        TensorValue::new(Vec::new(), TensorData::Bool(vec![true])).unwrap(),
    );
    let sub_out = sub_session.run(sub_in).expect("run subgraph external model");
    assert_eq!(sub_out["out"].data(), &TensorData::F32(vec![7.0, 8.0]));

    // Subgraph external data location pointing to a directory must be rejected before ORT opens it.
    let dir_target = tempfile::tempdir().expect("create dir target tempdir");
    std::fs::create_dir_all(dir_target.path().join("nested/sub_weights.bin"))
        .expect("create directory at subgraph external path");
    let dir_sub_model_path = dir_target.path().join("sub_ext_dir.onnx");
    std::fs::write(&dir_sub_model_path, &sub_model).expect("write subgraph model");
    let dir_err = OnnxSession::load_file(&dir_sub_model_path, OnnxSessionConfig::default())
        .expect_err("subgraph external data pointing to a directory must fail");
    assert!(
        matches!(dir_err, LlmError::Io(ref io) if io.kind() == std::io::ErrorKind::IsADirectory),
        "got {dir_err:?}"
    );

    // Native Rust `load_file` loads valid local external weights and rejects URI external locations.
    let model_path = dir.path().join("ext_add.onnx");
    std::fs::write(&model_path, &ext_model).expect("write model");
    std::fs::write(dir.path().join("weights.bin"), &ext_weights).expect("write weights");
    let mut file_session =
        OnnxSession::load_file(&model_path, OnnxSessionConfig::default()).expect("load_file external model");
    let mut file_in = BTreeMap::new();
    file_in.insert(
        "x".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![0.5, 1.5, 2.5])).unwrap(),
    );
    let file_out = file_session.run(file_in).expect("run load_file external model");
    assert_eq!(file_out["y"].data(), &TensorData::F32(vec![10.5, 21.5, 32.5]));

    let (remote_ext_model, _) =
        build_external_bias_add_model("https://evil.invalid/weights.bin", [1.0, 2.0, 3.0]);
    let remote_model_path = dir.path().join("remote_ext.onnx");
    std::fs::write(&remote_model_path, &remote_ext_model).expect("write remote ext model");
    let offline_err = OnnxSession::load_file(&remote_model_path, OnnxSessionConfig::default())
        .expect_err("URI external data location must violate offline policy");
    assert!(
        matches!(offline_err, LlmError::OfflinePolicyViolation { .. }),
        "got {offline_err:?}"
    );
}

#[test]
fn embedding_rejects_excessive_fixed_seq_dim_before_tokenizer_allocation() {
    let tok_bytes = build_wordpiece_tokenizer_json();

    // Fixed [1, i64::MAX] model loads on CPU ORT but must reject with ShapeMismatch before tokenizer
    // allocation instead of panicking on Vec capacity overflow.
    let huge_model = build_fixed_seq_shape_probe_embedding_model(i64::MAX);
    let mut huge_embedder = EmbeddingModel::load_bytes(
        &huge_model,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load [1, i64::MAX] shape probe model");
    let err = huge_embedder
        .embed_one("hello")
        .expect_err("fixed_seq = i64::MAX must reject with ShapeMismatch");
    assert!(matches!(err, LlmError::ShapeMismatch { .. }), "got {err:?}");
    assert_eq!(err.domain_code(), Some(nsh_llm_common::codes::ERR_LLM_SHAPE_MISMATCH));

    // Control: same graph with reasonable fixed_seq = 5 succeeds cleanly.
    let small_model = build_fixed_seq_shape_probe_embedding_model(5);
    let mut small_embedder = EmbeddingModel::load_bytes(
        &small_model,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load [1, 5] shape probe model");
    let vec = small_embedder
        .embed_one("hello")
        .expect("fixed_seq=5 control must succeed");
    assert_eq!(vec, vec![1.0, 5.0]);
}

#[test]
fn fixed_batch_unmasked_grouping_preserves_original_row_positions() {
    let model_bytes = build_fixed_batch_row_biased_unmasked_embedding_model();
    let tok_bytes = build_wordpiece_tokenizer_json();
    let mut model = EmbeddingModel::load_bytes(
        &model_bytes,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: false,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load fixed-batch [2, seq] row-biased unmasked model");

    let table = embedding_table_rows();
    let add_bias = |base: Vec<f32>, bias: f32| -> Vec<f32> { base.into_iter().map(|v| v + bias).collect() };

    let hello_base = mean_rows(&table, &[2, 4, 3]);
    let world_base = mean_rows(&table, &[2, 5, 3]);
    let long_base = mean_rows(&table, &[2, 4, 5, 6, 3]);

    // 1. Equal-length batch: row 0 gets +10, row 1 gets +20.
    let equal = model.embed(&["hello", "world"]).expect("equal-length batch");
    assert_vec_close(&equal.embeddings[0], &add_bias(hello_base.clone(), 10.0), 1e-5);
    assert_vec_close(&equal.embeddings[1], &add_bias(world_base, 20.0), 1e-5);

    // 2. Mixed-length batch [short, long]: row 0 MUST still receive +10 and row 1 MUST receive +20.
    let mixed = model
        .embed(&["hello", "hello world rust"])
        .expect("mixed-length batch");
    assert_vec_close(&mixed.embeddings[0], &add_bias(hello_base.clone(), 10.0), 1e-5);
    assert_vec_close(&mixed.embeddings[1], &add_bias(long_base.clone(), 20.0), 1e-5);

    // 3. Reversed mixed-length batch [long, short]: row 0 receives +10, row 1 receives +20.
    let reversed = model
        .embed(&["hello world rust", "hello"])
        .expect("reversed mixed-length batch");
    assert_vec_close(&reversed.embeddings[0], &add_bias(long_base, 10.0), 1e-5);
    assert_vec_close(&reversed.embeddings[1], &add_bias(hello_base, 20.0), 1e-5);
}

#[test]
fn non_tensor_sequence_input_returns_dtype_mismatch() {
    let model_bytes = onnx_builder::build_sequence_input_model();
    let mut session = OnnxSession::load_bytes(&model_bytes, OnnxSessionConfig::default())
        .expect("load Sequence-input ONNX model");

    for tensor in [
        TensorValue::new(vec![], TensorData::F32(vec![1.0])).expect("scalar tensor"),
        TensorValue::new(vec![2], TensorData::F32(vec![1.0, 2.0])).expect("1D tensor"),
    ] {
        let mut inputs = BTreeMap::new();
        inputs.insert("input_seq".to_owned(), tensor);
        let err = session
            .run(inputs)
            .expect_err("submitting tensor to non-tensor Sequence input must fail");
        assert!(
            matches!(err, LlmError::DTypeMismatch { ref expected, .. } if expected == "sequence"),
            "expected DTypeMismatch(sequence), got {err:?}"
        );
        assert_eq!(err.domain_code(), Some(nsh_llm_common::codes::ERR_LLM_DTYPE_MISMATCH));
    }
}

#[test]
fn onnx_top_level_sparse_initializer_external_data_rejected_in_memory_and_uses_model_dir_for_load_file() {
    const CHILD_ENV: &str = "NSH_ONNX_SPARSE_EXT_CHILD";
    const MODEL_PATH_ENV: &str = "NSH_ONNX_SPARSE_EXT_MODEL";

    if std::env::var_os(CHILD_ENV).is_some() {
        let model_path = std::path::PathBuf::from(std::env::var_os(MODEL_PATH_ENV).expect("model path env"));
        let model_bytes = std::fs::read(&model_path).expect("read sparse external model");
        let decoy_bytes = std::fs::read(model_path.parent().unwrap().join("secret.bin"))
            .expect("read model_dir secret.bin");

        // Verify scanner classifies top-level `sparse_initializer` into `scan.subgraph` (non-dense).
        let scan = nsh_onnx::external_data::scan_external_data_bytes(&model_bytes)
            .expect("scan sparse external model");
        assert!(
            scan.top_level.is_empty(),
            "sparse_initializer must not be classified as top_level"
        );
        assert_eq!(scan.subgraph, vec!["secret.bin".to_owned()]);

        // Pure `load_bytes` and `load_authorized_file_bytes` must BOTH reject with `ModelLoad`
        // even though `secret.bin` exists in the child process CWD.
        let bytes_err = OnnxSession::load_bytes(&model_bytes, OnnxSessionConfig::default())
            .expect_err("load_bytes must reject sparse_initializer external data");
        assert!(matches!(bytes_err, LlmError::ModelLoad { .. }), "got {bytes_err:?}");

        let mem_ext = vec![("secret.bin".to_owned(), Arc::<[u8]>::from(decoy_bytes.as_slice()))];
        let auth_err =
            OnnxSession::load_authorized_file_bytes(&model_bytes, &mem_ext, OnnxSessionConfig::default())
                .expect_err("load_authorized_file_bytes must reject sparse_initializer external data");
        assert!(matches!(auth_err, LlmError::ModelLoad { .. }), "got {auth_err:?}");

        // Native `OnnxSession::load_file` falls back to `LoadSource::File` and loads from
        // `model_dir/secret.bin` ([10, 20, 30]), NOT from `cwd/secret.bin` ([999, 999, 999]).
        let mut file_session = OnnxSession::load_file(&model_path, OnnxSessionConfig::default())
            .expect("native load_file should load sparse_initializer from model_dir");
        let mut inputs = BTreeMap::new();
        inputs.insert(
            "x".to_owned(),
            TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
        );
        let out = file_session.run(inputs).expect("run sparse_initializer model");
        assert_eq!(out["y"].data(), &TensorData::F32(vec![11.0, 22.0, 33.0]));
        return;
    }

    let tmp = tempfile::tempdir().expect("create tempdir");
    let model_dir = tmp.path().join("model_dir");
    let cwd_dir = tmp.path().join("cwd_dir");
    std::fs::create_dir_all(&model_dir).expect("create model_dir");
    std::fs::create_dir_all(&cwd_dir).expect("create cwd_dir");

    let (model_bytes, decoy_bytes) = build_sparse_external_bias_add_model("secret.bin", [10.0, 20.0, 30.0]);
    let mut cwd_secret_bytes = Vec::with_capacity(12);
    for val in [999.0_f32, 999.0_f32, 999.0_f32] {
        cwd_secret_bytes.extend_from_slice(&val.to_le_bytes());
    }

    let model_path = model_dir.join("sparse_ext.onnx");
    std::fs::write(&model_path, &model_bytes).expect("write sparse_ext.onnx");
    std::fs::write(model_dir.join("secret.bin"), &decoy_bytes).expect("write model_dir/secret.bin");
    std::fs::write(cwd_dir.join("secret.bin"), &cwd_secret_bytes).expect("write cwd_dir/secret.bin");

    let current_exe = std::env::current_exe().expect("locate current test executable");
    let output = std::process::Command::new(&current_exe)
        .current_dir(&cwd_dir)
        .arg("--exact")
        .arg("onnx_top_level_sparse_initializer_external_data_rejected_in_memory_and_uses_model_dir_for_load_file")
        .arg("--nocapture")
        .env(CHILD_ENV, "1")
        .env(MODEL_PATH_ENV, &model_path)
        .output()
        .expect("spawn isolated CWD child test");
    assert!(
        output.status.success(),
        "sparse_initializer child test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn onnx_subdirectory_external_data_uses_authorized_model_dir_not_cwd() {
    const CHILD_ENV: &str = "NSH_ONNX_SUBDIR_EXT_CHILD";
    const MODEL_PATH_ENV: &str = "NSH_ONNX_SUBDIR_EXT_MODEL";

    if std::env::var_os(CHILD_ENV).is_some() {
        let model_path = std::path::PathBuf::from(std::env::var_os(MODEL_PATH_ENV).expect("model path env"));
        let model_bytes = std::fs::read(&model_path).expect("read subdir external model");
        let auth_weights = std::fs::read(model_path.parent().unwrap().join("sub").join("weights.bin"))
            .expect("read authorized models/sub/weights.bin");

        // 1. Native `OnnxSession::load_file` loads authorized `models/sub/weights.bin` ([10, 20, 30]),
        //    never CWD decoy `sub/weights.bin` ([999, 999, 999]).
        let mut file_session = OnnxSession::load_file(&model_path, OnnxSessionConfig::default())
            .expect("load_file with sub/weights.bin should succeed");
        let mut inputs = BTreeMap::new();
        inputs.insert(
            "x".to_owned(),
            TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
        );
        let file_out = file_session
            .run(inputs.clone())
            .expect("run load_file subdir model");
        assert_eq!(file_out["y"].data(), &TensorData::F32(vec![11.0, 22.0, 33.0]));

        // 2. `OnnxSession::load_authorized_file_bytes` uses the flat in-memory alias and produces
        //    exact `[11, 22, 33]` from authorized memory buffer, ignoring CWD decoy.
        let ext_bufs = vec![("sub/weights.bin".to_owned(), Arc::<[u8]>::from(auth_weights.as_slice()))];
        let mut mem_session =
            OnnxSession::load_authorized_file_bytes(&model_bytes, &ext_bufs, OnnxSessionConfig::default())
                .expect("load_authorized_file_bytes with sub/weights.bin should succeed");
        let mem_out = mem_session
            .run(inputs)
            .expect("run authorized bytes subdir model");
        assert_eq!(mem_out["y"].data(), &TensorData::F32(vec![11.0, 22.0, 33.0]));
        return;
    }

    let tmp = tempfile::tempdir().expect("create tempdir");
    let model_dir = tmp.path().join("models");
    let cwd_dir = tmp.path().join("cwd");
    std::fs::create_dir_all(model_dir.join("sub")).expect("create models/sub");
    std::fs::create_dir_all(cwd_dir.join("sub")).expect("create cwd/sub");

    let (model_bytes, auth_weights) = build_external_bias_add_model("sub/weights.bin", [10.0, 20.0, 30.0]);
    let mut cwd_decoy = Vec::with_capacity(12);
    for val in [999.0_f32, 999.0_f32, 999.0_f32] {
        cwd_decoy.extend_from_slice(&val.to_le_bytes());
    }

    let model_path = model_dir.join("subdir_ext.onnx");
    std::fs::write(&model_path, &model_bytes).expect("write subdir_ext.onnx");
    std::fs::write(model_dir.join("sub").join("weights.bin"), &auth_weights).expect("write auth weights");
    std::fs::write(cwd_dir.join("sub").join("weights.bin"), &cwd_decoy).expect("write cwd decoy");

    let current_exe = std::env::current_exe().expect("locate current test executable");
    let output = std::process::Command::new(&current_exe)
        .current_dir(&cwd_dir)
        .arg("--exact")
        .arg("onnx_subdirectory_external_data_uses_authorized_model_dir_not_cwd")
        .arg("--nocapture")
        .env(CHILD_ENV, "1")
        .env(MODEL_PATH_ENV, &model_path)
        .output()
        .expect("spawn isolated CWD subdir external test");
    assert!(
        output.status.success(),
        "subdir external data child test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn onnx_load_file_rejects_dot_normalized_windows_device_unc_external_data_offline() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let (model_bytes, _) =
        build_external_bias_add_model(r"\\.\.\UNC\nonexistent.invalid\share\weights.bin", [1.0, 2.0, 3.0]);
    let model_path = tmp.path().join("dot_unc_ext.onnx");
    std::fs::write(&model_path, &model_bytes).expect("write dot_unc_ext.onnx");

    let err = OnnxSession::load_file(&model_path, OnnxSessionConfig::default())
        .expect_err("non-verbatim device UNC external data with dot segments must fail offline");
    assert!(
        matches!(err, LlmError::OfflinePolicyViolation { .. }),
        "expected OfflinePolicyViolation before any filesystem/SMB open, got {err:?}"
    );
}

fn mean_rows(table: &[[f32; EMBEDDING_DIM]], ids: &[usize]) -> Vec<f32> {
    let mut sum = [0.0_f32; EMBEDDING_DIM];
    for &id in ids {
        for (dst, &src) in sum.iter_mut().zip(table[id].iter()) {
            *dst += src;
        }
    }
    let count = ids.len() as f32;
    sum.into_iter().map(|v| v / count).collect()
}

fn assert_vec_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len());
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!((a - e).abs() <= tol, "mismatch at index {idx}: actual={a}, expected={e}");
    }
}

#[test]
fn split_encoded_sparse_external_values_merges_and_loads_via_load_file() {
    use prost::encoding::{WireType, encode_key, encode_varint};

    fn encode_len_delim(buf: &mut Vec<u8>, field: u32, bytes: &[u8]) {
        encode_key(field, WireType::LengthDelimited, buf);
        encode_varint(bytes.len() as u64, buf);
        buf.extend_from_slice(bytes);
    }

    // Build a split-encoded `SparseTensorProto.values` where wire chunk 1 carries
    // `data_location = EXTERNAL` and wire chunk 2 carries `external_data.location`.
    let mut kv = Vec::new();
    encode_len_delim(&mut kv, 1, b"location");
    encode_len_delim(&mut kv, 2, b"sparse_weights.bin");

    let mut values_part1 = Vec::new();
    encode_key(14, WireType::Varint, &mut values_part1);
    encode_varint(1, &mut values_part1); // DATA_LOCATION_EXTERNAL

    let mut values_part2 = Vec::new();
    encode_len_delim(&mut values_part2, 13, &kv);

    let mut sparse_proto = Vec::new();
    encode_len_delim(&mut sparse_proto, 1, &values_part1);
    encode_len_delim(&mut sparse_proto, 1, &values_part2);

    let mut graph_proto = Vec::new();
    encode_len_delim(&mut graph_proto, 15, &sparse_proto);

    let mut model_proto = Vec::new();
    encode_len_delim(&mut model_proto, 7, &graph_proto);

    let scan = nsh_onnx::external_data::scan_external_data_bytes(&model_proto)
        .expect("split-encoded SparseTensorProto.values must merge cleanly");
    assert_eq!(scan.subgraph, vec!["sparse_weights.bin".to_owned()]);

    // Duplicate `location` across split chunks must still be rejected.
    let mut dup_sparse = sparse_proto.clone();
    encode_len_delim(&mut dup_sparse, 1, &values_part2);
    let mut dup_graph = Vec::new();
    encode_len_delim(&mut dup_graph, 15, &dup_sparse);
    let mut dup_model = Vec::new();
    encode_len_delim(&mut dup_model, 7, &dup_graph);
    assert!(matches!(
        nsh_onnx::external_data::scan_external_data_bytes(&dup_model),
        Err(LlmError::ModelLoad { .. })
    ));

    // Also verify real `load_file` with standard sparse external bias model works through the
    // isolated private snapshot and runs after `load_file` returns (snapshot dropped).
    let (single_model, weights) = build_sparse_external_bias_add_model("sparse_weights.bin", [2.0, 4.0, 6.0]);
    let dir = tempfile::tempdir().expect("create tempdir");
    let model_path = dir.path().join("sparse.onnx");
    std::fs::write(&model_path, &single_model).expect("write sparse model");
    std::fs::write(dir.path().join("sparse_weights.bin"), &weights).expect("write sparse weights");
    let mut session = OnnxSession::load_file(&model_path, OnnxSessionConfig::default())
        .expect("load_file sparse model via private snapshot");
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "x".to_owned(),
        TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
    );
    let out = session.run(inputs).expect("run sparse model after snapshot drop");
    assert_eq!(out["y"].data(), &TensorData::F32(vec![3.0, 6.0, 9.0]));
}

#[test]
fn embedding_handles_static_zero_dim_empty_token_huge_hidden_non_finite_norm_and_dynamic_budget() {
    use prost::Message as _;

    // 1. Static `[batch, 0]` model reports `dimension() == Some(0)` before AND after inference.
    let zero_dim_model = build_constant_shape_embedding_model(vec![None, Some(0)], vec![1, 0], &[]);
    let tok_bytes = build_wordpiece_tokenizer_json();
    let mut zero_model = EmbeddingModel::load_bytes(
        &zero_dim_model,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: true,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load static [batch, 0] model");
    assert_eq!(zero_model.dimension(), Some(0));
    let zero_out = zero_model.embed(&["hello"]).expect("embed [1, 0]");
    assert_eq!(zero_out.dimension, 0);
    assert_eq!(zero_model.dimension(), Some(0));

    // 2. Empty token axis `[1, 0, 1_073_741_824]` must reject with ShapeMismatch before allocating.
    let huge_empty_model =
        build_constant_shape_embedding_model(vec![None, None, None], vec![1, 0, 1_073_741_824], &[]);
    let bare_tok = build_bare_wordpiece_tokenizer_json();
    let mut huge_empty = EmbeddingModel::load_bytes(
        &huge_empty_model,
        &bare_tok,
        EmbeddingConfig {
            pooling: PoolingStrategy::Mean,
            normalize: false,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load [1, 0, 1_073_741_824] model");
    let empty_err = huge_empty
        .embed(&[""])
        .expect_err("empty token axis with huge hidden dim must reject with ShapeMismatch");
    assert!(matches!(empty_err, LlmError::ShapeMismatch { .. }), "got {empty_err:?}");

    // 3. `normalize = true` rejects NaN / Inf model outputs while allowing finite zero vectors.
    let nan_model_bytes =
        build_constant_shape_embedding_model(vec![None, Some(2)], vec![1, 2], &[f32::NAN, 1.0]);
    let mut nan_model = EmbeddingModel::load_bytes(
        &nan_model_bytes,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: true,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load NaN output model");
    let nan_err = nan_model
        .embed_one("hello")
        .expect_err("NaN output with normalize=true must fail");
    assert!(matches!(nan_err, LlmError::InferenceFailed { .. }), "got {nan_err:?}");

    let finite_zero_bytes =
        build_constant_shape_embedding_model(vec![None, Some(2)], vec![1, 2], &[0.0, 0.0]);
    let mut finite_zero = EmbeddingModel::load_bytes(
        &finite_zero_bytes,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::None,
            normalize: true,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load zero output model");
    assert_eq!(finite_zero.embed_one("hello").expect("zero vector allowed"), vec![0.0, 0.0]);

    // 4. Dynamic batch padding enforces `16 Mi` element budget BEFORE padding matrix allocation.
    let dyn_model = build_gather_embedding_model(false, false);
    let mut dyn_embedder = EmbeddingModel::load_bytes(
        &dyn_model,
        &tok_bytes,
        EmbeddingConfig {
            pooling: PoolingStrategy::Mean,
            normalize: false,
            max_length: 16_384,
            ..EmbeddingConfig::default()
        },
    )
    .expect("load dynamic embedding model");
    let long_text = "hello ".repeat(2_000);
    let mut texts: Vec<&str> = vec!["hi"; 10_000];
    texts[0] = long_text.as_str();
    let budget_err = dyn_embedder
        .embed(&texts)
        .expect_err("10_000 * 2_002 > 16 Mi elements must fail with ShapeMismatch before padding");
    assert!(matches!(budget_err, LlmError::ShapeMismatch { .. }), "got {budget_err:?}");

    // Helper building a tiny ONNX model taking `input_ids` [batch, seq] and emitting a constant
    // float tensor with the given `output_dims` and `const_shape` / `const_values`.
    fn build_constant_shape_embedding_model(
        output_dims: Vec<Option<i64>>,
        const_shape: Vec<i64>,
        const_values: &[f32],
    ) -> Vec<u8> {
        #[derive(Clone, PartialEq, prost::Message)]
        struct Dim {
            #[prost(int64, tag = "1")]
            dim_value: i64,
            #[prost(string, tag = "2")]
            dim_param: String,
        }
        #[derive(Clone, PartialEq, prost::Message)]
        struct Shape {
            #[prost(message, repeated, tag = "1")]
            dim: Vec<Dim>,
        }
        #[derive(Clone, PartialEq, prost::Message)]
        struct TensorType {
            #[prost(int32, tag = "1")]
            elem_type: i32,
            #[prost(message, optional, tag = "2")]
            shape: Option<Shape>,
        }
        #[derive(Clone, PartialEq, prost::Message)]
        struct TypeProto {
            #[prost(message, optional, tag = "1")]
            tensor_type: Option<TensorType>,
        }
        #[derive(Clone, PartialEq, prost::Message)]
        struct ValueInfo {
            #[prost(string, tag = "1")]
            name: String,
            #[prost(message, optional, tag = "2")]
            r#type: Option<TypeProto>,
        }
        #[derive(Clone, PartialEq, prost::Message)]
        struct TensorProto {
            #[prost(int64, repeated, tag = "1")]
            dims: Vec<i64>,
            #[prost(int32, tag = "2")]
            data_type: i32,
            #[prost(string, tag = "8")]
            name: String,
            #[prost(bytes = "vec", tag = "9")]
            raw_data: Vec<u8>,
        }
        #[derive(Clone, PartialEq, prost::Message)]
        struct Attr {
            #[prost(string, tag = "1")]
            name: String,
            #[prost(message, optional, tag = "5")]
            t: Option<TensorProto>,
            #[prost(int32, tag = "20")]
            r#type: i32,
        }
        #[derive(Clone, PartialEq, prost::Message)]
        struct Node {
            #[prost(string, repeated, tag = "1")]
            input: Vec<String>,
            #[prost(string, repeated, tag = "2")]
            output: Vec<String>,
            #[prost(string, tag = "4")]
            op_type: String,
            #[prost(message, repeated, tag = "5")]
            attribute: Vec<Attr>,
        }
        #[derive(Clone, PartialEq, prost::Message)]
        struct Graph {
            #[prost(message, repeated, tag = "1")]
            node: Vec<Node>,
            #[prost(string, tag = "2")]
            name: String,
            #[prost(message, repeated, tag = "11")]
            input: Vec<ValueInfo>,
            #[prost(message, repeated, tag = "12")]
            output: Vec<ValueInfo>,
        }
        #[derive(Clone, PartialEq, prost::Message)]
        struct Opset {
            #[prost(int64, tag = "2")]
            version: i64,
        }
        #[derive(Clone, PartialEq, prost::Message)]
        struct Model {
            #[prost(int64, tag = "1")]
            ir_version: i64,
            #[prost(message, optional, tag = "7")]
            graph: Option<Graph>,
            #[prost(message, repeated, tag = "8")]
            opset_import: Vec<Opset>,
        }

        let mut raw_data = Vec::with_capacity(const_values.len() * 4);
        for &v in const_values {
            raw_data.extend_from_slice(&v.to_le_bytes());
        }
        let make_vi = |name: &str, elem_type: i32, dims: Vec<Option<i64>>| ValueInfo {
            name: name.to_owned(),
            r#type: Some(TypeProto {
                tensor_type: Some(TensorType {
                    elem_type,
                    shape: Some(Shape {
                        dim: dims
                            .into_iter()
                            .enumerate()
                            .map(|(i, d)| match d {
                                Some(v) => Dim {
                                    dim_value: v,
                                    dim_param: String::new(),
                                },
                                None => Dim {
                                    dim_value: 0,
                                    dim_param: format!("d{i}"),
                                },
                            })
                            .collect(),
                    }),
                }),
            }),
        };

        let model = Model {
            ir_version: 9,
            opset_import: vec![Opset { version: 18 }],
            graph: Some(Graph {
                name: "const_shape_embed".to_owned(),
                input: vec![
                    make_vi("input_ids", 7, vec![None, None]),
                    make_vi("attention_mask", 7, vec![None, None]),
                ],
                output: vec![make_vi("sentence_embedding", 1, output_dims)],
                node: vec![Node {
                    input: vec![],
                    output: vec!["sentence_embedding".to_owned()],
                    op_type: "Constant".to_owned(),
                    attribute: vec![Attr {
                        name: "value".to_owned(),
                        t: Some(TensorProto {
                            dims: const_shape,
                            data_type: 1,
                            name: "c".to_owned(),
                            raw_data,
                        }),
                        r#type: 4, // TENSOR
                    }],
                }],
            }),
        };
        model.encode_to_vec()
    }
}

#[test]
fn onnx_load_file_enforces_external_data_containment_and_tensor_shape_i64_bounds() {
    init_runtime(&OnnxRuntimeConfig::default()).expect("init ONNX runtime");

    // 1. Zero-element tensor with a dimension > i64::MAX must be rejected at TensorValue::new
    //    with ShapeMismatch rather than wrapping to a negative i64 inside ORT.
    #[cfg(target_pointer_width = "64")]
    {
        let huge_zero = TensorValue::new(vec![0, usize::MAX], TensorData::F32(Vec::new()));
        assert!(matches!(huge_zero, Err(LlmError::ShapeMismatch { .. })), "got {huge_zero:?}");
    }
    let valid_zero = TensorValue::new(vec![0, 4], TensorData::F32(Vec::new()));
    assert!(
        valid_zero.is_ok(),
        "valid zero-element shape must still succeed: {valid_zero:?}"
    );

    // 2. Native OnnxSession::load_file must reject external_data paths escaping model_dir
    //    via parent traversal, absolute paths, or out-of-directory symlinks, while allowing
    //    legitimate in-directory external weights (and intra-directory symlinks).
    let root = tempfile::tempdir().expect("tempdir");
    let model_dir = root.path().join("models");
    let outside_dir = root.path().join("outside");
    std::fs::create_dir_all(model_dir.join("nested")).expect("create model_dir/nested");
    std::fs::create_dir_all(&outside_dir).expect("create outside_dir");

    let (valid_ext_model, ext_weights) =
        build_external_bias_add_model("nested/real_weights.bin", [10.0, 20.0, 30.0]);
    std::fs::write(model_dir.join("nested/real_weights.bin"), &ext_weights).expect("write real weights");
    std::fs::write(outside_dir.join("secret.bin"), &ext_weights).expect("write outside weights");

    // 2a. Parent traversal `../outside/secret.bin` must fail with ModelLoad.
    let (traverse_model, _) = build_external_bias_add_model("../outside/secret.bin", [10.0, 20.0, 30.0]);
    let traverse_path = model_dir.join("traverse.onnx");
    std::fs::write(&traverse_path, &traverse_model).expect("write traverse.onnx");
    let traverse_err = OnnxSession::load_file(&traverse_path, OnnxSessionConfig::default())
        .expect_err("parent traversal external data must be rejected");
    assert!(matches!(traverse_err, LlmError::ModelLoad { .. }), "got {traverse_err:?}");

    // 2b. Absolute external_data path must fail with ModelLoad.
    let abs_loc = outside_dir.join("secret.bin").to_string_lossy().into_owned();
    let (abs_model, _) = build_external_bias_add_model(&abs_loc, [10.0, 20.0, 30.0]);
    let abs_path = model_dir.join("abs.onnx");
    std::fs::write(&abs_path, &abs_model).expect("write abs.onnx");
    let abs_err = OnnxSession::load_file(&abs_path, OnnxSessionConfig::default())
        .expect_err("absolute external data path must be rejected");
    assert!(matches!(abs_err, LlmError::ModelLoad { .. }), "got {abs_err:?}");

    // 2c. Valid contained model succeeds.
    let cpu_config = OnnxSessionConfig {
        accelerator: AcceleratorConfig {
            provider: ExecutionProvider::Cpu,
            ..AcceleratorConfig::default()
        },
        ..OnnxSessionConfig::default()
    };
    let valid_path = model_dir.join("valid.onnx");
    std::fs::write(&valid_path, &valid_ext_model).expect("write valid.onnx");
    let valid_session = OnnxSession::load_file(&valid_path, cpu_config.clone())
        .expect("contained external weights must load cleanly");
    assert_eq!(valid_session.metadata().active_provider, ExecutionProvider::Cpu);

    // 2d. On Unix, test symlink escape (rejected) vs intra-directory symlink (allowed) for both
    //     top-level dense and subgraph external initializers.
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(outside_dir.join("secret.bin"), model_dir.join("escape_link.bin"))
            .expect("create escaping symlink");
        let (esc_top_model, _) = build_external_bias_add_model("escape_link.bin", [10.0, 20.0, 30.0]);
        let esc_top_path = model_dir.join("esc_top.onnx");
        std::fs::write(&esc_top_path, &esc_top_model).expect("write esc_top.onnx");
        let esc_top_err = OnnxSession::load_file(&esc_top_path, cpu_config.clone())
            .expect_err("top-level symlink escaping model_dir must be rejected");
        assert!(matches!(esc_top_err, LlmError::ModelLoad { .. }), "got {esc_top_err:?}");

        let (esc_sub_model, _) = build_external_subgraph_model("escape_link.bin");
        let esc_sub_path = model_dir.join("esc_sub.onnx");
        std::fs::write(&esc_sub_path, &esc_sub_model).expect("write esc_sub.onnx");
        let esc_sub_err = OnnxSession::load_file(&esc_sub_path, cpu_config.clone())
            .expect_err("subgraph symlink escaping model_dir must be rejected");
        assert!(matches!(esc_sub_err, LlmError::ModelLoad { .. }), "got {esc_sub_err:?}");

        std::os::unix::fs::symlink(
            model_dir.join("nested/real_weights.bin"),
            model_dir.join("in_dir_link.bin"),
        )
        .expect("create intra-directory symlink");
        let (ok_link_model, _) = build_external_bias_add_model("in_dir_link.bin", [10.0, 20.0, 30.0]);
        let ok_link_path = model_dir.join("ok_link.onnx");
        std::fs::write(&ok_link_path, &ok_link_model).expect("write ok_link.onnx");
        let ok_link_session = OnnxSession::load_file(&ok_link_path, cpu_config)
            .expect("intra-directory symlink must remain allowed");
        assert_eq!(ok_link_session.metadata().active_provider, ExecutionProvider::Cpu);
    }
}
