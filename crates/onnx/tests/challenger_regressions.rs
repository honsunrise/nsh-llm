//! Challenger concurrency, boundary, and reference-differential probes for `nsh-onnx`.

mod onnx_builder;

use std::collections::BTreeMap;
use std::sync::{Arc, Barrier, Mutex};

use half::f16;
use nsh_llm_common::LlmError;
use nsh_onnx::{
    EmbeddingConfig, EmbeddingModel, OnnxRuntimeConfig, OnnxSession, OnnxSessionConfig, PoolingStrategy,
    TensorDType, TensorData, TensorValue, cosine_similarity, init_runtime,
};
use tempfile::NamedTempFile;

use crate::onnx_builder::{
    EMBEDDING_DIM, ONNX_TYPE_FLOAT, ONNX_TYPE_FLOAT16, ONNX_TYPE_INT64, build_add_f32_model,
    build_gather_embedding_model, build_identity_model, build_wordpiece_tokenizer_json, embedding_table_rows,
};

const ONNX_TYPE_UINT8: i32 = 2;
const ONNX_TYPE_INT8: i32 = 3;
const ONNX_TYPE_DOUBLE: i32 = 11;

fn build_bare_wordpiece_tokenizer_json() -> Vec<u8> {
    r###"{
  "version": "2.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": {
    "type": "BertNormalizer",
    "clean_text": true,
    "handle_chinese_chars": true,
    "strip_accents": null,
    "lowercase": true
  },
  "pre_tokenizer": {
    "type": "BertPreTokenizer"
  },
  "post_processor": null,
  "decoder": {
    "type": "WordPiece",
    "prefix": "##",
    "cleanup": true
  },
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": {
      "[PAD]": 0,
      "[UNK]": 1,
      "[CLS]": 2,
      "[SEP]": 3,
      "hello": 4,
      "world": 5,
      "rust": 6,
      "onnx": 7,
      "##s": 8,
      "local": 9
    }
  }
}"###
    .as_bytes()
    .to_vec()
}

/// Independent double-precision reference implementation for pooling + optional L2 normalization.
fn ref_pool_and_normalize(
    hidden_batch: &[Vec<[f32; EMBEDDING_DIM]>],
    masks: &[Vec<i64>],
    strategy: PoolingStrategy,
    normalize: bool,
) -> Vec<Vec<f32>> {
    hidden_batch
        .iter()
        .zip(masks.iter())
        .map(|(seq_vecs, mask)| {
            let mut out_f64 = [0.0_f64; EMBEDDING_DIM];
            if !seq_vecs.is_empty() {
                match strategy {
                    PoolingStrategy::Mean => {
                        let mut weight_sum = 0.0_f64;
                        for (vec, &m) in seq_vecs.iter().zip(mask.iter()) {
                            if m != 0 {
                                weight_sum += 1.0;
                                for (acc, &v) in out_f64.iter_mut().zip(vec.iter()) {
                                    *acc += f64::from(v);
                                }
                            }
                        }
                        let denom = if weight_sum > 1e-9 { weight_sum } else { 1e-9 };
                        for acc in &mut out_f64 {
                            *acc /= denom;
                        }
                    },
                    PoolingStrategy::Cls => {
                        if let Some(idx) = mask.iter().position(|&m| m != 0) {
                            for (dst, &v) in out_f64.iter_mut().zip(seq_vecs[idx].iter()) {
                                *dst = f64::from(v);
                            }
                        }
                    },
                    PoolingStrategy::LastToken => {
                        if let Some(idx) = mask.iter().rposition(|&m| m != 0) {
                            for (dst, &v) in out_f64.iter_mut().zip(seq_vecs[idx].iter()) {
                                *dst = f64::from(v);
                            }
                        }
                    },
                    PoolingStrategy::None => panic!("unsupported in rank-3 reference"),
                }
            }

            let mut out: Vec<f32> = out_f64.iter().map(|&v| v as f32).collect();
            if normalize {
                let norm_sq: f64 = out.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let norm = norm_sq.sqrt();
                if norm > 0.0 && norm.is_finite() {
                    for v in &mut out {
                        *v = (f64::from(*v) / norm) as f32;
                    }
                }
            }
            out
        })
        .collect()
}

fn ref_cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

#[test]
fn concurrent_init_runtime_race_and_conflict_probes() {
    let threads = 8;
    let barrier = Arc::new(Barrier::new(threads));
    let other = NamedTempFile::new().expect("temp file");
    let other_path = other.path().to_path_buf();

    std::thread::scope(|s| {
        for idx in 0..threads {
            let b = Arc::clone(&barrier);
            let p = other_path.clone();
            s.spawn(move || {
                b.wait();
                let env_res = init_runtime(&OnnxRuntimeConfig::default());
                assert!(env_res.is_ok(), "thread {idx} default init failed: {env_res:?}");

                // Conflicting path must consistently fail without poisoning INIT_MUTEX.
                let conflict = init_runtime(&OnnxRuntimeConfig {
                    library_path: Some(p),
                    allow_env_override: true,
                });
                assert!(matches!(conflict, Err(LlmError::ModelLoad { .. })));
            });
        }
    });

    // Subsequent default init still succeeds cleanly.
    assert!(init_runtime(&OnnxRuntimeConfig::default()).is_ok());
}

#[test]
fn concurrent_onnx_session_and_embedding_model_across_threads() {
    let add_bytes = build_add_f32_model();
    let shared_session = Arc::new(Mutex::new(
        OnnxSession::load_bytes(&add_bytes, OnnxSessionConfig::default()).expect("load add session"),
    ));

    let embed_bytes = build_gather_embedding_model(false, false);
    let tok_bytes = build_wordpiece_tokenizer_json();
    let shared_embed = Arc::new(Mutex::new(
        EmbeddingModel::load_bytes(&embed_bytes, &tok_bytes, EmbeddingConfig::default())
            .expect("load embedding model"),
    ));

    let threads = 6;
    let barrier = Arc::new(Barrier::new(threads));

    std::thread::scope(|s| {
        for tid in 0..threads {
            let sess = Arc::clone(&shared_session);
            let emb = Arc::clone(&shared_embed);
            let b = Arc::clone(&barrier);
            let add_bytes_ref = &add_bytes;
            s.spawn(move || {
                b.wait();
                for iter in 0..5 {
                    let base = (tid * 10 + iter) as f32;
                    let mut inputs = BTreeMap::new();
                    inputs.insert(
                        "a".to_owned(),
                        TensorValue::new(vec![1, 3], TensorData::F32(vec![base, base + 1.0, base + 2.0]))
                            .unwrap(),
                    );
                    inputs.insert(
                        "b".to_owned(),
                        TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
                    );
                    let out = sess.lock().unwrap().run(inputs).expect("shared session run");
                    assert_eq!(
                        out.get("sum").unwrap().data(),
                        &TensorData::F32(vec![base + 1.0, base + 3.0, base + 5.0])
                    );

                    // Also run independent per-thread session sharing the same process-wide ORT env.
                    let mut local_sess = OnnxSession::load_bytes(add_bytes_ref, OnnxSessionConfig::default())
                        .expect("per-thread session load");
                    let mut local_in = BTreeMap::new();
                    local_in.insert(
                        "a".to_owned(),
                        TensorValue::new(vec![1, 3], TensorData::F32(vec![base, 0.0, 0.0])).unwrap(),
                    );
                    local_in.insert(
                        "b".to_owned(),
                        TensorValue::new(vec![1, 3], TensorData::F32(vec![2.0, 0.0, 0.0])).unwrap(),
                    );
                    let local_out = local_sess.run(local_in).expect("local session run");
                    assert_eq!(
                        local_out.get("sum").unwrap().data(),
                        &TensorData::F32(vec![base + 2.0, 0.0, 0.0])
                    );

                    let emb_out = emb
                        .lock()
                        .unwrap()
                        .embed(&["hello", "hello world rust"])
                        .expect("shared embed");
                    assert_eq!(emb_out.embeddings.len(), 2);
                    assert_eq!(emb_out.dimension, EMBEDDING_DIM);
                }
            });
        }
    });
}

#[test]
fn repeated_onnx_session_load_run_drop_loop_is_stable() {
    let add_bytes = build_add_f32_model();
    for i in 0..40 {
        let mut session =
            OnnxSession::load_bytes(&add_bytes, OnnxSessionConfig::default()).expect("load in loop");
        let v = i as f32;
        let mut inputs = BTreeMap::new();
        inputs.insert(
            "a".to_owned(),
            TensorValue::new(vec![1, 3], TensorData::F32(vec![v, v, v])).unwrap(),
        );
        inputs.insert(
            "b".to_owned(),
            TensorValue::new(vec![1, 3], TensorData::F32(vec![1.0, 2.0, 3.0])).unwrap(),
        );
        let out = session.run(inputs).expect("run in loop");
        assert_eq!(
            out.get("sum").unwrap().data(),
            &TensorData::F32(vec![v + 1.0, v + 2.0, v + 3.0])
        );
    }
}

#[test]
fn reference_differential_pooling_uneven_padding_zero_masks_and_zero_norm() {
    let model_bytes = build_gather_embedding_model(false, false);
    let bare_tok = build_bare_wordpiece_tokenizer_json();
    let table = embedding_table_rows();

    // Batch with uneven padding + empty string producing all-zero attention_mask [0, 0, 0]!
    // "" -> [] padded to len 3 => ids [0,0,0], mask [0,0,0]
    // "hello" -> [4] padded to len 3 => ids [4,0,0], mask [1,0,0]
    // "hello world rust" -> [4,5,6] => ids [4,5,6], mask [1,1,1]
    let texts = ["", "hello", "hello world rust"];
    let hidden_batch = vec![
        vec![table[0], table[0], table[0]],
        vec![table[4], table[0], table[0]],
        vec![table[4], table[5], table[6]],
    ];
    let masks = vec![vec![0, 0, 0], vec![1, 0, 0], vec![1, 1, 1]];

    for strategy in [
        PoolingStrategy::Mean,
        PoolingStrategy::Cls,
        PoolingStrategy::LastToken,
    ] {
        for normalize in [false, true] {
            let mut model = EmbeddingModel::load_bytes(
                &model_bytes,
                &bare_tok,
                EmbeddingConfig {
                    pooling: strategy,
                    normalize,
                    ..EmbeddingConfig::default()
                },
            )
            .expect("load model");

            let out = model.embed(&texts).expect("embed batch with all-zero mask item");
            assert_eq!(out.token_counts, vec![0, 1, 3]);
            assert_eq!(out.dimension, EMBEDDING_DIM);

            let expected = ref_pool_and_normalize(&hidden_batch, &masks, strategy, normalize);
            for (b, (actual_vec, expected_vec)) in out.embeddings.iter().zip(expected.iter()).enumerate() {
                assert!(actual_vec.iter().all(|x| x.is_finite()), "non-finite at batch {b}");
                for (d, (&a, &e)) in actual_vec.iter().zip(expected_vec.iter()).enumerate() {
                    assert!(
                        (a - e).abs() <= 1e-6,
                        "strategy={strategy:?} normalize={normalize} batch={b} dim={d}: actual={a}, expected={e}"
                    );
                }
            }

            // Cosine similarity between zero-norm vector and non-zero vector must be 0.0 (no NaN).
            let sim_zero = cosine_similarity(&out.embeddings[0], &out.embeddings[2]).unwrap();
            assert_eq!(sim_zero, 0.0);

            // Differential check against naive f64 cosine_similarity.
            let sim_non_zero = cosine_similarity(&out.embeddings[1], &out.embeddings[2]).unwrap();
            let ref_sim = ref_cosine_similarity(&out.embeddings[1], &out.embeddings[2]);
            assert!(
                (sim_non_zero - ref_sim).abs() <= 1e-6,
                "cosine mismatch: actual={sim_non_zero}, ref={ref_sim}"
            );
        }
    }
}

#[test]
fn embedding_all_empty_bare_tokenizer_zero_seq_len() {
    let model_bytes = build_gather_embedding_model(false, false);
    let bare_tok = build_bare_wordpiece_tokenizer_json();
    let mut model =
        EmbeddingModel::load_bytes(&model_bytes, &bare_tok, EmbeddingConfig::default()).expect("load model");

    // Probe what happens when seq_len == 0 (all texts tokenize to 0 tokens).
    let res = model.embed(&[""]);
    match res {
        Ok(out) => {
            assert_eq!(out.embeddings.len(), 1);
            assert_eq!(out.token_counts, vec![0]);
            assert!(out.embeddings[0].iter().all(|&v| v == 0.0));
        },
        Err(err) => {
            // If ORT itself rejects 0-length Gather input, ensure it is a clean LlmError (no panic).
            assert!(matches!(err, LlmError::InferenceFailed { .. } | LlmError::ShapeMismatch { .. }));
        },
    }
}

#[test]
fn tensor_boundary_inputs_zero_element_scalar_f16_specials_and_integer_extremes() {
    // 1. Zero-element tensor [0, 4] on Identity
    let zero_model = build_identity_model(ONNX_TYPE_FLOAT, vec![None, Some(4)]);
    let mut zero_sess =
        OnnxSession::load_bytes(&zero_model, OnnxSessionConfig::default()).expect("load zero-el model");
    let zero_tensor = TensorValue::new(vec![0, 4], TensorData::F32(vec![])).unwrap();
    let mut zero_in = BTreeMap::new();
    zero_in.insert("x".to_owned(), zero_tensor.clone());
    let zero_out = zero_sess.run(zero_in).expect("0-element tensor must run cleanly");
    assert_eq!(zero_out.get("y").unwrap(), &zero_tensor);

    // 2. Scalar rank-0 tensor [] on Identity
    let scalar_model = build_identity_model(ONNX_TYPE_FLOAT, vec![]);
    let mut scalar_sess =
        OnnxSession::load_bytes(&scalar_model, OnnxSessionConfig::default()).expect("load scalar model");
    let scalar_tensor = TensorValue::new(vec![], TensorData::F32(vec![42.5])).unwrap();
    let mut scalar_in = BTreeMap::new();
    scalar_in.insert("x".to_owned(), scalar_tensor.clone());
    let scalar_out = scalar_sess
        .run(scalar_in)
        .expect("scalar rank-0 tensor must run cleanly");
    assert_eq!(scalar_out.get("y").unwrap(), &scalar_tensor);

    // 3. F16 NaN / +Inf / -Inf / smallest subnormal / -0.0 bit-exact roundtrip
    let f16_bits = vec![
        f16::NAN.to_bits(),
        f16::INFINITY.to_bits(),
        f16::NEG_INFINITY.to_bits(),
        0x0001_u16, // smallest positive subnormal f16
        0x03ff_u16, // largest subnormal f16
        0x8000_u16, // -0.0
    ];
    let f16_model = build_identity_model(ONNX_TYPE_FLOAT16, vec![Some(6)]);
    let mut f16_sess =
        OnnxSession::load_bytes(&f16_model, OnnxSessionConfig::default()).expect("load f16 model");
    let f16_tensor = TensorValue::new(vec![6], TensorData::F16(f16_bits.clone())).unwrap();
    let mut f16_in = BTreeMap::new();
    f16_in.insert("x".to_owned(), f16_tensor);
    let f16_out = f16_sess.run(f16_in).expect("f16 specials roundtrip");
    assert_eq!(f16_out.get("y").unwrap().data(), &TensorData::F16(f16_bits));

    // 4. I8 min/max (-128..=127)
    let i8_model = build_identity_model(ONNX_TYPE_INT8, vec![Some(4)]);
    let mut i8_sess = OnnxSession::load_bytes(&i8_model, OnnxSessionConfig::default()).expect("load i8");
    let i8_tensor = TensorValue::new(vec![4], TensorData::I8(vec![i8::MIN, -1, 0, i8::MAX])).unwrap();
    let mut i8_in = BTreeMap::new();
    i8_in.insert("x".to_owned(), i8_tensor.clone());
    assert_eq!(i8_sess.run(i8_in).unwrap().get("y").unwrap(), &i8_tensor);

    // 5. U8 & F64 roundtrip
    let u8_model = build_identity_model(ONNX_TYPE_UINT8, vec![Some(2)]);
    let mut u8_sess = OnnxSession::load_bytes(&u8_model, OnnxSessionConfig::default()).expect("load u8");
    let u8_tensor = TensorValue::new(vec![2], TensorData::U8(vec![u8::MIN, u8::MAX])).unwrap();
    let mut u8_in = BTreeMap::new();
    u8_in.insert("x".to_owned(), u8_tensor.clone());
    assert_eq!(u8_sess.run(u8_in).unwrap().get("y").unwrap(), &u8_tensor);

    let f64_model = build_identity_model(ONNX_TYPE_DOUBLE, vec![Some(3)]);
    let mut f64_sess = OnnxSession::load_bytes(&f64_model, OnnxSessionConfig::default()).expect("load f64");
    let f64_tensor =
        TensorValue::new(vec![3], TensorData::F64(vec![f64::MIN_POSITIVE, -0.0, 1e300])).unwrap();
    let mut f64_in = BTreeMap::new();
    f64_in.insert("x".to_owned(), f64_tensor.clone());
    assert_eq!(f64_sess.run(f64_in).unwrap().get("y").unwrap(), &f64_tensor);

    // 6. I64 precision boundaries (2^53 - 1, 2^53 + 1, i64::MIN, i64::MAX)
    let i64_model = build_identity_model(ONNX_TYPE_INT64, vec![Some(4)]);
    let mut i64_sess = OnnxSession::load_bytes(&i64_model, OnnxSessionConfig::default()).expect("load i64");
    let i64_vals = vec![
        9_007_199_254_740_991_i64,
        9_007_199_254_740_993_i64,
        i64::MIN,
        i64::MAX,
    ];
    let i64_tensor = TensorValue::new(vec![4], TensorData::I64(i64_vals)).unwrap();
    let mut i64_in = BTreeMap::new();
    i64_in.insert("x".to_owned(), i64_tensor.clone());
    assert_eq!(i64_sess.run(i64_in).unwrap().get("y").unwrap(), &i64_tensor);

    // 7. Oversized shape overflow check (32-bit and 64-bit safe)
    assert!(matches!(
        TensorValue::new(vec![usize::MAX, 2], TensorData::F32(vec![])),
        Err(LlmError::ShapeMismatch { .. })
    ));
    // Verify dtype metadata for U8, I8, F64
    assert_eq!(u8_sess.metadata().inputs[0].dtype, Some(TensorDType::U8));
    assert_eq!(i8_sess.metadata().inputs[0].dtype, Some(TensorDType::I8));
    assert_eq!(f64_sess.metadata().inputs[0].dtype, Some(TensorDType::F64));
}
