//! Black-box TypeScript declaration and headless TSX E2E tests for `nsh-llm`.

#![cfg(all(feature = "onnx", feature = "whisper"))]

use std::f32::consts::TAU;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use hound::{SampleFormat, WavSpec, WavWriter};
use nsh_core::element::declarations;
use nsh_testing::{TestResult, TestRun, TestStatus, compiler, run_file};
use prost::Message;

const EMBEDDING_DIM: usize = 4;
const VOCAB_SIZE: usize = 10;
const ONNX_TYPE_FLOAT: i32 = 1;
const ONNX_TYPE_INT64: i32 = 7;

const GGML_FILE_MAGIC: u32 = 0x6767_6d6c;
const GGML_TYPE_F32: i32 = 0;
const GGML_TYPE_F16: i32 = 1;
const GGML_FTYPE_MOSTLY_F16: i32 = 1;
const N_AUDIO_CTX: i32 = 1500;
const N_STATE: i32 = 4;
const N_HEAD: i32 = 1;
const N_LAYER: i32 = 1;
const N_TEXT_CTX: i32 = 16;
const N_MELS: i32 = 80;
const N_FFT_BINS: i32 = 201;
const F16_TWO_BITS: u16 = 0x4000;

#[derive(Clone, PartialEq, Message)]
struct ModelProto {
    #[prost(int64, tag = "1")]
    ir_version: i64,
    #[prost(message, repeated, tag = "8")]
    opset_import: Vec<OperatorSetIdProto>,
    #[prost(string, tag = "2")]
    producer_name: String,
    #[prost(string, tag = "3")]
    producer_version: String,
    #[prost(message, optional, tag = "7")]
    graph: Option<GraphProto>,
}

#[derive(Clone, PartialEq, Message)]
struct OperatorSetIdProto {
    #[prost(string, tag = "1")]
    domain: String,
    #[prost(int64, tag = "2")]
    version: i64,
}

#[derive(Clone, PartialEq, Message)]
struct GraphProto {
    #[prost(message, repeated, tag = "1")]
    node: Vec<NodeProto>,
    #[prost(string, tag = "2")]
    name: String,
    #[prost(message, repeated, tag = "5")]
    initializer: Vec<TensorProto>,
    #[prost(message, repeated, tag = "11")]
    input: Vec<ValueInfoProto>,
    #[prost(message, repeated, tag = "12")]
    output: Vec<ValueInfoProto>,
}

#[derive(Clone, PartialEq, Message)]
struct NodeProto {
    #[prost(string, repeated, tag = "1")]
    input: Vec<String>,
    #[prost(string, repeated, tag = "2")]
    output: Vec<String>,
    #[prost(string, tag = "3")]
    name: String,
    #[prost(string, tag = "4")]
    op_type: String,
    #[prost(message, repeated, tag = "5")]
    attribute: Vec<AttributeProto>,
}

#[derive(Clone, PartialEq, Message)]
struct AttributeProto {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(int64, tag = "3")]
    i: i64,
    #[prost(int32, tag = "20")]
    r#type: i32,
}

#[derive(Clone, PartialEq, Message)]
struct ValueInfoProto {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(message, optional, tag = "2")]
    r#type: Option<TypeProto>,
}

#[derive(Clone, PartialEq, Message)]
struct TypeProto {
    #[prost(message, optional, tag = "1")]
    tensor_type: Option<TensorTypeProto>,
}

#[derive(Clone, PartialEq, Message)]
struct TensorTypeProto {
    #[prost(int32, tag = "1")]
    elem_type: i32,
    #[prost(message, optional, tag = "2")]
    shape: Option<TensorShapeProto>,
}

#[derive(Clone, PartialEq, Message)]
struct TensorShapeProto {
    #[prost(message, repeated, tag = "1")]
    dim: Vec<Dimension>,
}

#[derive(Clone, PartialEq, Message)]
struct Dimension {
    #[prost(oneof = "DimensionValue", tags = "1, 2")]
    value: Option<DimensionValue>,
}

#[derive(Clone, PartialEq, prost::Oneof)]
enum DimensionValue {
    #[prost(int64, tag = "1")]
    DimValue(i64),
    #[prost(string, tag = "2")]
    DimParam(String),
}

#[derive(Clone, PartialEq, Message)]
struct StringStringEntryProto {
    #[prost(string, tag = "1")]
    key: String,
    #[prost(string, tag = "2")]
    value: String,
}

#[derive(Clone, PartialEq, Message)]
struct TensorProto {
    #[prost(int64, repeated, tag = "1")]
    dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    data_type: i32,
    #[prost(float, repeated, tag = "4")]
    float_data: Vec<f32>,
    #[prost(int64, repeated, tag = "7")]
    int64_data: Vec<i64>,
    #[prost(string, tag = "8")]
    name: String,
    #[prost(message, repeated, tag = "13")]
    external_data: Vec<StringStringEntryProto>,
    #[prost(int32, tag = "14")]
    data_location: i32,
}

fn dim_param(name: &str) -> Dimension {
    Dimension {
        value: Some(DimensionValue::DimParam(name.to_owned())),
    }
}

fn dim_value(val: i64) -> Dimension {
    Dimension {
        value: Some(DimensionValue::DimValue(val)),
    }
}

fn tensor_value_info(name: &str, elem_type: i32, dims: Vec<Dimension>) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_owned(),
        r#type: Some(TypeProto {
            tensor_type: Some(TensorTypeProto {
                elem_type,
                shape: Some(TensorShapeProto { dim: dims }),
            }),
        }),
    }
}

fn int_attr(name: &str, value: i64) -> AttributeProto {
    AttributeProto {
        name: name.to_owned(),
        i: value,
        r#type: 2,
    }
}

fn build_add_f32_model() -> Vec<u8> {
    let shape = vec![dim_param("batch"), dim_value(3)];
    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["a".to_owned(), "b".to_owned()],
                output: vec!["sum".to_owned()],
                name: "add_node".to_owned(),
                op_type: "Add".to_owned(),
                attribute: Vec::new(),
            }],
            name: "add_graph".to_owned(),
            initializer: Vec::new(),
            input: vec![
                tensor_value_info("a", ONNX_TYPE_FLOAT, shape.clone()),
                tensor_value_info("b", ONNX_TYPE_FLOAT, shape.clone()),
            ],
            output: vec![tensor_value_info("sum", ONNX_TYPE_FLOAT, shape)],
        }),
    }
    .encode_to_vec()
}

fn build_dynamic_gather_embedding_model() -> Vec<u8> {
    let rows: [[f32; EMBEDDING_DIM]; VOCAB_SIZE] = [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 2.0, 0.0, 0.0],
        [0.0, 2.0, 1.0, 0.0],
        [0.0, 0.0, 2.0, 1.0],
        [2.0, 0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        [0.5, 0.5, 0.5, 0.5],
    ];
    let table_flat: Vec<f32> = rows.iter().flat_map(|row| row.iter().copied()).collect();

    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 18,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![
                NodeProto {
                    input: vec!["embedding_table".to_owned(), "input_ids".to_owned()],
                    output: vec!["gathered".to_owned()],
                    name: "gather_tokens".to_owned(),
                    op_type: "Gather".to_owned(),
                    attribute: vec![int_attr("axis", 0)],
                },
                NodeProto {
                    input: vec!["attention_mask".to_owned()],
                    output: vec!["mask_f32".to_owned()],
                    name: "cast_mask".to_owned(),
                    op_type: "Cast".to_owned(),
                    attribute: vec![int_attr("to", i64::from(ONNX_TYPE_FLOAT))],
                },
                NodeProto {
                    input: vec!["mask_f32".to_owned(), "unsq_axis".to_owned()],
                    output: vec!["mask_3d".to_owned()],
                    name: "unsqueeze_mask".to_owned(),
                    op_type: "Unsqueeze".to_owned(),
                    attribute: Vec::new(),
                },
                NodeProto {
                    input: vec!["gathered".to_owned(), "mask_3d".to_owned()],
                    output: vec!["masked_hidden".to_owned()],
                    name: "apply_mask".to_owned(),
                    op_type: "Mul".to_owned(),
                    attribute: Vec::new(),
                },
                NodeProto {
                    input: vec!["input_ids".to_owned()],
                    output: vec!["ids_shape".to_owned()],
                    name: "shape_ids".to_owned(),
                    op_type: "Shape".to_owned(),
                    attribute: Vec::new(),
                },
                NodeProto {
                    input: vec!["ids_shape".to_owned(), "seq_idx".to_owned()],
                    output: vec!["seq_len".to_owned()],
                    name: "gather_seq_len".to_owned(),
                    op_type: "Gather".to_owned(),
                    attribute: vec![int_attr("axis", 0)],
                },
                NodeProto {
                    input: vec!["seq_len".to_owned(), "neg_one".to_owned()],
                    output: vec!["is_neg_one".to_owned()],
                    name: "eq_neg_one".to_owned(),
                    op_type: "Equal".to_owned(),
                    attribute: Vec::new(),
                },
                NodeProto {
                    input: vec!["is_neg_one".to_owned()],
                    output: vec!["zero_offset".to_owned()],
                    name: "cast_zero".to_owned(),
                    op_type: "Cast".to_owned(),
                    attribute: vec![int_attr("to", i64::from(ONNX_TYPE_INT64))],
                },
                NodeProto {
                    input: vec!["zero_offset".to_owned(), "dyn_dim_base".to_owned()],
                    output: vec!["slice_end".to_owned()],
                    name: "add_dim".to_owned(),
                    op_type: "Add".to_owned(),
                    attribute: Vec::new(),
                },
                NodeProto {
                    input: vec![
                        "masked_hidden".to_owned(),
                        "slice_start".to_owned(),
                        "slice_end".to_owned(),
                        "slice_axes".to_owned(),
                    ],
                    output: vec!["last_hidden_state".to_owned()],
                    name: "slice_hidden".to_owned(),
                    op_type: "Slice".to_owned(),
                    attribute: Vec::new(),
                },
            ],
            name: "gather_embedding_graph".to_owned(),
            initializer: vec![
                TensorProto {
                    dims: vec![VOCAB_SIZE as i64, EMBEDDING_DIM as i64],
                    data_type: ONNX_TYPE_FLOAT,
                    float_data: table_flat,
                    int64_data: Vec::new(),
                    name: "embedding_table".to_owned(),
                    ..TensorProto::default()
                },
                TensorProto {
                    dims: vec![1],
                    data_type: ONNX_TYPE_INT64,
                    float_data: Vec::new(),
                    int64_data: vec![2],
                    name: "unsq_axis".to_owned(),
                    ..TensorProto::default()
                },
                TensorProto {
                    dims: vec![1],
                    data_type: ONNX_TYPE_INT64,
                    float_data: Vec::new(),
                    int64_data: vec![1],
                    name: "seq_idx".to_owned(),
                    ..TensorProto::default()
                },
                TensorProto {
                    dims: vec![1],
                    data_type: ONNX_TYPE_INT64,
                    float_data: Vec::new(),
                    int64_data: vec![-1],
                    name: "neg_one".to_owned(),
                    ..TensorProto::default()
                },
                TensorProto {
                    dims: vec![1],
                    data_type: ONNX_TYPE_INT64,
                    float_data: Vec::new(),
                    int64_data: vec![EMBEDDING_DIM as i64],
                    name: "dyn_dim_base".to_owned(),
                    ..TensorProto::default()
                },
                TensorProto {
                    dims: vec![1],
                    data_type: ONNX_TYPE_INT64,
                    float_data: Vec::new(),
                    int64_data: vec![0],
                    name: "slice_start".to_owned(),
                    ..TensorProto::default()
                },
                TensorProto {
                    dims: vec![1],
                    data_type: ONNX_TYPE_INT64,
                    float_data: Vec::new(),
                    int64_data: vec![2],
                    name: "slice_axes".to_owned(),
                    ..TensorProto::default()
                },
            ],
            input: vec![
                tensor_value_info("input_ids", ONNX_TYPE_INT64, vec![dim_param("batch"), dim_param("seq")]),
                tensor_value_info(
                    "attention_mask",
                    ONNX_TYPE_INT64,
                    vec![dim_param("batch"), dim_param("seq")],
                ),
            ],
            output: vec![tensor_value_info(
                "last_hidden_state",
                ONNX_TYPE_FLOAT,
                vec![dim_param("batch"), dim_param("seq"), dim_param("hidden")],
            )],
        }),
    }
    .encode_to_vec()
}

fn build_wordpiece_tokenizer_json() -> Vec<u8> {
    r###"{
  "version": "2.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 3, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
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
  "post_processor": {
    "type": "TemplateProcessing",
    "single": [
      {"ids": [2]},
      {"seq": "A"},
      {"ids": [3]}
    ],
    "pair": [
      {"ids": [2]},
      {"seq": "A"},
      {"ids": [3]},
      {"seq": "B", "type_id": 1},
      {"ids": [3], "type_id": 1}
    ]
  },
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

fn build_stereo_48k_wav(duration_secs: f32) -> Vec<u8> {
    let sample_rate = 48_000_u32;
    let total_frames = (sample_rate as f32 * duration_secs).round() as usize;
    let mut buf = Vec::new();
    let spec = WavSpec {
        channels: 2,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::new(Cursor::new(&mut buf), spec).expect("create wav writer");
    for idx in 0..total_frames {
        let t = idx as f32 / sample_rate as f32;
        let sample = ((TAU * 440.0 * t).sin() * 0.25 * 32_767.0)
            .round()
            .clamp(-32_768.0, 32_767.0) as i16;
        writer.write_sample(sample).expect("write left sample");
        writer.write_sample(sample).expect("write right sample");
    }
    writer.finalize().expect("finalize wav");
    buf
}

fn build_minimal_whisper_ggml(multilingual: bool) -> Vec<u8> {
    let n_vocab: i32 = if multilingual { 51_865 } else { 51_864 };
    let mut out = Vec::with_capacity(1024 * 1024);

    out.extend_from_slice(&GGML_FILE_MAGIC.to_le_bytes());
    for val in [
        n_vocab,
        N_AUDIO_CTX,
        N_STATE,
        N_HEAD,
        N_LAYER,
        N_TEXT_CTX,
        N_STATE,
        N_HEAD,
        N_LAYER,
        N_MELS,
        GGML_FTYPE_MOSTLY_F16,
    ] {
        out.extend_from_slice(&val.to_le_bytes());
    }

    out.extend_from_slice(&N_MELS.to_le_bytes());
    out.extend_from_slice(&N_FFT_BINS.to_le_bytes());
    let mel_len = (N_MELS as usize) * (N_FFT_BINS as usize);
    for idx in 0..mel_len {
        let weight = if idx % (N_FFT_BINS as usize + 1) == 0 {
            0.05_f32
        } else {
            0.001_f32
        };
        out.extend_from_slice(&weight.to_le_bytes());
    }

    let base_tokens = [" hello", " world", " test", " ok", " "];
    out.extend_from_slice(&(base_tokens.len() as i32).to_le_bytes());
    for token in base_tokens {
        let bytes = token.as_bytes();
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(bytes);
    }

    let state = N_STATE as usize;
    let audio_ctx = N_AUDIO_CTX as usize;
    let text_ctx = N_TEXT_CTX as usize;
    let vocab_sz = n_vocab as usize;
    let mels = N_MELS as usize;

    write_zero_f32_tensor(&mut out, "encoder.positional_embedding", &[state, audio_ctx]);
    write_zero_f16_tensor(&mut out, "encoder.conv1.weight", &[3, mels, state]);
    write_zero_f32_tensor(&mut out, "encoder.conv1.bias", &[1, state]);
    write_zero_f16_tensor(&mut out, "encoder.conv2.weight", &[3, state, state]);
    write_zero_f32_tensor(&mut out, "encoder.conv2.bias", &[1, state]);
    write_filled_f32_tensor(&mut out, "encoder.ln_post.weight", &[state], 1.0);
    write_zero_f32_tensor(&mut out, "encoder.ln_post.bias", &[state]);
    write_block_tensors(&mut out, "encoder", false, state);

    write_zero_f32_tensor(&mut out, "decoder.positional_embedding", &[state, text_ctx]);
    write_token_embedding_f16_tensor(&mut out, state, vocab_sz);
    write_filled_f32_tensor(&mut out, "decoder.ln.weight", &[state], 1.0);
    write_f32_tensor_with_data(&mut out, "decoder.ln.bias", &[state], &[1.0, 0.0, 0.0, 0.0]);
    write_block_tensors(&mut out, "decoder", true, state);

    out
}

fn write_block_tensors(out: &mut Vec<u8>, prefix: &str, with_cross_attn: bool, state: usize) {
    let mlp_hidden = 4 * state;
    write_filled_f32_tensor(out, &format!("{prefix}.blocks.0.mlp_ln.weight"), &[state], 1.0);
    write_zero_f32_tensor(out, &format!("{prefix}.blocks.0.mlp_ln.bias"), &[state]);
    write_zero_f16_tensor(out, &format!("{prefix}.blocks.0.mlp.0.weight"), &[state, mlp_hidden]);
    write_zero_f32_tensor(out, &format!("{prefix}.blocks.0.mlp.0.bias"), &[mlp_hidden]);
    write_zero_f16_tensor(out, &format!("{prefix}.blocks.0.mlp.2.weight"), &[mlp_hidden, state]);
    write_zero_f32_tensor(out, &format!("{prefix}.blocks.0.mlp.2.bias"), &[state]);

    write_filled_f32_tensor(out, &format!("{prefix}.blocks.0.attn_ln.weight"), &[state], 1.0);
    write_zero_f32_tensor(out, &format!("{prefix}.blocks.0.attn_ln.bias"), &[state]);
    write_zero_f16_tensor(out, &format!("{prefix}.blocks.0.attn.query.weight"), &[state, state]);
    write_zero_f32_tensor(out, &format!("{prefix}.blocks.0.attn.query.bias"), &[state]);
    write_zero_f16_tensor(out, &format!("{prefix}.blocks.0.attn.key.weight"), &[state, state]);
    write_zero_f16_tensor(out, &format!("{prefix}.blocks.0.attn.value.weight"), &[state, state]);
    write_zero_f32_tensor(out, &format!("{prefix}.blocks.0.attn.value.bias"), &[state]);
    write_zero_f16_tensor(out, &format!("{prefix}.blocks.0.attn.out.weight"), &[state, state]);
    write_zero_f32_tensor(out, &format!("{prefix}.blocks.0.attn.out.bias"), &[state]);

    if with_cross_attn {
        write_filled_f32_tensor(out, &format!("{prefix}.blocks.0.cross_attn_ln.weight"), &[state], 1.0);
        write_zero_f32_tensor(out, &format!("{prefix}.blocks.0.cross_attn_ln.bias"), &[state]);
        write_zero_f16_tensor(out, &format!("{prefix}.blocks.0.cross_attn.query.weight"), &[state, state]);
        write_zero_f32_tensor(out, &format!("{prefix}.blocks.0.cross_attn.query.bias"), &[state]);
        write_zero_f16_tensor(out, &format!("{prefix}.blocks.0.cross_attn.key.weight"), &[state, state]);
        write_zero_f16_tensor(out, &format!("{prefix}.blocks.0.cross_attn.value.weight"), &[state, state]);
        write_zero_f32_tensor(out, &format!("{prefix}.blocks.0.cross_attn.value.bias"), &[state]);
        write_zero_f16_tensor(out, &format!("{prefix}.blocks.0.cross_attn.out.weight"), &[state, state]);
        write_zero_f32_tensor(out, &format!("{prefix}.blocks.0.cross_attn.out.bias"), &[state]);
    }
}

fn write_token_embedding_f16_tensor(out: &mut Vec<u8>, state: usize, vocab_sz: usize) {
    let mut data = vec![0_u16; state * vocab_sz];
    data[0] = F16_TWO_BITS;
    write_tensor_header(out, "decoder.token_embedding.weight", &[state, vocab_sz], GGML_TYPE_F16);
    for val in data {
        out.extend_from_slice(&val.to_le_bytes());
    }
}

fn write_zero_f32_tensor(out: &mut Vec<u8>, name: &str, dims: &[usize]) {
    write_filled_f32_tensor(out, name, dims, 0.0);
}

fn write_filled_f32_tensor(out: &mut Vec<u8>, name: &str, dims: &[usize], value: f32) {
    let count: usize = dims.iter().product();
    write_tensor_header(out, name, dims, GGML_TYPE_F32);
    let bytes = value.to_le_bytes();
    for _ in 0..count {
        out.extend_from_slice(&bytes);
    }
}

fn write_f32_tensor_with_data(out: &mut Vec<u8>, name: &str, dims: &[usize], data: &[f32]) {
    let expected: usize = dims.iter().product();
    assert_eq!(expected, data.len());
    write_tensor_header(out, name, dims, GGML_TYPE_F32);
    for &val in data {
        out.extend_from_slice(&val.to_le_bytes());
    }
}

fn write_zero_f16_tensor(out: &mut Vec<u8>, name: &str, dims: &[usize]) {
    let count: usize = dims.iter().product();
    write_tensor_header(out, name, dims, GGML_TYPE_F16);
    out.resize(out.len() + count * 2, 0);
}

fn write_tensor_header(out: &mut Vec<u8>, name: &str, dims: &[usize], ttype: i32) {
    let name_bytes = name.as_bytes();
    out.extend_from_slice(&(dims.len() as i32).to_le_bytes());
    out.extend_from_slice(&(name_bytes.len() as i32).to_le_bytes());
    out.extend_from_slice(&ttype.to_le_bytes());
    for &dim in dims {
        out.extend_from_slice(&(dim as i32).to_le_bytes());
    }
    out.extend_from_slice(name_bytes);
}

fn copy_e2e_app_fixture(dst: &Path) {
    let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/e2e_app");
    std::fs::create_dir_all(dst).expect("create e2e_app staging dir");
    for file in ["nsh.json", "tsconfig.json", "App.tsx", "App.test.tsx"] {
        std::fs::copy(src.join(file), dst.join(file))
            .unwrap_or_else(|e| panic!("failed to copy {file}: {e}"));
    }
}

#[test]
fn typescript_declarations_include_all_nsh_llm_exports_and_renamed_enums() {
    let reg = nsh_llm::registry();
    assert_eq!(reg.specifier(), Some("nsh-llm"));

    let dts = declarations(&reg, &[]);

    for symbol in [
        "LlmRuntime",
        "OnnxSession",
        "EmbeddingSession",
        "WhisperSession",
        "ExecutionProvider",
        "AcceleratorPolicy",
        "TensorDType",
        "PoolingStrategy",
        "GraphOptimization",
        "RuntimeCapabilities",
        "OnnxOptions",
        "OnnxMetadata",
        "EmbeddingOptions",
        "EmbeddingResult",
        "WhisperOptions",
        "TranscribeOptions",
        "TranscriptionResult",
        "TensorValue",
    ] {
        assert!(dts.contains(symbol), "declarations missing `{symbol}`:\n{dts}");
    }

    for variant in [
        "\"auto\"",
        "\"cpu\"",
        "\"metal\"",
        "\"coreml\"",
        "\"directml\"",
        "\"nnapi\"",
        "\"vulkan\"",
        "\"fallback\"",
        "\"strict\"",
        "\"f32\"",
        "\"f64\"",
        "\"i8\"",
        "\"i32\"",
        "\"i64\"",
        "\"u8\"",
        "\"bool\"",
        "\"f16\"",
        "\"mean\"",
        "\"cls\"",
        "\"lastToken\"",
        "\"none\"",
        "\"disabled\"",
        "\"basic\"",
        "\"extended\"",
        "\"all\"",
    ] {
        assert!(dts.contains(variant), "declarations missing enum variant {variant}:\n{dts}");
    }

    assert!(!dts.contains("\"coreMl\""), "unexpected camelCase coreMl:\n{dts}");
    assert!(!dts.contains("\"directMl\""), "unexpected camelCase directMl:\n{dts}");
}

fn build_uint16_identity_model() -> Vec<u8> {
    const ONNX_TYPE_UINT16: i32 = 4;
    let shape = vec![dim_value(1)];
    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["x".to_owned()],
                output: vec!["y".to_owned()],
                name: "identity_u16".to_owned(),
                op_type: "Identity".to_owned(),
                attribute: Vec::new(),
            }],
            name: "identity_u16_graph".to_owned(),
            initializer: Vec::new(),
            input: vec![tensor_value_info("x", ONNX_TYPE_UINT16, shape.clone())],
            output: vec![tensor_value_info("y", ONNX_TYPE_UINT16, shape)],
        }),
    }
    .encode_to_vec()
}

fn build_dynamic_seq_dim_unmasked_embedding_model() -> Vec<u8> {
    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 18,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["input_ids".to_owned()],
                output: vec!["sentence_embedding".to_owned()],
                name: "cast_ids_to_f32".to_owned(),
                op_type: "Cast".to_owned(),
                attribute: vec![int_attr("to", i64::from(ONNX_TYPE_FLOAT))],
            }],
            name: "dynamic_seq_dim_unmasked_graph".to_owned(),
            initializer: Vec::new(),
            input: vec![tensor_value_info(
                "input_ids",
                ONNX_TYPE_INT64,
                vec![dim_param("batch"), dim_param("seq")],
            )],
            output: vec![tensor_value_info(
                "sentence_embedding",
                ONNX_TYPE_FLOAT,
                vec![dim_param("batch"), dim_param("dyn_hidden")],
            )],
        }),
    }
    .encode_to_vec()
}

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
  "pre_tokenizer": { "type": "BertPreTokenizer" },
  "post_processor": null,
  "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": {
      "[PAD]": 0,
      "[UNK]": 1,
      "hello": 4,
      "world": 5,
      "rust": 6
    }
  }
}"###
    .as_bytes()
    .to_vec()
}

#[test]
fn headless_tsx_e2e_suite_exercises_onnx_embedding_whisper_and_security() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let app_dir = tmp.path().join("e2e_app");
    let sandbox_dir = app_dir.join("sandbox");
    let outside_dir = tmp.path().join("outside");
    let work_dir = tmp.path().join("work");

    copy_e2e_app_fixture(&app_dir);
    std::fs::create_dir_all(&sandbox_dir).expect("create sandbox dir");
    std::fs::create_dir_all(&outside_dir).expect("create outside dir");

    let add_bytes = build_add_f32_model();
    let u16_identity_bytes = build_uint16_identity_model();
    let embed_bytes = build_dynamic_gather_embedding_model();
    let dyn_seq_embed_bytes = build_dynamic_seq_dim_unmasked_embedding_model();
    let tok_bytes = build_wordpiece_tokenizer_json();
    let bare_tok_bytes = build_bare_wordpiece_tokenizer_json();
    let whisper_bytes = build_minimal_whisper_ggml(true);
    let wav_bytes = build_stereo_48k_wav(1.0);

    std::fs::write(sandbox_dir.join("add.onnx"), &add_bytes).expect("write add.onnx");
    std::fs::write(sandbox_dir.join("identity_u16.onnx"), &u16_identity_bytes)
        .expect("write identity_u16.onnx");
    std::fs::write(sandbox_dir.join("embed_dynamic.onnx"), &embed_bytes).expect("write embed_dynamic.onnx");
    std::fs::write(sandbox_dir.join("embed_dyn_seq.onnx"), &dyn_seq_embed_bytes)
        .expect("write embed_dyn_seq.onnx");
    std::fs::write(sandbox_dir.join("tokenizer.json"), &tok_bytes).expect("write tokenizer.json");
    std::fs::write(sandbox_dir.join("bare_tokenizer.json"), &bare_tok_bytes)
        .expect("write bare_tokenizer.json");
    std::fs::write(sandbox_dir.join("whisper_minimal.ggml"), &whisper_bytes)
        .expect("write whisper_minimal.ggml");
    std::fs::write(sandbox_dir.join("tone_48k_stereo.wav"), &wav_bytes).expect("write tone_48k_stereo.wav");

    let secret_onnx = outside_dir.join("secret.onnx");
    std::fs::write(&secret_onnx, &add_bytes).expect("write outside secret.onnx");
    std::fs::write(outside_dir.join("secret.wav"), &wav_bytes).expect("write outside secret.wav");

    #[cfg(unix)]
    std::os::unix::fs::symlink(&secret_onnx, sandbox_dir.join("escape_link.onnx"))
        .expect("create escape symlink");

    let ui_sets = vec![nsh_llm::registry()];
    let run = TestRun {
        ui_sets: ui_sets.clone(),
        compile: compiler(ui_sets),
        work_dir,
        filters: Vec::new(),
        only_tests: None,
        bail: None,
        retry: 0,
        trace: None,
        host: None,
        target: None,
        page_host: None,
    };

    let mut reported: Vec<TestResult> = Vec::new();
    let results = run_file(&run, &app_dir.join("App.test.tsx"), &mut |result| {
        reported.push(result.clone());
    })
    .expect("App.test.tsx should execute cleanly");

    assert_eq!(results.len(), 6, "expected 6 TSX tests, got: {results:#?}");
    assert_eq!(reported.len(), results.len());

    let failures: Vec<_> = results
        .iter()
        .filter(|r| r.status != TestStatus::Passed || r.failure.is_some())
        .collect();
    assert!(failures.is_empty(), "TSX E2E tests failed:\n{failures:#?}");
}

fn external_f32_tensor(name: &str, dims: Vec<i64>, location: &str, byte_len: usize) -> TensorProto {
    TensorProto {
        dims,
        data_type: ONNX_TYPE_FLOAT,
        float_data: Vec::new(),
        int64_data: Vec::new(),
        name: name.to_owned(),
        external_data: vec![
            StringStringEntryProto {
                key: "location".to_owned(),
                value: location.to_owned(),
            },
            StringStringEntryProto {
                key: "offset".to_owned(),
                value: "0".to_owned(),
            },
            StringStringEntryProto {
                key: "length".to_owned(),
                value: byte_len.to_string(),
            },
        ],
        data_location: 1,
    }
}

fn build_external_bias_add_model(location: &str, bias: [f32; 3]) -> (Vec<u8>, Vec<u8>) {
    let mut ext_bytes = Vec::with_capacity(12);
    for val in bias {
        ext_bytes.extend_from_slice(&val.to_le_bytes());
    }
    let shape = vec![dim_value(1), dim_value(3)];
    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["x".to_owned(), "ext_bias".to_owned()],
                output: vec!["y".to_owned()],
                name: "add_ext_bias".to_owned(),
                op_type: "Add".to_owned(),
                attribute: Vec::new(),
            }],
            name: "external_bias_graph".to_owned(),
            initializer: vec![external_f32_tensor(
                "ext_bias",
                vec![1, 3],
                location,
                ext_bytes.len(),
            )],
            input: vec![tensor_value_info("x", ONNX_TYPE_FLOAT, shape.clone())],
            output: vec![tensor_value_info("y", ONNX_TYPE_FLOAT, shape)],
        }),
    };
    (model.encode_to_vec(), ext_bytes)
}

fn build_external_gather_embedding_model(location: &str) -> (Vec<u8>, Vec<u8>) {
    let table: [[f32; EMBEDDING_DIM]; VOCAB_SIZE] = [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 2.0, 0.0, 0.0],
        [0.0, 2.0, 1.0, 0.0],
        [0.0, 0.0, 2.0, 1.0],
        [2.0, 0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        [0.5, 0.5, 0.5, 0.5],
    ];
    let mut ext_bytes = Vec::with_capacity(VOCAB_SIZE * EMBEDDING_DIM * 4);
    for row in table {
        for val in row {
            ext_bytes.extend_from_slice(&val.to_le_bytes());
        }
    }
    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 18,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["embedding_table".to_owned(), "input_ids".to_owned()],
                output: vec!["last_hidden_state".to_owned()],
                name: "gather_ext_table".to_owned(),
                op_type: "Gather".to_owned(),
                attribute: vec![int_attr("axis", 0)],
            }],
            name: "external_embed_graph".to_owned(),
            initializer: vec![external_f32_tensor(
                "embedding_table",
                vec![VOCAB_SIZE as i64, EMBEDDING_DIM as i64],
                location,
                ext_bytes.len(),
            )],
            input: vec![tensor_value_info(
                "input_ids",
                ONNX_TYPE_INT64,
                vec![dim_param("batch"), dim_param("seq")],
            )],
            output: vec![tensor_value_info(
                "last_hidden_state",
                ONNX_TYPE_FLOAT,
                vec![
                    dim_param("batch"),
                    dim_param("seq"),
                    dim_value(EMBEDDING_DIM as i64),
                ],
            )],
        }),
    };
    (model.encode_to_vec(), ext_bytes)
}

fn run_inline_nsh_app(
    app_dir: &Path,
    work_dir: &Path,
    nsh_json: &str,
    app_tsx: &str,
    test_tsx: &str,
) -> Vec<TestResult> {
    std::fs::create_dir_all(app_dir).expect("create app_dir");
    std::fs::write(app_dir.join("nsh.json"), nsh_json).expect("write nsh.json");
    std::fs::write(app_dir.join("App.tsx"), app_tsx).expect("write App.tsx");
    std::fs::write(app_dir.join("App.test.tsx"), test_tsx).expect("write App.test.tsx");

    let ui_sets = vec![nsh_llm::registry()];
    let run = TestRun {
        ui_sets: ui_sets.clone(),
        compile: compiler(ui_sets),
        work_dir: work_dir.to_path_buf(),
        filters: Vec::new(),
        only_tests: None,
        bail: None,
        retry: 0,
        trace: None,
        host: None,
        target: None,
        page_host: None,
    };

    run_file(&run, &app_dir.join("App.test.tsx"), &mut |_| {}).expect("run inline NSH TSX test")
}

#[test]
fn headless_tsx_e2e_rejects_js_init_onnx_runtime_even_when_library_is_readable() {
    let real_ort = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .expect("ORT_DYLIB_PATH must be set");

    let tmp = tempfile::tempdir().expect("create tempdir");
    let app_dir = tmp.path().join("init_guard_app");
    let sandbox_dir = app_dir.join("sandbox");
    std::fs::create_dir_all(&sandbox_dir).expect("create sandbox dir");

    std::fs::copy(&real_ort, sandbox_dir.join("ort_copy.so")).expect("copy ORT dylib into sandbox");
    std::fs::write(sandbox_dir.join("add.onnx"), build_add_f32_model()).expect("write add.onnx");

    let nsh_json = r#"{
  "name": "nsh-llm-init-guard",
  "id": "dev.nsh.llm.initguard",
  "capabilities": {
    "windows": true,
    "fs": {
      "read": ["${pluginDir}/sandbox"]
    }
  }
}"#;
    let app_tsx = r#"import { readFile } from "fs/promises";
import { mount, signal, Text, View } from "nsh";
import { Window } from "nsh/desktop";
import { LlmRuntime, OnnxSession } from "nsh-llm";
import { fileURLToPath } from "url";

function sandboxPath(rel: string): string {
  return fileURLToPath(new URL(`./sandbox/${rel}`, import.meta.url));
}

function App() {
  const status = signal("idle");

  async function runCheck() {
    try {
      const ortPath = sandboxPath("ort_copy.so");
      const raw = await readFile(ortPath);
      if (raw.length === 0) throw new Error("ort_copy.so must be readable");

      let explicitCode: string | undefined;
      try {
        await LlmRuntime.initOnnxRuntime(ortPath);
      } catch (err) {
        explicitCode = (err as { code?: string }).code;
      }
      if (explicitCode !== "ERR_ACCESS_DENIED") {
        throw new Error(`expected ERR_ACCESS_DENIED, got ${String(explicitCode)}`);
      }

      await LlmRuntime.initOnnxRuntime();
      const session = await OnnxSession.loadFile(sandboxPath("add.onnx"));
      try {
        const out = await session.run({
          a: { dtype: "f32", shape: [1, 3], data: [1, 2, 3] },
          b: { dtype: "f32", shape: [1, 3], data: [4, 5, 6] },
        });
        const sum = out.sum?.data ?? [];
        if (sum.join(",") !== "5,7,9") {
          throw new Error(`unexpected sum ${sum.join(",")}`);
        }
      } finally {
        session.dispose();
      }
      status.set("init_guard: PASS");
    } catch (err) {
      status.set(`init_guard: FAIL ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  return (
    <View style={{ flex: 1 }}>
      <View onPress={() => void runCheck()}>
        <Text>Run</Text>
      </View>
      <Text>{status()}</Text>
    </View>
  );
}

mount(() => <Window id="main">{App}</Window>);
"#;
    let test_tsx = r#"import { open, test } from "nsh/test";

test("rejects JS initOnnxRuntime(path) even with readable library", async () => {
  const app = await open("./App.tsx", { platform: "linux" });
  await app.press("Run");
  await app.waitFor("text:init_guard: PASS");
});
"#;

    let results = run_inline_nsh_app(&app_dir, &tmp.path().join("work"), nsh_json, app_tsx, test_tsx);
    let failures: Vec<_> = results
        .iter()
        .filter(|r| r.status != TestStatus::Passed || r.failure.is_some())
        .collect();
    assert!(failures.is_empty(), "init guard TSX test failed:\n{failures:#?}");
}

#[test]
fn headless_tsx_e2e_authorizes_onnx_external_data_files() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let outside_dir = tmp.path().join("outside");
    std::fs::create_dir_all(&outside_dir).expect("create outside dir");

    let (ext_add_model, ext_bias_bytes) = build_external_bias_add_model("ext_bias.bin", [10.0, 20.0, 30.0]);
    let (ext_dot_rel_model, _) = build_external_bias_add_model("./ext_bias.bin", [10.0, 20.0, 30.0]);
    let (ext_traverse_model, _) =
        build_external_bias_add_model("../../outside/ext_bias.bin", [10.0, 20.0, 30.0]);
    let (ext_embed_model, ext_table_bytes) = build_external_gather_embedding_model("ext_table.bin");
    let tok_bytes = build_wordpiece_tokenizer_json();

    let outside_bias = outside_dir.join("ext_bias.bin");
    let outside_table = outside_dir.join("ext_table.bin");
    std::fs::write(&outside_bias, &ext_bias_bytes).unwrap();
    std::fs::write(&outside_table, &ext_table_bytes).unwrap();

    // 1. App granted ONLY `${pluginDir}/models`:
    //    - `ext_traverse.onnx` references `../../outside/ext_bias.bin` -> ERR_ACCESS_DENIED
    //    - `ext_add.onnx` references `ext_bias.bin` symlinked to outside -> ERR_ACCESS_DENIED
    //    - `ext_dot_rel.onnx` references `./ext_bias.bin` symlinked to outside -> ERR_ACCESS_DENIED
    //    - `ext_embed.onnx` references `ext_table.bin` symlinked to outside -> ERR_ACCESS_DENIED
    //    - `OnnxSession.loadBytes` on an external-data `.onnx` -> ERR_LLM_MODEL_LOAD
    let denied_dir = tmp.path().join("denied_app");
    let denied_models = denied_dir.join("models");
    std::fs::create_dir_all(&denied_models).expect("create denied models dir");
    std::fs::write(denied_models.join("ext_add.onnx"), &ext_add_model).unwrap();
    std::fs::write(denied_models.join("ext_dot_rel.onnx"), &ext_dot_rel_model).unwrap();
    std::fs::write(denied_models.join("ext_traverse.onnx"), &ext_traverse_model).unwrap();
    std::fs::write(denied_models.join("ext_embed.onnx"), &ext_embed_model).unwrap();
    std::fs::write(denied_models.join("tokenizer.json"), &tok_bytes).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside_bias, denied_models.join("ext_bias.bin"))
            .expect("symlink ext_bias.bin outside sandbox");
        std::os::unix::fs::symlink(&outside_table, denied_models.join("ext_table.bin"))
            .expect("symlink ext_table.bin outside sandbox");
    }

    let denied_nsh_json = r#"{
  "name": "nsh-llm-ext-denied",
  "id": "dev.nsh.llm.extdenied",
  "capabilities": {
    "windows": true,
    "fs": {
      "read": ["${pluginDir}/models"]
    }
  }
}"#;
    let denied_app_tsx = r#"import { readFile } from "fs/promises";
import { mount, signal, Text, View } from "nsh";
import { Window } from "nsh/desktop";
import { EmbeddingSession, LlmRuntime, OnnxSession } from "nsh-llm";
import { fileURLToPath } from "url";

function modelPath(rel: string): string {
  return fileURLToPath(new URL(`./models/${rel}`, import.meta.url));
}

async function expectCode(fn: () => Promise<unknown>, expected: string, label: string) {
  let code: string | undefined;
  try {
    await fn();
  } catch (err) {
    code = (err as { code?: string }).code;
  }
  if (code !== expected) {
    throw new Error(`${label}: expected ${expected}, got ${String(code)}`);
  }
}

function App() {
  const status = signal("idle");

  async function runCheck() {
    try {
      const caps = LlmRuntime.capabilities();
      await expectCode(
        () => OnnxSession.loadFile(modelPath("ext_traverse.onnx")),
        "ERR_ACCESS_DENIED",
        "OnnxSession.loadFile relative traversal external weights",
      );
      if (caps.os !== "windows") {
        await expectCode(
          () => OnnxSession.loadFile(modelPath("ext_add.onnx")),
          "ERR_ACCESS_DENIED",
          "OnnxSession.loadFile symlinked external weights",
        );
        await expectCode(
          () => OnnxSession.loadFile(modelPath("ext_dot_rel.onnx")),
          "ERR_ACCESS_DENIED",
          "OnnxSession.loadFile ./ext_bias.bin symlinked external weights",
        );
        await expectCode(
          () => EmbeddingSession.loadFiles(modelPath("ext_embed.onnx"), modelPath("tokenizer.json")),
          "ERR_ACCESS_DENIED",
          "EmbeddingSession.loadFiles symlinked external weights",
        );
      }
      const rawModel = await readFile(modelPath("ext_add.onnx"));
      await expectCode(
        () => OnnxSession.loadBytes(rawModel),
        "ERR_LLM_MODEL_LOAD",
        "OnnxSession.loadBytes external weights disallowed",
      );
      status.set("ext_denied: PASS");
    } catch (err) {
      status.set(`ext_denied: FAIL ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  return (
    <View style={{ flex: 1 }}>
      <View onPress={() => void runCheck()}>
        <Text>Run</Text>
      </View>
      <Text>{status()}</Text>
    </View>
  );
}

mount(() => <Window id="main">{App}</Window>);
"#;
    let denied_test_tsx = r#"import { open, test } from "nsh/test";

test("rejects ungranted ONNX external data files", async () => {
  const app = await open("./App.tsx", { platform: "linux" });
  await app.press("Run");
  await app.waitFor("text:ext_denied: PASS");
});
"#;
    let denied_results = run_inline_nsh_app(
        &denied_dir,
        &tmp.path().join("work_denied"),
        denied_nsh_json,
        denied_app_tsx,
        denied_test_tsx,
    );
    let denied_failures: Vec<_> = denied_results
        .iter()
        .filter(|r| r.status != TestStatus::Passed || r.failure.is_some())
        .collect();
    assert!(
        denied_failures.is_empty(),
        "external data denied TSX test failed:\n{denied_failures:#?}"
    );

    // 2. App granted the whole `models` directory (model + tokenizer + external `.bin` weights):
    //    both OnnxSession.loadFile and EmbeddingSession.loadFiles succeed and compute exact outputs.
    let granted_dir = tmp.path().join("granted_app");
    let granted_models = granted_dir.join("models");
    std::fs::create_dir_all(&granted_models).expect("create granted models dir");
    std::fs::write(granted_models.join("ext_add.onnx"), &ext_add_model).unwrap();
    std::fs::write(granted_models.join("ext_dot_rel.onnx"), &ext_dot_rel_model).unwrap();
    std::fs::write(granted_models.join("ext_bias.bin"), &ext_bias_bytes).unwrap();
    std::fs::write(granted_models.join("ext_embed.onnx"), &ext_embed_model).unwrap();
    std::fs::write(granted_models.join("ext_table.bin"), &ext_table_bytes).unwrap();
    std::fs::write(granted_models.join("tokenizer.json"), &tok_bytes).unwrap();

    let granted_nsh_json = r#"{
  "name": "nsh-llm-ext-granted",
  "id": "dev.nsh.llm.extgranted",
  "capabilities": {
    "windows": true,
    "fs": {
      "read": ["${pluginDir}/models"]
    }
  }
}"#;
    let granted_app_tsx = r#"import { mount, signal, Text, View } from "nsh";
import { Window } from "nsh/desktop";
import { EmbeddingSession, OnnxSession } from "nsh-llm";
import { fileURLToPath } from "url";

function modelPath(rel: string): string {
  return fileURLToPath(new URL(`./models/${rel}`, import.meta.url));
}

function App() {
  const status = signal("idle");

  async function runCheck() {
    try {
      const onnx = await OnnxSession.loadFile(modelPath("ext_add.onnx"));
      try {
        const out = await onnx.run({
          x: { dtype: "f32", shape: [1, 3], data: [1, 2, 3] },
        });
        const y = out.y?.data ?? [];
        if (y.join(",") !== "11,22,33") {
          throw new Error(`unexpected external bias sum: ${y.join(",")}`);
        }
      } finally {
        onnx.dispose();
      }

      const onnxDotRel = await OnnxSession.loadFile(modelPath("ext_dot_rel.onnx"));
      try {
        const out = await onnxDotRel.run({
          x: { dtype: "f32", shape: [1, 3], data: [1, 2, 3] },
        });
        const y = out.y?.data ?? [];
        if (y.join(",") !== "11,22,33") {
          throw new Error(`unexpected ./ext_bias.bin external bias sum: ${y.join(",")}`);
        }
      } finally {
        onnxDotRel.dispose();
      }

      const embedder = await EmbeddingSession.loadFiles(
        modelPath("ext_embed.onnx"),
        modelPath("tokenizer.json"),
        { pooling: "mean", normalize: false },
      );
      try {
        const vec = await embedder.embedOne("hello");
        // [CLS]=2 ([0,1,0,0]), hello=4 ([1,2,0,0]), [SEP]=3 ([0,0,1,0]) -> mean [1/3, 1, 1/3, 0]
        const expected = [1 / 3, 1, 1 / 3, 0];
        if (vec.length !== 4 || vec.some((v, i) => Math.abs(v - expected[i]) > 1e-5)) {
          throw new Error(`unexpected external embedding: ${vec.join(",")}`);
        }
      } finally {
        embedder.dispose();
      }
      status.set("ext_granted: PASS");
    } catch (err) {
      status.set(`ext_granted: FAIL ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  return (
    <View style={{ flex: 1 }}>
      <View onPress={() => void runCheck()}>
        <Text>Run</Text>
      </View>
      <Text>{status()}</Text>
    </View>
  );
}

mount(() => <Window id="main">{App}</Window>);
"#;
    let granted_test_tsx = r#"import { open, test } from "nsh/test";

test("loads authorized ONNX external data files in memory", async () => {
  const app = await open("./App.tsx", { platform: "linux" });
  await app.press("Run");
  await app.waitFor("text:ext_granted: PASS");
});
"#;
    let granted_results = run_inline_nsh_app(
        &granted_dir,
        &tmp.path().join("work_granted"),
        granted_nsh_json,
        granted_app_tsx,
        granted_test_tsx,
    );
    let granted_failures: Vec<_> = granted_results
        .iter()
        .filter(|r| r.status != TestStatus::Passed || r.failure.is_some())
        .collect();
    assert!(
        granted_failures.is_empty(),
        "external data granted TSX test failed:\n{granted_failures:#?}"
    );
}

fn build_sparse_external_bias_add_model(location: &str, bias: [f32; 3]) -> (Vec<u8>, Vec<u8>) {
    #[derive(Clone, PartialEq, Message)]
    struct SparseTensorProto {
        #[prost(message, optional, tag = "1")]
        values: Option<TensorProto>,
        #[prost(message, optional, tag = "2")]
        indices: Option<TensorProto>,
        #[prost(int64, repeated, tag = "3")]
        dims: Vec<i64>,
    }

    #[derive(Clone, PartialEq, Message)]
    struct SparseGraphProto {
        #[prost(message, repeated, tag = "1")]
        node: Vec<NodeProto>,
        #[prost(string, tag = "2")]
        name: String,
        #[prost(message, repeated, tag = "11")]
        input: Vec<ValueInfoProto>,
        #[prost(message, repeated, tag = "12")]
        output: Vec<ValueInfoProto>,
        #[prost(message, repeated, tag = "15")]
        sparse_initializer: Vec<SparseTensorProto>,
    }

    #[derive(Clone, PartialEq, Message)]
    struct SparseModelProto {
        #[prost(int64, tag = "1")]
        ir_version: i64,
        #[prost(message, repeated, tag = "8")]
        opset_import: Vec<OperatorSetIdProto>,
        #[prost(string, tag = "2")]
        producer_name: String,
        #[prost(string, tag = "3")]
        producer_version: String,
        #[prost(message, optional, tag = "7")]
        graph: Option<SparseGraphProto>,
    }

    let mut ext_bytes = Vec::with_capacity(12);
    for val in bias {
        ext_bytes.extend_from_slice(&val.to_le_bytes());
    }
    let shape = vec![dim_value(1), dim_value(3)];
    let model = SparseModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        producer_name: "nsh-onnx-test".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(SparseGraphProto {
            node: vec![NodeProto {
                input: vec!["x".to_owned(), "sp_bias".to_owned()],
                output: vec!["y".to_owned()],
                name: "add_sparse_ext_bias".to_owned(),
                op_type: "Add".to_owned(),
                attribute: Vec::new(),
            }],
            name: "sparse_external_bias_graph".to_owned(),
            input: vec![tensor_value_info("x", ONNX_TYPE_FLOAT, shape.clone())],
            output: vec![tensor_value_info("y", ONNX_TYPE_FLOAT, shape)],
            sparse_initializer: vec![SparseTensorProto {
                values: Some(external_f32_tensor("sp_bias", vec![3], location, ext_bytes.len())),
                indices: Some(TensorProto {
                    dims: vec![3],
                    data_type: ONNX_TYPE_INT64,
                    float_data: Vec::new(),
                    int64_data: vec![0, 1, 2],
                    name: String::new(),
                    ..TensorProto::default()
                }),
                dims: vec![1, 3],
            }],
        }),
    };
    (model.encode_to_vec(), ext_bytes)
}

#[test]
fn headless_tsx_e2e_rejects_sparse_initializer_external_data_without_reading_cwd() {
    const CHILD_ENV: &str = "NSH_E2E_SPARSE_EXT_CHILD";
    const APP_DIR_ENV: &str = "NSH_E2E_SPARSE_APP_DIR";
    const WORK_DIR_ENV: &str = "NSH_E2E_SPARSE_WORK_DIR";

    if std::env::var_os(CHILD_ENV).is_some() {
        let app_dir = PathBuf::from(std::env::var_os(APP_DIR_ENV).expect("app_dir env"));
        let work_dir = PathBuf::from(std::env::var_os(WORK_DIR_ENV).expect("work_dir env"));
        let ui_sets = vec![nsh_llm::registry()];
        let run = TestRun {
            ui_sets: ui_sets.clone(),
            compile: compiler(ui_sets),
            work_dir,
            filters: Vec::new(),
            only_tests: None,
            bail: None,
            retry: 0,
            trace: None,
            host: None,
            target: None,
            page_host: None,
        };
        let results = run_file(&run, &app_dir.join("App.test.tsx"), &mut |_| {})
            .expect("run sparse_initializer TSX test");
        let failures: Vec<_> = results
            .iter()
            .filter(|r| r.status != TestStatus::Passed || r.failure.is_some())
            .collect();
        assert!(failures.is_empty(), "sparse_initializer TSX test failed:\n{failures:#?}");
        return;
    }

    let tmp = tempfile::tempdir().expect("create tempdir");
    let app_dir = tmp.path().join("sparse_app");
    let models_dir = app_dir.join("models");
    let cwd_dir = tmp.path().join("cwd_dir");
    std::fs::create_dir_all(&models_dir).expect("create models dir");
    std::fs::create_dir_all(&cwd_dir).expect("create cwd dir");

    let (sparse_model, decoy_bytes) = build_sparse_external_bias_add_model("secret.bin", [10.0, 20.0, 30.0]);
    let mut cwd_secret_bytes = Vec::with_capacity(12);
    for val in [999.0_f32, 999.0_f32, 999.0_f32] {
        cwd_secret_bytes.extend_from_slice(&val.to_le_bytes());
    }
    std::fs::write(models_dir.join("sparse_ext.onnx"), &sparse_model).unwrap();
    std::fs::write(models_dir.join("secret.bin"), &decoy_bytes).unwrap();
    std::fs::write(models_dir.join("tokenizer.json"), build_wordpiece_tokenizer_json()).unwrap();
    std::fs::write(cwd_dir.join("secret.bin"), &cwd_secret_bytes).unwrap();

    let nsh_json = r#"{
  "name": "nsh-llm-sparse-ext",
  "id": "dev.nsh.llm.sparseext",
  "capabilities": {
    "windows": true,
    "fs": {
      "read": ["${pluginDir}/models"]
    }
  }
}"#;
    let app_tsx = r#"import { mount, signal, Text, View } from "nsh";
import { Window } from "nsh/desktop";
import { EmbeddingSession, OnnxSession } from "nsh-llm";
import { fileURLToPath } from "url";

function modelPath(rel: string): string {
  return fileURLToPath(new URL(`./models/${rel}`, import.meta.url));
}

async function expectCode(fn: () => Promise<unknown>, expected: string, label: string) {
  let code: string | undefined;
  try {
    await fn();
  } catch (err) {
    code = (err as { code?: string }).code;
  }
  if (code !== expected) {
    throw new Error(`${label}: expected ${expected}, got ${String(code)}`);
  }
}

function App() {
  const status = signal("idle");

  async function runCheck() {
    try {
      await expectCode(
        () => OnnxSession.loadFile(modelPath("sparse_ext.onnx")),
        "ERR_LLM_MODEL_LOAD",
        "OnnxSession.loadFile sparse_initializer external data",
      );
      await expectCode(
        () => EmbeddingSession.loadFiles(modelPath("sparse_ext.onnx"), modelPath("tokenizer.json")),
        "ERR_LLM_MODEL_LOAD",
        "EmbeddingSession.loadFiles sparse_initializer external data",
      );
      status.set("sparse_ext: PASS");
    } catch (err) {
      status.set(`sparse_ext: FAIL ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  return (
    <View style={{ flex: 1 }}>
      <View onPress={() => void runCheck()}>
        <Text>Run</Text>
      </View>
      <Text>{status()}</Text>
    </View>
  );
}

mount(() => <Window id="main">{App}</Window>);
"#;
    let test_tsx = r#"import { open, test } from "nsh/test";

test("rejects top-level sparse_initializer external data without reading CWD", async () => {
  const app = await open("./App.tsx", { platform: "linux" });
  await app.press("Run");
  await app.waitFor("text:sparse_ext: PASS");
});
"#;
    std::fs::write(app_dir.join("nsh.json"), nsh_json).unwrap();
    std::fs::write(app_dir.join("App.tsx"), app_tsx).unwrap();
    std::fs::write(app_dir.join("App.test.tsx"), test_tsx).unwrap();

    let current_exe = std::env::current_exe().expect("locate nsh_e2e test executable");
    let output = std::process::Command::new(&current_exe)
        .current_dir(&cwd_dir)
        .arg("--exact")
        .arg("headless_tsx_e2e_rejects_sparse_initializer_external_data_without_reading_cwd")
        .arg("--nocapture")
        .env(CHILD_ENV, "1")
        .env(APP_DIR_ENV, &app_dir)
        .env(WORK_DIR_ENV, tmp.path().join("work"))
        .output()
        .expect("spawn isolated CWD nsh_e2e child");
    assert!(
        output.status.success(),
        "isolated CWD sparse_initializer nsh_e2e child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn headless_tsx_e2e_subdirectory_external_data_reads_authorized_models_not_cwd() {
    const CHILD_ENV: &str = "NSH_E2E_SUBDIR_EXT_CHILD";
    const APP_DIR_ENV: &str = "NSH_E2E_SUBDIR_APP_DIR";
    const WORK_DIR_ENV: &str = "NSH_E2E_SUBDIR_WORK_DIR";

    if std::env::var_os(CHILD_ENV).is_some() {
        let app_dir = PathBuf::from(std::env::var_os(APP_DIR_ENV).expect("app_dir env"));
        let work_dir = PathBuf::from(std::env::var_os(WORK_DIR_ENV).expect("work_dir env"));
        let ui_sets = vec![nsh_llm::registry()];
        let run = TestRun {
            ui_sets: ui_sets.clone(),
            compile: compiler(ui_sets),
            work_dir,
            filters: Vec::new(),
            only_tests: None,
            bail: None,
            retry: 0,
            trace: None,
            host: None,
            target: None,
            page_host: None,
        };
        let results =
            run_file(&run, &app_dir.join("App.test.tsx"), &mut |_| {}).expect("run subdir external TSX test");
        let failures: Vec<_> = results
            .iter()
            .filter(|r| r.status != TestStatus::Passed || r.failure.is_some())
            .collect();
        assert!(failures.is_empty(), "subdir external TSX test failed:\n{failures:#?}");
        return;
    }

    let tmp = tempfile::tempdir().expect("create tempdir");
    let app_dir = tmp.path().join("subdir_ext_app");
    let models_dir = app_dir.join("models");
    let cwd_dir = tmp.path().join("cwd_dir");
    std::fs::create_dir_all(models_dir.join("sub")).expect("create models/sub");
    std::fs::create_dir_all(cwd_dir.join("sub")).expect("create cwd/sub");

    let (add_model, auth_bias) = build_external_bias_add_model("sub/weights.bin", [10.0, 20.0, 30.0]);
    let (embed_model, auth_table) = build_external_gather_embedding_model("sub/embed_table.bin");
    let tok_bytes = build_wordpiece_tokenizer_json();

    let mut decoy_bias = Vec::with_capacity(12);
    for val in [999.0_f32, 999.0_f32, 999.0_f32] {
        decoy_bias.extend_from_slice(&val.to_le_bytes());
    }
    let decoy_table: Vec<u8> = std::iter::repeat_n(999.0_f32, VOCAB_SIZE * EMBEDDING_DIM)
        .flat_map(f32::to_le_bytes)
        .collect();

    std::fs::write(models_dir.join("subdir_add.onnx"), &add_model).unwrap();
    std::fs::write(models_dir.join("subdir_embed.onnx"), &embed_model).unwrap();
    std::fs::write(models_dir.join("tokenizer.json"), &tok_bytes).unwrap();
    std::fs::write(models_dir.join("sub").join("weights.bin"), &auth_bias).unwrap();
    std::fs::write(models_dir.join("sub").join("embed_table.bin"), &auth_table).unwrap();

    std::fs::write(cwd_dir.join("sub").join("weights.bin"), &decoy_bias).unwrap();
    std::fs::write(cwd_dir.join("sub").join("embed_table.bin"), &decoy_table).unwrap();

    let nsh_json = r#"{
  "name": "nsh-llm-subdir-ext",
  "id": "dev.nsh.llm.subdirext",
  "capabilities": {
    "windows": true,
    "fs": {
      "read": ["${pluginDir}/models"]
    }
  }
}"#;
    let app_tsx = r#"import { mount, signal, Text, View } from "nsh";
import { Window } from "nsh/desktop";
import { EmbeddingSession, OnnxSession } from "nsh-llm";
import { fileURLToPath } from "url";

function modelPath(rel: string): string {
  return fileURLToPath(new URL(`./models/${rel}`, import.meta.url));
}

function App() {
  const status = signal("idle");

  async function runCheck() {
    try {
      const onnx = await OnnxSession.loadFile(modelPath("subdir_add.onnx"));
      try {
        const out = await onnx.run({
          x: { dtype: "f32", shape: [1, 3], data: [1, 2, 3] },
        });
        const y = out.y?.data ?? [];
        if (y.join(",") !== "11,22,33") {
          throw new Error(`unexpected sub/weights.bin sum: ${y.join(",")}`);
        }
      } finally {
        onnx.dispose();
      }

      const embedder = await EmbeddingSession.loadFiles(
        modelPath("subdir_embed.onnx"),
        modelPath("tokenizer.json"),
        { pooling: "mean", normalize: false },
      );
      try {
        const vec = await embedder.embedOne("hello");
        const expected = [1 / 3, 1, 1 / 3, 0];
        if (vec.length !== 4 || vec.some((v, i) => Math.abs(v - expected[i]) > 1e-5)) {
          throw new Error(`unexpected sub/embed_table.bin embedding: ${vec.join(",")}`);
        }
      } finally {
        embedder.dispose();
      }
      status.set("subdir_ext: PASS");
    } catch (err) {
      status.set(`subdir_ext: FAIL ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  return (
    <View style={{ flex: 1 }}>
      <View onPress={() => void runCheck()}>
        <Text>Run</Text>
      </View>
      <Text>{status()}</Text>
    </View>
  );
}

mount(() => <Window id="main">{App}</Window>);
"#;
    let test_tsx = r#"import { open, test } from "nsh/test";

test("loads authorized sub/ external data without falling back to CWD", async () => {
  const app = await open("./App.tsx", { platform: "linux" });
  await app.press("Run");
  await app.waitFor("text:subdir_ext: PASS");
});
"#;
    std::fs::write(app_dir.join("nsh.json"), nsh_json).unwrap();
    std::fs::write(app_dir.join("App.tsx"), app_tsx).unwrap();
    std::fs::write(app_dir.join("App.test.tsx"), test_tsx).unwrap();

    let current_exe = std::env::current_exe().expect("locate nsh_e2e test executable");
    let output = std::process::Command::new(&current_exe)
        .current_dir(&cwd_dir)
        .arg("--exact")
        .arg("headless_tsx_e2e_subdirectory_external_data_reads_authorized_models_not_cwd")
        .arg("--nocapture")
        .env(CHILD_ENV, "1")
        .env(APP_DIR_ENV, &app_dir)
        .env(WORK_DIR_ENV, tmp.path().join("work"))
        .output()
        .expect("spawn isolated CWD subdir nsh_e2e child");
    assert!(
        output.status.success(),
        "isolated CWD subdir nsh_e2e child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
