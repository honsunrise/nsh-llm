//! Challenger E2E TSX boundary, concurrency, and lifecycle tests for `nsh-llm`.

#![cfg(all(feature = "onnx", feature = "whisper"))]

use std::path::Path;

use nsh_testing::{TestResult, TestRun, TestStatus, compiler, run_file};
use prost::Message;

const ONNX_TYPE_FLOAT: i32 = 1;
const ONNX_TYPE_INT8: i32 = 3;
const ONNX_TYPE_INT64: i32 = 7;
const ONNX_TYPE_BOOL: i32 = 9;
const ONNX_TYPE_FLOAT16: i32 = 10;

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
    #[prost(message, optional, tag = "9")]
    optional_type: Option<Box<OptionalTypeProto>>,
}

#[derive(Clone, PartialEq, Message)]
struct OptionalTypeProto {
    #[prost(message, optional, tag = "1")]
    elem_type: Option<Box<TypeProto>>,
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
struct TensorProto {
    #[prost(int64, repeated, tag = "1")]
    dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    data_type: i32,
    #[prost(string, tag = "8")]
    name: String,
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
            optional_type: None,
        }),
    }
}

fn optional_tensor_value_info(name: &str, elem_type: i32, dims: Vec<Dimension>) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_owned(),
        r#type: Some(TypeProto {
            tensor_type: None,
            optional_type: Some(Box::new(OptionalTypeProto {
                elem_type: Some(Box::new(TypeProto {
                    tensor_type: Some(TensorTypeProto {
                        elem_type,
                        shape: Some(TensorShapeProto { dim: dims }),
                    }),
                    optional_type: None,
                })),
            })),
        }),
    }
}

fn build_optional_input_model() -> Vec<u8> {
    let shape = vec![dim_value(1), dim_value(3)];
    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 15,
        }],
        producer_name: "nsh-onnx-challenger".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![
                NodeProto {
                    input: vec!["x".to_owned()],
                    output: vec!["out_x".to_owned()],
                    name: "id_x".to_owned(),
                    op_type: "Identity".to_owned(),
                },
                NodeProto {
                    input: vec!["opt_bias".to_owned()],
                    output: vec!["has_opt".to_owned()],
                    name: "check_opt".to_owned(),
                    op_type: "OptionalHasElement".to_owned(),
                },
            ],
            name: "optional_input_graph".to_owned(),
            initializer: Vec::new(),
            input: vec![
                tensor_value_info("x", ONNX_TYPE_FLOAT, shape.clone()),
                optional_tensor_value_info("opt_bias", ONNX_TYPE_FLOAT, shape.clone()),
            ],
            output: vec![
                tensor_value_info("out_x", ONNX_TYPE_FLOAT, shape),
                tensor_value_info("has_opt", ONNX_TYPE_BOOL, Vec::new()),
            ],
        }),
    }
    .encode_to_vec()
}

fn build_identity_model(elem_type: i32, dims: Vec<Option<i64>>) -> Vec<u8> {
    let proto_dims: Vec<Dimension> = dims
        .into_iter()
        .enumerate()
        .map(|(i, d)| match d {
            Some(v) => dim_value(v),
            None => dim_param(&format!("d{i}")),
        })
        .collect();

    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        producer_name: "nsh-onnx-challenger".to_owned(),
        producer_version: "1.0".to_owned(),
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["x".to_owned()],
                output: vec!["y".to_owned()],
                name: "identity".to_owned(),
                op_type: "Identity".to_owned(),
            }],
            name: "identity_graph".to_owned(),
            initializer: Vec::new(),
            input: vec![tensor_value_info("x", elem_type, proto_dims.clone())],
            output: vec![tensor_value_info("y", elem_type, proto_dims)],
        }),
    }
    .encode_to_vec()
}

fn build_minimal_whisper_ggml() -> Vec<u8> {
    let n_vocab: i32 = 51_864;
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
    let mut emb_data = vec![0_u16; state * vocab_sz];
    emb_data[0] = F16_TWO_BITS;
    write_tensor_header(&mut out, "decoder.token_embedding.weight", &[state, vocab_sz], GGML_TYPE_F16);
    for val in emb_data {
        out.extend_from_slice(&val.to_le_bytes());
    }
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

fn write_challenger_tsx_files(app_dir: &Path) {
    std::fs::create_dir_all(app_dir).expect("create app_dir");
    std::fs::write(
        app_dir.join("nsh.json"),
        r#"{
  "name": "nsh-llm-challenger-e2e",
  "id": "dev.nsh.llm.challenger.e2e",
  "capabilities": {
    "windows": true,
    "fs": {
      "read": ["${pluginDir}/sandbox"]
    }
  }
}"#,
    )
    .expect("write nsh.json");

    std::fs::write(
        app_dir.join("tsconfig.json"),
        r#"{
  "extends": "./.nsh/tsconfig.json",
  "include": ["*.tsx"]
}"#,
    )
    .expect("write tsconfig.json");

    std::fs::write(
        app_dir.join("App.tsx"),
        r###"import { readFile } from "fs/promises";
import { mount, signal, Text, View } from "nsh";
import { Window } from "nsh/desktop";
import { LlmRuntime, OnnxSession, WhisperSession } from "nsh-llm";
import { fileURLToPath } from "url";

function sandboxPath(rel: string): string {
  return fileURLToPath(new URL(`./sandbox/${rel}`, import.meta.url));
}

function assert(cond: boolean, msg: string): asserts cond {
  if (!cond) {
    throw new Error(msg);
  }
}

async function expectCode(fn: () => Promise<unknown>, code: string, label: string): Promise<void> {
  let caught: (Error & { code?: string }) | undefined;
  try {
    await fn();
  } catch (err) {
    caught = err as Error & { code?: string };
  }
  assert(caught !== undefined, `${label}: expected rejection with ${code}`);
  assert(
    caught?.code === code,
    `${label}: expected code=${code}, got=${String(caught?.code)} (${caught?.message})`,
  );
}

async function runTensorBoundaries(setStatus: (v: string) => void): Promise<void> {
  try {
    const zeroBytes = await readFile(sandboxPath("id_f32_zero.onnx"));
    const zeroSess = await OnnxSession.loadBytes(zeroBytes);
    try {
      const outData = await zeroSess.run({ x: { dtype: "f32", shape: [0, 4], data: [] } });
      assert(
        outData.y.shape.length === 2 && outData.y.shape[0] === 0 && outData.y.shape[1] === 4,
        "zero shape mismatch",
      );
      assert((outData.y.data ?? []).length === 0, "zero data must be empty");

      const outRaw = await zeroSess.run({ x: { dtype: "f32", shape: [0, 4], bytes: new Uint8Array(0) } });
      assert(
        outRaw.y.shape.length === 2 && outRaw.y.shape[0] === 0 && outRaw.y.shape[1] === 4,
        "zero raw shape mismatch",
      );
      assert((outRaw.y.data ?? []).length === 0, "zero raw data must be empty");
    } finally {
      zeroSess.dispose();
    }

    const scalarBytes = await readFile(sandboxPath("id_f32_scalar.onnx"));
    const scalarSess = await OnnxSession.loadBytes(scalarBytes);
    try {
      const outScalar = await scalarSess.run({ x: { dtype: "f32", shape: [], data: [42.5] } });
      assert(outScalar.y.shape.length === 0, "scalar shape must be []");
      assert(outScalar.y.data?.[0] === 42.5, "scalar value mismatch");
    } finally {
      scalarSess.dispose();
    }

    const f16Bytes = await readFile(sandboxPath("id_f16.onnx"));
    const f16Sess = await OnnxSession.loadBytes(f16Bytes);
    try {
      const rawF16 = new Uint8Array([
        0x00, 0x7e, // NaN
        0x00, 0x7c, // +Inf
        0x00, 0xfc, // -Inf
        0x01, 0x00, // smallest subnormal (2^-24)
        0x00, 0x80, // -0.0
      ]);
      const outF16 = await f16Sess.run({ x: { dtype: "f16", shape: [5], bytes: rawF16 } });
      const d = outF16.y.data ?? [];
      assert(d.length === 5, "f16 bytes len must be 5");
      assert(Number.isNaN(d[0]), "f16[0] must be NaN");
      assert(d[1] === Infinity, "f16[1] must be +Inf");
      assert(d[2] === -Infinity, "f16[2] must be -Inf");
      assert(Math.abs(d[3] - Math.pow(2, -24)) < 1e-12, "f16[3] subnormal mismatch");
      assert(Object.is(d[4], -0), "f16[4] must be -0");

      const outF16Data = await f16Sess.run({
        x: { dtype: "f16", shape: [5], data: [NaN, Infinity, -Infinity, Math.pow(2, -24), -0] },
      });
      const d2 = outF16Data.y.data ?? [];
      assert(Number.isNaN(d2[0]) && d2[1] === Infinity && d2[2] === -Infinity, "f16 data specials");
      assert(Math.abs(d2[3] - Math.pow(2, -24)) < 1e-12, "f16 data subnormal");

      await expectCode(
        () => f16Sess.run({ x: { dtype: "f16", shape: [1], bytes: new Uint8Array([0x00]) } }),
        "ERR_LLM_INVALID_INPUT",
        "truncated f16 bytes",
      );
    } finally {
      f16Sess.dispose();
    }

    const i64Bytes = await readFile(sandboxPath("id_i64.onnx"));
    const i64Sess = await OnnxSession.loadBytes(i64Bytes);
    try {
      const outSafe = await i64Sess.run({
        x: {
          dtype: "i64",
          shape: [3],
          data: [Number.MAX_SAFE_INTEGER, -Number.MAX_SAFE_INTEGER, 9007199254740992],
        },
      });
      const safe = outSafe.y.data ?? [];
      assert(
        safe[0] === 9007199254740991 && safe[1] === -9007199254740991 && safe[2] === 9007199254740992,
        `i64 boundary mismatch: ${safe.join(",")}`,
      );
      assert(
        outSafe.y.bytes instanceof Uint8Array && outSafe.y.bytes.length === 24,
        "safe i64 output must also include 24-byte Uint8Array",
      );

      // Lossless i64 roundtrip across 2^53-1, 2^53, 2^53+1, i64::MIN, i64::MAX
      const extremeVals = [
        9007199254740991n,
        9007199254740992n,
        9007199254740993n,
        -9223372036854775808n,
        9223372036854775807n,
      ];
      const extremeBuf = new ArrayBuffer(extremeVals.length * 8);
      const extremeView = new DataView(extremeBuf);
      for (let i = 0; i < extremeVals.length; i += 1) {
        extremeView.setBigInt64(i * 8, extremeVals[i], true);
      }
      const extremeBytes = new Uint8Array(extremeBuf);

      const outExtreme = await i64Sess.run({
        x: { dtype: "i64", shape: [extremeVals.length], bytes: extremeBytes },
      });
      assert(
        outExtreme.y.data === undefined,
        "i64 output exceeding exact f64 integer range must omit rounded data",
      );
      assert(
        outExtreme.y.bytes instanceof Uint8Array && outExtreme.y.bytes.length === extremeBytes.length,
        "extreme i64 output must expose lossless Uint8Array bytes",
      );
      const outExtremeBytes: Uint8Array = outExtreme.y.bytes;
      for (let i = 0; i < extremeBytes.length; i += 1) {
        assert(
          outExtremeBytes[i] === extremeBytes[i],
          `extreme i64 output byte mismatch at index ${i}`,
        );
      }
      const outView = new DataView(
        outExtremeBytes.buffer,
        outExtremeBytes.byteOffset,
        outExtremeBytes.byteLength,
      );
      for (let i = 0; i < extremeVals.length; i += 1) {
        assert(
          outView.getBigInt64(i * 8, true) === extremeVals[i],
          `extreme i64 decoded value mismatch at index ${i}`,
        );
      }

      // Second inference roundtrip using the returned output bytes directly.
      const outRoundtrip = await i64Sess.run({
        x: { dtype: "i64", shape: outExtreme.y.shape, bytes: outExtremeBytes },
      });
      assert(outRoundtrip.y.data === undefined, "second-pass extreme i64 must omit data");
      assert(
        outRoundtrip.y.bytes instanceof Uint8Array &&
          outRoundtrip.y.bytes.length === extremeBytes.length,
        "second-pass extreme i64 bytes length mismatch",
      );
      const outRoundtripBytes: Uint8Array = outRoundtrip.y.bytes;
      for (let i = 0; i < extremeBytes.length; i += 1) {
        assert(
          outRoundtripBytes[i] === extremeBytes[i],
          `second-pass extreme i64 byte mismatch at index ${i}`,
        );
      }

      await expectCode(
        () => i64Sess.run({ x: { dtype: "i64", shape: [1], data: [1.5] } }),
        "ERR_LLM_INVALID_INPUT",
        "non-integral i64",
      );
      await expectCode(
        () => i64Sess.run({ x: { dtype: "i64", shape: [1], data: [1e20] } }),
        "ERR_LLM_INVALID_INPUT",
        "overflow i64",
      );
      await expectCode(
        () => i64Sess.run({ x: { dtype: "i64", shape: [1], bytes: new Uint8Array([1, 2, 3, 4, 5, 6, 7]) } }),
        "ERR_LLM_INVALID_INPUT",
        "truncated i64 bytes",
      );
      await expectCode(
        () => i64Sess.run({ x: { dtype: "i64", shape: [1] } }),
        "ERR_LLM_INVALID_INPUT",
        "neither data nor bytes",
      );
      await expectCode(
        () => i64Sess.run({ x: { dtype: "i64", shape: [1], data: [1], bytes: new Uint8Array(8) } }),
        "ERR_LLM_INVALID_INPUT",
        "both data and bytes",
      );
      await expectCode(
        () => i64Sess.run({ x: { dtype: "i64", shape: [4_194_304, 4_194_304, 4_194_304], data: [] } }),
        "ERR_LLM_SHAPE_MISMATCH",
        "oversized shape overflow",
      );
    } finally {
      i64Sess.dispose();
    }

    const i8Bytes = await readFile(sandboxPath("id_i8.onnx"));
    const i8Sess = await OnnxSession.loadBytes(i8Bytes);
    try {
      const outI8 = await i8Sess.run({ x: { dtype: "i8", shape: [2], data: [-128, 127] } });
      assert(outI8.y.data?.[0] === -128 && outI8.y.data?.[1] === 127, "i8 min/max");

      const outI8Raw = await i8Sess.run({ x: { dtype: "i8", shape: [2], bytes: new Uint8Array([0x80, 0x7f]) } });
      assert(outI8Raw.y.data?.[0] === -128 && outI8Raw.y.data?.[1] === 127, "i8 bytes min/max");

      await expectCode(
        () => i8Sess.run({ x: { dtype: "i8", shape: [1], data: [128] } }),
        "ERR_LLM_INVALID_INPUT",
        "i8 > 127",
      );
      await expectCode(
        () => i8Sess.run({ x: { dtype: "i8", shape: [1], data: [-129] } }),
        "ERR_LLM_INVALID_INPUT",
        "i8 < -128",
      );
    } finally {
      i8Sess.dispose();
    }

    const boolBytes = await readFile(sandboxPath("id_bool.onnx"));
    const boolSess = await OnnxSession.loadBytes(boolBytes);
    try {
      await expectCode(
        () => boolSess.run({ x: { dtype: "bool", shape: [1], data: [2] } }),
        "ERR_LLM_INVALID_INPUT",
        "bool non-0/1",
      );
    } finally {
      boolSess.dispose();
    }

    // Optional tensor input metadata, omission, provision, and validation
    const optBytes = await readFile(sandboxPath("opt_input.onnx"));
    const optSess = await OnnxSession.loadBytes(optBytes);
    try {
      const optMeta = optSess.metadata();
      assert(optMeta.inputs.length === 2, "optional model must declare 2 inputs");
      assert(optMeta.inputs[0].name === "x" && optMeta.inputs[0].optional === false, "x must be required");
      assert(
        optMeta.inputs[1].name === "opt_bias" &&
          optMeta.inputs[1].optional === true &&
          optMeta.inputs[1].dtype === "f32" &&
          optMeta.inputs[1].dimensions.length === 2 &&
          optMeta.inputs[1].dimensions[0] === 1 &&
          optMeta.inputs[1].dimensions[1] === 3,
        "opt_bias metadata mismatch",
      );

      const omitted = await optSess.run({
        x: { dtype: "f32", shape: [1, 3], data: [1, 2, 3] },
      });
      assert(omitted.has_opt.data?.[0] === 0, "omitted optional input must report has_opt=0");

      const provided = await optSess.run({
        x: { dtype: "f32", shape: [1, 3], data: [1, 2, 3] },
        opt_bias: { dtype: "f32", shape: [1, 3], data: [0.5, 0.5, 0.5] },
      });
      assert(provided.has_opt.data?.[0] === 1, "provided optional input must report has_opt=1");

      await expectCode(
        () =>
          optSess.run({
            x: { dtype: "f32", shape: [1, 3], data: [1, 2, 3] },
            opt_bias: { dtype: "i32", shape: [1, 3], data: [1, 2, 3] },
          }),
        "ERR_LLM_DTYPE_MISMATCH",
        "optional wrong dtype",
      );
      await expectCode(
        () =>
          optSess.run({
            x: { dtype: "f32", shape: [1, 3], data: [1, 2, 3] },
            opt_bias: { dtype: "f32", shape: [1, 4], data: [1, 2, 3, 4] },
          }),
        "ERR_LLM_SHAPE_MISMATCH",
        "optional wrong shape",
      );
      await expectCode(
        () => optSess.run({ opt_bias: { dtype: "f32", shape: [1, 3], data: [1, 2, 3] } }),
        "ERR_LLM_INVALID_INPUT",
        "missing required x with optional present",
      );
    } finally {
      optSess.dispose();
    }

    setStatus("tensors: PASS");
  } catch (err) {
    setStatus(`tensors: FAIL ${err instanceof Error ? err.message : String(err)}`);
  }
}

async function runRuntimeAndPaths(setStatus: (v: string) => void): Promise<void> {
  try {
    await Promise.all([
      LlmRuntime.initOnnxRuntime(null),
      LlmRuntime.initOnnxRuntime(),
      LlmRuntime.initOnnxRuntime(null),
    ]);

    await expectCode(
      () => LlmRuntime.initOnnxRuntime(sandboxPath("id_f32_scalar.onnx")),
      "ERR_ACCESS_DENIED",
      "explicit JS library path",
    );
    await expectCode(
      () => LlmRuntime.initOnnxRuntime("https://example.com/libonnxruntime.so"),
      "ERR_ACCESS_DENIED",
      "remote initOnnxRuntime",
    );
    await expectCode(
      () => OnnxSession.loadFile("  https://example.com/a.onnx  "),
      "ERR_LLM_OFFLINE_ONLY",
      "whitespace URI",
    );
    await expectCode(
      () => OnnxSession.loadFile("file:///tmp/model.onnx"),
      "ERR_LLM_OFFLINE_ONLY",
      "file:// URI",
    );
    await expectCode(
      () => OnnxSession.loadFile("data:application/octet-stream,AA"),
      "ERR_LLM_OFFLINE_ONLY",
      "data: URI",
    );
    await expectCode(
      () => OnnxSession.loadFile("   "),
      "ERR_LLM_INVALID_INPUT",
      "whitespace path",
    );

    let dirCaught: (Error & { code?: string }) | undefined;
    try {
      await OnnxSession.loadFile(sandboxPath(""));
    } catch (err) {
      dirCaught = err as Error & { code?: string };
    }
    assert(dirCaught !== undefined, "directory loadFile must reject");

    await expectCode(
      () => OnnxSession.loadFile("C:\\models\\model.onnx"),
      LlmRuntime.capabilities().os === "windows" ? "ERR_ACCESS_DENIED" : "ENOENT",
      "windows path not misclassified as URI",
    );
    await expectCode(
      () => OnnxSession.loadFile("relative/model.onnx"),
      "ENOENT",
      "relative path not misclassified as URI",
    );
    await expectCode(
      () => OnnxSession.loadFile(`  ${sandboxPath("id_f32_scalar.onnx")}  `),
      "ENOENT",
      "whitespace-padded sandbox path",
    );

    setStatus(`paths: PASS dir=${String(dirCaught?.code)}`);
  } catch (err) {
    setStatus(`paths: FAIL ${err instanceof Error ? err.message : String(err)}`);
  }
}

async function runLifecycleStress(setStatus: (v: string) => void): Promise<void> {
  try {
    const scalarBytes = await readFile(sandboxPath("id_f32_scalar.onnx"));
    const whisperBytes = await readFile(sandboxPath("whisper_minimal.ggml"));

    const onnx = await OnnxSession.loadBytes(scalarBytes);
    const onnxPromises = Array.from({ length: 12 }, (_, idx) =>
      onnx.run({ x: { dtype: "f32", shape: [], data: [idx] } }),
    );
    onnx.dispose();
    const onnxSettled = await Promise.allSettled(onnxPromises);
    for (let i = 0; i < onnxSettled.length; i += 1) {
      const res = onnxSettled[i];
      assert(res.status === "fulfilled", `onnx concurrent[${i}] failed`);
      if (res.status === "fulfilled") {
        assert(res.value.y.data?.[0] === i, `onnx concurrent[${i}] value mismatch`);
      }
    }

    let postRejected = false;
    try {
      await onnx.run({ x: { dtype: "f32", shape: [], data: [1] } });
    } catch {
      postRejected = true;
    }
    assert(postRejected, "post-dispose onnx.run must reject");

    const whisper = await WhisperSession.loadBytes(whisperBytes);
    const pcm = new Array<number>(16_000).fill(0);
    await expectCode(
      () => whisper.transcribePcm(pcm, 16_000, 1, { temperature: 1.5, threads: 1 }),
      "ERR_LLM_INVALID_INPUT",
      "whisper temperature > 1.0",
    );
    await expectCode(
      () => whisper.transcribePcm(pcm, 16_000, 1, { beamSize: 9, threads: 1 }),
      "ERR_LLM_INVALID_INPUT",
      "whisper beamSize > 8",
    );
    await expectCode(
      () => whisper.transcribePcm(pcm, 16_000, 1, { bestOf: 9, threads: 1 }),
      "ERR_LLM_INVALID_INPUT",
      "whisper bestOf > 8",
    );
    const maxBound = await whisper.transcribePcm(pcm, 16_000, 1, {
      temperature: 1.0,
      beamSize: 8,
      threads: 1,
    });
    assert(maxBound.durationMs === 1000, "whisper max valid bounds must succeed");

    const whisperPromises = Array.from({ length: 4 }, () =>
      whisper.transcribePcm(pcm, 16_000, 1, { language: "en", threads: 1 }),
    );
    whisper.dispose();
    const whisperSettled = await Promise.allSettled(whisperPromises);
    for (let i = 0; i < whisperSettled.length; i += 1) {
      assert(whisperSettled[i].status === "fulfilled", `whisper concurrent[${i}] failed`);
    }

    for (let i = 0; i < 25; i += 1) {
      const s = await OnnxSession.loadBytes(scalarBytes);
      try {
        const out = await s.run({ x: { dtype: "f32", shape: [], data: [i] } });
        assert(out.y.data?.[0] === i, `loop[${i}] value mismatch`);
      } finally {
        s.dispose();
      }
    }

    setStatus("stress: PASS");
  } catch (err) {
    setStatus(`stress: FAIL ${err instanceof Error ? err.message : String(err)}`);
  }
}

function App() {
  const tensorStatus = signal("tensors: idle");
  const pathStatus = signal("paths: idle");
  const stressStatus = signal("stress: idle");

  return (
    <View style={{ flex: 1 }}>
      <View onPress={() => void runTensorBoundaries((v) => tensorStatus.set(v))}>
        <Text>Run Tensors</Text>
      </View>
      <View onPress={() => void runRuntimeAndPaths((v) => pathStatus.set(v))}>
        <Text>Run Paths</Text>
      </View>
      <View onPress={() => void runLifecycleStress((v) => stressStatus.set(v))}>
        <Text>Run Stress</Text>
      </View>
      <Text>{tensorStatus()}</Text>
      <Text>{pathStatus()}</Text>
      <Text>{stressStatus()}</Text>
    </View>
  );
}

mount(() => <Window id="main">{App}</Window>);
"###,
    )
    .expect("write App.tsx");

    std::fs::write(
        app_dir.join("Challenger.test.tsx"),
        r###"import { open, test } from "nsh/test";

test("JsTensorValue boundaries in App", async () => {
  const app = await open("./App.tsx", { platform: "linux" });
  await app.press("Run Tensors");
  await app.waitFor("text:tensors: PASS", { timeout: 15000 });
});

test("initOnnxRuntime race/conflict and validateLocalPath edges in App", async () => {
  const app = await open("./App.tsx", { platform: "linux" });
  await app.press("Run Paths");
  await app.waitFor("text:paths: PASS dir=EISDIR", { timeout: 15000 });
});

test("rapid dispose + concurrent Promises and 25x load/run/dispose loop in App", async () => {
  const app = await open("./App.tsx", { platform: "linux" });
  await app.press("Run Stress");
  await app.waitFor("text:stress: PASS", { timeout: 30000 });
}, 60_000);
"###,
    )
    .expect("write Challenger.test.tsx");
}

#[test]
fn challenger_tsx_e2e_boundaries_and_concurrency() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let app_dir = tmp.path().join("challenger_app");
    let sandbox_dir = app_dir.join("sandbox");
    let work_dir = tmp.path().join("work");

    write_challenger_tsx_files(&app_dir);
    std::fs::create_dir_all(&sandbox_dir).expect("create sandbox");

    std::fs::write(
        sandbox_dir.join("id_f32_zero.onnx"),
        build_identity_model(ONNX_TYPE_FLOAT, vec![None, Some(4)]),
    )
    .unwrap();
    std::fs::write(
        sandbox_dir.join("id_f32_scalar.onnx"),
        build_identity_model(ONNX_TYPE_FLOAT, vec![]),
    )
    .unwrap();
    std::fs::write(
        sandbox_dir.join("id_f16.onnx"),
        build_identity_model(ONNX_TYPE_FLOAT16, vec![Some(5)]),
    )
    .unwrap();
    std::fs::write(
        sandbox_dir.join("id_i64.onnx"),
        build_identity_model(ONNX_TYPE_INT64, vec![None]),
    )
    .unwrap();
    std::fs::write(
        sandbox_dir.join("id_i8.onnx"),
        build_identity_model(ONNX_TYPE_INT8, vec![Some(2)]),
    )
    .unwrap();
    std::fs::write(
        sandbox_dir.join("id_bool.onnx"),
        build_identity_model(ONNX_TYPE_BOOL, vec![Some(1)]),
    )
    .unwrap();
    std::fs::write(sandbox_dir.join("opt_input.onnx"), build_optional_input_model()).unwrap();
    std::fs::write(sandbox_dir.join("whisper_minimal.ggml"), build_minimal_whisper_ggml()).unwrap();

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
    let results = run_file(&run, &app_dir.join("Challenger.test.tsx"), &mut |result| {
        reported.push(result.clone());
    })
    .expect("Challenger.test.tsx should execute cleanly");

    assert_eq!(results.len(), 3, "expected 3 challenger TSX tests, got {results:#?}");
    let failures: Vec<_> = results
        .iter()
        .filter(|r| r.status != TestStatus::Passed || r.failure.is_some())
        .collect();
    assert!(failures.is_empty(), "Challenger TSX E2E tests failed:\n{failures:#?}");
}
