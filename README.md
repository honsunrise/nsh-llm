# nsh-llm

Offline, privacy-preserving on-device AI inference for Rust and [Native Shell (NSH)](https://nsh.dev) (`0.12.0`) desktop and mobile applications.

`nsh-llm` packages three workspace crates and the `"nsh-llm"` native NSH module (`nshm`):

- **`nsh-llm-common`** (`crates/common`): Execution provider selection (`ExecutionProvider`), `Fallback` vs `Strict` hardware policies (`AcceleratorPolicy`), offline/local-only source validation, host capability probing (`RuntimeCapabilities`), and typed error codes (`ERR_LLM_*`).
- **`nsh-onnx`** (`crates/onnx`): ONNX Runtime (`ort`) session management (`OnnxSession`) and local text embedding pipeline (`EmbeddingModel`) combining offline HuggingFace `tokenizers` (`tokenizer.json`) with attention-masked pooling, L2 normalization, and cosine similarity.
- **`nsh-whisper`** (`crates/whisper`): Pure-Rust offline audio decoding (`WAV`, `FLAC`, `OGG/Vorbis`, raw `PCM f32`) and 16 kHz mono resampling (`hound`, `symphonia`, `rubato`) paired with offline Whisper transcription via `whisper-rs` (`whisper.cpp`).
- **`nsh-llm`** (root crate): Re-exports `common`, `onnx`, and `whisper`, and exposes `LlmRuntime`, `OnnxSession`, `EmbeddingSession`, and `WhisperSession` to TSX/QuickJS.

## Privacy & Offline Invariants

- **Zero implicit network I/O or telemetry**: `ort` is built with `default-features = false` (no `download-binaries`, no `fetch-models`), `tokenizers` has `http` / `hf-hub` disabled, and ONNX Runtime explicitly sets `.with_telemetry(false)`.
- **Strict URI and UNC network path rejection**: All path loaders reject URI schemes (`http://`, `https://`, `ftp://`, `s3://`, `file://`, `data:`, `blob:`) and Windows UNC network share prefixes (`\\server\share`, `\\?\UNC\...`, `\\.\UNC\...`, and `//server/share` on Windows) with `ERR_LLM_OFFLINE_ONLY` (`LlmError::OfflinePolicyViolation`). Locally mounted remote filesystems are outside the path-level check.
- **NSH filesystem sandboxing**: TSX file loaders (`OnnxSession.loadFile`, `EmbeddingSession.loadFiles`, `WhisperSession.loadFile`, and `WhisperSession.transcribeFile`) authorize paths—including every external tensor data file referenced by an ONNX model—via `System::readable_file` against `capabilities.fs.read`, rejecting ungranted paths with `ERR_ACCESS_DENIED` and passing authorized ONNX model/external-weight buffers strictly in memory to ONNX Runtime. `LlmRuntime.initOnnxRuntime()` only accepts an omitted/`null` path to initialize the host-configured ONNX Runtime (`ORT_DYLIB_PATH`, executable-relative library, or system lookup) and rejects explicit JS library paths with `ERR_ACCESS_DENIED` (native Rust callers retain `nsh_onnx::init_runtime(Some(path))`). Byte-buffer APIs (`loadBytes`, `transcribeBytes`, `transcribePcm`) execute strictly in memory without requiring `fs.read` grants (rejecting ONNX external tensor data references); on Apple targets, ONNX/Embedding `loadBytes` excludes CoreML / Metal-via-CoreML (which compile to temporary disk artifacts), falling back to CPU under `auto`/`fallback` or returning `ERR_LLM_ACCELERATOR_UNAVAILABLE` under `strict`, while `loadFile`/`loadFiles` retain full CoreML acceleration.
- **No sensitive payload logging**: User input text, transcripts, raw audio samples, and tensor values are never logged or written to temporary disk files. `nsh-whisper` installs `whisper_rs::install_logging_hooks()` once on startup to suppress `whisper.cpp` / GGML `stderr` output.

## Cargo Features

Root crate `nsh-llm` enables `onnx` and `whisper` by default:

| Feature | Effect | Target Platforms |
| --- | --- | --- |
| `onnx` *(default)* | Enables `nsh-onnx` (`OnnxSession`, `EmbeddingSession`) | All |
| `whisper` *(default)* | Enables `nsh-whisper` (`WhisperSession`) | All |
| `metal` | Enables `nsh-whisper/metal` (Apple Metal GPU) | macOS / iOS |
| `coreml` | Enables `nsh-onnx/coreml` (Apple Neural Engine / GPU; Whisper on Apple uses `metal`) | macOS / iOS |
| `directml` | Enables `nsh-onnx/directml` (DirectX 12 GPU/NPU) | Windows |
| `nnapi` | Enables `nsh-onnx/nnapi` (Android Neural Networks API) | Android |
| `vulkan` | Enables `nsh-whisper/vulkan` (Vulkan GPU) | Linux / Windows / Android |

## TSX Usage

Declare `fs.read` capabilities in `nsh.json` when loading models or audio from local files (or omit `fs.read` when loading strictly from bundled/in-memory `Uint8Array` buffers):

```json
{
  "nsh": ">=0.12.0, <0.12",
  "capabilities": {
    "fs": {
      "read": ["${dataDir}/models"]
    }
  }
}
```

### ONNX Tensor Inference

```tsx
import { OnnxSession } from "nsh-llm";

const session = await OnnxSession.loadFile("${dataDir}/models/add.onnx", {
  provider: "auto",
  policy: "fallback",
});

const outputs = await session.run({
  a: { dtype: "f32", shape: [1, 3], data: [1, 2, 3] },
  b: { dtype: "f32", shape: [1, 3], data: [4, 5, 6] },
});

console.log(outputs.sum.data); // [5, 7, 9]
session.dispose();
```

Inputs to `OnnxSession.run` also accept a little-endian `Uint8Array` via `bytes` (mutually exclusive with `data`). Outputs with `dtype: "i64"` always populate lossless little-endian `bytes`, and omit `data` whenever any element falls outside the exact IEEE-754 integer range `[-2^53, 2^53]`.

### Local Text Embeddings

```tsx
import { EmbeddingSession, LlmRuntime } from "nsh-llm";

const embedder = await EmbeddingSession.loadFiles(
  "${dataDir}/models/embed.onnx",
  "${dataDir}/models/tokenizer.json",
  { pooling: "mean", normalize: true, maxLength: 512 },
);

const [a, b] = (await embedder.embed(["local inference", "on-device ai"])).embeddings;
const similarity = LlmRuntime.cosineSimilarity(a, b);
embedder.dispose();
```

### Offline Whisper Transcription

> **Note (`whisper-rs-sys 0.15.0` upstream limitation):** For multi-window (>30 s) transcriptions with `noTimestamps: true` (or 2-layer non-v3 distilled models where `whisper.cpp` forces `no_timestamps` internally), `whisper.cpp`'s native window loop does not refresh row-0 `[SOT]` logits between windows after subsequent token decodes, so `noSpeechProb` on windows after the first reflects the previous window's decoder state. Single-window (≤30 s) transcriptions prime `[SOT]` logits before decoding.

```tsx
import { WhisperSession } from "nsh-llm";

const whisper = await WhisperSession.loadFile("${dataDir}/models/ggml-base.bin", {
  provider: "auto",
  policy: "fallback",
});

const result = await whisper.transcribeFile("${dataDir}/models/speech.wav", {
  language: "en",
  translate: false,
});

console.log(result.text, result.segments);
whisper.dispose();
```

## Examples

Complete, standalone Native Shell (`0.12.0`) TSX example applications live under [`examples/`](examples/README.md):

- [`examples/onnx-inference`](examples/onnx-inference): Offline ONNX tensor inference with sandboxed `loadFile`, `Picker.pickFiles` + `loadBytes`, metadata inspection, and mixed `data`/`bytes` inputs.
- [`examples/local-embeddings`](examples/local-embeddings): Offline semantic search indexing local notes with batched `EmbeddingSession.embed`, single-query `embedOne`, and `LlmRuntime.cosineSimilarity`.
- [`examples/whisper-transcribe`](examples/whisper-transcribe): Offline Whisper transcription from sandboxed files (`transcribeFile`), user-picked files (`transcribeBytes`), and raw 16 kHz PCM (`transcribePcm`).

## Rust Usage

Use `nsh-llm` directly from Rust (or depend on `nsh-llm-common`, `nsh-onnx`, or `nsh-whisper` individually without `nsh-core`):

```rust
use std::collections::BTreeMap;
use nsh_llm::onnx::{OnnxSession, OnnxSessionConfig, TensorData, TensorValue};

let mut session = OnnxSession::load_file("models/add.onnx", OnnxSessionConfig::default())?;
let mut inputs = BTreeMap::new();
inputs.insert("a".to_owned(), TensorValue::new(vec![1, 2], TensorData::F32(vec![1.0, 2.0]))?);
inputs.insert("b".to_owned(), TensorValue::new(vec![1, 2], TensorData::F32(vec![3.0, 4.0]))?);
let outputs = session.run(inputs)?;
```

## Error Codes

Domain validation and runtime errors rejected or thrown across `"nsh-llm"` expose stable `code` strings:

- `ERR_LLM_OFFLINE_ONLY`: Non-local URI scheme or UNC network path rejected by offline policy
- `ERR_LLM_INVALID_INPUT`: Domain validation failure (malformed paths, out-of-range options, invalid tensor data/bytes encoding)
- `ERR_LLM_MODEL_LOAD`: Runtime initialization or model/artifact loading failure
- `ERR_LLM_ACCELERATOR_UNAVAILABLE`: Explicit hardware provider unavailable under `Strict` policy
- `ERR_LLM_INFERENCE_FAILED`: Backend inference failure
- `ERR_LLM_AUDIO_DECODE`: Audio container decoding or resampling failure
- `ERR_LLM_TOKENIZER`: Tokenizer loading or encoding failure
- `ERR_LLM_SHAPE_MISMATCH`: Tensor rank, shape, or element count mismatch
- `ERR_LLM_DTYPE_MISMATCH`: Tensor dtype mismatch
- `ERR_ACCESS_DENIED`: Path denied by NSH `capabilities.fs.read`

Type/schema mismatches caught by the NSH JS binding decoder before entering `"nsh-llm"` (such as wrong JS types, negative numbers for unsigned integer options, unknown enum variants, or unrecognized properties on exact option objects) throw a standard JS `TypeError` without an `ERR_LLM_*` code.

## Development

This repository uses [devenv](https://devenv.sh/) (native 2.x workflow) with pinned Rust (`1.99.1`, MSRV `1.97`), nightly `rustfmt`, `taplo`, Native Shell CLI (`nsh 0.12.0`) via [`honsunrise/nsh-nix`](https://github.com/honsunrise/nsh-nix), `cmake`, `libclang`, and `onnxruntime`.

```sh
# Enter interactive development shell
devenv shell

# Verify tools provided by the environment
devenv shell -- nsh --version

# Format TOML and Rust sources
devenv shell -- taplo format
devenv shell -- cargo fmt --all

# Run the full verification suite (taplo, rustfmt, clippy, and workspace tests)
devenv shell rust-check
```

## License

Dual-licensed under MIT or Apache-2.0, at your option.
