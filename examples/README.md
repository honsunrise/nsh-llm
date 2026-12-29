# nsh-llm Examples

Standalone [Native Shell (NSH)](https://nsh.dev) (`0.11.1`) TSX applications demonstrating offline, privacy-preserving on-device AI inference with `nsh-llm`.

| Example | APIs Demonstrated | Capabilities |
| --- | --- | --- |
| [`onnx-inference`](./onnx-inference) | `LlmRuntime.capabilities`, `LlmRuntime.initOnnxRuntime`, `OnnxSession.loadFile`, `OnnxSession.loadBytes` (via `Picker.pickFiles`), `session.metadata`, `session.run` (`data` + little-endian `bytes`), `session.dispose` | `windows`, `picker`, `fs.read` |
| [`local-embeddings`](./local-embeddings) | `EmbeddingSession.loadFiles`, batched `embed`, single-query `embedOne`, `dimension`, `LlmRuntime.cosineSimilarity`, `session.dispose` | `windows`, `fs.read` |
| [`whisper-transcribe`](./whisper-transcribe) | `WhisperSession.loadFile`, `transcribeFile`, `transcribeBytes` (via `Picker.pickFiles`), `transcribePcm`, timestamped `segments` & `noSpeechProb`, `session.dispose` | `windows`, `picker`, `fs.read` |

## Integrating `nsh-llm` into Your NSH App

Add `nsh-llm` to your app's `nsh.json` via the NSH CLI:

```sh
# Local checkout
nsh add --path /path/to/nsh-llm

# Or enable platform-specific hardware accelerators
nsh add --path /path/to/nsh-llm --features coreml,metal   # macOS / iOS
nsh add --path /path/to/nsh-llm --features directml       # Windows
nsh add --path /path/to/nsh-llm --features nnapi          # Android
nsh add --path /path/to/nsh-llm --features vulkan         # Linux / Windows / Android (Whisper)
```

Declare filesystem read roots only for directories holding local models or audio files (or omit `fs.read` when using `Picker.pickFiles` + `loadBytes` / `transcribeBytes`):

```json
{
  "capabilities": {
    "windows": true,
    "picker": true,
    "fs": {
      "read": ["${pluginDir}/models", "${dataDir}/models"]
    }
  },
  "dependencies": {
    "nsh-llm": {
      "path": "../.."
    }
  }
}
```

## Running the Examples

Model binaries are not committed to this repository. Place your local offline files into each example's `models/` (and `audio/` for `whisper-transcribe`) directory before launching interactively (`${dataDir}/models` is also pre-authorized in `nsh.json` for apps that configure custom data-directory model paths):

- `examples/onnx-inference/models/add.onnx` (or pick any `.onnx` file via **Pick .onnx File**)
- `examples/local-embeddings/models/embed.onnx` and `examples/local-embeddings/models/tokenizer.json` (e.g. `all-MiniLM-L6-v2` / `bge-small-en-v1.5` exported to ONNX; loaded from `${pluginDir}/models`)
- `examples/whisper-transcribe/models/ggml-base.bin` (loaded from `${pluginDir}/models`) and `examples/whisper-transcribe/audio/sample.wav` (or pick any `.wav` / `.flac` / `.ogg` file via **Pick Audio**)

Then run with the NSH CLI:

```sh
devenv shell -- nsh run examples/onnx-inference
devenv shell -- nsh run examples/local-embeddings
devenv shell -- nsh run examples/whisper-transcribe
```

## Automated Headless Verification

All three example applications (`App.tsx` and `App.test.tsx`) are automatically verified end-to-end with generated local ONNX, tokenizer, Whisper GGML, and WAV fixtures by the workspace integration test suite:

```sh
devenv shell -- cargo test --locked --test examples_e2e
```
