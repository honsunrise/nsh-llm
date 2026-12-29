//! Offline speech transcription via `whisper-rs` and pure-Rust audio decoding and resampling.

pub mod audio;
mod ggml;
#[cfg(test)]
#[path = "../tests/ggml_builder.rs"]
mod test_ggml_builder;
pub mod whisper;

pub use audio::{AudioInput, WHISPER_SAMPLE_RATE, prepare_whisper_pcm, prepare_whisper_pcm_from_open_file};
pub use whisper::{
    TranscribeOptions, TranscriptSegment, TranscriptionResult, WhisperConfig, WhisperSession,
    compiled_execution_providers,
};
