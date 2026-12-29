//! Offline, privacy-preserving on-device AI inference for Rust and Native Shell (`nsh`).
//!
//! Exposes shared execution provider / offline policy contracts (`nsh-llm-common`), ONNX Runtime
//! sessions and local text embeddings (`nsh-onnx`), offline Whisper speech transcription
//! (`nsh-whisper`), and the `"nsh-llm"` native module bindings for TSX/QuickJS applications.

pub mod bindings;
#[cfg(all(test, feature = "whisper", unix))]
#[path = "../crates/whisper/tests/ggml_builder.rs"]
mod whisper_ggml_builder;

pub use nsh_llm_common::{
    AcceleratorConfig, AcceleratorPolicy, ExecutionProvider, LlmError, ModelSource, ModelSourceRef, codes,
};
#[cfg(feature = "onnx")]
pub use nsh_onnx as onnx;
#[cfg(feature = "whisper")]
pub use nsh_whisper as whisper;

/// Compile-time and host capability report scoped to the backends enabled on the root `nsh-llm` crate.
///
/// Unlike `nsh_llm_common::RuntimeCapabilities`, this report filters ONNX and Whisper provider lists
/// using `nsh-llm`'s own `onnx` and `whisper` Cargo features so feature unification on
/// `nsh-llm-common` cannot advertise backends whose sessions are not registered by `"nsh-llm"`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeCapabilities {
    /// Host operating system (`std::env::consts::OS`).
    pub os: String,
    /// Host CPU architecture (`std::env::consts::ARCH`).
    pub arch: String,
    /// Execution providers compiled and registered by `nsh-llm` for ONNX inference.
    pub onnx_compiled_eps: Vec<ExecutionProvider>,
    /// Execution providers compiled and registered by `nsh-llm` for Whisper inference.
    pub whisper_compiled_eps: Vec<ExecutionProvider>,
    /// Always `true`; Phase 1 enforces strictly offline local execution.
    pub offline_only: bool,
}

impl RuntimeCapabilities {
    /// Probes capabilities for the current host and the backends actually compiled into `nsh-llm`.
    #[must_use]
    pub fn detect() -> Self {
        Self {
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            #[cfg(feature = "onnx")]
            onnx_compiled_eps: nsh_onnx::compiled_execution_providers(),
            #[cfg(not(feature = "onnx"))]
            onnx_compiled_eps: Vec::new(),
            #[cfg(feature = "whisper")]
            whisper_compiled_eps: nsh_whisper::compiled_execution_providers(),
            #[cfg(not(feature = "whisper"))]
            whisper_compiled_eps: Vec::new(),
            offline_only: true,
        }
    }
}

impl Default for RuntimeCapabilities {
    fn default() -> Self {
        Self::detect()
    }
}

impl From<RuntimeCapabilities> for nsh_llm_common::RuntimeCapabilities {
    fn from(caps: RuntimeCapabilities) -> Self {
        Self {
            os: caps.os,
            arch: caps.arch,
            onnx_compiled_eps: caps.onnx_compiled_eps,
            whisper_compiled_eps: caps.whisper_compiled_eps,
            offline_only: caps.offline_only,
        }
    }
}

/// Native Shell (`nshm`) entry point exporting `"nsh-llm"` runtime, ONNX, embedding, and Whisper bindings.
#[nsh_core::prelude::native_module("nsh-llm")]
fn register(registry: &mut nsh_core::prelude::Registry) {
    registry.module::<bindings::LlmRuntime>();
    #[cfg(feature = "onnx")]
    registry
        .class::<bindings::OnnxSession>()
        .class::<bindings::EmbeddingSession>();
    #[cfg(feature = "whisper")]
    registry.class::<bindings::WhisperSession>();
}
