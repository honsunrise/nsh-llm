//! Host platform and compile-time accelerator capability probing.

use crate::accelerator::ExecutionProvider;

/// Compile-time and host capability report for `nsh-llm`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeCapabilities {
    /// Host operating system (`std::env::consts::OS`).
    pub os: String,
    /// Host CPU architecture (`std::env::consts::ARCH`).
    pub arch: String,
    /// Execution providers compiled into `nsh-onnx` for this target.
    pub onnx_compiled_eps: Vec<ExecutionProvider>,
    /// Execution providers compiled into `nsh-whisper` for this target.
    pub whisper_compiled_eps: Vec<ExecutionProvider>,
    /// Always `true`; Phase 1 enforces strictly offline local execution.
    pub offline_only: bool,
}

impl RuntimeCapabilities {
    /// Probes capabilities for the current host and compiled Cargo feature flags.
    #[must_use]
    pub fn detect() -> Self {
        Self {
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            onnx_compiled_eps: compiled_onnx_eps(),
            whisper_compiled_eps: compiled_whisper_eps(),
            offline_only: true,
        }
    }
}

impl Default for RuntimeCapabilities {
    fn default() -> Self {
        Self::detect()
    }
}

/// Returns the ONNX execution providers enabled for this build target and Cargo features.
#[must_use]
pub fn compiled_onnx_eps() -> Vec<ExecutionProvider> {
    if cfg!(not(feature = "onnx")) {
        return Vec::new();
    }
    let mut eps = Vec::new();
    if cfg!(all(feature = "onnx-coreml", target_vendor = "apple")) {
        eps.push(ExecutionProvider::Metal);
        eps.push(ExecutionProvider::CoreMl);
    }
    if cfg!(all(feature = "onnx-directml", target_os = "windows")) {
        eps.push(ExecutionProvider::DirectMl);
    }
    if cfg!(all(feature = "onnx-nnapi", target_os = "android")) {
        eps.push(ExecutionProvider::Nnapi);
    }
    eps.push(ExecutionProvider::Cpu);
    eps
}

/// Returns the Whisper execution providers enabled for this build target and Cargo features.
#[must_use]
pub fn compiled_whisper_eps() -> Vec<ExecutionProvider> {
    if cfg!(not(feature = "whisper")) {
        return Vec::new();
    }
    let mut eps = Vec::new();
    if cfg!(all(feature = "whisper-metal", target_vendor = "apple")) {
        eps.push(ExecutionProvider::Metal);
    }
    if cfg!(feature = "whisper-vulkan") {
        eps.push(ExecutionProvider::Vulkan);
    }
    eps.push(ExecutionProvider::Cpu);
    eps
}
