//! Shared core contracts for `nsh-llm`, `nsh-onnx`, and `nsh-whisper`.

pub mod accelerator;
pub mod capabilities;
pub mod error;
pub mod offline;

pub use accelerator::{
    AcceleratorConfig, AcceleratorPolicy, ExecutionProvider, MAX_INFERENCE_THREADS,
    platform_preference_order, platform_preference_order_for, resolve_execution_providers,
};
pub use capabilities::{RuntimeCapabilities, compiled_onnx_eps, compiled_whisper_eps};
pub use error::{LlmError, codes};
pub use offline::{ModelSource, ModelSourceRef, open_local_file, validate_local_file, validate_local_path};
