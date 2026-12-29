//! Typed error hierarchy and stable NSH `JsError` error codes.

use core::fmt;

use crate::accelerator::ExecutionProvider;

/// Stable string `code` properties emitted on NSH [`JsError`](nsh_core::prelude::JsError) values.
pub mod codes {
    /// A network or URI-scheme model source was rejected by the offline-only policy.
    pub const ERR_LLM_OFFLINE_ONLY: &str = "ERR_LLM_OFFLINE_ONLY";
    /// Caller supplied malformed or out-of-contract arguments.
    pub const ERR_LLM_INVALID_INPUT: &str = "ERR_LLM_INVALID_INPUT";
    /// Model parsing, runtime initialization, or artifact loading failed.
    pub const ERR_LLM_MODEL_LOAD: &str = "ERR_LLM_MODEL_LOAD";
    /// Requested hardware execution provider could not be satisfied under strict policy.
    pub const ERR_LLM_ACCELERATOR_UNAVAILABLE: &str = "ERR_LLM_ACCELERATOR_UNAVAILABLE";
    /// Runtime tensor evaluation or transcription execution failed.
    pub const ERR_LLM_INFERENCE_FAILED: &str = "ERR_LLM_INFERENCE_FAILED";
    /// Audio container decoding or sample resampling failed.
    pub const ERR_LLM_AUDIO_DECODE: &str = "ERR_LLM_AUDIO_DECODE";
    /// Tokenizer loading, encoding, or configuration failed.
    pub const ERR_LLM_TOKENIZER: &str = "ERR_LLM_TOKENIZER";
    /// Tensor rank, dimension, or element count failed validation.
    pub const ERR_LLM_SHAPE_MISMATCH: &str = "ERR_LLM_SHAPE_MISMATCH";
    /// Tensor element data type did not match the expected graph or value type.
    pub const ERR_LLM_DTYPE_MISMATCH: &str = "ERR_LLM_DTYPE_MISMATCH";
}

/// Errors produced across `nsh-llm-common`, `nsh-onnx`, and `nsh-whisper`.
#[derive(Debug)]
#[non_exhaustive]
pub enum LlmError {
    /// Rejected a non-local path or URI scheme under the offline-only invariant.
    OfflinePolicyViolation {
        /// Original rejected source target string.
        target: String,
    },
    /// Rejected invalid caller input before or during execution.
    InvalidInput {
        /// Human-readable reason.
        message: String,
    },
    /// Failed to initialize runtime or load a model/tokenizer artifact.
    ModelLoad {
        /// Human-readable reason.
        message: String,
    },
    /// Requested execution provider is unavailable or failed under strict policy.
    AcceleratorUnavailable {
        /// Execution provider requested by caller.
        requested: ExecutionProvider,
        /// Human-readable reason.
        reason: String,
    },
    /// Backend inference failed during execution.
    InferenceFailed {
        /// Human-readable reason.
        message: String,
    },
    /// Audio decoding or resampling failed.
    AudioDecode {
        /// Human-readable reason.
        message: String,
    },
    /// Tokenizer initialization or text tokenization failed.
    Tokenizer {
        /// Human-readable reason.
        message: String,
    },
    /// Tensor shape or element count mismatch.
    ShapeMismatch {
        /// Tensor or parameter name.
        name: String,
        /// Expected shape description.
        expected: String,
        /// Actual shape description.
        actual: String,
    },
    /// Tensor dtype mismatch.
    DTypeMismatch {
        /// Tensor or parameter name.
        name: String,
        /// Expected dtype description.
        expected: String,
        /// Actual dtype description.
        actual: String,
    },
    /// Underlying filesystem or OS I/O error.
    Io(std::io::Error),
}

impl LlmError {
    /// Returns the stable `ERR_LLM_*` domain error code, or `None` for raw [`LlmError::Io`].
    #[must_use]
    pub const fn domain_code(&self) -> Option<&'static str> {
        match self {
            Self::OfflinePolicyViolation { .. } => Some(codes::ERR_LLM_OFFLINE_ONLY),
            Self::InvalidInput { .. } => Some(codes::ERR_LLM_INVALID_INPUT),
            Self::ModelLoad { .. } => Some(codes::ERR_LLM_MODEL_LOAD),
            Self::AcceleratorUnavailable { .. } => Some(codes::ERR_LLM_ACCELERATOR_UNAVAILABLE),
            Self::InferenceFailed { .. } => Some(codes::ERR_LLM_INFERENCE_FAILED),
            Self::AudioDecode { .. } => Some(codes::ERR_LLM_AUDIO_DECODE),
            Self::Tokenizer { .. } => Some(codes::ERR_LLM_TOKENIZER),
            Self::ShapeMismatch { .. } => Some(codes::ERR_LLM_SHAPE_MISMATCH),
            Self::DTypeMismatch { .. } => Some(codes::ERR_LLM_DTYPE_MISMATCH),
            Self::Io(_) => None,
        }
    }
}

impl fmt::Display for LlmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OfflinePolicyViolation { target } => {
                write!(f, "offline-only policy rejected non-local target: {target}")
            },
            Self::InvalidInput { message } => write!(f, "invalid input: {message}"),
            Self::ModelLoad { message } => write!(f, "model load failed: {message}"),
            Self::AcceleratorUnavailable { requested, reason } => {
                write!(f, "accelerator '{requested}' unavailable: {reason}")
            },
            Self::InferenceFailed { message } => write!(f, "inference failed: {message}"),
            Self::AudioDecode { message } => write!(f, "audio decode failed: {message}"),
            Self::Tokenizer { message } => write!(f, "tokenizer error: {message}"),
            Self::ShapeMismatch {
                name,
                expected,
                actual,
            } => {
                write!(f, "shape mismatch for '{name}': expected {expected}, got {actual}")
            },
            Self::DTypeMismatch {
                name,
                expected,
                actual,
            } => {
                write!(f, "dtype mismatch for '{name}': expected {expected}, got {actual}")
            },
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for LlmError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for LlmError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

#[cfg(feature = "nsh")]
impl From<LlmError> for nsh_core::prelude::JsError {
    fn from(err: LlmError) -> Self {
        use nsh_core::prelude::JsError;

        match err {
            LlmError::Io(io_err) => JsError::from(io_err),
            other => {
                let message = other.to_string();
                match other.domain_code() {
                    Some(code) => JsError::Error(message).with_code(code),
                    None => JsError::Error(message),
                }
            },
        }
    }
}
