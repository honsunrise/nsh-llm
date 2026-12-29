//! Offline ONNX Runtime inference and local text embeddings for `nsh-llm`.

pub mod embedding;
pub mod external_data;
pub mod runtime;
pub mod session;
pub mod tensor;

pub use embedding::{EmbeddingConfig, EmbeddingModel, EmbeddingOutput, PoolingStrategy, cosine_similarity};
pub use external_data::{collect_external_data_locations, join_external_data_path};
pub use runtime::{OnnxRuntimeConfig, available_providers, init_runtime, init_runtime_with_environment};
pub use session::{
    GraphOptimization, OnnxSession, OnnxSessionConfig, SessionMetadata, TensorSpec,
    compiled_execution_providers,
};
pub use tensor::{TensorDType, TensorData, TensorValue};
