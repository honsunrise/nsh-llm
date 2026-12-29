//! Offline local text embedding pipeline combining `tokenizers` and `OnnxSession`.

use core::fmt;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use nsh_llm_common::{AcceleratorConfig, ExecutionProvider, LlmError, open_local_file};
use tokenizers::{EncodeOptions, PaddingDirection, PaddingStrategy, Tokenizer, TruncationParams};

use crate::session::{GraphOptimization, OnnxSession, OnnxSessionConfig, TensorSpec};
use crate::tensor::{TensorData, TensorValue};

/// Upper bound on total `i64` token elements allocated for a single embedding input tensor
/// (`batch_size * seq_len`), guarding against panics or OOM on adversarial fixed sequence lengths.
const MAX_EMBEDDING_TENSOR_ELEMENTS: usize = 16 * 1024 * 1024;

/// Pooling strategy applied over token hidden states (`[batch, seq_len, hidden]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "nsh", derive(nsh_core::prelude::PropEnum))]
pub enum PoolingStrategy {
    /// Attention-masked mean pooling across sequence tokens.
    #[default]
    Mean,
    /// First non-padding token hidden state according to the attention mask (index 0 for
    /// right-padded sequences; returns a zero vector when the attention mask is all zeros).
    Cls,
    /// Last non-padding token hidden state according to the attention mask.
    LastToken,
    /// Expect already-pooled rank-2 `[batch, hidden]` output directly from the model.
    None,
}

/// Configuration for [`EmbeddingModel`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddingConfig {
    /// Hardware execution provider and fallback policy.
    pub accelerator: AcceleratorConfig,
    /// Pooling applied when the model outputs rank-3 token embeddings.
    pub pooling: PoolingStrategy,
    /// Whether to L2-normalize resulting embedding vectors.
    pub normalize: bool,
    /// Maximum token sequence length (must be `>= 1`).
    pub max_length: usize,
    /// Input tensor name for token IDs.
    pub input_ids_name: String,
    /// Input tensor name for the attention mask.
    pub attention_mask_name: String,
    /// Optional input tensor name for token type IDs (auto-detected if `"token_type_ids"` exists).
    pub token_type_ids_name: Option<String>,
    /// Optional output tensor name (defaults to `"sentence_embedding"`, `"last_hidden_state"`, or first output).
    pub output_name: Option<String>,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            accelerator: AcceleratorConfig::default(),
            pooling: PoolingStrategy::Mean,
            normalize: true,
            max_length: 512,
            input_ids_name: "input_ids".to_owned(),
            attention_mask_name: "attention_mask".to_owned(),
            token_type_ids_name: None,
            output_name: None,
        }
    }
}

impl EmbeddingConfig {
    fn validate(&self) -> Result<(), LlmError> {
        self.accelerator.validate()?;
        if self.max_length == 0 {
            return Err(LlmError::InvalidInput {
                message: "embedding max_length must be >= 1".to_owned(),
            });
        }
        if self.input_ids_name.trim().is_empty() {
            return Err(LlmError::InvalidInput {
                message: "embedding input_ids_name must not be empty".to_owned(),
            });
        }
        if self.attention_mask_name.trim().is_empty() {
            return Err(LlmError::InvalidInput {
                message: "embedding attention_mask_name must not be empty".to_owned(),
            });
        }
        if self.input_ids_name == self.attention_mask_name {
            return Err(LlmError::InvalidInput {
                message: format!(
                    "embedding input_ids_name and attention_mask_name must not both be '{}'",
                    self.input_ids_name
                ),
            });
        }
        if let Some(tti_name) = &self.token_type_ids_name {
            if tti_name.trim().is_empty() {
                return Err(LlmError::InvalidInput {
                    message: "embedding token_type_ids_name must not be empty when specified".to_owned(),
                });
            }
            if tti_name == &self.input_ids_name || tti_name == &self.attention_mask_name {
                return Err(LlmError::InvalidInput {
                    message: format!(
                        "embedding token_type_ids_name '{tti_name}' duplicates another configured input name"
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Output produced by [`EmbeddingModel::embed`].
#[derive(Clone, Debug, PartialEq)]
pub struct EmbeddingOutput {
    /// One embedding vector per input text.
    pub embeddings: Vec<Vec<f32>>,
    /// Hidden embedding dimension (`0` if input batch is empty and dimension is dynamic).
    pub dimension: usize,
    /// Non-padding token count per input text.
    pub token_counts: Vec<usize>,
    /// Active execution provider backing the underlying ONNX session.
    pub active_provider: ExecutionProvider,
}

struct EncodedBatch {
    input_ids: Vec<i64>,
    attention_mask: Vec<i64>,
    token_type_ids: Vec<i64>,
    seq_len: usize,
    token_counts: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DimSpec {
    Dynamic,
    Fixed(usize),
    Conflicting,
}

/// Offline text embedding pipeline pairing a local `tokenizer.json` with an [`OnnxSession`].
pub struct EmbeddingModel {
    session: OnnxSession,
    tokenizer: Tokenizer,
    config: EmbeddingConfig,
    has_attention_mask_input: bool,
    batch_dim_spec: DimSpec,
    seq_len_spec: DimSpec,
    resolved_token_type_ids_name: Option<String>,
    resolved_output_name: String,
    cached_dimension: Option<usize>,
}

impl fmt::Debug for EmbeddingModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EmbeddingModel")
            .field("active_provider", &self.active_provider())
            .field("resolved_output_name", &self.resolved_output_name)
            .field("cached_dimension", &self.cached_dimension)
            .finish_non_exhaustive()
    }
}

impl EmbeddingModel {
    /// Loads an ONNX embedding model and `tokenizer.json` from local files.
    pub fn load_files(
        model_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
        config: EmbeddingConfig,
    ) -> Result<Self, LlmError> {
        config.validate()?;
        let model_path_ref = model_path.as_ref();
        let tokenizer_path_ref = tokenizer_path.as_ref();

        let session_config = session_config_from_embedding(&config);
        let mut tok_file = open_local_file(tokenizer_path_ref)?;
        let mut tok_bytes = Vec::new();
        std::io::Read::read_to_end(&mut tok_file, &mut tok_bytes)?;
        let session = OnnxSession::load_file(model_path_ref, session_config)?;
        let tokenizer = tokenizers::from_bytes(&tok_bytes).map_err(|err| LlmError::Tokenizer {
            message: format!("failed to load tokenizer '{}': {err}", tokenizer_path_ref.display()),
        })?;

        Self::from_parts(session, tokenizer, config)
    }

    /// Loads an ONNX embedding model and `tokenizer.json` from in-memory bytes.
    pub fn load_bytes(
        model_bytes: &[u8],
        tokenizer_json_bytes: &[u8],
        config: EmbeddingConfig,
    ) -> Result<Self, LlmError> {
        config.validate()?;
        let session_config = session_config_from_embedding(&config);
        let session = OnnxSession::load_bytes(model_bytes, session_config)?;
        let tokenizer = tokenizers::from_bytes(tokenizer_json_bytes).map_err(|err| LlmError::Tokenizer {
            message: format!("failed to load tokenizer bytes: {err}"),
        })?;

        Self::from_parts(session, tokenizer, config)
    }

    /// Loads an ONNX embedding model (with caller-authorized external tensor data buffers) and
    /// `tokenizer.json` bytes read from authorized local files.
    pub fn load_authorized_file_bytes(
        model_bytes: &[u8],
        external_files: &[(String, Arc<[u8]>)],
        tokenizer_json_bytes: &[u8],
        config: EmbeddingConfig,
    ) -> Result<Self, LlmError> {
        config.validate()?;
        let session_config = session_config_from_embedding(&config);
        let session = OnnxSession::load_authorized_file_bytes(model_bytes, external_files, session_config)?;
        let tokenizer = tokenizers::from_bytes(tokenizer_json_bytes).map_err(|err| LlmError::Tokenizer {
            message: format!("failed to load tokenizer bytes: {err}"),
        })?;

        Self::from_parts(session, tokenizer, config)
    }

    /// Returns the fixed or cached embedding vector dimension, if known.
    #[must_use]
    pub fn dimension(&self) -> Option<usize> {
        self.cached_dimension
    }

    /// Returns the active execution provider backing the ONNX session.
    #[must_use]
    pub fn active_provider(&self) -> ExecutionProvider {
        self.session.metadata().active_provider
    }

    /// Computes embeddings for a batch of input texts.
    pub fn embed(&mut self, texts: &[&str]) -> Result<EmbeddingOutput, LlmError> {
        if texts.is_empty() {
            return Ok(EmbeddingOutput {
                embeddings: Vec::new(),
                dimension: self.dimension().unwrap_or(0),
                token_counts: Vec::new(),
                active_provider: self.active_provider(),
            });
        }

        if !self.has_attention_mask_input && self.seq_len_spec == DimSpec::Dynamic && texts.len() > 1 {
            match self.batch_dim_spec {
                DimSpec::Dynamic => return self.embed_grouped_by_length(texts, None),
                DimSpec::Fixed(expected_batch) if texts.len() == expected_batch => {
                    return self.embed_grouped_by_length(texts, Some(expected_batch));
                },
                DimSpec::Fixed(_) | DimSpec::Conflicting => {},
            }
        }

        let batch = self.encode_batch(texts)?;
        let (embeddings, hidden_dim) = self.run_encoded_batch(texts.len(), &batch)?;
        self.cached_dimension = Some(hidden_dim);

        Ok(EmbeddingOutput {
            embeddings,
            dimension: hidden_dim,
            token_counts: batch.token_counts,
            active_provider: self.active_provider(),
        })
    }

    fn embed_grouped_by_length(
        &mut self,
        texts: &[&str],
        fixed_batch: Option<usize>,
    ) -> Result<EmbeddingOutput, LlmError> {
        let trunc_params = self.truncation_params(self.config.max_length);
        let options = EncodeOptions::default()
            .without_padding()
            .with_truncation(trunc_params);

        let encodings = self
            .tokenizer
            .encode(texts, &options)
            .wait()
            .map_err(|err| LlmError::Tokenizer {
                message: format!("tokenization failed: {err}"),
            })?;
        validate_encoding_token_budget(&encodings, self.config.max_length)?;

        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (idx, encoding) in encodings.iter().enumerate() {
            let base_len = encoding.len().min(self.config.max_length);
            let seq_len = self.padded_dynamic_len(base_len)?;
            groups.entry(seq_len).or_default().push(idx);
        }

        let mut embeddings = vec![Vec::new(); texts.len()];
        let mut token_counts = vec![0usize; texts.len()];
        let mut observed_dim: Option<usize> = None;

        for (seq_len, indices) in groups {
            let group_size = indices.len();
            let run_batch_size = fixed_batch.unwrap_or(group_size);
            let total =
                checked_embedding_tensor_elements(&self.config.input_ids_name, run_batch_size, seq_len)?;
            let mut input_ids = Vec::with_capacity(total);
            let mut attention_mask = Vec::with_capacity(total);
            let mut token_type_ids = Vec::with_capacity(total);
            let mut group_counts = vec![0usize; run_batch_size];

            if let Some(expected_batch) = fixed_batch {
                // Place each group member at its exact original batch row and fill remaining
                // rows with a valid template from the same exact-length group so row-indexed
                // operations (such as per-row bias tensors) observe the caller's original row.
                let mut row_source = vec![indices[0]; expected_batch];
                for &orig_idx in &indices {
                    row_source[orig_idx] = orig_idx;
                }
                for (row, &src_idx) in row_source.iter().enumerate() {
                    group_counts[row] = self.push_padded_encoding(
                        &encodings[src_idx],
                        self.config.max_length,
                        seq_len,
                        &mut input_ids,
                        &mut attention_mask,
                        &mut token_type_ids,
                    );
                }
            } else {
                for (row, &orig_idx) in indices.iter().enumerate() {
                    group_counts[row] = self.push_padded_encoding(
                        &encodings[orig_idx],
                        self.config.max_length,
                        seq_len,
                        &mut input_ids,
                        &mut attention_mask,
                        &mut token_type_ids,
                    );
                }
            }

            let group_batch = EncodedBatch {
                input_ids,
                attention_mask,
                token_type_ids,
                seq_len,
                token_counts: group_counts,
            };
            let (mut group_vecs, group_dim) = self.run_encoded_batch(run_batch_size, &group_batch)?;
            match observed_dim {
                Some(expected) if expected != group_dim => {
                    return Err(LlmError::ShapeMismatch {
                        name: self.resolved_output_name.clone(),
                        expected: format!("hidden dimension {expected}"),
                        actual: format!("hidden dimension {group_dim}"),
                    });
                },
                None => observed_dim = Some(group_dim),
                Some(_) => {},
            }

            if fixed_batch.is_some() {
                for &orig_idx in &indices {
                    embeddings[orig_idx] = std::mem::take(&mut group_vecs[orig_idx]);
                    token_counts[orig_idx] = group_batch.token_counts[orig_idx];
                }
            } else {
                for ((&orig_idx, vec), count) in indices
                    .iter()
                    .zip(group_vecs.into_iter().take(group_size))
                    .zip(group_batch.token_counts)
                {
                    embeddings[orig_idx] = vec;
                    token_counts[orig_idx] = count;
                }
            }
        }

        let hidden_dim = observed_dim.unwrap_or(0);
        self.cached_dimension = Some(hidden_dim);

        Ok(EmbeddingOutput {
            embeddings,
            dimension: hidden_dim,
            token_counts,
            active_provider: self.active_provider(),
        })
    }

    fn run_encoded_batch(
        &mut self,
        batch_size: usize,
        batch: &EncodedBatch,
    ) -> Result<(Vec<Vec<f32>>, usize), LlmError> {
        let mut inputs = BTreeMap::new();
        inputs.insert(
            self.config.input_ids_name.clone(),
            TensorValue::new_named(
                &self.config.input_ids_name,
                vec![batch_size, batch.seq_len],
                TensorData::I64(batch.input_ids.clone()),
            )?,
        );

        if self.has_attention_mask_input {
            inputs.insert(
                self.config.attention_mask_name.clone(),
                TensorValue::new_named(
                    &self.config.attention_mask_name,
                    vec![batch_size, batch.seq_len],
                    TensorData::I64(batch.attention_mask.clone()),
                )?,
            );
        }

        if let Some(tti_name) = &self.resolved_token_type_ids_name {
            inputs.insert(
                tti_name.clone(),
                TensorValue::new_named(
                    tti_name,
                    vec![batch_size, batch.seq_len],
                    TensorData::I64(batch.token_type_ids.clone()),
                )?,
            );
        }

        let output_tensor = self
            .session
            .run_single_output(inputs, &self.resolved_output_name)?;

        let (out_shape, out_data) = output_tensor.into_parts();
        let values = extract_f32_values(&self.resolved_output_name, out_data)?;

        let mut embeddings = pool_output(
            &self.resolved_output_name,
            &out_shape,
            &values,
            batch_size,
            batch.seq_len,
            &batch.attention_mask,
            self.config.pooling,
        )?;

        let hidden_dim = embeddings.first().map_or(0, Vec::len);

        if self.config.normalize {
            for vec in &mut embeddings {
                l2_normalize_in_place(vec)?;
            }
        }

        Ok((embeddings, hidden_dim))
    }

    /// Computes a single embedding vector for `text`.
    pub fn embed_one(&mut self, text: &str) -> Result<Vec<f32>, LlmError> {
        let mut out = self.embed(&[text])?;
        out.embeddings.pop().ok_or_else(|| LlmError::InferenceFailed {
            message: "embedding batch returned no output vector".to_owned(),
        })
    }

    fn from_parts(
        session: OnnxSession,
        tokenizer: Tokenizer,
        config: EmbeddingConfig,
    ) -> Result<Self, LlmError> {
        let meta = session.metadata();

        let Some(input_ids_spec) = meta.inputs.iter().find(|s| s.name == config.input_ids_name) else {
            return Err(LlmError::InvalidInput {
                message: format!("model does not declare input '{}'", config.input_ids_name),
            });
        };

        let has_attention_mask_input = meta.inputs.iter().any(|s| s.name == config.attention_mask_name);
        if !has_attention_mask_input && config.attention_mask_name != "attention_mask" {
            return Err(LlmError::InvalidInput {
                message: format!(
                    "model does not declare attention_mask input '{}'",
                    config.attention_mask_name
                ),
            });
        }

        let resolved_token_type_ids_name = match &config.token_type_ids_name {
            Some(name) => {
                if !meta.inputs.iter().any(|s| s.name == *name) {
                    return Err(LlmError::InvalidInput {
                        message: format!("model does not declare token_type_ids input '{name}'"),
                    });
                }
                Some(name.clone())
            },
            None => meta
                .inputs
                .iter()
                .find(|s| {
                    s.name == "token_type_ids"
                        && s.name != config.input_ids_name
                        && (!has_attention_mask_input || s.name != config.attention_mask_name)
                })
                .map(|s| s.name.clone()),
        };

        validate_unique_enabled_input_names(
            &config.input_ids_name,
            has_attention_mask_input.then_some(config.attention_mask_name.as_str()),
            resolved_token_type_ids_name.as_deref(),
        )?;

        let attention_mask_spec = has_attention_mask_input
            .then(|| meta.inputs.iter().find(|s| s.name == config.attention_mask_name))
            .flatten();
        let tti_spec = resolved_token_type_ids_name
            .as_deref()
            .and_then(|name| meta.inputs.iter().find(|s| s.name == name));
        let enabled_input_specs: Vec<&TensorSpec> = [Some(input_ids_spec), attention_mask_spec, tti_spec]
            .into_iter()
            .flatten()
            .collect();
        let batch_dim_spec = resolve_fixed_dim(enabled_input_specs.iter().copied(), 0);
        let seq_len_spec = resolve_fixed_dim(enabled_input_specs.iter().copied(), 1);

        let output_spec = resolve_output_spec(&meta.outputs, config.output_name.as_deref())?;
        let resolved_output_name = output_spec.name.clone();
        let cached_dimension = output_spec
            .dimensions
            .last()
            .and_then(|d| *d)
            .and_then(|d| usize::try_from(d).ok());

        Ok(Self {
            session,
            tokenizer,
            config,
            has_attention_mask_input,
            batch_dim_spec,
            seq_len_spec,
            resolved_token_type_ids_name,
            resolved_output_name,
            cached_dimension,
        })
    }

    fn truncation_params(&self, max_length: usize) -> TruncationParams {
        self.tokenizer
            .get_truncation()
            .cloned()
            .unwrap_or_default()
            .with_max_length(max_length)
    }

    fn encode_batch(&self, texts: &[&str]) -> Result<EncodedBatch, LlmError> {
        let effective_max_length = match self.seq_len_spec {
            DimSpec::Fixed(fixed_seq) => {
                checked_embedding_tensor_elements(&self.config.input_ids_name, texts.len(), fixed_seq)?;
                self.config.max_length.min(fixed_seq)
            },
            DimSpec::Dynamic | DimSpec::Conflicting => self.config.max_length,
        };
        let trunc_params = self.truncation_params(effective_max_length);
        // Disable tokenizer-side batch padding so dynamic `BatchLongest` cannot materialize a
        // multi-gigabyte padded matrix before `checked_embedding_tensor_elements` enforces the
        // element budget; pad directly below honoring the tokenizer's configured direction/IDs.
        let options = EncodeOptions::default()
            .without_padding()
            .with_truncation(trunc_params);

        let encodings = self
            .tokenizer
            .encode(texts, &options)
            .wait()
            .map_err(|err| LlmError::Tokenizer {
                message: format!("tokenization failed: {err}"),
            })?;
        validate_encoding_token_budget(&encodings, effective_max_length)?;

        let seq_len = match self.seq_len_spec {
            DimSpec::Fixed(fixed_seq) => fixed_seq,
            DimSpec::Dynamic | DimSpec::Conflicting => {
                let base_len = encodings
                    .iter()
                    .map(|enc| enc.len().min(effective_max_length))
                    .max()
                    .unwrap_or(0);
                self.padded_dynamic_len(base_len)?
            },
        };

        let batch_size = encodings.len();
        let total = checked_embedding_tensor_elements(&self.config.input_ids_name, batch_size, seq_len)?;
        let mut input_ids = Vec::with_capacity(total);
        let mut attention_mask = Vec::with_capacity(total);
        let mut token_type_ids = Vec::with_capacity(total);
        let mut token_counts = Vec::with_capacity(batch_size);

        for encoding in &encodings {
            let non_pad = self.push_padded_encoding(
                encoding,
                effective_max_length,
                seq_len,
                &mut input_ids,
                &mut attention_mask,
                &mut token_type_ids,
            );
            token_counts.push(non_pad);
        }

        Ok(EncodedBatch {
            input_ids,
            attention_mask,
            token_type_ids,
            seq_len,
            token_counts,
        })
    }

    fn padded_dynamic_len(&self, base_len: usize) -> Result<usize, LlmError> {
        let mut len = base_len;
        if let Some(params) = self.tokenizer.get_padding() {
            if let PaddingStrategy::Fixed(fixed_pad) = params.strategy {
                len = len.max(fixed_pad);
            }
            if let Some(multiple) = params.pad_to_multiple_of
                && multiple > 0
                && len > 0
            {
                len = len
                    .checked_next_multiple_of(multiple)
                    .ok_or_else(|| LlmError::ShapeMismatch {
                        name: self.config.input_ids_name.clone(),
                        expected: format!("padded sequence length <= {MAX_EMBEDDING_TENSOR_ELEMENTS}"),
                        actual: format!("len={len}, pad_to_multiple_of={multiple}"),
                    })?;
            }
        }
        Ok(len)
    }

    fn push_padded_encoding(
        &self,
        encoding: &tokenizers::Encoding,
        max_tokens: usize,
        seq_len: usize,
        input_ids: &mut Vec<i64>,
        attention_mask: &mut Vec<i64>,
        token_type_ids: &mut Vec<i64>,
    ) -> usize {
        let pad_params = self.tokenizer.get_padding();
        let pad_direction = pad_params.map_or(PaddingDirection::Right, |p| p.direction);
        let pad_id = pad_params.map_or(0, |p| p.pad_id);
        let pad_type_id = pad_params.map_or(0, |p| p.pad_type_id);

        let ids = encoding.ids();
        let raw_len = ids.len().min(max_tokens).min(seq_len);
        let pad_len = seq_len.saturating_sub(raw_len);
        let mask_slice = encoding.attention_mask();
        let type_slice = encoding.type_ids();

        if pad_direction == PaddingDirection::Left {
            for _ in 0..pad_len {
                input_ids.push(i64::from(pad_id));
                attention_mask.push(0);
                token_type_ids.push(i64::from(pad_type_id));
            }
        }

        let mut non_pad = 0usize;
        for idx in 0..raw_len {
            input_ids.push(i64::from(ids[idx]));
            let mask_val = mask_slice.map_or(1, |m| m[idx]);
            if mask_val != 0 {
                non_pad += 1;
            }
            attention_mask.push(i64::from(mask_val));
            token_type_ids.push(i64::from(type_slice.map_or(0, |t| t[idx])));
        }

        if pad_direction == PaddingDirection::Right {
            for _ in 0..pad_len {
                input_ids.push(i64::from(pad_id));
                attention_mask.push(0);
                token_type_ids.push(i64::from(pad_type_id));
            }
        }
        non_pad
    }
}

fn checked_embedding_tensor_elements(
    input_name: &str,
    batch_size: usize,
    seq_len: usize,
) -> Result<usize, LlmError> {
    let total = batch_size
        .checked_mul(seq_len)
        .filter(|&elems| {
            elems <= MAX_EMBEDDING_TENSOR_ELEMENTS && elems.checked_mul(core::mem::size_of::<i64>()).is_some()
        })
        .ok_or_else(|| LlmError::ShapeMismatch {
            name: input_name.to_owned(),
            expected: format!("batch_size * seq_len <= {MAX_EMBEDDING_TENSOR_ELEMENTS} elements"),
            actual: format!("[{batch_size}, {seq_len}]"),
        })?;
    Ok(total)
}

/// Computes cosine similarity between two equal-length non-empty embedding vectors.
///
/// Zero-norm vectors return `0.0` without producing `NaN`.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32, LlmError> {
    if a.is_empty() || b.is_empty() {
        return Err(LlmError::ShapeMismatch {
            name: "cosine_similarity".to_owned(),
            expected: "non-empty vectors of equal length".to_owned(),
            actual: format!("lengths {} and {}", a.len(), b.len()),
        });
    }
    if a.len() != b.len() {
        return Err(LlmError::ShapeMismatch {
            name: "cosine_similarity".to_owned(),
            expected: format!("length {}", a.len()),
            actual: format!("length {}", b.len()),
        });
    }

    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Err(LlmError::InvalidInput {
                message: "cosine_similarity inputs must contain only finite numbers".to_owned(),
            });
        }
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }

    if norm_a == 0.0 || norm_b == 0.0 {
        return Ok(0.0);
    }

    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return Ok(0.0);
    }
    Ok((dot / denom).clamp(-1.0, 1.0) as f32)
}

fn validate_encoding_token_budget(
    encodings: &[tokenizers::Encoding],
    effective_max_length: usize,
) -> Result<(), LlmError> {
    for encoding in encodings {
        let non_pad = match encoding.attention_mask() {
            Some(mask) => mask.iter().filter(|&&m| m != 0).count(),
            None => encoding.len(),
        };
        if non_pad > effective_max_length {
            return Err(LlmError::InvalidInput {
                message: format!(
                    "effective max_length ({effective_max_length}) is too small to fit the {non_pad} non-padding tokens produced by the tokenizer"
                ),
            });
        }
    }
    Ok(())
}

fn resolve_fixed_dim<'a>(specs: impl IntoIterator<Item = &'a TensorSpec>, axis: usize) -> DimSpec {
    let mut resolved = DimSpec::Dynamic;
    for spec in specs {
        if let Some(dim) = spec_fixed_dim(spec, axis) {
            resolved = match resolved {
                DimSpec::Dynamic => DimSpec::Fixed(dim),
                DimSpec::Fixed(prev) if prev == dim => DimSpec::Fixed(dim),
                DimSpec::Fixed(_) | DimSpec::Conflicting => DimSpec::Conflicting,
            };
        }
    }
    resolved
}

fn spec_fixed_dim(spec: &TensorSpec, axis: usize) -> Option<usize> {
    spec.dimensions
        .get(axis)
        .and_then(|d| *d)
        .and_then(|d| usize::try_from(d).ok())
        .filter(|&d| d > 0)
}

fn validate_unique_enabled_input_names(
    input_ids_name: &str,
    attention_mask_name: Option<&str>,
    token_type_ids_name: Option<&str>,
) -> Result<(), LlmError> {
    if let Some(mask_name) = attention_mask_name
        && mask_name == input_ids_name
    {
        return Err(LlmError::InvalidInput {
            message: format!("duplicate embedding input name '{mask_name}'"),
        });
    }
    if let Some(tti_name) = token_type_ids_name
        && (tti_name == input_ids_name || attention_mask_name == Some(tti_name))
    {
        return Err(LlmError::InvalidInput {
            message: format!("duplicate embedding input name '{tti_name}'"),
        });
    }
    Ok(())
}

fn session_config_from_embedding(config: &EmbeddingConfig) -> OnnxSessionConfig {
    OnnxSessionConfig {
        accelerator: config.accelerator.clone(),
        intra_op_threads: config.accelerator.num_threads,
        inter_op_threads: None,
        optimization: GraphOptimization::All,
    }
}

fn resolve_output_spec<'a>(
    outputs: &'a [TensorSpec],
    explicit: Option<&str>,
) -> Result<&'a TensorSpec, LlmError> {
    if let Some(name) = explicit {
        return outputs
            .iter()
            .find(|s| s.name == name)
            .ok_or_else(|| LlmError::InvalidInput {
                message: format!("model does not declare output '{name}'"),
            });
    }

    outputs
        .iter()
        .find(|s| s.name == "sentence_embedding")
        .or_else(|| outputs.iter().find(|s| s.name == "last_hidden_state"))
        .or_else(|| outputs.first())
        .ok_or_else(|| LlmError::ModelLoad {
            message: "embedding model has no graph outputs".to_owned(),
        })
}

fn extract_f32_values(name: &str, data: TensorData) -> Result<Vec<f32>, LlmError> {
    match data {
        TensorData::F32(v) => Ok(v),
        TensorData::F16(bits) => Ok(bits
            .into_iter()
            .map(|b| half::f16::from_bits(b).to_f32())
            .collect()),
        other => Err(LlmError::DTypeMismatch {
            name: name.to_owned(),
            expected: "f32 or f16".to_owned(),
            actual: other.dtype().to_string(),
        }),
    }
}

fn pool_output(
    output_name: &str,
    out_shape: &[usize],
    values: &[f32],
    batch_size: usize,
    seq_len: usize,
    attention_mask: &[i64],
    pooling: PoolingStrategy,
) -> Result<Vec<Vec<f32>>, LlmError> {
    match out_shape {
        [out_batch, hidden_dim] => {
            if *out_batch != batch_size {
                return Err(LlmError::ShapeMismatch {
                    name: output_name.to_owned(),
                    expected: format!("[{batch_size}, hidden]"),
                    actual: format!("{out_shape:?}"),
                });
            }
            let mut result = Vec::with_capacity(batch_size);
            for b in 0..batch_size {
                let start = b * hidden_dim;
                result.push(values[start..start + hidden_dim].to_vec());
            }
            Ok(result)
        },
        [out_batch, out_seq_len, hidden_dim] => {
            if *out_batch != batch_size || *out_seq_len != seq_len {
                return Err(LlmError::ShapeMismatch {
                    name: output_name.to_owned(),
                    expected: format!("[{batch_size}, {seq_len}, hidden]"),
                    actual: format!("{out_shape:?}"),
                });
            }
            if pooling == PoolingStrategy::None {
                return Err(LlmError::ShapeMismatch {
                    name: output_name.to_owned(),
                    expected: format!("[{batch_size}, hidden] for PoolingStrategy::None"),
                    actual: format!("{out_shape:?}"),
                });
            }
            // When `out_seq_len == 0`, ORT returned a zero-element tensor (`values.len() == 0`)
            // whose `hidden_dim` is unbounded by input size; guard `batch_size * hidden_dim` before
            // allocating zero vectors so `[1, 0, huge_hidden]` cannot OOM, without capping valid
            // non-empty outputs that ORT already materialized.
            if *out_seq_len == 0 {
                let _ = batch_size
                    .checked_mul(*hidden_dim)
                    .filter(|&elems| {
                        elems <= MAX_EMBEDDING_TENSOR_ELEMENTS
                            && elems.checked_mul(core::mem::size_of::<f32>()).is_some()
                    })
                    .ok_or_else(|| LlmError::ShapeMismatch {
                        name: output_name.to_owned(),
                        expected: format!(
                            "batch_size * hidden_dim <= {MAX_EMBEDDING_TENSOR_ELEMENTS} elements for empty token axis"
                        ),
                        actual: format!("{out_shape:?}"),
                    })?;
            }

            let mut result = Vec::with_capacity(batch_size);
            for b in 0..batch_size {
                let mut pooled = vec![0.0_f32; *hidden_dim];
                if *out_seq_len == 0 {
                    result.push(pooled);
                    continue;
                }

                let mask_base = b * seq_len;
                let row_stride = out_seq_len * hidden_dim;
                let batch_base = b * row_stride;

                match pooling {
                    PoolingStrategy::Mean => {
                        let mut weight_sum = 0.0_f64;
                        let mut accum = vec![0.0_f64; *hidden_dim];
                        for t in 0..*out_seq_len {
                            let m = if attention_mask[mask_base + t] != 0 {
                                1.0_f64
                            } else {
                                0.0_f64
                            };
                            if m > 0.0 {
                                weight_sum += m;
                                let tok_base = batch_base + t * hidden_dim;
                                for (acc, &val) in
                                    accum.iter_mut().zip(&values[tok_base..tok_base + hidden_dim])
                                {
                                    *acc += f64::from(val) * m;
                                }
                            }
                        }
                        let denom = weight_sum.max(1e-9);
                        for (dst, src) in pooled.iter_mut().zip(accum.iter()) {
                            *dst = (*src / denom) as f32;
                        }
                    },
                    PoolingStrategy::Cls => {
                        if let Some(first_idx) =
                            (0..*out_seq_len).find(|&t| attention_mask[mask_base + t] != 0)
                        {
                            let tok_base = batch_base + first_idx * hidden_dim;
                            pooled.copy_from_slice(&values[tok_base..tok_base + hidden_dim]);
                        }
                    },
                    PoolingStrategy::LastToken => {
                        if let Some(last_idx) = (0..*out_seq_len)
                            .rev()
                            .find(|&t| attention_mask[mask_base + t] != 0)
                        {
                            let tok_base = batch_base + last_idx * hidden_dim;
                            pooled.copy_from_slice(&values[tok_base..tok_base + hidden_dim]);
                        }
                    },
                    PoolingStrategy::None => unreachable!(),
                }

                result.push(pooled);
            }
            Ok(result)
        },
        _ => Err(LlmError::ShapeMismatch {
            name: output_name.to_owned(),
            expected: "rank-2 [batch, hidden] or rank-3 [batch, seq_len, hidden]".to_owned(),
            actual: format!("{out_shape:?}"),
        }),
    }
}

fn l2_normalize_in_place(vec: &mut [f32]) -> Result<(), LlmError> {
    if vec.iter().any(|v| !v.is_finite()) {
        return Err(LlmError::InferenceFailed {
            message: "embedding pooling produced non-finite values".to_owned(),
        });
    }
    let norm_sq: f64 = vec.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    let norm = norm_sq.sqrt();
    if !norm.is_finite() {
        return Err(LlmError::InferenceFailed {
            message: "embedding L2 norm overflowed to non-finite value".to_owned(),
        });
    }
    if norm > 0.0 {
        for x in vec {
            *x = (f64::from(*x) / norm) as f32;
        }
    }
    Ok(())
}
