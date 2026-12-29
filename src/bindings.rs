//! Native Shell (`nsh-core`) module, class, and DTO bindings for `"nsh-llm"`.

// `#[class]` expands `unsafe impl ::nsh_core::element::Trace`.
#![allow(unsafe_code)]

#[cfg(feature = "onnx")]
use std::collections::BTreeMap;
#[cfg(any(feature = "onnx", feature = "whisper"))]
use std::path::PathBuf;
#[cfg(any(feature = "onnx", feature = "whisper"))]
use std::sync::Arc;
#[cfg(feature = "onnx")]
use std::sync::atomic::{AtomicUsize, Ordering};

use nsh_core::prelude::*;
use nsh_llm_common::ExecutionProvider;
#[cfg(any(feature = "onnx", feature = "whisper"))]
use nsh_llm_common::{AcceleratorConfig, AcceleratorPolicy, LlmError, validate_local_path};
#[cfg(feature = "onnx")]
use nsh_onnx::{
    EmbeddingConfig, EmbeddingModel, GraphOptimization, OnnxRuntimeConfig, OnnxSessionConfig,
    PoolingStrategy, SessionMetadata, TensorDType, TensorData, TensorSpec, TensorValue, init_runtime,
};
#[cfg(feature = "whisper")]
use nsh_whisper::{AudioInput, TranscribeOptions, TranscriptionResult, WhisperConfig};
#[cfg(feature = "onnx")]
use tokio::sync::Mutex;

use crate::RuntimeCapabilities;

#[cfg(any(feature = "onnx", feature = "whisper"))]
fn authorize_local_file(sys: &System, raw_path: &str) -> Result<PathBuf, JsError> {
    validate_local_path(raw_path)?;
    validate_placeholder_anchor_offline(sys, raw_path)?;
    let real = sys.readable_file(raw_path)?;
    validate_resolved_local_path(&real)?;
    Ok(real)
}

#[cfg(any(feature = "onnx", feature = "whisper"))]
fn validate_placeholder_anchor_offline(sys: &System, raw_path: &str) -> Result<(), JsError> {
    let trimmed = raw_path.trim();
    if trimmed.starts_with("${") {
        validate_placeholder_root_offline(sys, trimmed)?;
    }
    // `nsh-core`'s `grant()` canonicalizes `granted.fs.read` and `declared.fs.read` entries
    // regardless of whether `raw_path` is absolute, relative, or placeholder-prefixed (joining
    // relative requests onto each resolved capability root rather than `plugin_dir`); reject any
    // UNC/URI capability root or unrooted root backed by a UNC `plugin_dir` lexically before
    // `sys.readable_file` touches the filesystem.
    for root in &sys.access.declared.fs.read {
        validate_capability_root_offline(sys, root)?;
    }
    if let Some(granted) = &sys.access.granted {
        for root in &granted.fs.read {
            validate_capability_root_offline(sys, root)?;
        }
    }
    Ok(())
}

#[cfg(any(feature = "onnx", feature = "whisper"))]
fn validate_placeholder_root_offline(sys: &System, path_with_placeholder: &str) -> Result<(), JsError> {
    let anchors: [(&str, Option<&std::path::Path>); 4] = [
        ("${dataDir}", sys.data_dir.as_deref()),
        ("${pluginDir}", sys.paths.plugin_dir.as_deref()),
        ("${homeDir}", sys.paths.home_dir.as_deref()),
        ("${cacheDir}", sys.paths.cache_dir.as_deref()),
    ];
    for (placeholder, anchor) in anchors {
        if path_with_placeholder.starts_with(placeholder)
            && let Some(dir) = anchor
        {
            validate_resolved_local_path(dir)?;
        }
    }
    if let Some(data_dir) = sys.data_dir.as_deref()
        && let Ok(expanded) = sys.paths.resolve_root(path_with_placeholder, data_dir)
    {
        validate_resolved_local_path(&expanded)?;
    }
    Ok(())
}

#[cfg(any(feature = "onnx", feature = "whisper"))]
fn validate_capability_root_offline(sys: &System, root: &str) -> Result<(), JsError> {
    if root.is_empty() {
        return Ok(());
    }
    let trimmed = root.trim();
    if !trimmed.is_empty() {
        validate_local_path(trimmed)?;
        if trimmed.starts_with("${") {
            validate_placeholder_root_offline(sys, trimmed)?;
        }
    }
    // `nsh-core`'s `TrustedPaths::resolve_root` does not trim capability roots, while `fs_roots`
    // expands `"/"` on Windows to local drives and `within` rejects rooted paths without touching
    // `plugin_dir`; check `plugin_dir` whenever `root` is unrooted and not placeholder-prefixed.
    if !root.starts_with("${")
        && !std::path::Path::new(root).has_root()
        && let Some(plugin_dir) = sys.paths.plugin_dir.as_deref()
    {
        validate_resolved_local_path(plugin_dir)?;
    }
    Ok(())
}

#[cfg(any(feature = "onnx", feature = "whisper"))]
fn validate_resolved_local_path(resolved: &std::path::Path) -> Result<(), JsError> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;

        if resolved.as_os_str().as_bytes().contains(&0) {
            return Err(JsError::from(LlmError::InvalidInput {
                message: "resolved path must not contain NUL bytes".to_owned(),
            }));
        }
    }
    let lossy = resolved.to_string_lossy();
    validate_local_path(lossy.as_ref())?;
    Ok(())
}

#[cfg(any(feature = "onnx", feature = "whisper"))]
fn open_regular_file(path: &std::path::Path) -> Result<std::fs::File, LlmError> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;

        // `authorize_local_file` returns a canonicalized path from `nsh-core::System::readable_file`,
        // so the final component is never legitimately a symlink; reject post-authorization symlink
        // swaps (`O_NOFOLLOW`) and avoid blocking Tokio worker threads on a swapped FIFO (`O_NONBLOCK`).
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;

        // `FILE_FLAG_OPEN_REPARSE_POINT` opens any swapped symlink/reparse point itself rather than
        // following it, allowing us to reject `!ft.is_symlink() && ft.is_file()` on the open handle.
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = open_file_mapping_dir(&options, path)?;
    let meta = file.metadata()?;
    let ft = meta.file_type();
    if ft.is_symlink() {
        return Err(LlmError::InvalidInput {
            message: format!("path '{}' resolved to a symlink", path.display()),
        });
    }
    if meta.is_dir() {
        return Err(LlmError::Io(std::io::Error::from(std::io::ErrorKind::IsADirectory)));
    }
    if !meta.is_file() {
        return Err(LlmError::InvalidInput {
            message: format!("path '{}' is not a regular file", path.display()),
        });
    }
    #[cfg(windows)]
    {
        // Minifilter reparse points such as CompactOS/WOF (`IO_REPARSE_TAG_WOF`) can hide
        // `FILE_ATTRIBUTE_REPARSE_POINT` from `GetFileInformationByHandle` even when opened with
        // `FILE_FLAG_OPEN_REPARSE_POINT`, while still bypassing filter decompression on reads.
        // Keep `file` open (pinning its NTFS file index), reopen without
        // `FILE_FLAG_OPEN_REPARSE_POINT` so filter drivers attach, and verify identical
        // `(volume_serial, file_index_high, file_index_low)` identity before returning.
        let stub_id = windows_file_identity(&file).ok_or_else(|| LlmError::InvalidInput {
            message: format!("failed to query file identity for '{}'", path.display()),
        })?;
        let mut resolved_options = std::fs::OpenOptions::new();
        resolved_options.read(true);
        let resolved = open_file_mapping_dir(&resolved_options, path)?;
        let resolved_meta = resolved.metadata()?;
        if resolved_meta.is_dir() {
            return Err(LlmError::Io(std::io::Error::from(std::io::ErrorKind::IsADirectory)));
        }
        if !resolved_meta.is_file() {
            return Err(LlmError::InvalidInput {
                message: format!("path '{}' is not a regular file", path.display()),
            });
        }
        let resolved_id = windows_file_identity(&resolved).ok_or_else(|| LlmError::InvalidInput {
            message: format!("failed to query resolved file identity for '{}'", path.display()),
        })?;
        if resolved_id != stub_id {
            return Err(LlmError::InvalidInput {
                message: format!(
                    "path '{}' changed identity or redirected through a reparse point during open",
                    path.display()
                ),
            });
        }
        Ok(resolved)
    }
    #[cfg(not(windows))]
    Ok(file)
}

#[cfg(any(feature = "onnx", feature = "whisper"))]
fn open_file_mapping_dir(
    options: &std::fs::OpenOptions,
    path: &std::path::Path,
) -> Result<std::fs::File, LlmError> {
    match options.open(path) {
        Ok(file) => Ok(file),
        Err(err) => {
            #[cfg(windows)]
            if err.kind() == std::io::ErrorKind::PermissionDenied
                && std::fs::symlink_metadata(path).is_ok_and(|meta| meta.is_dir())
            {
                return Err(LlmError::Io(std::io::Error::from(std::io::ErrorKind::IsADirectory)));
            }
            Err(LlmError::Io(err))
        },
    }
}

#[cfg(all(windows, any(feature = "onnx", feature = "whisper")))]
fn windows_file_identity(file: &std::fs::File) -> Option<(u32, u32, u32)> {
    use core::ffi::c_void;
    use std::os::windows::io::AsRawHandle as _;

    const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;

    #[repr(C)]
    struct FileTime {
        low_date_time: u32,
        high_date_time: u32,
    }

    #[repr(C)]
    struct ByHandleFileInformation {
        file_attributes: u32,
        creation_time: FileTime,
        last_access_time: FileTime,
        last_write_time: FileTime,
        volume_serial_number: u32,
        file_size_high: u32,
        file_size_low: u32,
        number_of_links: u32,
        file_index_high: u32,
        file_index_low: u32,
    }

    unsafe extern "system" {
        fn GetFileInformationByHandle(handle: *mut c_void, info: *mut ByHandleFileInformation) -> i32;
    }

    let handle = file.as_raw_handle();
    let mut info = core::mem::MaybeUninit::<ByHandleFileInformation>::zeroed();
    // SAFETY: `handle` is a live `std::fs::File` handle and `info` is properly aligned.
    let ok = unsafe { GetFileInformationByHandle(handle, info.as_mut_ptr()) };
    if ok == 0 {
        return None;
    }
    // SAFETY: `GetFileInformationByHandle` returned non-zero and initialized `info`.
    let info = unsafe { info.assume_init() };
    if (info.file_attributes & FILE_ATTRIBUTE_DIRECTORY) != 0 {
        return None;
    }
    if info.volume_serial_number == 0 && info.file_index_high == 0 && info.file_index_low == 0 {
        return None;
    }
    Some((info.volume_serial_number, info.file_index_high, info.file_index_low))
}

#[cfg(feature = "onnx")]
fn read_regular_file_bytes(path: &std::path::Path) -> Result<Vec<u8>, LlmError> {
    use std::io::Read as _;

    let mut file = open_regular_file(path)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

#[cfg(feature = "onnx")]
fn is_strictly_relative_subpath(location: &str) -> bool {
    use std::path::Component;

    let normalized = nsh_onnx::join_external_data_path(std::path::Path::new(""), location, cfg!(windows));
    let mut has_normal = false;
    for component in normalized.components() {
        match component {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {},
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    has_normal
}

#[cfg(feature = "onnx")]
fn join_placeholder_path(base: &str, tail: &str, is_windows: bool) -> String {
    let base_posix = if is_windows {
        base.trim_end_matches(['/', '\\']).replace('\\', "/")
    } else {
        base.trim_end_matches('/').to_owned()
    };
    let tail_posix = if is_windows {
        tail.trim_start_matches(['/', '\\']).replace('\\', "/")
    } else {
        tail.trim_start_matches('/').to_owned()
    };
    if tail_posix.is_empty() {
        base_posix
    } else {
        format!("{base_posix}/{tail_posix}")
    }
}

#[cfg(feature = "onnx")]
fn try_authorize_non_utf8_sibling(
    sys: &System,
    raw_model_path: &str,
    location: &str,
    candidate: &std::path::Path,
) -> Option<PathBuf> {
    if !is_strictly_relative_subpath(location) {
        return None;
    }
    let raw_parent = std::path::Path::new(raw_model_path).parent()?;
    // Keep POSIX `/` separators whenever `raw_parent` starts with an `nsh-core` placeholder anchor
    // (`${dataDir}`, `${pluginDir}`, ...), because `TrustedPaths::resolve_root` splits placeholder
    // tails on `/` even on Windows.
    let utf8_candidate_owned = if let Some(raw_parent_str) = raw_parent.to_str()
        && raw_parent_str.starts_with("${")
    {
        join_placeholder_path(raw_parent_str, location, cfg!(windows))
    } else {
        nsh_onnx::join_external_data_path(raw_parent, location, cfg!(windows))
            .to_str()?
            .to_owned()
    };
    let utf8_candidate = std::path::Path::new(&utf8_candidate_owned);
    let utf8_candidate_str = utf8_candidate_owned.as_str();

    // When `model_path` was reached through a UTF-8 symlink (either a capability root or
    // subdirectory) into a non-UTF-8 directory, authorize via the untrimmed caller parent path
    // and verify purely in memory that `valid == candidate` without issuing any un-authorized
    // filesystem lookup on `candidate`.
    if let Ok(valid) = authorize_local_file(sys, utf8_candidate_str)
        && valid == candidate
    {
        return Some(valid);
    }

    // If `utf8_candidate` is a relative path under multiple capability roots, an earlier root may
    // contain an unrelated file with the same relative name. Probe each configured root through
    // `authorize_local_file` until the canonicalized result matches `candidate` exactly.
    if !utf8_candidate.is_absolute() && !utf8_candidate_str.starts_with("${") {
        let data_dir = sys
            .data_dir
            .as_deref()
            .unwrap_or_else(|| std::path::Path::new(""));
        let roots = sys
            .access
            .declared
            .fs
            .read
            .iter()
            .chain(sys.access.granted.iter().flat_map(|g| g.fs.read.iter()));
        for root in roots {
            if let Ok(expanded_root) = sys.paths.resolve_root(root, data_dir) {
                let rooted =
                    nsh_onnx::join_external_data_path(&expanded_root, utf8_candidate_str, cfg!(windows));
                if let Some(rooted_str) = rooted.to_str()
                    && let Ok(valid) = authorize_local_file(sys, rooted_str)
                    && valid == candidate
                {
                    return Some(valid);
                }
            }
            // Keep a POSIX-separated placeholder path (`${...}/...`) so anchors whose OS path
            // contains non-UTF-8 bytes (or unpaired UTF-16 surrogates on Windows) still expand
            // inside `nsh_core::TrustedPaths::resolve_root`, which splits placeholder tails on `/`.
            let placeholder_rooted = if root.starts_with("${") {
                Some(join_placeholder_path(root, utf8_candidate_str, cfg!(windows)))
            } else if !std::path::Path::new(root).is_absolute() {
                let root_posix = if cfg!(windows) {
                    root.trim_matches(['/', '\\']).replace('\\', "/")
                } else {
                    root.trim_matches('/').to_owned()
                };
                let base = if root_posix.is_empty() || root_posix == "." {
                    "${pluginDir}".to_owned()
                } else {
                    format!("${{pluginDir}}/{root_posix}")
                };
                Some(join_placeholder_path(&base, utf8_candidate_str, cfg!(windows)))
            } else {
                None
            };
            if let Some(placeholder_str) = placeholder_rooted
                && let Ok(valid) = authorize_local_file(sys, &placeholder_str)
                && valid == candidate
            {
                return Some(valid);
            }
        }
    }

    None
}

#[cfg(feature = "onnx")]
fn authorize_onnx_external_files(
    sys: &System,
    raw_model_path: &str,
    model_path: &std::path::Path,
    locations: &[String],
) -> Result<Vec<(String, PathBuf)>, JsError> {
    if locations.is_empty() {
        return Ok(Vec::new());
    }
    let model_dir = model_path.parent().ok_or_else(|| {
        JsError::Error(
            "ONNX model file has no parent directory for resolving external tensor data".to_owned(),
        )
        .with_code("ERR_ACCESS_DENIED")
    })?;
    let mut authorized = Vec::with_capacity(locations.len());
    for location in locations {
        validate_local_path(location)?;
        let candidate = nsh_onnx::join_external_data_path(model_dir, location, cfg!(windows));
        let valid_ext = if let Some(candidate_str) = candidate.to_str() {
            authorize_local_file(sys, candidate_str)?
        } else if let Some(valid) = try_authorize_non_utf8_sibling(sys, raw_model_path, location, &candidate)
        {
            valid
        } else {
            return Err(JsError::Error(format!(
                "external tensor data path '{location}' is not valid UTF-8 and cannot be authorized"
            ))
            .with_code("ERR_ACCESS_DENIED"));
        };
        authorized.push((location.clone(), valid_ext));
    }
    Ok(authorized)
}

#[cfg(any(feature = "onnx", feature = "whisper"))]
async fn run_blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, LlmError> + Send + 'static,
) -> Result<T, JsError> {
    match blocking(work).await {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(err)) => Err(JsError::from(err)),
        Err(err) => Err(JsError::Error(format!("inference task failed: {err}"))),
    }
}

/// Host platform and compile-time accelerator capability report.
#[derive(Clone, Debug, JsObject)]
#[prop(exact, rename = "RuntimeCapabilities")]
pub struct JsRuntimeCapabilities {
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

impl From<RuntimeCapabilities> for JsRuntimeCapabilities {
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

/// Options for configuring an `OnnxSession`.
#[cfg(feature = "onnx")]
#[derive(Clone, Debug, Default, JsObject)]
#[prop(exact, rename = "OnnxOptions")]
pub struct JsOnnxOptions {
    /// Target execution provider.
    #[prop(default)]
    pub provider: ExecutionProvider,
    /// Fallback policy when the requested execution provider is unavailable.
    #[prop(default)]
    pub policy: AcceleratorPolicy,
    /// Optional backend device ordinal for multi-GPU hosts.
    #[prop(skip_none)]
    pub device_id: Option<i32>,
    /// Optional intra-op thread count.
    #[prop(skip_none)]
    pub intra_op_threads: Option<u32>,
    /// Optional inter-op thread count.
    #[prop(skip_none)]
    pub inter_op_threads: Option<u32>,
    /// Graph optimization level applied when compiling the session.
    #[prop(default)]
    pub optimization: GraphOptimization,
}

#[cfg(feature = "onnx")]
impl From<JsOnnxOptions> for OnnxSessionConfig {
    fn from(opts: JsOnnxOptions) -> Self {
        Self {
            accelerator: AcceleratorConfig {
                provider: opts.provider,
                policy: opts.policy,
                device_id: opts.device_id,
                num_threads: None,
            },
            intra_op_threads: opts.intra_op_threads,
            inter_op_threads: opts.inter_op_threads,
            optimization: opts.optimization,
        }
    }
}

/// Static shape and dtype metadata for a graph input or output tensor.
#[cfg(feature = "onnx")]
#[derive(Clone, Debug, JsObject)]
#[prop(exact, rename = "TensorSpec")]
pub struct JsTensorSpec {
    /// Tensor name in the ONNX graph.
    pub name: String,
    /// Element data type, or `null` if non-tensor or unsupported.
    #[prop(nullable)]
    pub dtype: Option<TensorDType>,
    /// Dimension sizes (`null` for symbolic or dynamic dimensions).
    pub dimensions: Vec<Option<i64>>,
    /// Whether the ONNX graph declares this input or output as optional.
    pub optional: bool,
}

#[cfg(feature = "onnx")]
impl From<&TensorSpec> for JsTensorSpec {
    fn from(spec: &TensorSpec) -> Self {
        Self {
            name: spec.name.clone(),
            dtype: spec.dtype,
            dimensions: spec.dimensions.clone(),
            optional: spec.optional,
        }
    }
}

/// Metadata describing a loaded `OnnxSession`.
#[cfg(feature = "onnx")]
#[derive(Clone, Debug, JsObject)]
#[prop(exact, rename = "OnnxMetadata")]
pub struct JsOnnxMetadata {
    /// Execution provider selected and activated for this session.
    pub active_provider: ExecutionProvider,
    /// Execution provider originally requested in options.
    pub requested_provider: ExecutionProvider,
    /// Declared model graph inputs.
    pub inputs: Vec<JsTensorSpec>,
    /// Declared model graph outputs.
    pub outputs: Vec<JsTensorSpec>,
    /// Optional model producer name from ONNX metadata.
    #[prop(nullable)]
    pub producer: Option<String>,
    /// Optional model graph name from ONNX metadata.
    #[prop(nullable)]
    pub graph_name: Option<String>,
}

#[cfg(feature = "onnx")]
impl From<&SessionMetadata> for JsOnnxMetadata {
    fn from(meta: &SessionMetadata) -> Self {
        Self {
            active_provider: meta.active_provider,
            requested_provider: meta.requested_provider,
            inputs: meta.inputs.iter().map(JsTensorSpec::from).collect(),
            outputs: meta.outputs.iter().map(JsTensorSpec::from).collect(),
            producer: meta.producer.clone(),
            graph_name: meta.graph_name.clone(),
        }
    }
}

/// Options for configuring an `EmbeddingSession`.
#[cfg(feature = "onnx")]
#[derive(Clone, Debug, JsObject)]
#[prop(exact, rename = "EmbeddingOptions")]
pub struct JsEmbeddingOptions {
    /// Target execution provider.
    #[prop(default)]
    pub provider: ExecutionProvider,
    /// Fallback policy when the requested execution provider is unavailable.
    #[prop(default)]
    pub policy: AcceleratorPolicy,
    /// Optional backend device ordinal for multi-GPU hosts.
    #[prop(skip_none)]
    pub device_id: Option<i32>,
    /// Optional thread hint forwarded to CPU or backend workers.
    #[prop(skip_none)]
    pub num_threads: Option<u32>,
    /// Pooling applied when the model outputs rank-3 token embeddings.
    #[prop(default)]
    pub pooling: PoolingStrategy,
    /// Whether to L2-normalize resulting embedding vectors.
    #[prop(default = true)]
    pub normalize: bool,
    /// Maximum token sequence length (must be `>= 1`).
    #[prop(default = 512)]
    pub max_length: usize,
    /// Input tensor name for token IDs (defaults to `"input_ids"`).
    #[prop(skip_none)]
    pub input_ids_name: Option<String>,
    /// Input tensor name for the attention mask (defaults to `"attention_mask"`).
    #[prop(skip_none)]
    pub attention_mask_name: Option<String>,
    /// Optional input tensor name for token type IDs.
    #[prop(skip_none)]
    pub token_type_ids_name: Option<String>,
    /// Optional output tensor name.
    #[prop(skip_none)]
    pub output_name: Option<String>,
}

#[cfg(feature = "onnx")]
impl Default for JsEmbeddingOptions {
    fn default() -> Self {
        Self {
            provider: ExecutionProvider::default(),
            policy: AcceleratorPolicy::default(),
            device_id: None,
            num_threads: None,
            pooling: PoolingStrategy::default(),
            normalize: true,
            max_length: 512,
            input_ids_name: None,
            attention_mask_name: None,
            token_type_ids_name: None,
            output_name: None,
        }
    }
}

#[cfg(feature = "onnx")]
impl From<JsEmbeddingOptions> for EmbeddingConfig {
    fn from(opts: JsEmbeddingOptions) -> Self {
        let mut config = Self {
            accelerator: AcceleratorConfig {
                provider: opts.provider,
                policy: opts.policy,
                device_id: opts.device_id,
                num_threads: opts.num_threads,
            },
            pooling: opts.pooling,
            normalize: opts.normalize,
            max_length: opts.max_length,
            token_type_ids_name: opts.token_type_ids_name,
            output_name: opts.output_name,
            ..Self::default()
        };
        if let Some(name) = opts.input_ids_name {
            config.input_ids_name = name;
        }
        if let Some(name) = opts.attention_mask_name {
            config.attention_mask_name = name;
        }
        config
    }
}

/// Output produced by `EmbeddingSession.embed`.
#[cfg(feature = "onnx")]
#[derive(Clone, Debug, JsObject)]
#[prop(exact, rename = "EmbeddingResult")]
pub struct JsEmbeddingResult {
    /// One embedding vector per input text.
    pub embeddings: Vec<Vec<f32>>,
    /// Hidden embedding dimension (`0` if input batch is empty and dimension is dynamic).
    pub dimension: usize,
    /// Non-padding token count per input text.
    pub token_counts: Vec<usize>,
    /// Active execution provider backing the underlying ONNX session.
    pub active_provider: ExecutionProvider,
}

/// Options for configuring a `WhisperSession`.
#[cfg(feature = "whisper")]
#[derive(Clone, Debug, Default, JsObject)]
#[prop(exact, rename = "WhisperOptions")]
pub struct JsWhisperOptions {
    /// Target execution provider.
    #[prop(default)]
    pub provider: ExecutionProvider,
    /// Fallback policy when the requested execution provider is unavailable.
    #[prop(default)]
    pub policy: AcceleratorPolicy,
    /// Optional backend device ordinal for multi-GPU hosts.
    #[prop(skip_none)]
    pub device_id: Option<i32>,
    /// Optional thread hint forwarded to CPU or backend workers.
    #[prop(skip_none)]
    pub num_threads: Option<u32>,
    /// Enable FlashAttention inside `whisper.cpp` when supported by the backend.
    #[prop(default)]
    pub flash_attention: bool,
}

#[cfg(feature = "whisper")]
impl From<JsWhisperOptions> for WhisperConfig {
    fn from(opts: JsWhisperOptions) -> Self {
        Self {
            accelerator: AcceleratorConfig {
                provider: opts.provider,
                policy: opts.policy,
                device_id: opts.device_id,
                num_threads: opts.num_threads,
            },
            flash_attention: opts.flash_attention,
        }
    }
}

/// Per-call decoding and formatting options for `WhisperSession` transcription.
#[cfg(feature = "whisper")]
#[derive(Clone, Debug, JsObject)]
#[prop(exact, rename = "TranscribeOptions")]
pub struct JsTranscribeOptions {
    /// Target language code (`null` or `"auto"` for auto-detection, or e.g. `"en"`, `"zh"`).
    #[prop(skip_none)]
    pub language: Option<String>,
    /// Translate non-English speech into English when supported by the model.
    #[prop(default)]
    pub translate: bool,
    /// Number of CPU threads to use during inference.
    #[prop(skip_none)]
    pub threads: Option<u32>,
    /// Initial sampling temperature in `0.0..=1.0`.
    #[prop(default = 0.0)]
    pub temperature: f32,
    /// Beam width when using beam search (`1..=8`; `> 1` enables beam search, otherwise greedy decoding).
    #[prop(skip_none)]
    pub beam_size: Option<u32>,
    /// Number of candidates for greedy decoding, or positive-temperature decoder width when beam
    /// search is active (`1..=8`; defaults to `beam_size` for beam search and `1` for greedy).
    #[prop(skip_none)]
    pub best_of: Option<u32>,
    /// Disable segment timestamp generation when `true`.
    #[prop(default)]
    pub no_timestamps: bool,
    /// Suppress blank outputs at the start of sampling.
    #[prop(default = true)]
    pub suppress_blank: bool,
    /// Optional initial prompt text conditioned into the decoder.
    #[prop(skip_none)]
    pub initial_prompt: Option<String>,
}

#[cfg(feature = "whisper")]
impl Default for JsTranscribeOptions {
    fn default() -> Self {
        Self {
            language: None,
            translate: false,
            threads: None,
            temperature: 0.0,
            beam_size: None,
            best_of: None,
            no_timestamps: false,
            suppress_blank: true,
            initial_prompt: None,
        }
    }
}

#[cfg(feature = "whisper")]
impl From<JsTranscribeOptions> for TranscribeOptions {
    fn from(opts: JsTranscribeOptions) -> Self {
        Self {
            language: opts.language,
            translate: opts.translate,
            threads: opts.threads,
            temperature: opts.temperature,
            beam_size: opts.beam_size,
            best_of: opts.best_of,
            no_timestamps: opts.no_timestamps,
            suppress_blank: opts.suppress_blank,
            initial_prompt: opts.initial_prompt,
        }
    }
}

/// A single timestamped transcript segment produced by `WhisperSession`.
#[cfg(feature = "whisper")]
#[derive(Clone, Debug, JsObject)]
#[prop(exact, rename = "TranscriptSegment")]
pub struct JsTranscriptSegment {
    /// Segment start time in milliseconds relative to the input audio.
    pub start_ms: i64,
    /// Segment end time in milliseconds relative to the input audio.
    pub end_ms: i64,
    /// Decoded segment text.
    pub text: String,
    /// Model-estimated probability that the segment contains no speech.
    pub no_speech_prob: f32,
}

/// Full output returned by `WhisperSession` transcription methods.
#[cfg(feature = "whisper")]
#[derive(Clone, Debug, JsObject)]
#[prop(exact, rename = "TranscriptionResult")]
pub struct JsTranscriptionResult {
    /// Concatenated transcript text across all segments.
    pub text: String,
    /// Detected or selected language code, if known.
    #[prop(nullable)]
    pub language: Option<String>,
    /// Ordered list of decoded transcript segments.
    pub segments: Vec<JsTranscriptSegment>,
    /// Duration of the unpadded input audio in milliseconds.
    pub duration_ms: u64,
    /// Execution provider active on the session that produced this result.
    pub active_provider: ExecutionProvider,
}

#[cfg(feature = "whisper")]
impl From<TranscriptionResult> for JsTranscriptionResult {
    fn from(res: TranscriptionResult) -> Self {
        Self {
            text: res.text,
            language: res.language,
            segments: res
                .segments
                .into_iter()
                .map(|seg| JsTranscriptSegment {
                    start_ms: seg.start_ms,
                    end_ms: seg.end_ms,
                    text: seg.text,
                    no_speech_prob: seg.no_speech_prob,
                })
                .collect(),
            duration_ms: res.duration_ms,
            active_provider: res.active_provider,
        }
    }
}

/// Dense tensor input/output container exchanged with `OnnxSession.run`.
#[cfg(feature = "onnx")]
#[derive(Clone, Debug, JsObject)]
#[prop(exact, rename = "TensorValue")]
pub struct JsTensorValue {
    /// Tensor element data type.
    pub dtype: TensorDType,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Numeric elements (`f32`/`f64`/`i8`/`i32`/`i64`/`u8`/`bool`/`f16`).
    ///
    /// On output, always populated for non-`i64` dtypes, and populated for `i64` outputs only when
    /// every element is exactly representable as an IEEE-754 `f64` integer (`-2^53..=2^53`).
    #[prop(skip_none)]
    pub data: Option<Vec<f64>>,
    /// Little-endian raw tensor bytes (`Uint8Array`).
    ///
    /// Accepted on input (mutually exclusive with `data`) and always populated on `i64` outputs for
    /// lossless 64-bit integer roundtripping.
    #[prop(skip_none)]
    pub bytes: Option<Vec<u8>>,
}

#[cfg(feature = "onnx")]
impl JsTensorValue {
    fn into_native(self, name: &str) -> Result<TensorValue, LlmError> {
        let data = match (self.data, self.bytes) {
            (Some(_), Some(_)) => {
                return Err(LlmError::InvalidInput {
                    message: format!("tensor '{name}' must specify either 'data' or 'bytes', not both"),
                });
            },
            (None, None) => {
                return Err(LlmError::InvalidInput {
                    message: format!("tensor '{name}' must specify either 'data' or 'bytes'"),
                });
            },
            (Some(values), None) => tensor_data_from_f64(name, self.dtype, values)?,
            (None, Some(raw)) => tensor_data_from_le_bytes(name, self.dtype, &raw)?,
        };

        TensorValue::new(self.shape, data).map_err(|err| match err {
            LlmError::ShapeMismatch {
                name: err_name,
                expected,
                actual,
            } => LlmError::ShapeMismatch {
                name: if err_name.is_empty() {
                    name.to_owned()
                } else {
                    err_name
                },
                expected,
                actual,
            },
            other => other,
        })
    }

    fn from_native(value: TensorValue) -> Self {
        const MIN_EXACT_F64_I64: i64 = -(1_i64 << 53);
        const MAX_EXACT_F64_I64: i64 = 1_i64 << 53;

        let (shape, data) = value.into_parts();
        let dtype = data.dtype();
        let (numeric, bytes) = match data {
            TensorData::F32(v) => (Some(v.into_iter().map(f64::from).collect()), None),
            TensorData::F64(v) => (Some(v), None),
            TensorData::I8(v) => (Some(v.into_iter().map(f64::from).collect()), None),
            TensorData::I32(v) => (Some(v.into_iter().map(f64::from).collect()), None),
            TensorData::I64(v) => {
                let mut raw = Vec::with_capacity(v.len().saturating_mul(8));
                let mut all_exact = true;
                for &x in &v {
                    raw.extend_from_slice(&x.to_le_bytes());
                    if !(MIN_EXACT_F64_I64..=MAX_EXACT_F64_I64).contains(&x) {
                        all_exact = false;
                    }
                }
                let numeric = all_exact.then(|| v.into_iter().map(|x| x as f64).collect());
                (numeric, Some(raw))
            },
            TensorData::U8(v) => (Some(v.into_iter().map(f64::from).collect()), None),
            TensorData::Bool(v) => (Some(v.into_iter().map(|b| if b { 1.0 } else { 0.0 }).collect()), None),
            TensorData::F16(bits) => (
                Some(
                    bits.into_iter()
                        .map(|b| f64::from(half::f16::from_bits(b).to_f32()))
                        .collect(),
                ),
                None,
            ),
        };

        Self {
            dtype,
            shape,
            data: numeric,
            bytes,
        }
    }
}

#[cfg(feature = "onnx")]
fn tensor_data_from_f64(name: &str, dtype: TensorDType, values: Vec<f64>) -> Result<TensorData, LlmError> {
    const MIN_I64_F64: f64 = -9_223_372_036_854_775_808.0;
    const MAX_I64_EXCL_F64: f64 = 9_223_372_036_854_775_808.0;

    match dtype {
        TensorDType::F32 => Ok(TensorData::F32(values.into_iter().map(|v| v as f32).collect())),
        TensorDType::F64 => Ok(TensorData::F64(values)),
        TensorDType::I8 => {
            let mut out = Vec::with_capacity(values.len());
            for v in values {
                if !is_integral_in_range(v, f64::from(i8::MIN), f64::from(i8::MAX)) {
                    return Err(invalid_int_element(name, dtype));
                }
                out.push(v as i8);
            }
            Ok(TensorData::I8(out))
        },
        TensorDType::I32 => {
            let mut out = Vec::with_capacity(values.len());
            for v in values {
                if !is_integral_in_range(v, f64::from(i32::MIN), f64::from(i32::MAX)) {
                    return Err(invalid_int_element(name, dtype));
                }
                out.push(v as i32);
            }
            Ok(TensorData::I32(out))
        },
        TensorDType::I64 => {
            let mut out = Vec::with_capacity(values.len());
            for v in values {
                if !v.is_finite() || v.fract() != 0.0 || v < MIN_I64_F64 || v >= MAX_I64_EXCL_F64 {
                    return Err(invalid_int_element(name, dtype));
                }
                out.push(v as i64);
            }
            Ok(TensorData::I64(out))
        },
        TensorDType::U8 => {
            let mut out = Vec::with_capacity(values.len());
            for v in values {
                if !is_integral_in_range(v, 0.0, f64::from(u8::MAX)) {
                    return Err(invalid_int_element(name, dtype));
                }
                out.push(v as u8);
            }
            Ok(TensorData::U8(out))
        },
        TensorDType::Bool => {
            let mut out = Vec::with_capacity(values.len());
            for v in values {
                if v == 0.0 {
                    out.push(false);
                } else if v == 1.0 {
                    out.push(true);
                } else {
                    return Err(LlmError::InvalidInput {
                        message: format!("tensor '{name}' bool data elements must be 0 or 1"),
                    });
                }
            }
            Ok(TensorData::Bool(out))
        },
        TensorDType::F16 => Ok(TensorData::F16(
            values
                .into_iter()
                .map(|v| half::f16::from_f64(v).to_bits())
                .collect(),
        )),
    }
}

#[cfg(feature = "onnx")]
fn is_integral_in_range(v: f64, min: f64, max: f64) -> bool {
    v.is_finite() && v.fract() == 0.0 && v >= min && v <= max
}

#[cfg(feature = "onnx")]
fn invalid_int_element(name: &str, dtype: TensorDType) -> LlmError {
    LlmError::InvalidInput {
        message: format!("tensor '{name}' contains non-integral or out-of-range element for '{dtype}'"),
    }
}

#[cfg(feature = "onnx")]
fn tensor_data_from_le_bytes(name: &str, dtype: TensorDType, raw: &[u8]) -> Result<TensorData, LlmError> {
    let elem_size = match dtype {
        TensorDType::I8 | TensorDType::U8 | TensorDType::Bool => 1,
        TensorDType::F16 => 2,
        TensorDType::F32 | TensorDType::I32 => 4,
        TensorDType::F64 | TensorDType::I64 => 8,
    };

    if !raw.len().is_multiple_of(elem_size) {
        return Err(LlmError::InvalidInput {
            message: format!(
                "tensor '{name}' byte length {} is not a multiple of '{dtype}' element size ({elem_size})",
                raw.len()
            ),
        });
    }

    Ok(match dtype {
        TensorDType::F32 => TensorData::F32(
            raw.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
        ),
        TensorDType::F64 => TensorData::F64(
            raw.as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(f64::from_le_bytes)
                .collect(),
        ),
        TensorDType::I8 => TensorData::I8(raw.iter().map(|&b| b as i8).collect()),
        TensorDType::I32 => TensorData::I32(
            raw.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(i32::from_le_bytes)
                .collect(),
        ),
        TensorDType::I64 => TensorData::I64(
            raw.as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(i64::from_le_bytes)
                .collect(),
        ),
        TensorDType::U8 => TensorData::U8(raw.to_vec()),
        TensorDType::Bool => TensorData::Bool(raw.iter().map(|&b| b != 0).collect()),
        TensorDType::F16 => TensorData::F16(
            raw.as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(u16::from_le_bytes)
                .collect(),
        ),
    })
}

/// Offline runtime inspection, initialization, and vector similarity helpers.
#[module]
pub struct LlmRuntime;

#[module]
impl LlmRuntime {
    /// Returns host platform and compile-time accelerator capabilities.
    pub fn capabilities() -> JsRuntimeCapabilities {
        RuntimeCapabilities::detect().into()
    }

    /// Initializes the process-wide ONNX Runtime dynamic library using host-configured discovery
    /// (`ORT_DYLIB_PATH`, executable-relative library, or system default lookup).
    ///
    /// Passing an explicit `libraryPath` from JS is rejected with `ERR_ACCESS_DENIED` to prevent
    /// untrusted JS code from loading arbitrary native shared libraries.
    #[cfg(feature = "onnx")]
    pub fn init_onnx_runtime(library_path: Option<String>) -> Result<Later<()>, JsError> {
        if library_path.is_some() {
            return Err(JsError::Error(
                "loading an arbitrary ONNX Runtime shared library path from JS is disallowed; omit libraryPath to use the host-configured runtime"
                    .to_owned(),
            )
            .with_code("ERR_ACCESS_DENIED"));
        }
        Ok(Later::new(async move {
            run_blocking(move || {
                let config = OnnxRuntimeConfig {
                    library_path: None,
                    allow_env_override: true,
                };
                init_runtime(&config).map(|_| ())
            })
            .await
        }))
    }

    /// Computes cosine similarity between two equal-length non-empty embedding vectors.
    #[cfg(feature = "onnx")]
    pub fn cosine_similarity(a: Vec<f32>, b: Vec<f32>) -> Result<f32, JsError> {
        nsh_onnx::cosine_similarity(&a, &b).map_err(JsError::from)
    }
}

/// Offline ONNX Runtime inference session.
#[cfg(feature = "onnx")]
#[class]
pub struct OnnxSession {
    session: Arc<Mutex<nsh_onnx::OnnxSession>>,
    metadata: JsOnnxMetadata,
}

#[cfg(feature = "onnx")]
#[class]
impl OnnxSession {
    /// Loads an ONNX model from a sandbox-authorized local file path, authorizing any referenced
    /// external tensor data files against `capabilities.fs.read` before handing buffers to ORT.
    pub fn load_file(
        sys: System,
        path: String,
        options: Option<JsOnnxOptions>,
    ) -> Result<Later<Self>, JsError> {
        let valid_path = authorize_local_file(&sys, &path)?;
        let config = options.map(OnnxSessionConfig::from).unwrap_or_default();
        Ok(Later::new::<JsError>(async move {
            let model_path_for_read = valid_path.clone();
            let (model_bytes, scan) = run_blocking(move || {
                let bytes = read_regular_file_bytes(&model_path_for_read)?;
                if bytes.is_empty() {
                    return Err(LlmError::ModelLoad {
                        message: "ONNX model file must not be empty".to_owned(),
                    });
                }
                let scan = nsh_onnx::external_data::scan_external_data_bytes(&bytes)?;
                Ok((bytes, scan))
            })
            .await?;

            let all_locations = scan.all_locations();
            let authorized_externals =
                authorize_onnx_external_files(&sys, &path, &valid_path, &all_locations)?;
            if !scan.subgraph.is_empty() {
                return Err(JsError::from(LlmError::ModelLoad {
                    message: format!(
                        "in-memory external tensor data registration does not support non-dense external initializers (subgraphs, node attributes, or sparse_initializer): ({})",
                        scan.subgraph.join(", ")
                    ),
                }));
            }

            let session = run_blocking(move || {
                let mut external_buffers = Vec::with_capacity(authorized_externals.len());
                for (location, ext_path) in authorized_externals {
                    let ext_bytes = read_regular_file_bytes(&ext_path)?;
                    external_buffers.push((location, Arc::<[u8]>::from(ext_bytes)));
                }
                nsh_onnx::OnnxSession::load_authorized_file_bytes(&model_bytes, &external_buffers, config)
            })
            .await?;
            let metadata = JsOnnxMetadata::from(session.metadata());
            Ok(Self {
                session: Arc::new(Mutex::new(session)),
                metadata,
            })
        }))
    }

    /// Loads an ONNX model directly from in-memory protobuf bytes.
    pub fn load_bytes(bytes: Vec<u8>, options: Option<JsOnnxOptions>) -> Result<Later<Self>, JsError> {
        let config = options.map(OnnxSessionConfig::from).unwrap_or_default();
        Ok(Later::new::<JsError>(async move {
            let session = run_blocking(move || nsh_onnx::OnnxSession::load_bytes(&bytes, config)).await?;
            let metadata = JsOnnxMetadata::from(session.metadata());
            Ok(Self {
                session: Arc::new(Mutex::new(session)),
                metadata,
            })
        }))
    }

    /// Execution provider selected and active on this session.
    #[getter]
    pub fn active_provider(&self) -> ExecutionProvider {
        self.metadata.active_provider
    }

    /// Returns static input/output specs and active execution provider metadata.
    pub fn metadata(&self) -> JsOnnxMetadata {
        self.metadata.clone()
    }

    /// Runs synchronous ONNX inference on the supplied named input tensors off the JS thread.
    pub fn run(
        &self,
        inputs: BTreeMap<String, JsTensorValue>,
    ) -> Result<Later<BTreeMap<String, JsTensorValue>>, JsError> {
        let mut native_inputs = BTreeMap::new();
        for (name, tensor) in inputs {
            let converted = tensor.into_native(&name).map_err(JsError::from)?;
            native_inputs.insert(name, converted);
        }

        let session = Arc::clone(&self.session);
        Ok(Later::new::<JsError>(async move {
            let guard = session.lock_owned().await;
            let outputs = run_blocking(move || {
                let mut locked = guard;
                locked.run(native_inputs)
            })
            .await?;

            let mut js_outputs = BTreeMap::new();
            for (name, value) in outputs {
                js_outputs.insert(name, JsTensorValue::from_native(value));
            }
            Ok(js_outputs)
        }))
    }
}

/// Sentinel value for [`EmbeddingSession::cached_dim`] indicating no dimension has been
/// observed yet (distinguishing unknown `None` from an observed zero-dimensional output `Some(0)`).
#[cfg(feature = "onnx")]
const UNKNOWN_EMBEDDING_DIMENSION: usize = usize::MAX;

/// Offline local text embedding pipeline combining `tokenizers` and `OnnxSession`.
#[cfg(feature = "onnx")]
#[class]
pub struct EmbeddingSession {
    model: Arc<Mutex<EmbeddingModel>>,
    active_provider: ExecutionProvider,
    cached_dim: Arc<AtomicUsize>,
}

#[cfg(feature = "onnx")]
#[class]
impl EmbeddingSession {
    /// Loads an ONNX embedding model and local `tokenizer.json` from sandbox-authorized file paths,
    /// authorizing any referenced ONNX external tensor data files against `capabilities.fs.read`.
    pub fn load_files(
        sys: System,
        model_path: String,
        tokenizer_path: String,
        options: Option<JsEmbeddingOptions>,
    ) -> Result<Later<Self>, JsError> {
        let valid_model = authorize_local_file(&sys, &model_path)?;
        let valid_tokenizer = authorize_local_file(&sys, &tokenizer_path)?;
        let config = options.map(EmbeddingConfig::from).unwrap_or_default();
        Ok(Later::new::<JsError>(async move {
            let model_path_for_read = valid_model.clone();
            let (model_bytes, scan) = run_blocking(move || {
                let model_bytes = read_regular_file_bytes(&model_path_for_read)?;
                if model_bytes.is_empty() {
                    return Err(LlmError::ModelLoad {
                        message: "ONNX model file must not be empty".to_owned(),
                    });
                }
                let scan = nsh_onnx::external_data::scan_external_data_bytes(&model_bytes)?;
                Ok((model_bytes, scan))
            })
            .await?;

            let all_locations = scan.all_locations();
            let authorized_externals =
                authorize_onnx_external_files(&sys, &model_path, &valid_model, &all_locations)?;
            if !scan.subgraph.is_empty() {
                return Err(JsError::from(LlmError::ModelLoad {
                    message: format!(
                        "in-memory external tensor data registration does not support non-dense external initializers (subgraphs, node attributes, or sparse_initializer): ({})",
                        scan.subgraph.join(", ")
                    ),
                }));
            }

            let model = run_blocking(move || {
                let tokenizer_bytes = read_regular_file_bytes(&valid_tokenizer)?;
                let mut external_buffers = Vec::with_capacity(authorized_externals.len());
                for (location, ext_path) in authorized_externals {
                    let ext_bytes = read_regular_file_bytes(&ext_path)?;
                    external_buffers.push((location, Arc::<[u8]>::from(ext_bytes)));
                }
                EmbeddingModel::load_authorized_file_bytes(
                    &model_bytes,
                    &external_buffers,
                    &tokenizer_bytes,
                    config,
                )
            })
            .await?;
            let active_provider = model.active_provider();
            let cached_dim =
                Arc::new(AtomicUsize::new(model.dimension().unwrap_or(UNKNOWN_EMBEDDING_DIMENSION)));
            Ok(Self {
                model: Arc::new(Mutex::new(model)),
                active_provider,
                cached_dim,
            })
        }))
    }

    /// Loads an ONNX embedding model and `tokenizer.json` directly from in-memory bytes.
    pub fn load_bytes(
        model_bytes: Vec<u8>,
        tokenizer_bytes: Vec<u8>,
        options: Option<JsEmbeddingOptions>,
    ) -> Result<Later<Self>, JsError> {
        let config = options.map(EmbeddingConfig::from).unwrap_or_default();
        Ok(Later::new::<JsError>(async move {
            let model =
                run_blocking(move || EmbeddingModel::load_bytes(&model_bytes, &tokenizer_bytes, config))
                    .await?;
            let active_provider = model.active_provider();
            let cached_dim =
                Arc::new(AtomicUsize::new(model.dimension().unwrap_or(UNKNOWN_EMBEDDING_DIMENSION)));
            Ok(Self {
                model: Arc::new(Mutex::new(model)),
                active_provider,
                cached_dim,
            })
        }))
    }

    /// Execution provider selected and active on this embedding session.
    #[getter]
    pub fn active_provider(&self) -> ExecutionProvider {
        self.active_provider
    }

    /// Known or runtime-observed embedding dimension, or `null` before first inference when dynamic.
    #[getter]
    pub fn dimension(&self) -> Option<usize> {
        let dim = self.cached_dim.load(Ordering::Acquire);
        if dim == UNKNOWN_EMBEDDING_DIMENSION {
            None
        } else {
            Some(dim)
        }
    }

    /// Computes embeddings for a batch of input texts off the JS thread.
    pub fn embed(&self, texts: Vec<String>) -> Result<Later<JsEmbeddingResult>, JsError> {
        let model = Arc::clone(&self.model);
        let cached_dim = Arc::clone(&self.cached_dim);
        Ok(Later::new::<JsError>(async move {
            let guard = model.lock_owned().await;
            let output = run_blocking(move || {
                let mut locked = guard;
                let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
                let output = locked.embed(&refs)?;
                // Publish observed dimension (including `0`) while holding the model mutex so
                // concurrent calls update `dimension` in exact model execution order.
                if let Some(dim) = locked.dimension() {
                    cached_dim.store(dim, Ordering::Release);
                }
                Ok::<_, LlmError>(output)
            })
            .await?;

            Ok(JsEmbeddingResult {
                embeddings: output.embeddings,
                dimension: output.dimension,
                token_counts: output.token_counts,
                active_provider: output.active_provider,
            })
        }))
    }

    /// Computes a single embedding vector for `text` off the JS thread.
    pub fn embed_one(&self, text: String) -> Result<Later<Vec<f32>>, JsError> {
        let model = Arc::clone(&self.model);
        let cached_dim = Arc::clone(&self.cached_dim);
        Ok(Later::new::<JsError>(async move {
            let guard = model.lock_owned().await;
            let vector = run_blocking(move || {
                let mut locked = guard;
                let vector = locked.embed_one(&text)?;
                if let Some(dim) = locked.dimension() {
                    cached_dim.store(dim, Ordering::Release);
                }
                Ok::<_, LlmError>(vector)
            })
            .await?;

            Ok(vector)
        }))
    }
}

/// Offline Whisper speech transcription session.
#[cfg(feature = "whisper")]
#[class]
pub struct WhisperSession {
    session: Arc<nsh_whisper::WhisperSession>,
    active_provider: ExecutionProvider,
    is_multilingual: bool,
}

#[cfg(feature = "whisper")]
#[class]
impl WhisperSession {
    /// Loads a GGML Whisper model from a sandbox-authorized local file path.
    pub fn load_file(
        sys: System,
        path: String,
        options: Option<JsWhisperOptions>,
    ) -> Result<Later<Self>, JsError> {
        let valid_path = authorize_local_file(&sys, &path)?;
        let config = options.map(WhisperConfig::from).unwrap_or_default();
        Ok(Later::new::<JsError>(async move {
            let session = run_blocking(move || {
                let file = open_regular_file(&valid_path)?;
                nsh_whisper::WhisperSession::load_open_file(file, config)
            })
            .await?;
            let active_provider = session.active_provider();
            let is_multilingual = session.is_multilingual();
            Ok(Self {
                session: Arc::new(session),
                active_provider,
                is_multilingual,
            })
        }))
    }

    /// Loads a GGML Whisper model directly from in-memory bytes.
    pub fn load_bytes(bytes: Vec<u8>, options: Option<JsWhisperOptions>) -> Result<Later<Self>, JsError> {
        let config = options.map(WhisperConfig::from).unwrap_or_default();
        Ok(Later::new::<JsError>(async move {
            let session =
                run_blocking(move || nsh_whisper::WhisperSession::load_bytes(&bytes, config)).await?;
            let active_provider = session.active_provider();
            let is_multilingual = session.is_multilingual();
            Ok(Self {
                session: Arc::new(session),
                active_provider,
                is_multilingual,
            })
        }))
    }

    /// Execution provider selected and active on this Whisper session.
    #[getter]
    pub fn active_provider(&self) -> ExecutionProvider {
        self.active_provider
    }

    /// Whether the loaded Whisper model supports multiple languages.
    #[getter]
    pub fn is_multilingual(&self) -> bool {
        self.is_multilingual
    }

    /// Transcribes a local audio file (`WAV`, `FLAC`, `OGG/Vorbis`) authorized by `capabilities.fs.read`.
    pub fn transcribe_file(
        &self,
        sys: System,
        audio_path: String,
        options: Option<JsTranscribeOptions>,
    ) -> Result<Later<JsTranscriptionResult>, JsError> {
        let valid_audio = authorize_local_file(&sys, &audio_path)?;
        let session = Arc::clone(&self.session);
        let opts = options.map(TranscribeOptions::from).unwrap_or_default();
        Ok(Later::new::<JsError>(async move {
            let result = run_blocking(move || {
                let file = open_regular_file(&valid_audio)?;
                let hint = valid_audio.extension().and_then(|ext| ext.to_str());
                session.transcribe_open_file(file, hint, &opts)
            })
            .await?;
            Ok(JsTranscriptionResult::from(result))
        }))
    }

    /// Transcribes in-memory encoded audio bytes (`WAV`, `FLAC`, `OGG/Vorbis`) off the JS thread.
    pub fn transcribe_bytes(
        &self,
        audio_bytes: Vec<u8>,
        options: Option<JsTranscribeOptions>,
    ) -> Result<Later<JsTranscriptionResult>, JsError> {
        let session = Arc::clone(&self.session);
        let opts = options.map(TranscribeOptions::from).unwrap_or_default();
        Ok(Later::new::<JsError>(async move {
            let result = run_blocking(move || {
                session.transcribe(
                    AudioInput::EncodedBytes {
                        bytes: &audio_bytes,
                        hint: None,
                    },
                    &opts,
                )
            })
            .await?;
            Ok(JsTranscriptionResult::from(result))
        }))
    }

    /// Transcribes raw interleaved 32-bit float PCM samples off the JS thread.
    pub fn transcribe_pcm(
        &self,
        samples: Vec<f32>,
        sample_rate: u32,
        channels: u16,
        options: Option<JsTranscribeOptions>,
    ) -> Result<Later<JsTranscriptionResult>, JsError> {
        let session = Arc::clone(&self.session);
        let opts = options.map(TranscribeOptions::from).unwrap_or_default();
        Ok(Later::new::<JsError>(async move {
            let result = run_blocking(move || {
                session.transcribe(
                    AudioInput::PcmF32 {
                        samples: &samples,
                        sample_rate,
                        channels,
                    },
                    &opts,
                )
            })
            .await?;
            Ok(JsTranscriptionResult::from(result))
        }))
    }
}

#[cfg(test)]
mod tests {
    #[cfg(any(feature = "onnx", feature = "whisper"))]
    use std::path::{Path, PathBuf};

    #[cfg(any(feature = "onnx", feature = "whisper"))]
    use nsh_core::prelude::System;

    #[cfg(any(feature = "onnx", feature = "whisper"))]
    use super::{authorize_local_file, validate_resolved_local_path};

    #[cfg(any(feature = "onnx", feature = "whisper"))]
    #[test]
    fn authorize_local_file_rejects_unc_placeholder_anchors_before_filesystem_access() {
        for unc_root in [
            r"\\fileserver\share\app",
            r"\\?\UNC\fileserver\share\app",
            r"\\?\GLOBALROOT\DosDevices\UNC\fileserver\share\app",
        ] {
            let mut sys = System::default();
            sys.data_dir = Some(PathBuf::from(unc_root));
            sys.paths.plugin_dir = Some(PathBuf::from(unc_root));

            let err_data = authorize_local_file(&sys, "${dataDir}/models/add.onnx")
                .expect_err("UNC ${dataDir} must be rejected lexically");
            assert_eq!(err_data.code(), Some("ERR_LLM_OFFLINE_ONLY"));

            let err_plugin = authorize_local_file(&sys, "${pluginDir}/models/add.onnx")
                .expect_err("UNC ${pluginDir} must be rejected lexically");
            assert_eq!(err_plugin.code(), Some("ERR_LLM_OFFLINE_ONLY"));

            let err_rel = authorize_local_file(&sys, "models/add.onnx").expect_err(
                "relative path without declared read roots must be denied without touching plugin_dir",
            );
            assert_eq!(err_rel.code(), Some("ERR_ACCESS_DENIED"));

            // Local plugin_dir + UNC data_dir declared in `capabilities.fs.read`: relative paths
            // resolve against declared read roots in `nsh-core` and must be rejected lexically.
            let mut mixed_sys = System::default();
            mixed_sys.data_dir = Some(PathBuf::from(unc_root));
            mixed_sys.paths.plugin_dir = Some(PathBuf::from(r"C:\local\app"));
            mixed_sys.access = std::sync::Arc::new(nsh_core::access::Access {
                declared: {
                    let mut caps = nsh_core::access::Capabilities::default();
                    caps.fs.read = vec!["${dataDir}/models".to_owned()];
                    caps
                },
                granted: None,
            });
            let err_declared_placeholder = authorize_local_file(&mixed_sys, "add.onnx")
                .expect_err("relative path with UNC ${dataDir} read root must be rejected lexically");
            assert_eq!(err_declared_placeholder.code(), Some("ERR_LLM_OFFLINE_ONLY"));

            // Local plugin_dir + literal UNC path declared in `capabilities.fs.read`:
            // relative, placeholder, whitespace-padded placeholder, and absolute requests must all
            // reject lexically before `nsh-core` canonicalizes any UNC read root.
            let mut literal_unc_sys = System::default();
            literal_unc_sys.data_dir = Some(PathBuf::from(r"C:\local\app"));
            literal_unc_sys.paths.plugin_dir = Some(PathBuf::from(r"C:\local\app"));
            literal_unc_sys.access = std::sync::Arc::new(nsh_core::access::Access {
                declared: {
                    let mut caps = nsh_core::access::Capabilities::default();
                    caps.fs.read = vec![format!(r"{unc_root}\models")];
                    caps
                },
                granted: None,
            });
            for req in [
                "add.onnx",
                "${dataDir}/models/add.onnx",
                "  ${dataDir}/models/add.onnx",
                "${pluginDir}/models/add.onnx",
                r"C:\local\app\models\add.onnx",
            ] {
                let err = authorize_local_file(&literal_unc_sys, req)
                    .expect_err(&format!("request '{req}' with literal UNC read root must fail lexically"));
                assert_eq!(err.code(), Some("ERR_LLM_OFFLINE_ONLY"));
            }

            // Local data_dir/plugin_dir + UNC `granted.fs.read` or relative root with UNC `plugin_dir`.
            let mut granted_unc_sys = System::default();
            granted_unc_sys.data_dir = Some(PathBuf::from(r"C:\local\app"));
            granted_unc_sys.paths.plugin_dir = Some(PathBuf::from(r"C:\local\app"));
            granted_unc_sys.paths.home_dir = Some(PathBuf::from(unc_root));
            granted_unc_sys.access = std::sync::Arc::new(nsh_core::access::Access {
                declared: nsh_core::access::Capabilities::default(),
                granted: Some({
                    let mut caps = nsh_core::access::Capabilities::default();
                    caps.fs.read = vec!["${homeDir}/models".to_owned()];
                    caps
                }),
            });
            let err_granted = authorize_local_file(&granted_unc_sys, r"C:\local\app\models\add.onnx")
                .expect_err("UNC granted.fs.read must fail lexically even for absolute local path");
            assert_eq!(err_granted.code(), Some("ERR_LLM_OFFLINE_ONLY"));

            let mut rel_root_unc_sys = System::default();
            rel_root_unc_sys.data_dir = Some(PathBuf::from(r"C:\local\app"));
            rel_root_unc_sys.paths.plugin_dir = Some(PathBuf::from(unc_root));
            rel_root_unc_sys.access = std::sync::Arc::new(nsh_core::access::Access {
                declared: {
                    let mut caps = nsh_core::access::Capabilities::default();
                    caps.fs.read = vec!["models".to_owned()];
                    caps
                },
                granted: None,
            });
            let err_rel_root = authorize_local_file(&rel_root_unc_sys, "${dataDir}/models/add.onnx")
                .expect_err("relative declared root with UNC plugin_dir must fail lexically");
            assert_eq!(err_rel_root.code(), Some("ERR_LLM_OFFLINE_ONLY"));

            // Whitespace-only or leading-whitespace capability roots are treated by `nsh-core` as
            // relative to `plugin_dir` and must also reject UNC `plugin_dir` lexically.
            for ws_root in [
                "   ",
                " /local/models",
                "  ${dataDir}/models",
                "C:models",
                r" C:\local\models",
                r" \\?\C:\local\models",
            ] {
                let mut ws_declared_sys = System::default();
                ws_declared_sys.data_dir = Some(PathBuf::from(r"C:\local\app"));
                ws_declared_sys.paths.plugin_dir = Some(PathBuf::from(unc_root));
                ws_declared_sys.access = std::sync::Arc::new(nsh_core::access::Access {
                    declared: {
                        let mut caps = nsh_core::access::Capabilities::default();
                        caps.fs.read = vec![ws_root.to_owned()];
                        caps
                    },
                    granted: None,
                });
                let err_ws_decl = authorize_local_file(&ws_declared_sys, "${dataDir}/models/add.onnx")
                    .expect_err(&format!(
                        "whitespace declared root '{ws_root}' with UNC plugin_dir must fail"
                    ));
                assert_eq!(err_ws_decl.code(), Some("ERR_LLM_OFFLINE_ONLY"));

                let mut ws_granted_sys = System::default();
                ws_granted_sys.data_dir = Some(PathBuf::from(r"C:\local\app"));
                ws_granted_sys.paths.plugin_dir = Some(PathBuf::from(unc_root));
                ws_granted_sys.access = std::sync::Arc::new(nsh_core::access::Access {
                    declared: nsh_core::access::Capabilities::default(),
                    granted: Some({
                        let mut caps = nsh_core::access::Capabilities::default();
                        caps.fs.read = vec![ws_root.to_owned()];
                        caps
                    }),
                });
                let err_ws_grant = authorize_local_file(&ws_granted_sys, "${dataDir}/models/add.onnx")
                    .expect_err(&format!(
                        "whitespace granted root '{ws_root}' with UNC plugin_dir must fail"
                    ));
                assert_eq!(err_ws_grant.code(), Some("ERR_LLM_OFFLINE_ONLY"));
            }
        }

        // Control: genuine local absolute/placeholder read roots (including `"/"` which `nsh-core`
        // expands to local drives on Windows) succeed for both absolute and relative requests even
        // when `plugin_dir` is an unrelated UNC path.
        let local_tmp = tempfile::tempdir().expect("create local tempdir");
        let local_model = local_tmp.path().join("add.onnx");
        std::fs::write(&local_model, b"ok").expect("write dummy local file");
        for read_root in [
            local_tmp.path().to_string_lossy().into_owned(),
            "${dataDir}".to_owned(),
            "/".to_owned(),
        ] {
            let mut local_abs_sys = System::default();
            local_abs_sys.data_dir = Some(local_tmp.path().to_path_buf());
            local_abs_sys.paths.plugin_dir = Some(PathBuf::from(r"\\fileserver\share\app"));
            local_abs_sys.access = std::sync::Arc::new(nsh_core::access::Access {
                declared: {
                    let mut caps = nsh_core::access::Capabilities::default();
                    caps.fs.read = vec![read_root.clone()];
                    caps
                },
                granted: None,
            });
            let authorized = authorize_local_file(&local_abs_sys, &local_model.to_string_lossy())
                .unwrap_or_else(|e| {
                    panic!("local rooted read root '{read_root}' must not be false-rejected: {e:?}")
                });
            assert!(authorized.is_file());

            if read_root != "/" {
                let authorized_rel = authorize_local_file(&local_abs_sys, "add.onnx").unwrap_or_else(|e| {
                    panic!(
                        "relative request under local read root '{read_root}' must not be false-rejected by unrelated UNC plugin_dir: {e:?}"
                    )
                });
                assert!(authorized_rel.is_file());
            }

            let mut local_granted_sys = System::default();
            local_granted_sys.data_dir = Some(local_tmp.path().to_path_buf());
            local_granted_sys.paths.plugin_dir = Some(PathBuf::from(r"\\fileserver\share\app"));
            local_granted_sys.access = std::sync::Arc::new(nsh_core::access::Access {
                declared: {
                    let mut caps = nsh_core::access::Capabilities::default();
                    caps.fs.read = vec![read_root.clone()];
                    caps
                },
                granted: Some({
                    let mut caps = nsh_core::access::Capabilities::default();
                    caps.fs.read = vec![read_root.clone()];
                    caps
                }),
            });
            let authorized_granted = authorize_local_file(&local_granted_sys, &local_model.to_string_lossy())
                .unwrap_or_else(|e| {
                    panic!("local rooted granted read root '{read_root}' must not be false-rejected: {e:?}")
                });
            assert!(authorized_granted.is_file());
        }

        assert!(validate_resolved_local_path(Path::new(r"\\?\C:\app\models\add.onnx")).is_ok());
        assert!(validate_resolved_local_path(Path::new("/tmp/app/models/add.onnx")).is_ok());
    }

    #[cfg(all(feature = "onnx", target_os = "linux"))]
    #[test]
    fn authorize_onnx_external_files_supports_utf8_symlink_to_non_utf8_parent_dir() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt as _;
        use std::os::unix::fs::symlink;

        use super::authorize_onnx_external_files;

        let tmp = tempfile::tempdir().expect("create tempdir");
        let non_utf8_dir = tmp.path().join(OsStr::from_bytes(b"dir_\xff_models"));
        std::fs::create_dir(&non_utf8_dir).expect("create non-utf8 dir");
        let sub_dir = non_utf8_dir.join("sub");
        std::fs::create_dir(&sub_dir).expect("create nested sub dir");
        let model_file = non_utf8_dir.join("model.onnx");
        let weights_file = non_utf8_dir.join("weights.bin");
        let sub_weights_file = sub_dir.join("weights.bin");
        let other_file = non_utf8_dir.join("other.bin");
        let redirected_link = non_utf8_dir.join("redirected.bin");
        std::fs::write(&model_file, b"onnx").expect("write model");
        std::fs::write(&weights_file, b"weights").expect("write weights");
        std::fs::write(&sub_weights_file, b"sub-weights").expect("write sub weights");
        std::fs::write(&other_file, b"other").expect("write other");
        symlink(&other_file, &redirected_link).expect("create sibling file symlink");
        let real_weights = std::fs::canonicalize(&weights_file).expect("canonicalize weights");
        let real_sub_weights = std::fs::canonicalize(&sub_weights_file).expect("canonicalize sub weights");

        let utf8_dir_link = tmp.path().join("utf8_models");
        symlink(&non_utf8_dir, &utf8_dir_link).expect("create utf8 dir symlink");

        let spaced_dir_link = tmp.path().join(" spaced_models");
        symlink(&non_utf8_dir, &spaced_dir_link).expect("create leading-space dir symlink");

        let mut sys = System::default();
        sys.data_dir = Some(tmp.path().to_path_buf());
        sys.access = std::sync::Arc::new(nsh_core::access::Access {
            declared: {
                let mut caps = nsh_core::access::Capabilities::default();
                caps.fs.read = vec!["${dataDir}".to_owned()];
                caps
            },
            granted: None,
        });

        for raw_model in ["${dataDir}/utf8_models/model.onnx", " spaced_models/model.onnx"] {
            let valid_model =
                authorize_local_file(&sys, raw_model).expect("authorize model via utf8 symlink");
            let authorized = authorize_onnx_external_files(
                &sys,
                raw_model,
                &valid_model,
                &["weights.bin".to_owned(), "sub/weights.bin".to_owned()],
            )
            .unwrap_or_else(|e| panic!("authorize sibling weights for '{raw_model}': {e:?}"));
            assert_eq!(authorized.len(), 2);
            assert_eq!(authorized[0], ("weights.bin".to_owned(), real_weights.clone()));
            assert_eq!(authorized[1], ("sub/weights.bin".to_owned(), real_sub_weights.clone()));

            // A file symlink inside `model_dir` redirecting `redirected.bin -> other.bin` must be
            // rejected because `valid != candidate`.
            let redir_err =
                authorize_onnx_external_files(&sys, raw_model, &valid_model, &["redirected.bin".to_owned()])
                    .expect_err("sibling file symlink inside non-utf8 dir must be rejected");
            assert_eq!(redir_err.code(), Some("ERR_ACCESS_DENIED"));
        }

        // Multi-root capability: root1 has a decoy `weights.bin`, while root2 is a UTF-8 symlink
        // pointing to the non-UTF-8 directory. Bare relative `"model.onnx"` must still authorize
        // root2's `"weights.bin"` and `"sub/weights.bin"`, never root1's decoy.
        let decoy_root = tmp.path().join("decoy_root");
        std::fs::create_dir(&decoy_root).expect("create decoy root");
        std::fs::write(decoy_root.join("weights.bin"), b"decoy-root-weights")
            .expect("write decoy root weights");

        let mut root_link_sys = System::default();
        root_link_sys.data_dir = Some(tmp.path().to_path_buf());
        root_link_sys.access = std::sync::Arc::new(nsh_core::access::Access {
            declared: {
                let mut caps = nsh_core::access::Capabilities::default();
                caps.fs.read = vec![
                    "${dataDir}/decoy_root".to_owned(),
                    "${dataDir}/utf8_models".to_owned(),
                ];
                caps
            },
            granted: None,
        });
        let valid_bare = authorize_local_file(&root_link_sys, "model.onnx").expect("authorize bare model");
        let auth_bare = authorize_onnx_external_files(
            &root_link_sys,
            "model.onnx",
            &valid_bare,
            &["weights.bin".to_owned(), "sub/weights.bin".to_owned()],
        )
        .expect("authorize sibling weights under multi-root symlinked capability root");
        assert_eq!(auth_bare[0].1, real_weights);
        assert_eq!(auth_bare[1].1, real_sub_weights);

        // Relative multi-root capability anchored to `plugin_dir`: `["decoy_root", "utf8_models"]`.
        let mut rel_root_sys = System::default();
        rel_root_sys.data_dir = Some(tmp.path().to_path_buf());
        rel_root_sys.paths.plugin_dir = Some(tmp.path().to_path_buf());
        rel_root_sys.access = std::sync::Arc::new(nsh_core::access::Access {
            declared: {
                let mut caps = nsh_core::access::Capabilities::default();
                caps.fs.read = vec!["decoy_root".to_owned(), "utf8_models".to_owned()];
                caps
            },
            granted: None,
        });
        let valid_rel_bare =
            authorize_local_file(&rel_root_sys, "model.onnx").expect("authorize bare model under rel roots");
        let auth_rel_bare = authorize_onnx_external_files(
            &rel_root_sys,
            "model.onnx",
            &valid_rel_bare,
            &["weights.bin".to_owned(), "sub/weights.bin".to_owned()],
        )
        .expect("authorize sibling weights under plugin_dir-relative multi-root capability");
        assert_eq!(auth_rel_bare[0].1, real_weights);
        assert_eq!(auth_rel_bare[1].1, real_sub_weights);

        // Placeholder joiner uses `/` on Windows (matching `nsh_core::TrustedPaths::resolve_root`)
        // while preserving literal `\` filename characters on Unix.
        assert_eq!(
            super::join_placeholder_path("${dataDir}", r"sub\weights.bin", true),
            "${dataDir}/sub/weights.bin"
        );
        assert_eq!(
            super::join_placeholder_path(r"${dataDir}\models\", "weights.bin", true),
            "${dataDir}/models/weights.bin"
        );
        assert_eq!(
            super::join_placeholder_path("${dataDir}", r"a\b.bin", false),
            r"${dataDir}/a\b.bin"
        );

        // File symlink pointing into a non-UTF-8 dir must NOT silently authorize a wrong sibling in
        // the symlink's parent directory.
        let decoy_weights = tmp.path().join("weights.bin");
        std::fs::write(&decoy_weights, b"decoy").expect("write decoy weights");
        let file_link = tmp.path().join("linked_model.onnx");
        symlink(&model_file, &file_link).expect("create file symlink");
        let raw_file_link = "${dataDir}/linked_model.onnx";
        let valid_linked = authorize_local_file(&sys, raw_file_link).expect("authorize file symlink");
        let err =
            authorize_onnx_external_files(&sys, raw_file_link, &valid_linked, &["weights.bin".to_owned()])
                .expect_err("file symlink must not authorize unrelated decoy weights");
        assert_eq!(err.code(), Some("ERR_ACCESS_DENIED"));
    }

    #[cfg(all(feature = "onnx", unix))]
    #[test]
    fn read_regular_file_bytes_rejects_symlinks_directories_and_fifos_without_blocking() {
        use std::io::ErrorKind;
        use std::os::unix::fs::symlink;
        use std::process::Command;

        use nsh_llm_common::LlmError;

        use super::read_regular_file_bytes;

        let tmp = tempfile::tempdir().expect("create tempdir");
        let regular = tmp.path().join("model.bin");
        std::fs::write(&regular, b"regular-bytes").expect("write regular file");
        assert_eq!(read_regular_file_bytes(&regular).expect("read regular file"), b"regular-bytes");

        let dir_err = read_regular_file_bytes(tmp.path()).expect_err("directory must be rejected");
        assert!(
            matches!(&dir_err, LlmError::Io(io_err) if io_err.kind() == ErrorKind::IsADirectory),
            "expected IsADirectory for directory, got: {dir_err:?}"
        );

        let link = tmp.path().join("swapped.bin");
        symlink(&regular, &link).expect("create symlink");
        let link_err = read_regular_file_bytes(&link).expect_err("final-component symlink must be rejected");
        assert!(
            matches!(&link_err, LlmError::Io(io_err) if io_err.raw_os_error() == Some(libc::ELOOP)),
            "expected ELOOP for symlink, got: {link_err:?}"
        );

        let fifo = tmp.path().join("swapped.fifo");
        let mkfifo_status = Command::new("mkfifo").arg(&fifo).status().expect("invoke mkfifo");
        assert!(mkfifo_status.success(), "mkfifo failed with {mkfifo_status}");

        let fifo_err = read_regular_file_bytes(&fifo).expect_err("FIFO must fail promptly without blocking");
        assert!(
            matches!(fifo_err, LlmError::InvalidInput { .. }),
            "expected InvalidInput for FIFO, got: {fifo_err:?}"
        );
    }

    #[cfg(all(feature = "whisper", unix))]
    #[test]
    fn whisper_open_regular_file_loads_and_transcribes_regular_files_and_rejects_symlink_dir_fifo() {
        use std::io::{Cursor, ErrorKind};
        use std::os::unix::fs::symlink;
        use std::process::Command;

        use hound::{SampleFormat, WavSpec, WavWriter};
        use nsh_llm_common::LlmError;
        use nsh_whisper::{TranscribeOptions, WHISPER_SAMPLE_RATE, WhisperConfig, WhisperSession};

        use super::open_regular_file;
        use crate::whisper_ggml_builder;

        let tmp = tempfile::tempdir().expect("create tempdir");
        let model_path = tmp.path().join("ggml.bin");
        let wav_path = tmp.path().join("tone.wav");

        std::fs::write(&model_path, whisper_ggml_builder::build_minimal_whisper_ggml(false))
            .expect("write minimal GGML model");

        let mut wav_bytes = Vec::new();
        {
            let spec = WavSpec {
                channels: 1,
                sample_rate: WHISPER_SAMPLE_RATE,
                bits_per_sample: 16,
                sample_format: SampleFormat::Int,
            };
            let mut writer = WavWriter::new(Cursor::new(&mut wav_bytes), spec).expect("create wav writer");
            for _ in 0..WHISPER_SAMPLE_RATE {
                writer.write_sample(0_i16).expect("write wav sample");
            }
            writer.finalize().expect("finalize wav writer");
        }
        std::fs::write(&wav_path, &wav_bytes).expect("write regular WAV");

        // Regular model & audio files load and transcribe cleanly through the single open handle.
        let model_file = open_regular_file(&model_path).expect("open regular GGML model");
        let session = WhisperSession::load_open_file(model_file, WhisperConfig::default())
            .expect("load_open_file must succeed on regular GGML model");
        let audio_file = open_regular_file(&wav_path).expect("open regular WAV");
        let result = session
            .transcribe_open_file(audio_file, Some("wav"), &TranscribeOptions::default())
            .expect("transcribe_open_file must succeed on regular WAV");
        assert_eq!(result.duration_ms, 1_000);

        // Final-component symlink must fail with ELOOP (`O_NOFOLLOW`).
        let link = tmp.path().join("swapped.bin");
        symlink(&model_path, &link).expect("create symlink");
        let link_err = open_regular_file(&link).expect_err("final-component symlink must be rejected");
        assert!(
            matches!(&link_err, LlmError::Io(io_err) if io_err.raw_os_error() == Some(libc::ELOOP)),
            "expected ELOOP for symlink, got: {link_err:?}"
        );

        // Directory must fail with IsADirectory.
        let dir_err = open_regular_file(tmp.path()).expect_err("directory must be rejected");
        assert!(
            matches!(&dir_err, LlmError::Io(io_err) if io_err.kind() == ErrorKind::IsADirectory),
            "expected IsADirectory for directory, got: {dir_err:?}"
        );

        // Named pipe (FIFO) must fail immediately without blocking (`O_NONBLOCK`).
        let fifo = tmp.path().join("swapped.fifo");
        let mkfifo_status = Command::new("mkfifo").arg(&fifo).status().expect("invoke mkfifo");
        assert!(mkfifo_status.success(), "mkfifo failed with {mkfifo_status}");
        let fifo_err = open_regular_file(&fifo).expect_err("FIFO must fail promptly without blocking");
        assert!(
            matches!(fifo_err, LlmError::InvalidInput { .. }),
            "expected InvalidInput for FIFO, got: {fifo_err:?}"
        );
    }

    #[cfg(all(windows, any(feature = "onnx", feature = "whisper")))]
    #[test]
    fn windows_open_regular_file_reads_wof_compressed_files_and_rejects_symlinks() {
        use std::io::{ErrorKind, Read as _};
        use std::os::windows::fs::symlink_file;
        use std::process::Command;

        use nsh_llm_common::LlmError;

        use super::open_regular_file;

        let tmp = tempfile::tempdir().expect("create tempdir");

        // 1. Regular uncompressed file succeeds.
        let regular_path = tmp.path().join("plain.bin");
        let plain_payload = b"plain-regular-file-payload";
        std::fs::write(&regular_path, plain_payload).expect("write plain file");
        let mut plain_buf = Vec::new();
        open_regular_file(&regular_path)
            .expect("open regular uncompressed file")
            .read_to_end(&mut plain_buf)
            .expect("read plain file");
        assert_eq!(plain_buf, plain_payload);

        // 2. WOF / CompactOS-compressed file (`compact /c /f /exe:xpress4k`) must return exact
        //    decompressed non-zero bytes rather than zeroed reparse-point stub bytes.
        let compressed_path = tmp.path().join("wof_weights.bin");
        let pattern = b"NSH_WOF_EXTERNAL_WEIGHTS_0123456789_NONZERO!";
        let mut expected_bytes = Vec::with_capacity(pattern.len() * 2_048);
        for _ in 0..2_048 {
            expected_bytes.extend_from_slice(pattern);
        }
        std::fs::write(&compressed_path, &expected_bytes).expect("write compressible weights");

        let compact_out = Command::new("compact")
            .args(["/c", "/f", "/exe:xpress4k"])
            .arg(&compressed_path)
            .output()
            .expect("invoke Windows compact.exe");
        let compact_stdout = String::from_utf8_lossy(&compact_out.stdout);
        let compact_stderr = String::from_utf8_lossy(&compact_out.stderr);
        assert!(
            compact_out.status.success() && compact_stdout.contains("[OK]"),
            "compact /c /f /exe:xpress4k did not compress file:\nstdout: {compact_stdout}\nstderr: {compact_stderr}"
        );

        let mut actual_bytes = Vec::new();
        open_regular_file(&compressed_path)
            .expect("open_regular_file must succeed on WOF-compressed file")
            .read_to_end(&mut actual_bytes)
            .expect("read WOF-compressed file");
        assert_eq!(actual_bytes, expected_bytes);

        #[cfg(feature = "onnx")]
        {
            let via_onnx_reader = super::read_regular_file_bytes(&compressed_path)
                .expect("read_regular_file_bytes must return exact WOF-compressed weights");
            assert_eq!(via_onnx_reader, expected_bytes);
        }

        // 3. Directory is rejected with `IsADirectory` (mapped from Windows `PermissionDenied`).
        let dir_err = open_regular_file(tmp.path()).expect_err("directory must be rejected");
        assert!(
            matches!(&dir_err, LlmError::Io(io_err) if io_err.kind() == ErrorKind::IsADirectory),
            "expected IsADirectory for directory, got: {dir_err:?}"
        );

        // 4. Symlink is rejected when the test runner has symlink creation privileges.
        let link_path = tmp.path().join("swapped_link.bin");
        if symlink_file(&regular_path, &link_path).is_ok() {
            let link_err = open_regular_file(&link_path).expect_err("symlink must be rejected");
            assert!(
                matches!(link_err, LlmError::InvalidInput { .. }),
                "expected InvalidInput for symlink, got: {link_err:?}"
            );
        }
    }
}
