//! Generic ONNX Runtime inference session, metadata inspection, and EP selection.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use nsh_llm_common::{
    AcceleratorConfig, AcceleratorPolicy, ExecutionProvider, LlmError, MAX_INFERENCE_THREADS,
    open_local_file, resolve_execution_providers, validate_local_path,
};
use ort::environment::Environment;
use ort::ep::ExecutionProvider as _;
use ort::session::Session;
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::value::{Outlet, ValueType};

use crate::external_data::{
    collect_external_data_locations, external_location_needs_in_memory_alias, join_external_data_path,
    rewrite_top_level_external_data_locations, scan_external_data_bytes, scan_external_data_reader,
};
use crate::runtime::{OnnxRuntimeConfig, init_runtime};
use crate::tensor::{TensorDType, TensorValue};

/// Graph optimization level applied when compiling an ONNX Runtime session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "nsh", derive(nsh_core::prelude::PropEnum))]
pub enum GraphOptimization {
    /// Disable all graph optimizations.
    Disabled,
    /// Enable basic semantics-preserving graph optimizations.
    Basic,
    /// Enable extended node fusion optimizations.
    Extended,
    /// Enable all available graph and layout optimizations.
    #[default]
    All,
}

impl GraphOptimization {
    const fn to_ort(self) -> GraphOptimizationLevel {
        match self {
            Self::Disabled => GraphOptimizationLevel::Disable,
            Self::Basic => GraphOptimizationLevel::Level1,
            Self::Extended => GraphOptimizationLevel::Level2,
            Self::All => GraphOptimizationLevel::All,
        }
    }
}

/// Configuration used when loading an [`OnnxSession`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnnxSessionConfig {
    /// Hardware execution provider and fallback policy.
    pub accelerator: AcceleratorConfig,
    /// Optional intra-op thread count (`None` defers to `accelerator.num_threads` or ORT default).
    pub intra_op_threads: Option<u32>,
    /// Optional inter-op thread count.
    pub inter_op_threads: Option<u32>,
    /// Graph optimization level.
    pub optimization: GraphOptimization,
}

impl Default for OnnxSessionConfig {
    fn default() -> Self {
        Self {
            accelerator: AcceleratorConfig::default(),
            intra_op_threads: None,
            inter_op_threads: None,
            optimization: GraphOptimization::All,
        }
    }
}

/// Static shape and dtype metadata for a graph input or output tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    /// Tensor name in the ONNX graph.
    pub name: String,
    /// Element data type, or `None` if non-tensor or unsupported dtype.
    pub dtype: Option<TensorDType>,
    /// Dimension sizes (`None` for symbolic or dynamic `-1` dimensions).
    pub dimensions: Vec<Option<i64>>,
    /// Whether the ONNX graph declares this input or output as an `Optional` value.
    pub optional: bool,
}

/// Metadata describing a loaded [`OnnxSession`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionMetadata {
    /// Execution provider selected and activated for this session.
    pub active_provider: ExecutionProvider,
    /// Execution provider originally requested in [`OnnxSessionConfig`].
    pub requested_provider: ExecutionProvider,
    /// Declared model graph inputs.
    pub inputs: Vec<TensorSpec>,
    /// Declared model graph outputs.
    pub outputs: Vec<TensorSpec>,
    /// Optional model producer name from ONNX metadata.
    pub producer: Option<String>,
    /// Optional model graph name from ONNX metadata.
    pub graph_name: Option<String>,
}

#[derive(Debug)]
enum OrtInputKind {
    Tensor(ort::value::TensorElementType),
    NonTensor(&'static str),
}

/// Synchronous, thread-safe (`Send + Sync`) ONNX Runtime inference session.
#[derive(Debug)]
pub struct OnnxSession {
    session: Session,
    metadata: SessionMetadata,
    input_ort_types: Vec<OrtInputKind>,
}

enum LoadSource<'a> {
    File(&'a Path),
    Bytes(&'a [u8]),
    AuthorizedFileBytes {
        bytes: &'a [u8],
        external_files: &'a [(String, Arc<[u8]>)],
    },
}

impl OnnxSession {
    /// Loads an ONNX model from a local file path.
    pub fn load_file(path: impl AsRef<Path>, config: OnnxSessionConfig) -> Result<Self, LlmError> {
        let raw_path = path.as_ref();
        if let Some(raw_str) = raw_path.to_str() {
            validate_local_path(raw_str)?;
        } else {
            validate_local_path(&raw_path.to_string_lossy())?;
        }
        // Resolve any parent directory symlinks (e.g. a mutable `current -> v1` release symlink)
        // ONCE before opening the model file so both the model and all sibling external weights
        // are read from the same canonical directory even if `current` is retargeted mid-load.
        let valid_path = std::fs::canonicalize(raw_path)?;
        let mut file = open_local_file(&valid_path)?;
        let file_len = file.metadata()?.len();
        if file_len == 0 {
            return Err(LlmError::ModelLoad {
                message: "ONNX model file must not be empty".to_owned(),
            });
        }
        let scan = scan_external_data_reader(&mut file, file_len)?;
        for location in scan.all_locations() {
            validate_local_path(&location)?;
        }

        // Read the model (and any top-level external tensor files) directly from already-opened
        // regular-file handles and route through `load_authorized_file_bytes`, which re-scans the
        // exact in-memory `model_bytes` so concurrent in-place modification cannot introduce
        // unregistered external paths or non-dense external initializers.
        if scan.subgraph.is_empty() {
            file.seek(SeekFrom::Start(0))?;
            let mut model_bytes = Vec::with_capacity(usize::try_from(file_len).unwrap_or(0));
            file.read_to_end(&mut model_bytes)?;

            let mut external_buffers = Vec::with_capacity(scan.top_level.len());
            if !scan.top_level.is_empty() {
                let model_dir = valid_path.parent().ok_or_else(|| LlmError::ModelLoad {
                    message: "ONNX model file has no parent directory for resolving external tensor data"
                        .to_owned(),
                })?;
                for location in &scan.top_level {
                    let (_, canonical_ext) = resolve_contained_external_data_path(model_dir, location)?;
                    let mut ext_file = open_local_file(&canonical_ext)?;
                    let mut ext_bytes = Vec::new();
                    ext_file.read_to_end(&mut ext_bytes)?;
                    external_buffers.push((location.clone(), Arc::<[u8]>::from(ext_bytes)));
                }
            }
            return Self::load_authorized_file_bytes(&model_bytes, &external_buffers, config);
        }

        // Non-dense external initializers (subgraphs, node attributes, sparse_initializer) require
        // ORT's `commit_from_file`: materialize a private, single-use snapshot directory containing
        // the exact bytes streamed from the already-opened model and external weight handles,
        // re-scan the private model copy, and have ORT load exclusively from that isolated snapshot
        // so concurrent A->B->A model or equal-length weight swaps cannot affect the loaded session.
        let model_dir = valid_path.parent().ok_or_else(|| LlmError::ModelLoad {
            message: "ONNX model file has no parent directory for resolving external tensor data".to_owned(),
        })?;
        let snapshot = materialize_private_model_snapshot(&mut file, model_dir)?;
        Self::load_source(LoadSource::File(&snapshot.model_path), &config)
    }

    /// Loads an ONNX model directly from in-memory protobuf bytes.
    pub fn load_bytes(bytes: &[u8], config: OnnxSessionConfig) -> Result<Self, LlmError> {
        if bytes.is_empty() {
            return Err(LlmError::ModelLoad {
                message: "ONNX model bytes must not be empty".to_owned(),
            });
        }
        let external_locations = collect_external_data_locations(bytes)?;
        if !external_locations.is_empty() {
            return Err(LlmError::ModelLoad {
                message: format!(
                    "in-memory ONNX model references external tensor data file(s) ({}), which are disallowed for load_bytes",
                    external_locations.join(", ")
                ),
            });
        }
        Self::load_source(LoadSource::Bytes(bytes), &config)
    }

    /// Loads an ONNX model whose protobuf bytes and external tensor data buffers were already
    /// read from caller-authorized local files, registering external data strictly in memory so
    /// ONNX Runtime never opens files from disk on its own.
    pub fn load_authorized_file_bytes(
        bytes: &[u8],
        external_files: &[(String, Arc<[u8]>)],
        config: OnnxSessionConfig,
    ) -> Result<Self, LlmError> {
        if bytes.is_empty() {
            return Err(LlmError::ModelLoad {
                message: "ONNX model bytes must not be empty".to_owned(),
            });
        }
        let mut provided = HashSet::with_capacity(external_files.len());
        for (name, _) in external_files {
            if name.contains('\0') {
                return Err(LlmError::InvalidInput {
                    message: "external tensor data location must not contain NUL bytes".to_owned(),
                });
            }
            if !provided.insert(name.as_str()) {
                return Err(LlmError::InvalidInput {
                    message: format!("duplicate external tensor data buffer supplied for '{name}'"),
                });
            }
        }
        let scan = scan_external_data_bytes(bytes)?;
        if !scan.subgraph.is_empty() {
            return Err(LlmError::ModelLoad {
                message: format!(
                    "in-memory external tensor data registration does not support non-dense external initializers (subgraphs, node attributes, or sparse_initializer): ({})",
                    scan.subgraph.join(", ")
                ),
            });
        }
        for location in &scan.top_level {
            if !provided.contains(location.as_str()) {
                return Err(LlmError::ModelLoad {
                    message: format!("missing authorized external tensor data buffer for '{location}'"),
                });
            }
        }
        Self::load_source(
            LoadSource::AuthorizedFileBytes {
                bytes,
                external_files,
            },
            &config,
        )
    }

    /// Returns metadata describing inputs, outputs, and the active execution provider.
    #[must_use]
    pub fn metadata(&self) -> &SessionMetadata {
        &self.metadata
    }

    /// Executes synchronous inference on the supplied named input tensors.
    pub fn run(
        &mut self,
        inputs: BTreeMap<String, TensorValue>,
    ) -> Result<BTreeMap<String, TensorValue>, LlmError> {
        self.validate_inputs(&inputs)?;

        let mut ort_inputs = Vec::with_capacity(inputs.len());
        for (name, value) in &inputs {
            let input_val = value.to_ort_input(name)?;
            ort_inputs.push((Cow::Borrowed(name.as_str()), input_val));
        }

        let outputs = self
            .session
            .run(ort_inputs)
            .map_err(|err| LlmError::InferenceFailed {
                message: format!("ONNX inference failed: {err}"),
            })?;

        let mut result = BTreeMap::new();
        for (name, value_ref) in outputs.iter() {
            let tensor = TensorValue::from_ort_value(name, &value_ref)?;
            result.insert(name.to_owned(), tensor);
        }

        Ok(result)
    }

    pub(crate) fn run_single_output(
        &mut self,
        inputs: BTreeMap<String, TensorValue>,
        output_name: &str,
    ) -> Result<TensorValue, LlmError> {
        self.validate_inputs(&inputs)?;

        let mut ort_inputs = Vec::with_capacity(inputs.len());
        for (name, value) in &inputs {
            let input_val = value.to_ort_input(name)?;
            ort_inputs.push((Cow::Borrowed(name.as_str()), input_val));
        }

        let outputs = self
            .session
            .run(ort_inputs)
            .map_err(|err| LlmError::InferenceFailed {
                message: format!("ONNX inference failed: {err}"),
            })?;

        let value_ref = outputs
            .get(output_name)
            .ok_or_else(|| LlmError::InferenceFailed {
                message: format!("ONNX model missing output '{output_name}'"),
            })?;
        TensorValue::from_ort_value(output_name, value_ref)
    }

    fn load_source(source: LoadSource<'_>, config: &OnnxSessionConfig) -> Result<Self, LlmError> {
        validate_session_config(config)?;
        let env = init_runtime(&OnnxRuntimeConfig::default())?;

        let available = available_onnx_eps();
        let candidates = resolve_execution_providers(&config.accelerator, &available)?;

        let mut last_hw_error: Option<LlmError> = None;
        for (idx, &ep) in candidates.iter().enumerate() {
            match try_build_session(env, &source, config, ep) {
                Ok(session) => {
                    let input_ort_types = session
                        .inputs()
                        .iter()
                        .map(|outlet| unwrap_ort_element_type(outlet.dtype()))
                        .collect();
                    let metadata = extract_metadata(&session, ep, config.accelerator.provider);
                    return Ok(Self {
                        session,
                        metadata,
                        input_ort_types,
                    });
                },
                Err(BuildSessionError::Accelerator(err)) => {
                    last_hw_error = Some(err);
                },
                Err(BuildSessionError::Commit { ep, err }) if ep.is_hardware() => {
                    let has_more_candidates = idx + 1 < candidates.len();
                    if !has_more_candidates
                        && try_build_session(env, &source, config, ExecutionProvider::Cpu).is_err()
                    {
                        return Err(LlmError::ModelLoad {
                            message: format!("failed to load ONNX model: {err}"),
                        });
                    }
                    last_hw_error = Some(LlmError::AcceleratorUnavailable {
                        requested: ep,
                        reason: format!("failed to initialize session with '{ep}': {err}"),
                    });
                },
                Err(BuildSessionError::Commit { err, .. }) => {
                    return Err(LlmError::ModelLoad {
                        message: format!("failed to load ONNX model: {err}"),
                    });
                },
                Err(BuildSessionError::Other(err)) => return Err(err),
            }
        }

        Err(last_hw_error.unwrap_or_else(|| LlmError::AcceleratorUnavailable {
            requested: config.accelerator.provider,
            reason: "no execution provider could initialize ONNX session".to_owned(),
        }))
    }

    fn validate_inputs(&self, inputs: &BTreeMap<String, TensorValue>) -> Result<(), LlmError> {
        for (spec, raw_ort_ty) in self.metadata.inputs.iter().zip(&self.input_ort_types) {
            let Some(value) = inputs.get(&spec.name) else {
                if spec.optional {
                    continue;
                }
                return Err(LlmError::InvalidInput {
                    message: format!("missing required input '{}'", spec.name),
                });
            };

            match (spec.dtype, raw_ort_ty) {
                (Some(expected_dtype), _) => {
                    if value.dtype() != expected_dtype {
                        return Err(LlmError::DTypeMismatch {
                            name: spec.name.clone(),
                            expected: expected_dtype.to_string(),
                            actual: value.dtype().to_string(),
                        });
                    }
                },
                (None, OrtInputKind::Tensor(unsupported_ort_ty)) => {
                    return Err(LlmError::DTypeMismatch {
                        name: spec.name.clone(),
                        expected: format!("{unsupported_ort_ty:?}"),
                        actual: value.dtype().to_string(),
                    });
                },
                (None, OrtInputKind::NonTensor(kind)) => {
                    return Err(LlmError::DTypeMismatch {
                        name: spec.name.clone(),
                        expected: (*kind).to_owned(),
                        actual: value.dtype().to_string(),
                    });
                },
            }

            validate_input_shape(spec, value.shape())?;
        }

        for name in inputs.keys() {
            if !self.metadata.inputs.iter().any(|spec| spec.name == *name) {
                return Err(LlmError::InvalidInput {
                    message: format!("unexpected input '{name}'"),
                });
            }
        }

        Ok(())
    }
}

const SNAPSHOT_MODEL_FILENAME: &str = ".nsh_onnx_snapshot_model.onnx";

static SNAPSHOT_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct PrivateModelSnapshot {
    root_dir: PathBuf,
    model_path: PathBuf,
}

impl Drop for PrivateModelSnapshot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root_dir);
    }
}

fn create_private_snapshot_dir() -> Result<PathBuf, LlmError> {
    let base = std::env::temp_dir();
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);

    for _ in 0..64 {
        let seq = SNAPSHOT_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("nsh-onnx-snap-{pid}-{nanos}-{seq}"));
        let builder = {
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt as _;

                let mut builder = std::fs::DirBuilder::new();
                builder.mode(0o700);
                builder
            }
            #[cfg(not(unix))]
            {
                std::fs::DirBuilder::new()
            }
        };
        match builder.create(&dir) {
            Ok(()) => return Ok(dir),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(LlmError::Io(err)),
        }
    }
    Err(LlmError::ModelLoad {
        message: "failed to create unique private snapshot directory for ONNX model".to_owned(),
    })
}

fn normalize_snapshot_relative_location(location: &str) -> Result<PathBuf, LlmError> {
    validate_local_path(location)?;
    let normalized = join_external_data_path(Path::new(""), location, cfg!(windows));
    let mut rel = PathBuf::new();
    for component in normalized.components() {
        match component {
            Component::Normal(seg) => rel.push(seg),
            Component::CurDir => {},
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(LlmError::ModelLoad {
                    message: format!(
                        "non-dense external tensor data location '{location}' escapes the model directory and is unsupported for isolated loading"
                    ),
                });
            },
        }
    }
    if rel.as_os_str().is_empty() {
        return Err(LlmError::ModelLoad {
            message: format!("invalid non-dense external tensor data location '{location}'"),
        });
    }
    Ok(rel)
}

fn choose_collision_free_snapshot_model_name(used_rel_paths: &HashSet<PathBuf>) -> String {
    // Compare ASCII-case-insensitively so case-insensitive filesystems (Windows/macOS) never
    // collide between the snapshot model file and an external weight directory such as
    // `.NSH_ONNX_SNAPSHOT_MODEL.ONNX/weights.bin`.
    let top_level_entries: HashSet<String> = used_rel_paths
        .iter()
        .filter_map(|rel| match rel.components().next() {
            Some(Component::Normal(first)) => first.to_str().map(str::to_ascii_lowercase),
            _ => None,
        })
        .collect();
    if !top_level_entries.contains(SNAPSHOT_MODEL_FILENAME) {
        return SNAPSHOT_MODEL_FILENAME.to_owned();
    }
    for idx in 0u64.. {
        let candidate = format!(".nsh_onnx_snapshot_model_{idx}.onnx");
        if !top_level_entries.contains(&candidate) {
            return candidate;
        }
    }
    unreachable!()
}

fn copy_handle_to_new_file(src: &mut std::fs::File, dst_path: &Path) -> Result<u64, LlmError> {
    let mut dst = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dst_path)?;
    let copied = std::io::copy(src, &mut dst)?;
    let _ = dst.sync_data();
    Ok(copied)
}

fn materialize_private_model_snapshot(
    model_file: &mut std::fs::File,
    model_dir: &Path,
) -> Result<PrivateModelSnapshot, LlmError> {
    let root_dir = create_private_snapshot_dir()?;
    let model_path = root_dir.join(SNAPSHOT_MODEL_FILENAME);
    let mut snapshot = PrivateModelSnapshot { root_dir, model_path };

    model_file.seek(SeekFrom::Start(0))?;
    let copied_len = copy_handle_to_new_file(model_file, &snapshot.model_path)?;
    if copied_len == 0 {
        return Err(LlmError::ModelLoad {
            message: "ONNX model file must not be empty".to_owned(),
        });
    }

    // Re-scan the exact private snapshot copy ORT will open so no concurrent mutation of the
    // original model file can introduce unvalidated external data locations.
    let mut snap_model_reader = open_local_file(&snapshot.model_path)?;
    let snap_scan = scan_external_data_reader(&mut snap_model_reader, copied_len)?;
    drop(snap_model_reader);

    let mut normalized_entries = Vec::new();
    let mut used_rel_paths = HashSet::new();
    for location in snap_scan.all_locations() {
        let rel_path = normalize_snapshot_relative_location(&location)?;
        if used_rel_paths.insert(rel_path.clone()) {
            normalized_entries.push((location, rel_path));
        }
    }

    // If a legitimate external weight file shares `SNAPSHOT_MODEL_FILENAME`, rename the snapshot
    // model file inside `root_dir` to a collision-free name before copying external files.
    let model_name = choose_collision_free_snapshot_model_name(&used_rel_paths);
    if model_name != SNAPSHOT_MODEL_FILENAME {
        let renamed = snapshot.root_dir.join(model_name);
        std::fs::rename(&snapshot.model_path, &renamed)?;
        snapshot.model_path = renamed;
    }

    let mut materialized_sources: HashMap<SnapshotFileId, SnapshotFileId> = HashMap::new();
    for (location, rel_path) in normalized_entries {
        let (_, canonical_source) = resolve_contained_external_data_path(model_dir, &location)?;
        let mut ext_file = open_local_file(&canonical_source)?;
        let source_id = snapshot_file_id(&canonical_source, Some(&ext_file));
        let dst_path = snapshot.root_dir.join(&rel_path);
        if let Some(parent) = dst_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        match copy_handle_to_new_file(&mut ext_file, &dst_path) {
            Ok(_) => {
                let dst_id = snapshot_file_id(&dst_path, None);
                materialized_sources.insert(dst_id, source_id);
            },
            Err(LlmError::Io(err)) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                let dst_id = snapshot_file_id(&dst_path, None);
                if materialized_sources.get(&dst_id) != Some(&source_id) {
                    return Err(LlmError::ModelLoad {
                        message: format!(
                            "ONNX external data location '{location}' collides with another external data file in snapshot"
                        ),
                    });
                }
            },
            Err(err) => return Err(err),
        }
    }

    Ok(snapshot)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum SnapshotFileId {
    #[cfg(unix)]
    DevIno(u64, u64),
    #[cfg(windows)]
    Win(u32, u32, u32),
    Path(PathBuf),
}

fn snapshot_file_id(path: &Path, open_file: Option<&std::fs::File>) -> SnapshotFileId {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;

        let meta = open_file
            .and_then(|file| file.metadata().ok())
            .or_else(|| std::fs::metadata(path).ok());
        if let Some(meta) = meta {
            return SnapshotFileId::DevIno(meta.dev(), meta.ino());
        }
    }
    #[cfg(windows)]
    {
        let _ = open_file;
        if let Some((vol, hi, lo)) = crate::runtime::windows_file_identity(path) {
            return SnapshotFileId::Win(vol, hi, lo);
        }
    }
    #[cfg(not(any(unix, windows)))]
    let _ = open_file;
    SnapshotFileId::Path(std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()))
}

fn resolve_contained_external_data_path(
    model_dir: &Path,
    location: &str,
) -> Result<(PathBuf, PathBuf), LlmError> {
    let rel_path = normalize_snapshot_relative_location(location)?;
    let candidate = join_external_data_path(model_dir, location, cfg!(windows));
    let canonical_ext = std::fs::canonicalize(&candidate)?;
    if !is_path_within_dir(&canonical_ext, model_dir) {
        return Err(LlmError::ModelLoad {
            message: format!("ONNX external data location '{location}' resolves outside model directory"),
        });
    }
    Ok((rel_path, canonical_ext))
}

fn is_path_within_dir(canonical_path: &Path, canonical_dir: &Path) -> bool {
    if canonical_path.starts_with(canonical_dir) {
        return true;
    }
    // On casefold filesystems (e.g. Linux ext4 with casefold), `realpath` preserves the input
    // spelling of ordinary components (`models` vs `Models`), so fall back to comparing filesystem
    // identity of canonical ancestors against `canonical_dir`.
    let dir_id = snapshot_file_id(canonical_dir, None);
    if matches!(dir_id, SnapshotFileId::Path(_)) {
        return false;
    }
    canonical_path
        .ancestors()
        .skip(1)
        .any(|ancestor| snapshot_file_id(ancestor, None) == dir_id)
}

fn validate_session_config(config: &OnnxSessionConfig) -> Result<(), LlmError> {
    config.accelerator.validate()?;
    if let Some(threads) = config.intra_op_threads
        && (threads == 0 || threads > MAX_INFERENCE_THREADS)
    {
        return Err(LlmError::InvalidInput {
            message: format!("intra_op_threads must be within 1..={MAX_INFERENCE_THREADS} when specified"),
        });
    }
    if let Some(threads) = config.inter_op_threads
        && (threads == 0 || threads > MAX_INFERENCE_THREADS)
    {
        return Err(LlmError::InvalidInput {
            message: format!("inter_op_threads must be within 1..={MAX_INFERENCE_THREADS} when specified"),
        });
    }
    Ok(())
}

fn validate_input_shape(spec: &TensorSpec, actual: &[usize]) -> Result<(), LlmError> {
    if actual.len() != spec.dimensions.len() {
        return Err(LlmError::ShapeMismatch {
            name: spec.name.clone(),
            expected: format_spec_shape(&spec.dimensions),
            actual: format!("{actual:?}"),
        });
    }

    for (&actual_dim, expected_dim_opt) in actual.iter().zip(spec.dimensions.iter()) {
        if let Some(expected_dim) = expected_dim_opt
            && *expected_dim >= 0
            && i64::try_from(actual_dim).ok() != Some(*expected_dim)
        {
            return Err(LlmError::ShapeMismatch {
                name: spec.name.clone(),
                expected: format_spec_shape(&spec.dimensions),
                actual: format!("{actual:?}"),
            });
        }
    }

    Ok(())
}

fn format_spec_shape(dims: &[Option<i64>]) -> String {
    let parts = dims
        .iter()
        .map(|d| d.map_or_else(|| "dyn".to_owned(), |v| v.to_string()))
        .collect::<Vec<_>>();
    format!("[{}]", parts.join(", "))
}

/// Returns the ONNX execution providers actually compiled into `nsh-onnx` for this target,
/// immune to Cargo feature unification on `nsh-llm-common`.
#[must_use]
pub fn compiled_execution_providers() -> Vec<ExecutionProvider> {
    let mut eps = Vec::new();
    if cfg!(all(feature = "coreml", target_vendor = "apple")) {
        eps.push(ExecutionProvider::Metal);
        eps.push(ExecutionProvider::CoreMl);
    }
    if cfg!(all(feature = "directml", target_os = "windows")) {
        eps.push(ExecutionProvider::DirectMl);
    }
    if cfg!(all(feature = "nnapi", target_os = "android")) {
        eps.push(ExecutionProvider::Nnapi);
    }
    eps.push(ExecutionProvider::Cpu);
    eps
}

fn available_onnx_eps() -> Vec<ExecutionProvider> {
    compiled_execution_providers()
        .into_iter()
        .filter(|&ep| is_ep_runtime_available(ep))
        .collect()
}

fn is_ep_runtime_available(ep: ExecutionProvider) -> bool {
    match ep {
        ExecutionProvider::Cpu => ort::ep::CPU::is_available().unwrap_or(true),
        ExecutionProvider::Metal | ExecutionProvider::CoreMl => {
            #[cfg(all(feature = "coreml", target_vendor = "apple"))]
            {
                ort::ep::CoreML::is_available().unwrap_or(false)
            }
            #[cfg(not(all(feature = "coreml", target_vendor = "apple")))]
            {
                false
            }
        },
        ExecutionProvider::DirectMl => {
            #[cfg(all(feature = "directml", target_os = "windows"))]
            {
                ort::ep::DirectML::is_available().unwrap_or(false)
            }
            #[cfg(not(all(feature = "directml", target_os = "windows")))]
            {
                false
            }
        },
        ExecutionProvider::Nnapi => {
            #[cfg(all(feature = "nnapi", target_os = "android"))]
            {
                ort::ep::NNAPI::is_available().unwrap_or(false)
            }
            #[cfg(not(all(feature = "nnapi", target_os = "android")))]
            {
                false
            }
        },
        ExecutionProvider::Auto | ExecutionProvider::Vulkan => false,
    }
}

enum BuildSessionError {
    Accelerator(LlmError),
    Commit { ep: ExecutionProvider, err: ort::Error },
    Other(LlmError),
}

fn try_build_session(
    env: &Environment,
    source: &LoadSource<'_>,
    config: &OnnxSessionConfig,
    ep: ExecutionProvider,
) -> Result<Session, BuildSessionError> {
    let mut builder = Session::builder(env).map_err(|err| {
        BuildSessionError::Other(LlmError::ModelLoad {
            message: format!("failed to create ONNX session builder: {err}"),
        })
    })?;

    builder = builder
        .with_optimization_level(config.optimization.to_ort())
        .map_err(|err| {
            BuildSessionError::Other(LlmError::ModelLoad {
                message: format!("failed to configure ONNX graph optimization: {err}"),
            })
        })?;

    let intra_threads = config.intra_op_threads.or(config.accelerator.num_threads);
    if let Some(threads) = intra_threads {
        builder = builder.with_intra_threads(threads as usize).map_err(|err| {
            BuildSessionError::Other(LlmError::ModelLoad {
                message: format!("failed to configure intra-op threads: {err}"),
            })
        })?;
    }

    if let Some(threads) = config.inter_op_threads {
        check_ep_thread_compatibility(ep, Some(threads)).map_err(BuildSessionError::Accelerator)?;
        builder = builder
            .with_parallel_execution(threads > 1)
            .map_err(|err| {
                BuildSessionError::Other(LlmError::ModelLoad {
                    message: format!("failed to configure execution mode: {err}"),
                })
            })?
            .with_inter_threads(threads as usize)
            .map_err(|err| {
                BuildSessionError::Other(LlmError::ModelLoad {
                    message: format!("failed to configure inter-op threads: {err}"),
                })
            })?;
    }

    if should_disable_cpu_fallback(config, ep) {
        builder = builder.with_disable_cpu_fallback().map_err(|err| {
            BuildSessionError::Accelerator(LlmError::AcceleratorUnavailable {
                requested: ep,
                reason: format!("failed to disable CPU fallback for '{ep}': {err}"),
            })
        })?;
    }

    check_ep_source_compatibility(ep, source).map_err(BuildSessionError::Accelerator)?;
    check_ep_device_id_compatibility(ep, config.accelerator.device_id)
        .map_err(BuildSessionError::Accelerator)?;

    builder = configure_execution_provider(builder, ep, config.accelerator.device_id).map_err(|err| {
        if ep.is_hardware() {
            BuildSessionError::Accelerator(err)
        } else {
            BuildSessionError::Other(err)
        }
    })?;

    let commit_res = match source {
        LoadSource::File(path) => builder.commit_from_file(path),
        LoadSource::Bytes(bytes) => builder.commit_from_memory(bytes),
        LoadSource::AuthorizedFileBytes {
            bytes,
            external_files,
        } => {
            // ORT's `AddExternalInitializersFromFilesInMemory` normalizes registered keys (e.g.
            // `./ext_bias.bin` -> `ext_bias.bin`) while `Graph::InjectExternalInitializersFromFilesInMemory`
            // looks up the raw `TensorProto` `location` string. Alias non-canonical external
            // locations to clean flat in-memory keys in both the protobuf copy and registration table.
            let mut replacements = HashMap::new();
            let mut used_names: HashSet<String> = external_files.iter().map(|(loc, _)| loc.clone()).collect();
            let mut alias_counter = 0usize;
            for (location, _) in *external_files {
                if external_location_needs_in_memory_alias(location) {
                    let alias = loop {
                        let candidate = format!("__nsh_ext_{alias_counter}.bin");
                        alias_counter += 1;
                        if used_names.insert(candidate.clone()) {
                            break candidate;
                        }
                    };
                    replacements.insert(location.clone(), alias);
                }
            }
            let commit_bytes = if replacements.is_empty() {
                Cow::Borrowed(*bytes)
            } else {
                match rewrite_top_level_external_data_locations(bytes, &replacements) {
                    Ok(rewritten) => Cow::Owned(rewritten),
                    Err(err) => return Err(BuildSessionError::Other(err)),
                }
            };
            for (location, buffer) in *external_files {
                let key = replacements
                    .get(location)
                    .map_or(location.as_str(), String::as_str);
                builder = builder
                    .with_external_initializer_file_in_memory(Path::new(key), Arc::clone(buffer))
                    .map_err(|err| {
                        BuildSessionError::Other(LlmError::ModelLoad {
                            message: format!(
                                "failed to register external tensor data '{location}' in memory: {err}"
                            ),
                        })
                    })?;
            }
            builder.commit_from_memory(&commit_bytes)
        },
    };

    commit_res.map_err(|err| BuildSessionError::Commit { ep, err })
}

fn configure_execution_provider(
    builder: SessionBuilder,
    ep: ExecutionProvider,
    device_id: Option<i32>,
) -> Result<SessionBuilder, LlmError> {
    match ep {
        ExecutionProvider::Cpu => builder
            .with_execution_providers([ort::ep::CPU::default().build()])
            .map_err(|err| LlmError::ModelLoad {
                message: format!("failed to configure CPU execution provider: {err}"),
            }),
        ExecutionProvider::Metal => {
            #[cfg(all(feature = "coreml", target_vendor = "apple"))]
            {
                let _ = device_id;
                let dispatch = ort::ep::CoreML::default()
                    .with_compute_units(ort::ep::coreml::ComputeUnits::CPUAndGPU)
                    .build()
                    .error_on_failure();
                builder
                    .with_execution_providers([dispatch])
                    .map_err(|err| LlmError::AcceleratorUnavailable {
                        requested: ExecutionProvider::Metal,
                        reason: err.to_string(),
                    })
            }
            #[cfg(not(all(feature = "coreml", target_vendor = "apple")))]
            {
                let _ = (builder, device_id);
                Err(LlmError::AcceleratorUnavailable {
                    requested: ExecutionProvider::Metal,
                    reason: "CoreML/Metal execution provider is not compiled for this target".to_owned(),
                })
            }
        },
        ExecutionProvider::CoreMl => {
            #[cfg(all(feature = "coreml", target_vendor = "apple"))]
            {
                let _ = device_id;
                let dispatch = ort::ep::CoreML::default().build().error_on_failure();
                builder
                    .with_execution_providers([dispatch])
                    .map_err(|err| LlmError::AcceleratorUnavailable {
                        requested: ExecutionProvider::CoreMl,
                        reason: err.to_string(),
                    })
            }
            #[cfg(not(all(feature = "coreml", target_vendor = "apple")))]
            {
                let _ = (builder, device_id);
                Err(LlmError::AcceleratorUnavailable {
                    requested: ExecutionProvider::CoreMl,
                    reason: "CoreML execution provider is not compiled for this target".to_owned(),
                })
            }
        },
        ExecutionProvider::DirectMl => {
            #[cfg(all(feature = "directml", target_os = "windows"))]
            {
                let mut dml = ort::ep::DirectML::default();
                if let Some(id) = device_id {
                    dml = dml.with_device_id(id);
                }
                let dispatch = dml.build().error_on_failure();
                builder
                    .with_execution_providers([dispatch])
                    .map_err(|err| LlmError::AcceleratorUnavailable {
                        requested: ExecutionProvider::DirectMl,
                        reason: err.to_string(),
                    })
            }
            #[cfg(not(all(feature = "directml", target_os = "windows")))]
            {
                let _ = (builder, device_id);
                Err(LlmError::AcceleratorUnavailable {
                    requested: ExecutionProvider::DirectMl,
                    reason: "DirectML execution provider is not compiled for this target".to_owned(),
                })
            }
        },
        ExecutionProvider::Nnapi => {
            #[cfg(all(feature = "nnapi", target_os = "android"))]
            {
                let _ = device_id;
                let dispatch = ort::ep::NNAPI::default().build().error_on_failure();
                builder
                    .with_execution_providers([dispatch])
                    .map_err(|err| LlmError::AcceleratorUnavailable {
                        requested: ExecutionProvider::Nnapi,
                        reason: err.to_string(),
                    })
            }
            #[cfg(not(all(feature = "nnapi", target_os = "android")))]
            {
                let _ = (builder, device_id);
                Err(LlmError::AcceleratorUnavailable {
                    requested: ExecutionProvider::Nnapi,
                    reason: "NNAPI execution provider is not compiled for this target".to_owned(),
                })
            }
        },
        other => {
            let _ = (builder, device_id);
            Err(LlmError::AcceleratorUnavailable {
                requested: other,
                reason: format!("execution provider '{other}' is unsupported by ONNX Runtime"),
            })
        },
    }
}

fn extract_metadata(
    session: &Session,
    active_provider: ExecutionProvider,
    requested_provider: ExecutionProvider,
) -> SessionMetadata {
    let inputs = session.inputs().iter().map(outlet_to_spec).collect();
    let outputs = session.outputs().iter().map(outlet_to_spec).collect();

    let (producer, graph_name) = match session.metadata() {
        Ok(meta) => (meta.producer().filter(|s| !s.is_empty()), meta.name().filter(|s| !s.is_empty())),
        Err(_) => (None, None),
    };

    SessionMetadata {
        active_provider,
        requested_provider,
        inputs,
        outputs,
        producer,
        graph_name,
    }
}

fn outlet_to_spec(outlet: &Outlet) -> TensorSpec {
    let (dtype, dimensions, optional) = unwrap_value_type(outlet.dtype());

    TensorSpec {
        name: outlet.name().to_owned(),
        dtype,
        dimensions,
        optional,
    }
}

const fn should_disable_cpu_fallback(config: &OnnxSessionConfig, ep: ExecutionProvider) -> bool {
    matches!(config.accelerator.policy, AcceleratorPolicy::Strict)
        && config.accelerator.provider.is_hardware()
        && ep.is_hardware()
}

fn check_ep_source_compatibility(ep: ExecutionProvider, source: &LoadSource<'_>) -> Result<(), LlmError> {
    if matches!(source, LoadSource::Bytes(_))
        && matches!(ep, ExecutionProvider::CoreMl | ExecutionProvider::Metal)
    {
        return Err(LlmError::AcceleratorUnavailable {
            requested: ep,
            reason: format!(
                "ONNX execution provider '{ep}' compiles CoreML models to temporary disk artifacts and is disallowed for strictly in-memory load_bytes"
            ),
        });
    }
    Ok(())
}

fn check_ep_device_id_compatibility(ep: ExecutionProvider, device_id: Option<i32>) -> Result<(), LlmError> {
    if let Some(id) = device_id
        && matches!(
            ep,
            ExecutionProvider::CoreMl | ExecutionProvider::Metal | ExecutionProvider::Nnapi
        )
    {
        return Err(LlmError::AcceleratorUnavailable {
            requested: ep,
            reason: format!(
                "ONNX execution provider '{ep}' does not support explicit device_id selection (requested device_id={id})"
            ),
        });
    }
    Ok(())
}

fn check_ep_thread_compatibility(
    ep: ExecutionProvider,
    inter_op_threads: Option<u32>,
) -> Result<(), LlmError> {
    if ep == ExecutionProvider::DirectMl && inter_op_threads.is_some_and(|threads| threads > 1) {
        return Err(LlmError::AcceleratorUnavailable {
            requested: ExecutionProvider::DirectMl,
            reason: "DirectML execution provider does not support parallel inter-op execution (inter_op_threads > 1)".to_owned(),
        });
    }
    Ok(())
}

fn unwrap_ort_element_type(mut value_type: &ValueType) -> OrtInputKind {
    while let ValueType::Optional(inner) = value_type {
        value_type = inner;
    }
    match value_type {
        ValueType::Tensor { ty, .. } => OrtInputKind::Tensor(*ty),
        ValueType::Sequence(_) => OrtInputKind::NonTensor("sequence"),
        ValueType::Map { .. } => OrtInputKind::NonTensor("map"),
        _ => OrtInputKind::NonTensor("non-tensor"),
    }
}

fn unwrap_value_type(mut value_type: &ValueType) -> (Option<TensorDType>, Vec<Option<i64>>, bool) {
    let mut optional = false;
    while let ValueType::Optional(inner) = value_type {
        optional = true;
        value_type = inner;
    }

    match value_type {
        ValueType::Tensor { ty, shape, .. } => {
            let dims = shape
                .iter()
                .map(|&d| if d < 0 { None } else { Some(d) })
                .collect();
            (TensorDType::from_ort(*ty), dims, optional)
        },
        _ => (None, Vec::new(), optional),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use nsh_llm_common::{AcceleratorConfig, AcceleratorPolicy, ExecutionProvider, LlmError};

    use super::{
        LoadSource, OnnxSessionConfig, check_ep_device_id_compatibility, check_ep_source_compatibility,
        check_ep_thread_compatibility, materialize_private_model_snapshot,
        normalize_snapshot_relative_location, should_disable_cpu_fallback,
    };

    #[test]
    fn private_model_snapshot_isolates_model_and_cleans_up_on_drop() {
        assert!(normalize_snapshot_relative_location("../escape.bin").is_err());
        assert!(normalize_snapshot_relative_location("/abs/weights.bin").is_err());
        assert_eq!(
            normalize_snapshot_relative_location("nested/./weights.bin").expect("valid relative location"),
            Path::new("nested/weights.bin")
        );

        let dir = tempfile::tempdir().expect("create tempdir");
        let path = dir.path().join("model.onnx");
        // Minimal empty ModelProto (ir_version = 9)
        std::fs::write(&path, [0x08, 0x09]).expect("write model");
        let mut handle = std::fs::File::open(&path).expect("open model");
        let snap = materialize_private_model_snapshot(&mut handle, dir.path()).expect("create snapshot");
        let snap_dir = snap.root_dir.clone();
        assert!(snap.model_path.is_file());
        assert_eq!(std::fs::read(&snap.model_path).expect("read snap"), vec![0x08, 0x09]);

        // Overwriting the original file on disk does not mutate the isolated snapshot.
        std::fs::write(&path, [0x08, 0x0a]).expect("overwrite original");
        assert_eq!(
            std::fs::read(&snap.model_path).expect("read snap after overwrite"),
            vec![0x08, 0x09]
        );

        drop(snap);
        assert!(!snap_dir.exists(), "snapshot directory must be removed on Drop");
    }

    #[test]
    fn strict_hardware_disables_cpu_fallback_while_fallback_and_cpu_allow_it() {
        let strict_dml = OnnxSessionConfig {
            accelerator: AcceleratorConfig {
                provider: ExecutionProvider::DirectMl,
                policy: AcceleratorPolicy::Strict,
                ..AcceleratorConfig::default()
            },
            ..OnnxSessionConfig::default()
        };
        assert!(should_disable_cpu_fallback(&strict_dml, ExecutionProvider::DirectMl));
        assert!(!should_disable_cpu_fallback(&strict_dml, ExecutionProvider::Cpu));

        let fallback_dml = OnnxSessionConfig {
            accelerator: AcceleratorConfig {
                provider: ExecutionProvider::DirectMl,
                policy: AcceleratorPolicy::Fallback,
                ..AcceleratorConfig::default()
            },
            ..OnnxSessionConfig::default()
        };
        assert!(!should_disable_cpu_fallback(&fallback_dml, ExecutionProvider::DirectMl));

        let auto_strict = OnnxSessionConfig {
            accelerator: AcceleratorConfig {
                provider: ExecutionProvider::Auto,
                policy: AcceleratorPolicy::Strict,
                ..AcceleratorConfig::default()
            },
            ..OnnxSessionConfig::default()
        };
        assert!(!should_disable_cpu_fallback(&auto_strict, ExecutionProvider::DirectMl));
    }

    #[test]
    fn directml_parallel_inter_op_reports_accelerator_unavailable_so_fallback_reaches_cpu() {
        assert!(check_ep_thread_compatibility(ExecutionProvider::DirectMl, None).is_ok());
        assert!(check_ep_thread_compatibility(ExecutionProvider::DirectMl, Some(1)).is_ok());
        assert!(check_ep_thread_compatibility(ExecutionProvider::Cpu, Some(4)).is_ok());
        assert!(matches!(
            check_ep_thread_compatibility(ExecutionProvider::DirectMl, Some(4)),
            Err(LlmError::AcceleratorUnavailable {
                requested: ExecutionProvider::DirectMl,
                ..
            })
        ));
    }

    #[test]
    fn explicit_device_id_on_coreml_metal_nnapi_reports_accelerator_unavailable() {
        for ep in [
            ExecutionProvider::CoreMl,
            ExecutionProvider::Metal,
            ExecutionProvider::Nnapi,
        ] {
            assert!(check_ep_device_id_compatibility(ep, None).is_ok());
            for id in [0, 1, i32::MAX] {
                assert!(matches!(
                    check_ep_device_id_compatibility(ep, Some(id)),
                    Err(LlmError::AcceleratorUnavailable { requested, .. }) if requested == ep
                ));
            }
        }

        // DirectML natively supports device_id selection; CPU ignores hardware device_id for fallback.
        for ep in [ExecutionProvider::DirectMl, ExecutionProvider::Cpu] {
            assert!(check_ep_device_id_compatibility(ep, None).is_ok());
            assert!(check_ep_device_id_compatibility(ep, Some(0)).is_ok());
            assert!(check_ep_device_id_compatibility(ep, Some(2)).is_ok());
        }
    }

    #[test]
    fn coreml_and_metal_are_disallowed_for_in_memory_bytes_and_allowed_for_file() {
        let bytes_source = LoadSource::Bytes(&[]);
        let file_source = LoadSource::File(Path::new("/tmp/model.onnx"));

        for ep in [ExecutionProvider::CoreMl, ExecutionProvider::Metal] {
            assert!(matches!(
                check_ep_source_compatibility(ep, &bytes_source),
                Err(LlmError::AcceleratorUnavailable { requested, .. }) if requested == ep
            ));
            assert!(check_ep_source_compatibility(ep, &file_source).is_ok());
        }

        for ep in [
            ExecutionProvider::Cpu,
            ExecutionProvider::DirectMl,
            ExecutionProvider::Nnapi,
        ] {
            assert!(check_ep_source_compatibility(ep, &bytes_source).is_ok());
            assert!(check_ep_source_compatibility(ep, &file_source).is_ok());
        }
    }

    #[test]
    fn snapshot_model_name_avoids_external_weight_directory_prefix_collisions() {
        use std::collections::HashSet;
        use std::path::PathBuf;

        use super::{SNAPSHOT_MODEL_FILENAME, choose_collision_free_snapshot_model_name};

        let mut used = HashSet::new();
        used.insert(PathBuf::from(format!(
            "{}/weights.bin",
            SNAPSHOT_MODEL_FILENAME.to_ascii_uppercase()
        )));
        used.insert(PathBuf::from(".nsh_onnx_snapshot_model_0.onnx/shard0.bin"));
        used.insert(PathBuf::from(".NSH_ONNX_SNAPSHOT_MODEL_1.ONNX/shard1.bin"));
        let chosen = choose_collision_free_snapshot_model_name(&used);
        assert_eq!(chosen, ".nsh_onnx_snapshot_model_2.onnx");
    }
}
