//! ONNX Runtime dynamic library initialization and execution provider discovery.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use nsh_llm_common::offline::validate_local_path_for_os;
use nsh_llm_common::{LlmError, validate_local_file, validate_local_path};
use ort::environment::Environment;

/// Process-wide configuration for initializing the ONNX Runtime dynamic library.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnnxRuntimeConfig {
    /// Explicit local path to the ONNX Runtime shared library.
    pub library_path: Option<PathBuf>,
    /// Whether `ORT_DYLIB_PATH` may be consulted when `library_path` is `None`.
    pub allow_env_override: bool,
}

impl Default for OnnxRuntimeConfig {
    fn default() -> Self {
        Self {
            library_path: None,
            allow_env_override: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LoadedModuleIdentity {
    canonical_path: PathBuf,
    #[cfg(unix)]
    dev_ino: (u64, u64),
    #[cfg(windows)]
    file_id: (u32, u32, u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum LoadedLibrary {
    Canonical(LoadedModuleIdentity),
    UnresolvedSystemDefault,
}

struct InitializedRuntime {
    library: LoadedLibrary,
    env: Environment,
}

static RUNTIME: OnceLock<InitializedRuntime> = OnceLock::new();
static INIT_MUTEX: Mutex<()> = Mutex::new(());

/// Initializes the process-wide ONNX Runtime environment if not already initialized.
///
/// Calling `init_runtime` again with `library_path: None` or with a path resolving to the same
/// library returns the existing environment idempotently. Passing a different `library_path`
/// after initialization (or when the initial dynamic loader path cannot be resolved to a file)
/// returns [`LlmError::ModelLoad`].
pub fn init_runtime(config: &OnnxRuntimeConfig) -> Result<&'static Environment, LlmError> {
    if config.library_path.is_none()
        && let Some(runtime) = RUNTIME.get()
    {
        return Ok(&runtime.env);
    }

    let requested_path = if let Some(path) = &config.library_path {
        Some(validate_and_canonicalize_library_file(path, cfg!(windows))?)
    } else {
        None
    };

    let _guard = INIT_MUTEX.lock().map_err(|_| LlmError::ModelLoad {
        message: "ONNX Runtime initialization mutex poisoned".to_owned(),
    })?;

    if let Some(runtime) = RUNTIME.get() {
        if let Some(requested) = requested_path {
            verify_cached_library_matches_request(&runtime.library, &requested)?;
        }
        return Ok(&runtime.env);
    }

    // Detect if another caller in this process already loaded `G_ORT_LIB` before `nsh-onnx`,
    // including renamed `.so`/`.dylib`/`.dll` libraries on Linux, macOS, and Windows.
    if is_ort_already_loaded() {
        let loaded = if let Some(existing) = resolve_loaded_ort_module_identity() {
            if let Some(requested) = &requested_path
                && !module_identity_matches_path(&existing, requested)
            {
                return Err(LlmError::ModelLoad {
                    message: "ONNX Runtime already loaded externally with a different library path"
                        .to_owned(),
                });
            }
            LoadedLibrary::Canonical(existing)
        } else {
            if requested_path.is_some() {
                return Err(LlmError::ModelLoad {
                    message:
                        "ONNX Runtime already loaded externally; explicit library path cannot be verified"
                            .to_owned(),
                });
            }
            LoadedLibrary::UnresolvedSystemDefault
        };

        let env = ort::init()
            .with_name("nsh-onnx")
            .with_telemetry(false)
            .build()
            .map_err(|err| LlmError::ModelLoad {
                message: format!("failed to create ONNX Runtime environment: {err}"),
            })?;
        let _ = RUNTIME.set(InitializedRuntime { library: loaded, env });
        return RUNTIME
            .get()
            .map(|runtime| &runtime.env)
            .ok_or_else(|| LlmError::ModelLoad {
                message: "ONNX Runtime initialization state missing".to_owned(),
            });
    }

    let resolved_path = match &requested_path {
        Some(path) => path.clone(),
        None => resolve_default_library_path(config.allow_env_override)?,
    };

    let builder = ort::init_from(&resolved_path).map_err(|err| LlmError::ModelLoad {
        message: format!("failed to load ONNX Runtime library '{}': {err}", resolved_path.display()),
    })?;

    // Verify the actually loaded ORT shared module BEFORE building the environment or caching
    // `RUNTIME`, catching any concurrent external `ort::init_from(...)` that raced after
    // `is_ort_already_loaded()`.
    let loaded =
        verify_post_init_loaded_library(requested_path.as_deref(), resolve_loaded_ort_module_identity())?;

    let env = builder
        .with_name("nsh-onnx")
        .with_telemetry(false)
        .build()
        .map_err(|err| LlmError::ModelLoad {
            message: format!("failed to create ONNX Runtime environment: {err}"),
        })?;

    let _ = RUNTIME.set(InitializedRuntime { library: loaded, env });

    RUNTIME
        .get()
        .map(|runtime| &runtime.env)
        .ok_or_else(|| LlmError::ModelLoad {
            message: "ONNX Runtime initialization state missing".to_owned(),
        })
}

/// Registers a host-created ONNX Runtime [`Environment`] with `nsh-onnx`.
///
/// Use this when the host process already initialized ONNX Runtime via `ort::init()` or
/// `ort::init_from(...).build()` before calling into `nsh-onnx`, because `ort` permits only one
/// [`Environment`] per process. Borrows `env` so validation failures never drop the host's last
/// handle. The supplied `env` must not configure environment-level execution providers (so
/// `nsh-onnx` can enforce per-session EP selection and CPU fallback cleanly), and the caller is
/// responsible for ensuring it complies with the application's offline/telemetry policy (for
/// example, `.with_telemetry(false)`).
pub fn init_runtime_with_environment(
    env: &Environment,
    config: &OnnxRuntimeConfig,
) -> Result<&'static Environment, LlmError> {
    use ort::AsPointer as _;

    if !env.execution_providers().is_empty() {
        return Err(LlmError::InvalidInput {
            message: "host ONNX Runtime Environment must not register environment-level execution providers; configure execution providers per session via OnnxSessionConfig".to_owned(),
        });
    }

    let requested_path = if let Some(path) = &config.library_path {
        Some(validate_and_canonicalize_library_file(path, cfg!(windows))?)
    } else {
        None
    };

    let _guard = INIT_MUTEX.lock().map_err(|_| LlmError::ModelLoad {
        message: "ONNX Runtime initialization mutex poisoned".to_owned(),
    })?;

    if let Some(runtime) = RUNTIME.get() {
        if let Some(requested) = requested_path {
            verify_cached_library_matches_request(&runtime.library, &requested)?;
        }
        if env.ptr() != runtime.env.ptr() {
            return Err(LlmError::ModelLoad {
                message: "ONNX Runtime is already initialized with a different Environment instance"
                    .to_owned(),
            });
        }
        return Ok(&runtime.env);
    }

    let loaded = if let Some(existing) = resolve_loaded_ort_module_identity() {
        if let Some(requested) = &requested_path
            && !module_identity_matches_path(&existing, requested)
        {
            return Err(LlmError::ModelLoad {
                message: "ONNX Runtime already loaded externally with a different library path".to_owned(),
            });
        }
        LoadedLibrary::Canonical(existing)
    } else {
        if requested_path.is_some() {
            return Err(LlmError::ModelLoad {
                message: "ONNX Runtime already loaded externally; explicit library path cannot be verified"
                    .to_owned(),
            });
        }
        LoadedLibrary::UnresolvedSystemDefault
    };

    let _ = RUNTIME.set(InitializedRuntime {
        library: loaded,
        env: env.clone(),
    });
    RUNTIME
        .get()
        .map(|runtime| &runtime.env)
        .ok_or_else(|| LlmError::ModelLoad {
            message: "ONNX Runtime initialization state missing".to_owned(),
        })
}

/// Ensures ONNX Runtime is initialized and returns the available ONNX Runtime execution provider names.
pub fn available_providers() -> Result<Vec<String>, LlmError> {
    use ort::ep::ExecutionProvider as _;

    let env = init_runtime(&OnnxRuntimeConfig::default())?;
    let mut providers = Vec::new();

    if ort::ep::CPU::is_available().unwrap_or(false) {
        push_unique(&mut providers, ort::ep::CPU::NAME);
    }

    #[cfg(feature = "coreml")]
    if ort::ep::CoreML::is_available().unwrap_or(false) {
        push_unique(&mut providers, ort::ep::CoreML::NAME);
    }

    #[cfg(feature = "directml")]
    if ort::ep::DirectML::is_available().unwrap_or(false) {
        push_unique(&mut providers, ort::ep::DirectML::NAME);
    }

    #[cfg(feature = "nnapi")]
    if ort::ep::NNAPI::is_available().unwrap_or(false) {
        push_unique(&mut providers, ort::ep::NNAPI::NAME);
    }

    #[cfg(feature = "openvino")]
    if ort::ep::OpenVINO::is_available().unwrap_or(false) {
        push_unique(&mut providers, ort::ep::OpenVINO::NAME);
    }

    #[cfg(feature = "cuda")]
    if ort::ep::CUDA::is_available().unwrap_or(false) {
        push_unique(&mut providers, ort::ep::CUDA::NAME);
    }

    #[cfg(feature = "webgpu")]
    if ort::ep::WebGPU::is_available().unwrap_or(false) {
        push_unique(&mut providers, ort::ep::WebGPU::NAME);
    }

    #[cfg(feature = "xnnpack")]
    if ort::ep::XNNPACK::is_available().unwrap_or(false) {
        push_unique(&mut providers, ort::ep::XNNPACK::NAME);
    }

    for device in env.devices() {
        if let Ok(ep_name) = device.ep() {
            push_unique(&mut providers, ep_name);
        }
    }

    Ok(providers)
}

fn verify_cached_library_matches_request(cached: &LoadedLibrary, requested: &Path) -> Result<(), LlmError> {
    match cached {
        LoadedLibrary::Canonical(loaded) => {
            if !module_identity_matches_path(loaded, requested) {
                return Err(LlmError::ModelLoad {
                    message: "ONNX Runtime already initialized with a different library path or file"
                        .to_owned(),
                });
            }
            #[cfg(target_os = "linux")]
            {
                let live = resolve_loaded_ort_module_identity().ok_or_else(|| LlmError::ModelLoad {
                    message: "ONNX Runtime loaded module has been replaced or unlinked since initialization"
                        .to_owned(),
                })?;
                if live.dev_ino != loaded.dev_ino {
                    return Err(LlmError::ModelLoad {
                        message: "ONNX Runtime loaded module no longer matches the requested library"
                            .to_owned(),
                    });
                }
            }
            Ok(())
        },
        LoadedLibrary::UnresolvedSystemDefault => Err(LlmError::ModelLoad {
            message: "ONNX Runtime already initialized via system default lookup; explicit library path cannot be verified".to_owned(),
        }),
    }
}

fn module_identity_matches_path(loaded: &LoadedModuleIdentity, requested: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        std::fs::metadata(requested)
            .is_ok_and(|meta| meta.is_file() && (meta.dev(), meta.ino()) == loaded.dev_ino)
    }
    #[cfg(windows)]
    {
        requested == loaded.canonical_path
            && windows_file_identity(requested).is_some_and(|id| id == loaded.file_id)
    }
    #[cfg(not(any(unix, windows)))]
    {
        requested == loaded.canonical_path && requested.is_file()
    }
}

fn verify_post_init_loaded_library(
    requested_path: Option<&Path>,
    actual_module: Option<LoadedModuleIdentity>,
) -> Result<LoadedLibrary, LlmError> {
    if let Some(actual) = actual_module {
        if let Some(requested) = requested_path
            && !module_identity_matches_path(&actual, requested)
        {
            return Err(LlmError::ModelLoad {
                message: "ONNX Runtime was loaded with a different library path".to_owned(),
            });
        }
        return Ok(LoadedLibrary::Canonical(actual));
    }
    if requested_path.is_some() {
        return Err(LlmError::ModelLoad {
            message: "ONNX Runtime loaded module path could not be verified against explicit library_path"
                .to_owned(),
        });
    }
    Ok(LoadedLibrary::UnresolvedSystemDefault)
}

fn push_unique(providers: &mut Vec<String>, name: &str) {
    if !providers.iter().any(|existing| existing == name) {
        providers.push(name.to_owned());
    }
}

fn resolve_default_library_path(allow_env_override: bool) -> Result<PathBuf, LlmError> {
    let current_dir = std::env::current_dir().ok();
    if allow_env_override
        && let Some(raw) = std::env::var_os("ORT_DYLIB_PATH")
        && !raw.is_empty()
    {
        if let Some(raw_str) = raw.to_str() {
            validate_local_path(raw_str)?;
        } else {
            validate_local_path(&raw.to_string_lossy())?;
        }
        let path = PathBuf::from(&raw);
        if cfg!(windows)
            && path.is_relative()
            && let Some(cwd) = current_dir.as_deref()
        {
            validate_path_lexically(cwd, true)?;
        }
        if path.exists() {
            return validate_and_canonicalize_library_file(&path, cfg!(windows));
        }
        return resolve_in_search_paths_or_self(&path, current_dir.as_deref());
    }

    resolve_in_search_paths_or_self(Path::new(default_dylib_name()), current_dir.as_deref())
}

fn resolve_in_search_paths_or_self(path: &Path, current_dir: Option<&Path>) -> Result<PathBuf, LlmError> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    let env_dirs = loader_env_search_dirs();
    resolve_relative_library_path(path, exe_dir.as_deref(), current_dir, env_dirs, cfg!(windows))
}

fn loader_env_search_dirs() -> Vec<PathBuf> {
    let env_var = if cfg!(target_vendor = "apple") {
        "DYLD_LIBRARY_PATH"
    } else if cfg!(unix) {
        "LD_LIBRARY_PATH"
    } else if cfg!(windows) {
        "PATH"
    } else {
        return Vec::new();
    };

    std::env::var_os(env_var)
        .map(|dirs| std::env::split_paths(&dirs).collect())
        .unwrap_or_default()
}

fn resolve_relative_library_path(
    path: &Path,
    exe_dir: Option<&Path>,
    current_dir: Option<&Path>,
    env_dirs: impl IntoIterator<Item = PathBuf>,
    is_windows: bool,
) -> Result<PathBuf, LlmError> {
    if !path.is_relative() {
        return Ok(path.to_path_buf());
    }

    let mut blocked_exe_offline: Option<String> = None;
    if let Some(dir) = exe_dir {
        match validate_path_lexically(dir, is_windows) {
            Ok(()) => {
                let candidate = dir.join(path);
                match validate_path_lexically(&candidate, is_windows) {
                    Ok(()) if candidate.is_file() => {
                        match validate_and_canonicalize_library_file(&candidate, is_windows) {
                            Ok(resolved) => return Ok(resolved),
                            Err(LlmError::OfflinePolicyViolation { target }) => {
                                blocked_exe_offline = Some(target);
                            },
                            Err(err) => return Err(err),
                        }
                    },
                    Ok(()) => {},
                    Err(LlmError::OfflinePolicyViolation { target }) => {
                        blocked_exe_offline = Some(target);
                    },
                    Err(_) => {},
                }
            },
            Err(LlmError::OfflinePolicyViolation { target }) => {
                blocked_exe_offline = Some(target);
            },
            Err(_) => {},
        }
    }

    if let Some(found) = search_library_in_dirs(env_dirs, path, current_dir, is_windows)? {
        return Ok(found);
    }

    // Refuse to pass a bare filename to `ort::init_from` when the executable resides on a
    // disallowed network directory (e.g. Windows UNC share), since `ort::load_library` joins
    // relative filenames against `current_exe().parent()`.
    if let Some(target) = blocked_exe_offline {
        return Err(LlmError::OfflinePolicyViolation { target });
    }

    // On Windows, `LoadLibraryExW` probes the current working directory when given a bare filename;
    // reject falling through if `current_dir` points to a network share.
    if is_windows && let Some(cwd) = current_dir {
        validate_path_lexically(cwd, true)?;
    }

    Ok(path.to_path_buf())
}

fn search_library_in_dirs(
    dirs: impl IntoIterator<Item = PathBuf>,
    path: &Path,
    current_dir: Option<&Path>,
    is_windows: bool,
) -> Result<Option<PathBuf>, LlmError> {
    let mut blocked_offline_dir: Option<String> = None;

    for dir in dirs {
        if dir.as_os_str().is_empty() {
            continue;
        }
        // Pure lexical offline check before touching filesystem metadata (`is_file`/`exists`),
        // preventing implicit Windows UNC/SMB network queries or timeouts.
        match validate_path_lexically(&dir, is_windows) {
            Ok(()) => {},
            Err(LlmError::OfflinePolicyViolation { target }) => {
                blocked_offline_dir.get_or_insert(target);
                continue;
            },
            Err(_) => continue,
        }

        if is_windows && dir.is_relative() && !has_windows_drive_prefix(&dir) {
            let Some(cwd) = current_dir else {
                continue;
            };
            match validate_path_lexically(cwd, true)
                .and_then(|()| validate_path_lexically(&cwd.join(&dir), true))
            {
                Ok(()) => {},
                Err(LlmError::OfflinePolicyViolation { target }) => {
                    blocked_offline_dir.get_or_insert(target);
                    continue;
                },
                Err(_) => continue,
            }
        }

        let candidate = dir.join(path);
        match validate_path_lexically(&candidate, is_windows) {
            Ok(()) => {},
            Err(LlmError::OfflinePolicyViolation { target }) => {
                blocked_offline_dir.get_or_insert(target);
                continue;
            },
            Err(_) => continue,
        }

        if candidate.is_file() {
            match validate_and_canonicalize_library_file(&candidate, is_windows) {
                Ok(resolved) => return Ok(Some(resolved)),
                Err(LlmError::OfflinePolicyViolation { target }) => {
                    blocked_offline_dir.get_or_insert(target);
                    continue;
                },
                Err(err) => return Err(err),
            }
        }
    }

    // If no local library was found and the loader search path contained a disallowed network
    // directory (such as a Windows UNC share in `PATH`), refuse to fall through to the OS loader
    // with a bare filename, which would otherwise probe that network directory.
    if let Some(target) = blocked_offline_dir {
        return Err(LlmError::OfflinePolicyViolation { target });
    }

    Ok(None)
}

fn validate_and_canonicalize_library_file(path: &Path, is_windows: bool) -> Result<PathBuf, LlmError> {
    validate_path_lexically(path, is_windows)?;
    let valid = validate_local_file(path)?;
    let canonical = canonicalize_or_self(&valid);
    validate_path_lexically(&canonical, is_windows)?;
    Ok(canonical)
}

fn has_windows_drive_prefix(path: &Path) -> bool {
    let raw = path.to_string_lossy();
    let bytes = raw.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

fn validate_path_lexically(path: &Path, is_windows: bool) -> Result<(), LlmError> {
    if path.as_os_str().is_empty() {
        return Err(LlmError::InvalidInput {
            message: "path must not be empty".to_owned(),
        });
    }
    if let Some(raw) = path.to_str() {
        validate_local_path_for_os(raw, is_windows)?;
    } else {
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt as _;
            if path.as_os_str().as_bytes().contains(&0) {
                return Err(LlmError::InvalidInput {
                    message: "path must not contain NUL bytes".to_owned(),
                });
            }
        }
        let lossy = path.to_string_lossy();
        validate_local_path_for_os(&lossy, is_windows)?;
    }
    Ok(())
}

/// Probes whether `ort`'s process-wide dynamic library handle (`G_ORT_LIB`) is already initialized
/// without loading any library or touching the filesystem.
///
/// An absolute sentinel path containing an interior NUL is rejected in-memory by `libloading`
/// before any OS loader syscall when `G_ORT_LIB` is unset, while `ort::init_from` short-circuits
/// to `Ok` when `G_ORT_LIB` was already initialized externally.
fn is_ort_already_loaded() -> bool {
    let sentinel = if cfg!(windows) {
        Path::new("C:\\\0nsh-onnx-preinit-probe")
    } else {
        Path::new("/\0nsh-onnx-preinit-probe")
    };
    ort::init_from(sentinel).is_ok()
}

/// Resolves the canonical filesystem identity of the shared library actually defining `ort::api()`.
///
/// On Linux, inspects `/proc/self/maps` as raw bytes by exact code address (preserving non-UTF-8
/// filenames elsewhere in `/proc/self/maps` and reading the kernel-opened backing `d_path`,
/// unaffected by later symlink retargeting) and verifies `st_ino` against the backing file.
/// Must only be called after confirming `ort` has loaded its dynamic library.
#[cfg(target_os = "linux")]
fn resolve_loaded_ort_module_identity() -> Option<LoadedModuleIdentity> {
    let fn_addr = ort::api().CreateEnv as usize as u64;
    let maps = std::fs::read("/proc/self/maps").ok()?;
    let (expected_dev, expected_ino, raw_path) = parse_proc_maps_entry_for_addr(&maps, fn_addr)?;
    verify_linux_mapped_module(raw_path, expected_dev, expected_ino)
}

#[cfg(any(target_os = "linux", test))]
fn parse_proc_maps_entry_for_addr(maps: &[u8], addr: u64) -> Option<((u32, u32), u64, &[u8])> {
    for raw_line in maps.split(|&b| b == b'\n') {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line.is_empty() {
            continue;
        }
        let Some((range_bytes, rest)) = next_ascii_field(line) else {
            continue;
        };
        let Some(range_str) = core::str::from_utf8(range_bytes).ok() else {
            continue;
        };
        let Some((start_hex, end_hex)) = range_str.split_once('-') else {
            continue;
        };
        let Ok(start) = u64::from_str_radix(start_hex, 16) else {
            continue;
        };
        let Ok(end) = u64::from_str_radix(end_hex, 16) else {
            continue;
        };
        if addr < start || addr >= end {
            continue;
        }

        let (_, rest) = next_ascii_field(rest)?; // perms
        let (_, rest) = next_ascii_field(rest)?; // offset
        let (dev_bytes, rest) = next_ascii_field(rest)?;
        let dev_str = core::str::from_utf8(dev_bytes).ok()?;
        let (maj_hex, min_hex) = dev_str.split_once(':')?;
        let dev_major = u32::from_str_radix(maj_hex, 16).ok()?;
        let dev_minor = u32::from_str_radix(min_hex, 16).ok()?;
        let (inode_bytes, rest) = next_ascii_field(rest)?;
        let inode = core::str::from_utf8(inode_bytes).ok()?.parse::<u64>().ok()?;
        if inode == 0 {
            return None;
        }

        let pathname = trim_leading_ascii_ws(rest);
        if pathname.is_empty() || pathname.starts_with(b"[") {
            return None;
        }
        return Some(((dev_major, dev_minor), inode, pathname));
    }
    None
}

#[cfg(any(target_os = "linux", test))]
fn trim_leading_ascii_ws(mut bytes: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = bytes.split_first() {
        if first == b' ' || first == b'\t' {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

#[cfg(any(target_os = "linux", test))]
fn next_ascii_field(bytes: &[u8]) -> Option<(&[u8], &[u8])> {
    let trimmed = trim_leading_ascii_ws(bytes);
    if trimmed.is_empty() {
        return None;
    }
    let split_at = trimmed
        .iter()
        .position(|&b| b == b' ' || b == b'\t')
        .unwrap_or(trimmed.len());
    Some((&trimmed[..split_at], &trimmed[split_at..]))
}

#[cfg(any(target_os = "linux", test))]
fn unescape_proc_maps_newlines(raw: &[u8]) -> Option<Vec<u8>> {
    if !raw.windows(4).any(|w| w == b"\\012") {
        return None;
    }
    let mut out = Vec::with_capacity(raw.len());
    let mut idx = 0usize;
    while idx < raw.len() {
        if raw.get(idx..idx + 4) == Some(b"\\012") {
            out.push(b'\n');
            idx += 4;
        } else {
            out.push(raw[idx]);
            idx += 1;
        }
    }
    Some(out)
}

#[cfg(target_os = "linux")]
const fn linux_dev_major_minor(dev: u64) -> (u32, u32) {
    let major = (((dev >> 8) & 0x0fff) | ((dev >> 32) & !0x0fff)) as u32;
    let minor = ((dev & 0x00ff) | ((dev >> 12) & !0x00ff)) as u32;
    (major, minor)
}

#[cfg(target_os = "linux")]
fn linux_mount_is_synthetic_subvol_dev(expected_dev: (u32, u32)) -> bool {
    if expected_dev.0 != 0 {
        return false;
    }
    let Ok(mountinfo) = std::fs::read("/proc/self/mountinfo") else {
        return false;
    };
    let expected_tag = format!("{}:{}", expected_dev.0, expected_dev.1);
    let expected_bytes = expected_tag.as_bytes();
    for line in mountinfo.split(|&b| b == b'\n') {
        let mut fields = line.split(|b| b.is_ascii_whitespace()).filter(|f| !f.is_empty());
        let (_id, _parent, Some(dev_field)) = (fields.next(), fields.next(), fields.next()) else {
            continue;
        };
        if dev_field != expected_bytes {
            continue;
        }
        if let Some(sep_idx) = line.windows(3).position(|w| w == b" - ")
            && let Some(fstype) = line[sep_idx + 3..]
                .split(|b| b.is_ascii_whitespace())
                .find(|f| !f.is_empty())
            && matches!(fstype, b"btrfs" | b"overlay")
        {
            return true;
        }
    }
    false
}

#[cfg(target_os = "linux")]
fn verify_linux_mapped_module(
    raw_path: &[u8],
    expected_dev: (u32, u32),
    expected_ino: u64,
) -> Option<LoadedModuleIdentity> {
    use std::os::unix::ffi::OsStrExt as _;

    let direct = Path::new(std::ffi::OsStr::from_bytes(raw_path));
    if let Some(identity) = verify_linux_mapped_path(direct, expected_dev, expected_ino) {
        return Some(identity);
    }
    // Linux `show_map_vma` escapes literal `\n` bytes in mapped paths as `\012`.
    let unescaped = unescape_proc_maps_newlines(raw_path)?;
    verify_linux_mapped_path(Path::new(std::ffi::OsStr::from_bytes(&unescaped)), expected_dev, expected_ino)
}

#[cfg(target_os = "linux")]
fn verify_linux_mapped_path(
    path: &Path,
    expected_dev: (u32, u32),
    expected_ino: u64,
) -> Option<LoadedModuleIdentity> {
    use std::os::unix::fs::MetadataExt as _;

    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.ino() != expected_ino {
        return None;
    }

    // Verify `(major, minor)` device identity to block cross-device inode collisions (including
    // ambiguous ` (deleted)` mappings). Only permit a minor mismatch under `major == 0` when
    // `/proc/self/mountinfo` confirms `expected_dev` is a `btrfs`/`overlay` superblock whose
    // subvolume `stat(2)` reports a synthetic anonymous `st_dev`, and verify `path` itself is
    // canonical with no symlink components (blocking unprivileged cross-subvolume snapshot inode
    // collisions via leaf or parent symlinks while still permitting legitimate single-file bind
    // mounts across Btrfs subvolumes).
    let stat_dev = linux_dev_major_minor(meta.dev());
    let canonical_path = if stat_dev != expected_dev {
        if !(stat_dev.0 == 0 && linux_mount_is_synthetic_subvol_dev(expected_dev)) {
            return None;
        }
        let lmeta = std::fs::symlink_metadata(path).ok()?;
        if lmeta.file_type().is_symlink() || lmeta.dev() != meta.dev() || lmeta.ino() != meta.ino() {
            return None;
        }
        let canonical = std::fs::canonicalize(path).ok()?;
        if canonical != path {
            return None;
        }
        canonical
    } else {
        canonicalize_or_self(path)
    };

    if let Ok(exe) = std::env::current_exe()
        && canonicalize_or_self(&exe) == canonical_path
    {
        return None;
    }
    Some(LoadedModuleIdentity {
        canonical_path,
        dev_ino: (meta.dev(), meta.ino()),
    })
}

#[cfg(all(unix, not(target_os = "linux")))]
#[allow(unsafe_code)]
fn resolve_loaded_ort_module_identity() -> Option<LoadedModuleIdentity> {
    use core::ffi::{CStr, c_char, c_int, c_void};

    #[repr(C)]
    struct DlInfo {
        dli_fname: *const c_char,
        dli_fbase: *mut c_void,
        dli_sname: *const c_char,
        dli_saddr: *mut c_void,
    }

    unsafe extern "C" {
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
    }

    let fn_addr = ort::api().CreateEnv as *const c_void;
    let mut info = DlInfo {
        dli_fname: core::ptr::null(),
        dli_fbase: core::ptr::null_mut(),
        dli_sname: core::ptr::null(),
        dli_saddr: core::ptr::null_mut(),
    };

    // SAFETY: `fn_addr` is a valid function pointer from the already-loaded `OrtApi` table and
    // `info` is a properly aligned mutable `DlInfo` struct for `dladdr` to populate.
    let rc = unsafe { dladdr(fn_addr, &raw mut info) };
    if rc == 0 || info.dli_fname.is_null() {
        return None;
    }

    // SAFETY: `dladdr` returned non-zero with a non-null NUL-terminated path string `dli_fname`.
    let raw_bytes = unsafe { CStr::from_ptr(info.dli_fname) }.to_bytes();
    if raw_bytes.is_empty() {
        return None;
    }
    use std::os::unix::ffi::OsStrExt as _;
    let path = Path::new(std::ffi::OsStr::from_bytes(raw_bytes));
    verify_resolved_module_identity(path)
}

#[cfg(windows)]
#[allow(unsafe_code)]
fn resolve_loaded_ort_module_identity() -> Option<LoadedModuleIdentity> {
    use core::ffi::c_void;
    use std::os::windows::ffi::OsStringExt as _;

    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
    const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x0000_0002;

    unsafe extern "system" {
        fn GetModuleHandleExW(flags: u32, module_name: *const u16, module: *mut *mut c_void) -> i32;
        fn GetModuleFileNameW(module: *mut c_void, filename: *mut u16, size: u32) -> u32;
    }

    let fn_addr = ort::api().CreateEnv as *const u16;
    let mut module: *mut c_void = core::ptr::null_mut();

    // SAFETY: `GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | UNCHANGED_REFCOUNT` interprets
    // `fn_addr` as a code address inside the already-loaded ORT DLL without altering its refcount.
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            fn_addr,
            &raw mut module,
        )
    };
    if ok == 0 || module.is_null() {
        return None;
    }

    let mut capacity = 512usize;
    while capacity <= 32_768 {
        let mut buf = vec![0u16; capacity];
        // SAFETY: `module` is a valid loaded module handle and `buf` has length `capacity`.
        let len = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), capacity as u32) } as usize;
        if len == 0 {
            return None;
        }
        if len < capacity {
            buf.truncate(len);
            let os = std::ffi::OsString::from_wide(&buf);
            return verify_resolved_module_identity(Path::new(&os));
        }
        capacity *= 2;
    }
    None
}

#[cfg(not(any(unix, windows)))]
fn resolve_loaded_ort_module_identity() -> Option<LoadedModuleIdentity> {
    None
}

#[cfg(windows)]
#[allow(unsafe_code)]
pub(crate) fn windows_file_identity(path: &Path) -> Option<(u32, u32, u32)> {
    use core::ffi::c_void;
    use std::os::windows::ffi::OsStrExt as _;

    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;
    const OPEN_EXISTING: u32 = 3;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    const INVALID_HANDLE_VALUE: *mut c_void = !0usize as *mut c_void;

    unsafe extern "system" {
        fn CreateFileW(
            file_name: *const u16,
            desired_access: u32,
            share_mode: u32,
            security_attributes: *mut c_void,
            creation_disposition: u32,
            flags_and_attributes: u32,
            template_file: *mut c_void,
        ) -> *mut c_void;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    if wide.contains(&0) {
        return None;
    }
    wide.push(0);

    // SAFETY: `wide` is a valid NUL-terminated UTF-16 path; access 0 queries metadata without
    // reading file contents or blocking concurrent writers/renames.
    let handle = unsafe {
        CreateFileW(
            wide.as_ptr(),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            core::ptr::null_mut(),
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            core::ptr::null_mut(),
        )
    };
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        return None;
    }

    let id = windows_file_identity_from_raw_handle(handle);
    // SAFETY: `handle` is owned exclusively here and closed once before returning.
    unsafe { CloseHandle(handle) };
    id
}

#[cfg(windows)]
#[allow(unsafe_code)]
fn windows_file_identity_from_raw_handle(handle: *mut core::ffi::c_void) -> Option<(u32, u32, u32)> {
    use core::ffi::c_void;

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

    let mut info = core::mem::MaybeUninit::<ByHandleFileInformation>::zeroed();
    // SAFETY: `handle` is a valid open file handle and `info` is properly aligned.
    let ok = unsafe { GetFileInformationByHandle(handle, info.as_mut_ptr()) };
    if ok == 0 {
        return None;
    }
    // SAFETY: `GetFileInformationByHandle` returned non-zero and initialized `info`.
    let info = unsafe { info.assume_init() };
    if (info.file_attributes & FILE_ATTRIBUTE_DIRECTORY) != 0 {
        return None;
    }
    Some((info.volume_serial_number, info.file_index_high, info.file_index_low))
}

#[cfg(any(windows, all(unix, not(target_os = "linux"))))]
fn verify_resolved_module_identity(path: &Path) -> Option<LoadedModuleIdentity> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let canonical_path = canonicalize_or_self(path);
    if let Ok(exe) = std::env::current_exe()
        && canonicalize_or_self(&exe) == canonical_path
    {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        Some(LoadedModuleIdentity {
            canonical_path,
            dev_ino: (meta.dev(), meta.ino()),
        })
    }
    #[cfg(windows)]
    {
        let file_id = windows_file_identity(&canonical_path)?;
        Some(LoadedModuleIdentity {
            canonical_path,
            file_id,
        })
    }
}

fn canonicalize_or_self(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

const fn default_dylib_name() -> &'static str {
    if cfg!(target_vendor = "apple") {
        "libonnxruntime.dylib"
    } else if cfg!(target_os = "windows") {
        "onnxruntime.dll"
    } else {
        "libonnxruntime.so"
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use nsh_llm_common::LlmError;

    use super::{
        LoadedLibrary, LoadedModuleIdentity, parse_proc_maps_entry_for_addr, resolve_relative_library_path,
        search_library_in_dirs, unescape_proc_maps_newlines, verify_post_init_loaded_library,
    };

    fn test_identity(path: &Path) -> LoadedModuleIdentity {
        let canonical_path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            let meta = std::fs::metadata(path).expect("stat test library file");
            LoadedModuleIdentity {
                canonical_path,
                dev_ino: (meta.dev(), meta.ino()),
            }
        }
        #[cfg(windows)]
        {
            let file_id = super::windows_file_identity(&canonical_path).expect("query Windows file identity");
            LoadedModuleIdentity {
                canonical_path,
                file_id,
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            LoadedModuleIdentity { canonical_path }
        }
    }

    #[test]
    fn windows_search_skips_unc_dirs_lexically_and_loads_local_or_rejects_offline() {
        let local_dir = tempfile::tempdir().expect("create local dir");
        let fake_dll = local_dir.path().join("onnxruntime.dll");
        std::fs::write(&fake_dll, b"local-dll-placeholder").expect("write placeholder");
        let canonical_dll = std::fs::canonicalize(&fake_dll).expect("canonicalize local dll");

        // UNC directory before a local directory containing onnxruntime.dll must be skipped
        // lexically, returning the canonical local file.
        let found = search_library_in_dirs(
            [
                PathBuf::from(r"\\nonexistent-unc-host.invalid\share"),
                PathBuf::from("//another-unc.invalid/share"),
                local_dir.path().to_path_buf(),
            ],
            Path::new("onnxruntime.dll"),
            Some(local_dir.path()),
            true,
        )
        .expect("local copy after UNC entries should succeed");
        assert_eq!(found, Some(canonical_dll.clone()));

        // When no local copy exists and PATH contains a UNC directory, refuse to fall back to
        // OS default search (which would probe the UNC share).
        let empty_dir = tempfile::tempdir().expect("create empty dir");
        let err = search_library_in_dirs(
            [
                PathBuf::from(r"\\nonexistent-unc-host.invalid\share"),
                empty_dir.path().to_path_buf(),
            ],
            Path::new("onnxruntime.dll"),
            Some(empty_dir.path()),
            true,
        )
        .expect_err("UNC search dir with no local library must fail offline check");
        assert!(matches!(err, LlmError::OfflinePolicyViolation { .. }));

        // Relative PATH entry (`.` or `\bin`) with a UNC current_dir must be skipped before probing,
        // still allowing a subsequent local directory to succeed and rejecting if none match.
        let unc_cwd = Path::new(r"\\unc-cwd-host.invalid\work");
        let found_after_rel_unc = search_library_in_dirs(
            [
                PathBuf::from("."),
                PathBuf::from(r"\bin"),
                local_dir.path().to_path_buf(),
            ],
            Path::new("onnxruntime.dll"),
            Some(unc_cwd),
            true,
        )
        .expect("local copy after relative PATH entries under UNC cwd should succeed");
        assert_eq!(found_after_rel_unc, Some(canonical_dll.clone()));

        let err_rel_unc = search_library_in_dirs(
            [PathBuf::from("."), empty_dir.path().to_path_buf()],
            Path::new("onnxruntime.dll"),
            Some(unc_cwd),
            true,
        )
        .expect_err("relative PATH entry under UNC cwd with no local copy must fail offline check");
        assert!(matches!(err_rel_unc, LlmError::OfflinePolicyViolation { .. }));

        // Windows executable hosted on a UNC share: local PATH hit succeeds with absolute path;
        // miss must fail with OfflinePolicyViolation rather than returning bare filename to `ort`.
        let unc_exe_dir = Path::new(r"\\unc-app-host.invalid\bin");
        let resolved_local = resolve_relative_library_path(
            Path::new("onnxruntime.dll"),
            Some(unc_exe_dir),
            Some(empty_dir.path()),
            [local_dir.path().to_path_buf()],
            true,
        )
        .expect("local PATH library should resolve even when exe_dir is UNC");
        assert_eq!(resolved_local, canonical_dll);

        // Valid local DLL in `current_dir` (not in exe_dir or PATH) preserves bare filename so
        // host `SetDefaultDllDirectories`/`AddDllDirectory` search order is not overridden.
        let preserved_order = resolve_relative_library_path(
            Path::new("onnxruntime.dll"),
            Some(empty_dir.path()),
            Some(local_dir.path()),
            [empty_dir.path().to_path_buf()],
            true,
        )
        .expect("valid local cwd candidate must preserve host Windows search order");
        assert_eq!(preserved_order, Path::new("onnxruntime.dll"));

        let unc_exe_err = resolve_relative_library_path(
            Path::new("onnxruntime.dll"),
            Some(unc_exe_dir),
            Some(empty_dir.path()),
            [empty_dir.path().to_path_buf()],
            true,
        )
        .expect_err("UNC exe_dir with no local library must reject bare filename fallback");
        assert!(matches!(unc_exe_err, LlmError::OfflinePolicyViolation { .. }));

        // Windows CWD on a UNC share: local hit succeeds; bare-filename fallback must fail offline.
        let unc_cwd = Path::new(r"\\unc-cwd-host.invalid\work");
        let resolved_with_unc_cwd = resolve_relative_library_path(
            Path::new("onnxruntime.dll"),
            Some(empty_dir.path()),
            Some(unc_cwd),
            [local_dir.path().to_path_buf()],
            true,
        )
        .expect("local PATH library should resolve even when cwd is UNC");
        assert_eq!(resolved_with_unc_cwd, canonical_dll);

        let unc_cwd_err = resolve_relative_library_path(
            Path::new("onnxruntime.dll"),
            Some(empty_dir.path()),
            Some(unc_cwd),
            [empty_dir.path().to_path_buf()],
            true,
        )
        .expect_err("UNC current_dir with no local library must reject bare filename fallback");
        assert!(matches!(unc_cwd_err, LlmError::OfflinePolicyViolation { .. }));
    }

    #[test]
    fn post_init_module_verification_detects_concurrent_external_library_mismatch() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let path_a = dir.path().join("libonnxruntime_a.so");
        let path_b = dir.path().join("libonnxruntime_b.so");
        std::fs::write(&path_a, b"ort-a").expect("write library a");
        std::fs::write(&path_b, b"ort-b").expect("write library b");
        let path_a = std::fs::canonicalize(&path_a).expect("canonicalize a");
        let path_b = std::fs::canonicalize(&path_b).expect("canonicalize b");
        let id_a = test_identity(&path_a);

        // Concurrent external `ort::init_from(A)` wins against requested absolute path B -> reject.
        let mismatch = verify_post_init_loaded_library(Some(&path_b), Some(id_a.clone()));
        assert!(matches!(mismatch, Err(LlmError::ModelLoad { .. })));

        // Unverifiable module identity (e.g. deleted external shared object) with explicit path B -> reject.
        let unverifiable_explicit = verify_post_init_loaded_library(Some(&path_b), None);
        assert!(matches!(unverifiable_explicit, Err(LlmError::ModelLoad { .. })));

        // Matching absolute path succeeds with actual canonical identity.
        let matched = verify_post_init_loaded_library(Some(&path_a), Some(id_a.clone()))
            .expect("matching module should pass");
        assert_eq!(matched, LoadedLibrary::Canonical(id_a.clone()));

        // On Unix, a hard link to the same inode matches loaded module identity.
        #[cfg(unix)]
        {
            let hardlink_a = dir.path().join("libonnxruntime_a_hardlink.so");
            std::fs::hard_link(&path_a, &hardlink_a).expect("create hard link");
            let matched_link = verify_post_init_loaded_library(Some(&hardlink_a), Some(id_a.clone()))
                .expect("hard link to same inode should pass");
            assert_eq!(matched_link, LoadedLibrary::Canonical(id_a.clone()));
        }

        // Default (`requested_path = None`) records the actual loaded module A.
        let default_race = verify_post_init_loaded_library(None, Some(id_a.clone()))
            .expect("default request should record actual loaded module");
        assert_eq!(default_race, LoadedLibrary::Canonical(id_a));

        // Default (`requested_path = None`) when platform cannot introspect loaded module path.
        assert_eq!(
            verify_post_init_loaded_library(None, None).unwrap(),
            LoadedLibrary::UnresolvedSystemDefault
        );
    }

    #[test]
    fn proc_maps_parser_handles_non_utf8_unrelated_entries_and_rejects_deleted_mappings() {
        let mut sample = Vec::new();
        sample.extend_from_slice(
            b"7f0000010000-7f0000020000 r--p 00000000 08:01 111   /tmp/non_utf8_\xff\xfe.dat\n",
        );
        sample.extend_from_slice(
            b"7f0000100000-7f0000150000 r-xp 00001000 08:01 123456   /opt/my libs/libonnxruntime.so\n",
        );
        sample.extend_from_slice(
            b"7f0000180000-7f0000190000 r-xp 00001000 08:01 222222   /opt/raw_\xff/libonnxruntime.so\n",
        );
        sample.extend_from_slice(
            b"7f0000200000-7f0000300000 r-xp 00000000 08:01 654321   /tmp/old.so (deleted)\n",
        );
        sample.extend_from_slice(b"7f0000300000-7f0000400000 r-xp 00000000 00:00 0        [vdso]\n");

        assert_eq!(
            parse_proc_maps_entry_for_addr(&sample, 0x7f00_0010_0040),
            Some(((8, 1), 123_456, &b"/opt/my libs/libonnxruntime.so"[..]))
        );
        assert_eq!(
            parse_proc_maps_entry_for_addr(&sample, 0x7f00_0018_0010),
            Some(((8, 1), 222_222, &b"/opt/raw_\xff/libonnxruntime.so"[..]))
        );
        assert_eq!(
            parse_proc_maps_entry_for_addr(&sample, 0x7f00_0020_0010),
            Some(((8, 1), 654_321, &b"/tmp/old.so (deleted)"[..]))
        );
        assert_eq!(parse_proc_maps_entry_for_addr(&sample, 0x7f00_0030_0010), None);
        assert_eq!(parse_proc_maps_entry_for_addr(&sample, 0x7f00_0050_0010), None);

        #[cfg(target_os = "linux")]
        {
            use std::os::unix::ffi::OsStrExt as _;
            use std::os::unix::fs::MetadataExt as _;

            let dir = tempfile::tempdir().expect("create tempdir");
            let literal_deleted = dir.path().join("libort.so (deleted)");
            std::fs::write(&literal_deleted, b"dummy").expect("write literal deleted file");
            let meta = std::fs::metadata(&literal_deleted).expect("stat file");
            let dev = super::linux_dev_major_minor(meta.dev());
            let ino = meta.ino();
            assert!(
                super::verify_linux_mapped_module(literal_deleted.as_os_str().as_bytes(), dev, ino).is_some(),
                "existing file literally ending with ' (deleted)' must verify when dev+inode match"
            );
            assert!(
                super::verify_linux_mapped_module(
                    literal_deleted.as_os_str().as_bytes(),
                    (dev.0.wrapping_add(1), dev.1),
                    ino
                )
                .is_none(),
                "cross-device inode collision on ' (deleted)' path must fail"
            );
            assert!(
                super::verify_linux_mapped_module(
                    literal_deleted.as_os_str().as_bytes(),
                    dev,
                    ino.wrapping_add(1)
                )
                .is_none(),
                "unlinked mapping whose inode does not match a decoy ' (deleted)' file must fail"
            );
            assert!(
                super::verify_linux_mapped_module(b"/nonexistent/unlinked.so (deleted)", (8, 1), 654_321)
                    .is_none(),
                "truly unlinked mapping must fail verification"
            );
        }

        assert_eq!(unescape_proc_maps_newlines(b"/opt/plain/libort.so"), None);
        assert_eq!(
            unescape_proc_maps_newlines(b"/tmp/dir\\012line2/libort.so").as_deref(),
            Some(&b"/tmp/dir\nline2/libort.so"[..])
        );
    }
}
