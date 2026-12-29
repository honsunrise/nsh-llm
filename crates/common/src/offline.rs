//! Offline-only model source validation and representation.

use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use crate::error::LlmError;

/// Owned model artifact source, either a local file path or in-memory bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelSource {
    /// Path to a local file on disk.
    File(PathBuf),
    /// In-memory model bytes.
    Bytes(Vec<u8>),
}

/// Borrowed model artifact source, either a local file path or in-memory byte slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelSourceRef<'a> {
    /// Borrowed path to a local file on disk.
    File(&'a Path),
    /// Borrowed in-memory model byte slice.
    Bytes(&'a [u8]),
}

impl<'a> From<&'a ModelSource> for ModelSourceRef<'a> {
    fn from(source: &'a ModelSource) -> Self {
        match source {
            ModelSource::File(path) => Self::File(path.as_path()),
            ModelSource::Bytes(bytes) => Self::Bytes(bytes.as_slice()),
        }
    }
}

/// Validates that `raw` is a local path candidate and contains no network URI or UNC share prefix.
///
/// Rejects empty/whitespace-only strings and embedded NUL bytes with [`LlmError::InvalidInput`],
/// and rejects URI schemes (`<scheme>://`, `data:`, `blob:`) as well as Windows UNC network paths
/// (`\\server\share`, `\\?\UNC\...`, `\\.\UNC\...`, and `//server/share` on Windows) with
/// [`LlmError::OfflinePolicyViolation`].
pub fn validate_local_path(raw: &str) -> Result<PathBuf, LlmError> {
    validate_local_path_for_os(raw, cfg!(windows))
}

/// Validates a local path candidate using an explicit Windows/non-Windows UNC interpretation.
pub fn validate_local_path_for_os(raw: &str, is_windows: bool) -> Result<PathBuf, LlmError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(LlmError::InvalidInput {
            message: "path must not be empty".to_owned(),
        });
    }
    if raw.contains('\0') {
        return Err(LlmError::InvalidInput {
            message: "path must not contain NUL bytes".to_owned(),
        });
    }
    if has_disallowed_uri_scheme(trimmed, is_windows) || has_disallowed_unc_prefix(trimmed, is_windows) {
        return Err(LlmError::OfflinePolicyViolation {
            target: raw.to_owned(),
        });
    }
    Ok(PathBuf::from(raw))
}

/// Validates that `path` is a local, existing, readable regular file on disk and returns the open
/// [`File`] handle.
///
/// On Unix, opens with `O_NONBLOCK` and inspects the opened file descriptor so replacing the path
/// with a FIFO cannot block the calling thread indefinitely.
pub fn open_local_file(path: impl AsRef<Path>) -> Result<File, LlmError> {
    let path_ref = path.as_ref();
    if path_ref.as_os_str().is_empty() {
        return Err(LlmError::InvalidInput {
            message: "path must not be empty".to_owned(),
        });
    }
    if let Some(raw) = path_ref.to_str() {
        validate_local_path(raw)?;
    } else {
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt as _;
            if path_ref.as_os_str().as_bytes().contains(&0) {
                return Err(LlmError::InvalidInput {
                    message: "path must not contain NUL bytes".to_owned(),
                });
            }
        }
        let lossy = path_ref.to_string_lossy();
        validate_local_path(&lossy)?;
    }

    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;

        options.custom_flags(libc::O_NONBLOCK);
    }

    let file = match options.open(path_ref) {
        Ok(file) => file,
        Err(err) => {
            #[cfg(windows)]
            if err.kind() == ErrorKind::PermissionDenied
                && std::fs::metadata(path_ref).is_ok_and(|meta| meta.is_dir())
            {
                return Err(LlmError::Io(std::io::Error::from(ErrorKind::IsADirectory)));
            }
            return Err(LlmError::Io(err));
        },
    };
    let meta = file.metadata()?;
    if meta.is_dir() {
        return Err(LlmError::Io(std::io::Error::from(ErrorKind::IsADirectory)));
    }
    if !meta.is_file() {
        return Err(LlmError::InvalidInput {
            message: format!("path is not a regular file: {}", path_ref.display()),
        });
    }
    Ok(file)
}

/// Validates that `path` is a local, existing, readable regular file on disk.
pub fn validate_local_file(path: impl AsRef<Path>) -> Result<PathBuf, LlmError> {
    let path_ref = path.as_ref();
    let _file = open_local_file(path_ref)?;
    Ok(path_ref.to_path_buf())
}

fn has_disallowed_uri_scheme(value: &str, is_windows: bool) -> bool {
    if has_ascii_prefix_ignore_case(value, "data:") || has_ascii_prefix_ignore_case(value, "blob:") {
        return true;
    }

    let Some(colon_idx) = value.find("://") else {
        return false;
    };
    let scheme = &value[..colon_idx];
    let mut chars = scheme.bytes();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphabetic() {
        return false;
    }
    if is_windows && scheme.len() == 1 {
        return false;
    }
    chars.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
}

fn has_disallowed_unc_prefix(value: &str, is_windows: bool) -> bool {
    // Extended and device UNC prefixes (`\\?\UNC\...`, `\\.\UNC\...`, `//?/UNC/...`, `//./UNC/...`)
    // and native Windows NT object-manager network namespaces (`\??\UNC\...`, `\Device\Mup\...`, etc.).
    if has_extended_unc_prefix(value) || has_nt_network_prefix(value, is_windows) {
        return true;
    }

    // Standard backslash UNC share (`\\server\share`), excluding local extended/device prefixes
    // (`\\?\C:\...`, `\\.\PhysicalDrive0`, etc.).
    if let Some(rest) = value.strip_prefix("\\\\") {
        let is_local_device_prefix = rest.starts_with("?\\")
            || rest.starts_with("?/")
            || rest.starts_with(".\\")
            || rest.starts_with("./");
        if !is_local_device_prefix {
            return true;
        }
    }

    // On Windows, forward-slash UNC (`//server/share`) and mixed (`\/server\share`, `/\server\share`)
    // also resolve as SMB network shares unless using a local device prefix (`//?/C:/...`, `//./...`).
    if is_windows {
        let bytes = value.as_bytes();
        if bytes.len() >= 2 && is_win_sep(bytes[0]) && is_win_sep(bytes[1]) {
            let rest = &value[2..];
            let is_local_device_prefix = rest.len() >= 2
                && matches!(rest.as_bytes()[0], b'?' | b'.')
                && is_win_sep(rest.as_bytes()[1]);
            if !is_local_device_prefix {
                return true;
            }
        }
    }

    false
}

#[derive(Clone, Copy)]
enum NtNamespace {
    DosDevices,
    NtRoot,
}

fn has_extended_unc_prefix(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() < 4
        || !is_win_sep(bytes[0])
        || !is_win_sep(bytes[1])
        || !matches!(bytes[2], b'?' | b'.')
        || !is_win_sep(bytes[3])
    {
        return false;
    }
    // Only the exact 4-byte verbatim prefix `\\?\` (all backslashes) bypasses Win32
    // `RtlGetFullPathName_U` normalization; all other 4-byte device prefixes (`\\.\`, `//./`,
    // `//?/`, `\\?/`, mixed slashes) collapse `.` and `seg\..` clamped at the 4-char root.
    if bytes.starts_with(b"\\\\?\\") {
        return is_nt_network_namespace(&bytes[4..], NtNamespace::DosDevices);
    }
    let normalized = normalize_win_device_subpath(&bytes[4..]);
    is_nt_network_namespace(&normalized, NtNamespace::DosDevices)
}

fn normalize_win_device_subpath(rest: &[u8]) -> Vec<u8> {
    let mut parts: Vec<&[u8]> = Vec::new();
    for seg in rest.split(|&b| is_win_sep(b)) {
        if seg.is_empty() || seg == b"." {
            continue;
        }
        if seg == b".." {
            parts.pop();
        } else {
            parts.push(seg);
        }
    }
    let total_len = parts.iter().map(|part| part.len()).sum::<usize>() + parts.len().saturating_sub(1);
    let mut out = Vec::with_capacity(total_len);
    for (idx, part) in parts.iter().enumerate() {
        if idx > 0 {
            out.push(b'\\');
        }
        out.extend_from_slice(part);
    }
    out
}

fn has_nt_network_prefix(value: &str, is_windows: bool) -> bool {
    // Native Windows NT object-manager prefixes (`\??\UNC\...`, `\Device\Mup\...`) are only
    // interpreted by the Windows kernel; on Unix, `\` is an ordinary filename character.
    if !is_windows {
        return false;
    }
    let bytes = value.as_bytes();
    let Some(&first) = bytes.first() else {
        return false;
    };
    if !is_win_sep(first) || bytes.get(1).is_some_and(|&b| is_win_sep(b)) {
        return false;
    }
    is_nt_network_namespace(&bytes[1..], NtNamespace::NtRoot)
}

fn is_nt_network_namespace(mut rest: &[u8], mut ns: NtNamespace) -> bool {
    // Reject Windows NT object-manager network namespaces (including `Global\` and nested
    // `GLOBALROOT\` aliases) while preserving local volume paths such as `\\?\Global\C:\...` and
    // `\\?\GLOBALROOT\Device\HarddiskVolume1\...`.
    const NETWORK_DEVICES: &[&[u8]] = &[
        b"mup",
        b"lanmanredirector",
        b"webdavredirector",
        b"dfsclient",
        b"rdpdr",
        b"tsclient",
    ];

    loop {
        match ns {
            NtNamespace::DosDevices => {
                if has_win_path_component_prefix(rest, b"unc") {
                    return true;
                }
                if let Some(after_global) = strip_win_path_component(rest, b"global") {
                    rest = after_global;
                    continue;
                }
                if let Some(after_globalroot) = strip_win_path_component(rest, b"globalroot") {
                    rest = after_globalroot;
                    ns = NtNamespace::NtRoot;
                    continue;
                }
                return false;
            },
            NtNamespace::NtRoot => {
                if let Some(after_dos) = strip_win_path_component(rest, b"??")
                    .or_else(|| strip_win_path_component(rest, b"global??"))
                    .or_else(|| strip_win_path_component(rest, b"dosdevices"))
                {
                    rest = after_dos;
                    ns = NtNamespace::DosDevices;
                    continue;
                }
                if let Some(after_device) = strip_win_path_component(rest, b"device") {
                    return NETWORK_DEVICES
                        .iter()
                        .any(|dev| has_win_path_component_prefix(after_device, dev));
                }
                return false;
            },
        }
    }
}

fn has_win_path_component_prefix(bytes: &[u8], component: &[u8]) -> bool {
    let trimmed = skip_leading_win_seps(bytes);
    trimmed.len() >= component.len()
        && trimmed[..component.len()].eq_ignore_ascii_case(component)
        && (trimmed.len() == component.len() || is_win_sep(trimmed[component.len()]))
}

fn strip_win_path_component<'a>(bytes: &'a [u8], component: &[u8]) -> Option<&'a [u8]> {
    let trimmed = skip_leading_win_seps(bytes);
    if trimmed.len() > component.len()
        && trimmed[..component.len()].eq_ignore_ascii_case(component)
        && is_win_sep(trimmed[component.len()])
    {
        Some(&trimmed[component.len() + 1..])
    } else {
        None
    }
}

fn skip_leading_win_seps(mut bytes: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = bytes.split_first() {
        if is_win_sep(first) {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

const fn is_win_sep(b: u8) -> bool {
    b == b'\\' || b == b'/'
}

fn has_ascii_prefix_ignore_case(value: &str, prefix: &str) -> bool {
    value
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}
