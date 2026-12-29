//! Lightweight ONNX Protobuf wire scanner for external tensor data file locations.

use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use nsh_llm_common::LlmError;

const WIRE_VARINT: u32 = 0;
const WIRE_64BIT: u32 = 1;
const WIRE_LEN_DELIMITED: u32 = 2;
const WIRE_32BIT: u32 = 5;

const DATA_LOCATION_DEFAULT: u64 = 0;
const DATA_LOCATION_EXTERNAL: u64 = 1;
const MAX_NESTING_DEPTH: usize = 32;
const MAX_EXTERNAL_STRING_BYTES: usize = 64 * 1024;

/// External tensor data locations discovered in an ONNX `ModelProto`, separated by whether
/// they appear in top-level dense `GraphProto.initializer` entries (supported by ORT's
/// `AddExternalInitializersFromFilesInMemory`) or in non-dense locations (nested subgraphs,
/// node attributes, `sparse_initializer`, `training_info`, or `functions`) that cannot be
/// registered strictly in memory.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExternalDataScan {
    /// Unique external data `location` values referenced by top-level dense `GraphProto.initializer` tensors.
    pub top_level: Vec<String>,
    /// Unique external data `location` values referenced by non-dense-initializer locations
    /// (nested subgraphs, node attributes, `sparse_initializer`, `training_info`, or `functions`).
    pub subgraph: Vec<String>,
}

impl ExternalDataScan {
    /// Returns every unique external data `location` across top-level and nested subgraphs.
    #[must_use]
    pub fn all_locations(&self) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut out = Vec::with_capacity(self.top_level.len() + self.subgraph.len());
        for loc in self.top_level.iter().chain(self.subgraph.iter()) {
            if seen.insert(loc.as_str()) {
                out.push(loc.clone());
            }
        }
        out
    }

    /// Returns `true` if the model references no external tensor data anywhere.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.top_level.is_empty() && self.subgraph.is_empty()
    }
}

/// Resolves an ONNX external tensor data `location` relative to `model_dir`, normalizing POSIX
/// separators and `.`/`..`/duplicate-separator segments on Windows verbatim (`\\?\`, `\\.\`)
/// directories while leaving drive-prefixed paths (`C:weights.bin`, `D:\...`) detached from `model_dir`.
#[must_use]
pub fn join_external_data_path(model_dir: &Path, location: &str, is_windows: bool) -> PathBuf {
    if !is_windows {
        return if Path::new(location).is_absolute() {
            PathBuf::from(location)
        } else {
            model_dir.join(location)
        };
    }

    let bytes = location.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return PathBuf::from(location.replace('/', "\\"));
    }
    if bytes.len() >= 2 && matches!(bytes[0], b'\\' | b'/') && matches!(bytes[1], b'\\' | b'/') {
        return PathBuf::from(location);
    }

    let Some(dir_str) = model_dir.to_str() else {
        #[cfg(windows)]
        {
            use std::ffi::OsString;
            use std::os::windows::ffi::{OsStrExt as _, OsStringExt as _};

            let dir_wide: Vec<u16> = model_dir.as_os_str().encode_wide().collect();
            if let Some(normalized) = normalize_windows_verbatim_wide(&dir_wide, location) {
                return PathBuf::from(OsString::from_wide(&normalized));
            }
        }
        return model_dir.join(location.replace('/', "\\"));
    };
    if !(dir_str.starts_with(r"\\?\") || dir_str.starts_with(r"\\.\")) {
        return model_dir.join(location.replace('/', "\\"));
    }

    let (root, base_rest) = split_windows_verbatim_root(dir_str);
    let mut parts: Vec<&str> = Vec::new();
    let is_rooted = location.starts_with(['/', '\\']);
    if !is_rooted {
        for seg in base_rest.split(['/', '\\']) {
            if seg.is_empty() || seg == "." {
                continue;
            }
            if seg == ".." {
                parts.pop();
            } else {
                parts.push(seg);
            }
        }
    }
    for seg in location.split(['/', '\\']) {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            parts.pop();
        } else {
            parts.push(seg);
        }
    }
    if parts.is_empty() {
        PathBuf::from(format!("{root}\\"))
    } else {
        PathBuf::from(format!("{root}\\{}", parts.join("\\")))
    }
}

#[derive(Clone, Copy)]
enum VerbatimRootNamespace {
    DosDevices,
    NtRoot,
}

fn count_windows_verbatim_root_segments<T, I, F>(mut segs: I, eq_ascii: F) -> usize
where
    I: Iterator<Item = T>,
    F: Fn(&T, &[u8]) -> bool,
{
    let mut ns = VerbatimRootNamespace::DosDevices;
    let mut count = 0usize;
    while let Some(seg) = segs.next() {
        count += 1;
        match ns {
            VerbatimRootNamespace::DosDevices => {
                if eq_ascii(&seg, b"global") {
                    continue;
                }
                if eq_ascii(&seg, b"globalroot") {
                    ns = VerbatimRootNamespace::NtRoot;
                    continue;
                }
                if eq_ascii(&seg, b"unc") && segs.next().is_some() && segs.next().is_some() {
                    count += 2;
                }
                break;
            },
            VerbatimRootNamespace::NtRoot => {
                if eq_ascii(&seg, b"dosdevices") || eq_ascii(&seg, b"??") || eq_ascii(&seg, b"global??") {
                    ns = VerbatimRootNamespace::DosDevices;
                    continue;
                }
                if eq_ascii(&seg, b"device") && segs.next().is_some() {
                    count += 1;
                }
                break;
            },
        }
    }
    count
}

fn split_windows_verbatim_root(dir_str: &str) -> (&str, &str) {
    let prefix = &dir_str[..4];
    let after_prefix = &dir_str[4..];
    let root_seg_count = count_windows_verbatim_root_segments(
        after_prefix.split('\\').filter(|s| !s.is_empty()),
        |seg, ascii| seg.as_bytes().eq_ignore_ascii_case(ascii),
    );
    if root_seg_count == 0 {
        return (prefix.trim_end_matches('\\'), "");
    }
    let mut consumed = 4usize;
    let mut seen = 0usize;
    let bytes = dir_str.as_bytes();
    while consumed < bytes.len() && seen < root_seg_count {
        while consumed < bytes.len() && bytes[consumed] == b'\\' {
            consumed += 1;
        }
        let start = consumed;
        while consumed < bytes.len() && bytes[consumed] != b'\\' {
            consumed += 1;
        }
        if consumed > start {
            seen += 1;
        }
    }
    (&dir_str[..consumed], &dir_str[consumed..])
}

#[cfg(any(windows, test))]
fn normalize_windows_verbatim_wide(dir_wide: &[u16], location: &str) -> Option<Vec<u16>> {
    const BS: u16 = b'\\' as u16;
    const FS: u16 = b'/' as u16;
    const DOT: u16 = b'.' as u16;
    const QMARK: u16 = b'?' as u16;

    if dir_wide.len() < 4
        || dir_wide[0] != BS
        || dir_wide[1] != BS
        || !matches!(dir_wide[2], QMARK | DOT)
        || dir_wide[3] != BS
    {
        return None;
    }

    let loc_wide: Vec<u16> = location.encode_utf16().collect();
    let (root, base_rest) = split_windows_verbatim_root_wide(dir_wide);
    let mut parts: Vec<&[u16]> = Vec::new();
    let is_rooted = matches!(loc_wide.first(), Some(&(FS | BS)));
    if !is_rooted {
        for seg in base_rest.split(|&u| u == FS || u == BS) {
            if seg.is_empty() || seg == [DOT] {
                continue;
            }
            if seg == [DOT, DOT] {
                parts.pop();
            } else {
                parts.push(seg);
            }
        }
    }
    for seg in loc_wide.split(|&u| u == FS || u == BS) {
        if seg.is_empty() || seg == [DOT] {
            continue;
        }
        if seg == [DOT, DOT] {
            parts.pop();
        } else {
            parts.push(seg);
        }
    }

    let extra_len: usize = parts.iter().map(|part| part.len() + 1).sum();
    let mut out = Vec::with_capacity(root.len() + 1 + extra_len);
    out.extend_from_slice(root);
    out.push(BS);
    for (idx, part) in parts.iter().enumerate() {
        if idx > 0 {
            out.push(BS);
        }
        out.extend_from_slice(part);
    }
    Some(out)
}

#[cfg(any(windows, test))]
fn split_windows_verbatim_root_wide(dir_wide: &[u16]) -> (&[u16], &[u16]) {
    const BS: u16 = b'\\' as u16;

    let after_prefix = &dir_wide[4..];
    let root_seg_count = count_windows_verbatim_root_segments(
        after_prefix.split(|&u| u == BS).filter(|s| !s.is_empty()),
        |seg, ascii| wide_eq_ascii_ignore_case(seg, ascii),
    );
    if root_seg_count == 0 {
        let trimmed_len = dir_wide[..4]
            .iter()
            .rposition(|&u| u != BS)
            .map_or(0, |idx| idx + 1);
        return (&dir_wide[..trimmed_len], &[]);
    }

    let mut consumed = 4usize;
    let mut seen = 0usize;
    while consumed < dir_wide.len() && seen < root_seg_count {
        while consumed < dir_wide.len() && dir_wide[consumed] == BS {
            consumed += 1;
        }
        let start = consumed;
        while consumed < dir_wide.len() && dir_wide[consumed] != BS {
            consumed += 1;
        }
        if consumed > start {
            seen += 1;
        }
    }
    (&dir_wide[..consumed], &dir_wide[consumed..])
}

#[cfg(any(windows, test))]
fn wide_eq_ascii_ignore_case(seg: &[u16], ascii: &[u8]) -> bool {
    seg.len() == ascii.len()
        && seg
            .iter()
            .zip(ascii.iter())
            .all(|(&u, &a)| u <= 0x7f && (u as u8).eq_ignore_ascii_case(&a))
}

/// Returns `true` when an ONNX external data `location` cannot be passed verbatim to ORT's
/// `AddExternalInitializersFromFilesInMemory` (which normalizes path separators and `.`/`..`
/// segments—including converting `/` to `\` on Windows—while
/// `Graph::InjectExternalInitializersFromFilesInMemory` looks up the raw string).
///
/// Single-segment flat filenames (e.g. `"weights.bin"`, `"model.onnx.data"`) return `false` and
/// keep the zero-copy path.
#[must_use]
pub fn external_location_needs_in_memory_alias(location: &str) -> bool {
    if location.is_empty() || location.contains(['/', '\\']) {
        return true;
    }
    let bytes = location.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return true;
    }
    matches!(location, "." | "..")
}

/// Rewrites top-level `GraphProto.initializer` `external_data` `"location"` entries according to
/// `replacements`, preserving all other protobuf fields verbatim.
pub fn rewrite_top_level_external_data_locations(
    model_bytes: &[u8],
    replacements: &HashMap<String, String>,
) -> Result<Vec<u8>, LlmError> {
    if replacements.is_empty() {
        return Ok(model_bytes.to_vec());
    }
    rewrite_message(model_bytes, |field_num, wire_type, raw_field, payload, out| {
        if field_num == 7 && wire_type == WIRE_LEN_DELIMITED {
            let rewritten_graph = rewrite_graph_proto_locations(payload, replacements)?;
            write_len_delimited_field(7, &rewritten_graph, out);
        } else {
            out.extend_from_slice(raw_field);
        }
        Ok(())
    })
}

fn rewrite_graph_proto_locations(
    graph_bytes: &[u8],
    replacements: &HashMap<String, String>,
) -> Result<Vec<u8>, LlmError> {
    rewrite_message(graph_bytes, |field_num, wire_type, raw_field, payload, out| {
        if field_num == 5 && wire_type == WIRE_LEN_DELIMITED {
            let rewritten_tensor = rewrite_tensor_proto_locations(payload, replacements)?;
            write_len_delimited_field(5, &rewritten_tensor, out);
        } else {
            out.extend_from_slice(raw_field);
        }
        Ok(())
    })
}

fn rewrite_tensor_proto_locations(
    tensor_bytes: &[u8],
    replacements: &HashMap<String, String>,
) -> Result<Vec<u8>, LlmError> {
    rewrite_message(tensor_bytes, |field_num, wire_type, raw_field, payload, out| {
        if field_num == 13 && wire_type == WIRE_LEN_DELIMITED {
            let mut cursor = Cursor::new(payload);
            let mut seen_top = HashSet::new();
            let mut seen_sub = HashSet::new();
            let mut scan = ExternalDataScan::default();
            let mut scanner = Scanner {
                reader: &mut cursor,
                seen_top: &mut seen_top,
                seen_sub: &mut seen_sub,
                scan: &mut scan,
            };
            let (key, value) = scanner.read_string_string_entry(payload.len() as u64)?;
            if key == "location"
                && let Some(alias) = replacements.get(&value)
            {
                let mut entry = Vec::with_capacity(key.len() + alias.len() + 8);
                write_len_delimited_field(1, key.as_bytes(), &mut entry);
                write_len_delimited_field(2, alias.as_bytes(), &mut entry);
                write_len_delimited_field(13, &entry, out);
                return Ok(());
            }
        }
        out.extend_from_slice(raw_field);
        Ok(())
    })
}

fn rewrite_message<F>(bytes: &[u8], mut on_field: F) -> Result<Vec<u8>, LlmError>
where
    F: FnMut(u32, u32, &[u8], &[u8], &mut Vec<u8>) -> Result<(), LlmError>,
{
    let mut out = Vec::with_capacity(bytes.len());
    let mut pos = 0usize;
    while pos < bytes.len() {
        let field_start = pos;
        let (tag, next) = decode_slice_varint(bytes, pos)?;
        pos = next;
        let field_num = u32::try_from(tag >> 3).map_err(|_| LlmError::ModelLoad {
            message: "ONNX protobuf field number out of range".to_owned(),
        })?;
        if field_num == 0 {
            return Err(LlmError::ModelLoad {
                message: "ONNX protobuf contains invalid field number 0".to_owned(),
            });
        }
        let wire_type = (tag & 0x7) as u32;
        let (payload, field_end) =
            match wire_type {
                WIRE_VARINT => {
                    let (_, end) = decode_slice_varint(bytes, pos)?;
                    (&bytes[pos..end], end)
                },
                WIRE_64BIT => {
                    let end = pos.checked_add(8).filter(|&e| e <= bytes.len()).ok_or_else(|| {
                        LlmError::ModelLoad {
                            message: "truncated ONNX protobuf 64-bit field".to_owned(),
                        }
                    })?;
                    (&bytes[pos..end], end)
                },
                WIRE_LEN_DELIMITED => {
                    let (len, data_start) = decode_slice_varint(bytes, pos)?;
                    let len_usize = usize::try_from(len).map_err(|_| LlmError::ModelLoad {
                        message: "ONNX protobuf length exceeds platform address space".to_owned(),
                    })?;
                    let end = data_start
                        .checked_add(len_usize)
                        .filter(|&e| e <= bytes.len())
                        .ok_or_else(|| LlmError::ModelLoad {
                            message: "truncated ONNX protobuf length-delimited field".to_owned(),
                        })?;
                    (&bytes[data_start..end], end)
                },
                WIRE_32BIT => {
                    let end = pos.checked_add(4).filter(|&e| e <= bytes.len()).ok_or_else(|| {
                        LlmError::ModelLoad {
                            message: "truncated ONNX protobuf 32-bit field".to_owned(),
                        }
                    })?;
                    (&bytes[pos..end], end)
                },
                other => {
                    return Err(LlmError::ModelLoad {
                        message: format!("unsupported ONNX protobuf wire type {other}"),
                    });
                },
            };
        on_field(field_num, wire_type, &bytes[field_start..field_end], payload, &mut out)?;
        pos = field_end;
    }
    Ok(out)
}

fn decode_slice_varint(bytes: &[u8], mut pos: usize) -> Result<(u64, usize), LlmError> {
    let mut result = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let &byte = bytes.get(pos).ok_or_else(|| LlmError::ModelLoad {
            message: "truncated ONNX protobuf varint".to_owned(),
        })?;
        pos += 1;
        let val = u64::from(byte & 0x7f);
        if shift == 63 && val > 1 {
            return Err(LlmError::ModelLoad {
                message: "ONNX protobuf varint overflow".to_owned(),
            });
        }
        result |= val << shift;
        if (byte & 0x80) == 0 {
            return Ok((result, pos));
        }
        shift += 7;
    }
    Err(LlmError::ModelLoad {
        message: "malformed ONNX protobuf varint exceeds 10 bytes".to_owned(),
    })
}

fn write_varint(mut val: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (val & 0x7f) as u8;
        val >>= 7;
        if val == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn write_len_delimited_field(field_num: u32, payload: &[u8], out: &mut Vec<u8>) {
    write_varint((u64::from(field_num) << 3) | u64::from(WIRE_LEN_DELIMITED), out);
    write_varint(payload.len() as u64, out);
    out.extend_from_slice(payload);
}

/// Scans raw ONNX `ModelProto` protobuf bytes and returns every unique external tensor data
/// `location` referenced anywhere in the model graph or nested subgraph attributes.
pub fn collect_external_data_locations(model_bytes: &[u8]) -> Result<Vec<String>, LlmError> {
    Ok(scan_external_data_bytes(model_bytes)?.all_locations())
}

/// Scans raw ONNX `ModelProto` protobuf bytes and separates top-level vs nested subgraph external
/// tensor data references.
pub fn scan_external_data_bytes(model_bytes: &[u8]) -> Result<ExternalDataScan, LlmError> {
    let mut cursor = Cursor::new(model_bytes);
    scan_external_data_reader(&mut cursor, model_bytes.len() as u64)
}

/// Scans an ONNX `ModelProto` from a seekable reader (`std::fs::File` or in-memory cursor),
/// seeking past inline tensor payloads (`raw_data`) in `O(1)` memory.
pub fn collect_external_data_locations_from_reader<R: Read + Seek>(
    reader: &mut R,
    total_len: u64,
) -> Result<Vec<String>, LlmError> {
    Ok(scan_external_data_reader(reader, total_len)?.all_locations())
}

/// Scans an ONNX `ModelProto` from a seekable reader, separating top-level and subgraph references.
pub fn scan_external_data_reader<R: Read + Seek>(
    reader: &mut R,
    total_len: u64,
) -> Result<ExternalDataScan, LlmError> {
    let mut seen_top = HashSet::new();
    let mut seen_sub = HashSet::new();
    let mut scan = ExternalDataScan::default();
    let mut state = Scanner {
        reader,
        seen_top: &mut seen_top,
        seen_sub: &mut seen_sub,
        scan: &mut scan,
    };
    state.scan_model_proto(total_len)?;
    Ok(scan)
}

#[derive(Default)]
struct TensorProtoScanState {
    data_location: u64,
    location_entry: Option<String>,
}

#[derive(Default)]
struct SparseTensorScanState {
    values: TensorProtoScanState,
    indices: TensorProtoScanState,
}

struct Scanner<'a, R> {
    reader: &'a mut R,
    seen_top: &'a mut HashSet<String>,
    seen_sub: &'a mut HashSet<String>,
    scan: &'a mut ExternalDataScan,
}

impl<R: Read + Seek> Scanner<'_, R> {
    fn scan_model_proto(&mut self, end: u64) -> Result<(), LlmError> {
        while self.pos()? < end {
            let (field_num, wire_type) = self.read_tag(end)?;
            match (field_num, wire_type) {
                (7, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    self.scan_graph_proto(sub_end, 0)?;
                },
                (20, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    self.scan_training_info_proto(sub_end)?;
                },
                (25, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    self.scan_function_proto(sub_end)?;
                },
                _ => self.skip_field(wire_type, end)?,
            }
        }
        Ok(())
    }

    fn scan_training_info_proto(&mut self, end: u64) -> Result<(), LlmError> {
        while self.pos()? < end {
            let (field_num, wire_type) = self.read_tag(end)?;
            match (field_num, wire_type) {
                (1 | 2, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    self.scan_graph_proto(sub_end, 1)?;
                },
                _ => self.skip_field(wire_type, end)?,
            }
        }
        Ok(())
    }

    fn scan_function_proto(&mut self, end: u64) -> Result<(), LlmError> {
        while self.pos()? < end {
            let (field_num, wire_type) = self.read_tag(end)?;
            match (field_num, wire_type) {
                (7, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    self.scan_node_proto(sub_end, 1)?;
                },
                (11, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    self.scan_attribute_proto(sub_end, 1)?;
                },
                _ => self.skip_field(wire_type, end)?,
            }
        }
        Ok(())
    }

    fn scan_graph_proto(&mut self, end: u64, depth: usize) -> Result<(), LlmError> {
        if depth > MAX_NESTING_DEPTH {
            return Err(LlmError::ModelLoad {
                message: "ONNX model exceeds maximum nested subgraph depth".to_owned(),
            });
        }
        while self.pos()? < end {
            let (field_num, wire_type) = self.read_tag(end)?;
            match (field_num, wire_type) {
                (1, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    self.scan_node_proto(sub_end, depth)?;
                },
                (5, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    self.scan_tensor_proto(sub_end, depth > 0)?;
                },
                (15, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    // ONNX Runtime's `AddExternalInitializersFromFilesInMemory` only applies to
                    // dense `GraphProto.initializer` entries; `sparse_initializer` reads directly
                    // from disk (relative to CWD under `commit_from_memory`). Always classify as
                    // non-in-memory-registrable so in-memory / NSH sandboxed loaders reject it.
                    self.scan_sparse_tensor_proto(sub_end, true)?;
                },
                _ => self.skip_field(wire_type, end)?,
            }
        }
        Ok(())
    }

    fn scan_node_proto(&mut self, end: u64, depth: usize) -> Result<(), LlmError> {
        while self.pos()? < end {
            let (field_num, wire_type) = self.read_tag(end)?;
            if field_num == 5 && wire_type == WIRE_LEN_DELIMITED {
                let sub_end = self.read_submessage_end(end)?;
                self.scan_attribute_proto(sub_end, depth)?;
            } else {
                self.skip_field(wire_type, end)?;
            }
        }
        Ok(())
    }

    fn scan_attribute_proto(&mut self, end: u64, depth: usize) -> Result<(), LlmError> {
        let mut singular_tensor = TensorProtoScanState::default();
        let mut singular_sparse = SparseTensorScanState::default();
        while self.pos()? < end {
            let (field_num, wire_type) = self.read_tag(end)?;
            match (field_num, wire_type) {
                (5, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    self.merge_tensor_proto(sub_end, &mut singular_tensor)?;
                },
                (10, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    self.scan_tensor_proto(sub_end, true)?;
                },
                (6 | 11, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    self.scan_graph_proto(sub_end, depth + 1)?;
                },
                (22, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    self.merge_sparse_tensor_proto(sub_end, &mut singular_sparse)?;
                },
                (23, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    self.scan_sparse_tensor_proto(sub_end, true)?;
                },
                _ => self.skip_field(wire_type, end)?,
            }
        }
        self.finalize_tensor_proto(singular_tensor, true)?;
        self.finalize_sparse_tensor_proto(singular_sparse, true)?;
        Ok(())
    }

    fn scan_sparse_tensor_proto(&mut self, end: u64, in_subgraph: bool) -> Result<(), LlmError> {
        let mut state = SparseTensorScanState::default();
        self.merge_sparse_tensor_proto(end, &mut state)?;
        self.finalize_sparse_tensor_proto(state, in_subgraph)
    }

    fn merge_sparse_tensor_proto(
        &mut self,
        end: u64,
        state: &mut SparseTensorScanState,
    ) -> Result<(), LlmError> {
        while self.pos()? < end {
            let (field_num, wire_type) = self.read_tag(end)?;
            match (field_num, wire_type) {
                (1, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    self.merge_tensor_proto(sub_end, &mut state.values)?;
                },
                (2, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    self.merge_tensor_proto(sub_end, &mut state.indices)?;
                },
                _ => self.skip_field(wire_type, end)?,
            }
        }
        Ok(())
    }

    fn finalize_sparse_tensor_proto(
        &mut self,
        state: SparseTensorScanState,
        in_subgraph: bool,
    ) -> Result<(), LlmError> {
        self.finalize_tensor_proto(state.values, in_subgraph)?;
        self.finalize_tensor_proto(state.indices, in_subgraph)?;
        Ok(())
    }

    fn scan_tensor_proto(&mut self, end: u64, in_subgraph: bool) -> Result<(), LlmError> {
        let mut state = TensorProtoScanState::default();
        self.merge_tensor_proto(end, &mut state)?;
        self.finalize_tensor_proto(state, in_subgraph)
    }

    fn merge_tensor_proto(&mut self, end: u64, state: &mut TensorProtoScanState) -> Result<(), LlmError> {
        while self.pos()? < end {
            let (field_num, wire_type) = self.read_tag(end)?;
            match (field_num, wire_type) {
                (13, WIRE_LEN_DELIMITED) => {
                    let sub_end = self.read_submessage_end(end)?;
                    let (key, value) = self.read_string_string_entry(sub_end)?;
                    if key == "location" {
                        if state.location_entry.is_some() {
                            return Err(LlmError::ModelLoad {
                                message: "ONNX tensor declares duplicate external_data location entries"
                                    .to_owned(),
                            });
                        }
                        state.location_entry = Some(value);
                    }
                },
                (14, WIRE_VARINT) => {
                    state.data_location = self.read_varint(end)?;
                },
                _ => self.skip_field(wire_type, end)?,
            }
        }
        Ok(())
    }

    fn finalize_tensor_proto(
        &mut self,
        state: TensorProtoScanState,
        in_subgraph: bool,
    ) -> Result<(), LlmError> {
        match state.data_location {
            DATA_LOCATION_DEFAULT => {
                if let Some(loc) = state.location_entry
                    && !loc.is_empty()
                {
                    self.record_location(loc, in_subgraph);
                }
            },
            DATA_LOCATION_EXTERNAL => {
                let loc = state
                    .location_entry
                    .filter(|val| !val.is_empty())
                    .ok_or_else(|| LlmError::ModelLoad {
                        message: "ONNX tensor declares EXTERNAL data_location without a location entry"
                            .to_owned(),
                    })?;
                self.record_location(loc, in_subgraph);
            },
            other => {
                return Err(LlmError::ModelLoad {
                    message: format!("ONNX tensor declares unsupported data_location value {other}"),
                });
            },
        }
        Ok(())
    }

    fn read_string_string_entry(&mut self, end: u64) -> Result<(String, String), LlmError> {
        let mut key = String::new();
        let mut value = String::new();
        while self.pos()? < end {
            let (field_num, wire_type) = self.read_tag(end)?;
            match (field_num, wire_type) {
                (1, WIRE_LEN_DELIMITED) => {
                    key = self.read_utf8_string(end)?;
                },
                (2, WIRE_LEN_DELIMITED) => {
                    value = self.read_utf8_string(end)?;
                },
                _ => self.skip_field(wire_type, end)?,
            }
        }
        Ok((key, value))
    }

    fn record_location(&mut self, location: String, in_subgraph: bool) {
        if in_subgraph {
            if self.seen_sub.insert(location.clone()) {
                self.scan.subgraph.push(location);
            }
        } else if self.seen_top.insert(location.clone()) {
            self.scan.top_level.push(location);
        }
    }

    fn pos(&mut self) -> Result<u64, LlmError> {
        self.reader.stream_position().map_err(LlmError::Io)
    }

    fn read_tag(&mut self, end: u64) -> Result<(u32, u32), LlmError> {
        let tag = self.read_varint(end)?;
        let field_num = u32::try_from(tag >> 3).map_err(|_| LlmError::ModelLoad {
            message: "ONNX protobuf field number out of range".to_owned(),
        })?;
        if field_num == 0 {
            return Err(LlmError::ModelLoad {
                message: "ONNX protobuf contains invalid field number 0".to_owned(),
            });
        }
        let wire_type = (tag & 0x7) as u32;
        Ok((field_num, wire_type))
    }

    fn read_varint(&mut self, end: u64) -> Result<u64, LlmError> {
        let mut result = 0u64;
        let mut shift = 0u32;
        let mut byte = [0u8; 1];

        for _ in 0..10 {
            if self.pos()? >= end {
                return Err(LlmError::ModelLoad {
                    message: "truncated ONNX protobuf varint".to_owned(),
                });
            }
            self.reader
                .read_exact(&mut byte)
                .map_err(|err| LlmError::ModelLoad {
                    message: format!("failed reading ONNX protobuf varint: {err}"),
                })?;
            let val = u64::from(byte[0] & 0x7f);
            if shift == 63 && val > 1 {
                return Err(LlmError::ModelLoad {
                    message: "ONNX protobuf varint overflow".to_owned(),
                });
            }
            result |= val << shift;
            if (byte[0] & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }

        Err(LlmError::ModelLoad {
            message: "malformed ONNX protobuf varint exceeds 10 bytes".to_owned(),
        })
    }

    fn read_submessage_end(&mut self, parent_end: u64) -> Result<u64, LlmError> {
        let len = self.read_varint(parent_end)?;
        let start = self.pos()?;
        let sub_end = start.checked_add(len).ok_or_else(|| LlmError::ModelLoad {
            message: "ONNX protobuf length overflow".to_owned(),
        })?;
        if sub_end > parent_end {
            return Err(LlmError::ModelLoad {
                message: "truncated ONNX protobuf length-delimited field".to_owned(),
            });
        }
        Ok(sub_end)
    }

    fn read_utf8_string(&mut self, end: u64) -> Result<String, LlmError> {
        let len = self.read_varint(end)?;
        let start = self.pos()?;
        let str_end = start.checked_add(len).ok_or_else(|| LlmError::ModelLoad {
            message: "ONNX protobuf string length overflow".to_owned(),
        })?;
        if str_end > end {
            return Err(LlmError::ModelLoad {
                message: "truncated ONNX protobuf string field".to_owned(),
            });
        }
        let len_usize = usize::try_from(len).map_err(|_| LlmError::ModelLoad {
            message: "ONNX external_data string length exceeds platform address space".to_owned(),
        })?;
        if len_usize > MAX_EXTERNAL_STRING_BYTES {
            return Err(LlmError::ModelLoad {
                message: "ONNX external_data string exceeds maximum allowed length".to_owned(),
            });
        }
        let mut buf = vec![0u8; len_usize];
        self.reader
            .read_exact(&mut buf)
            .map_err(|err| LlmError::ModelLoad {
                message: format!("failed reading ONNX protobuf string: {err}"),
            })?;
        String::from_utf8(buf).map_err(|_| LlmError::ModelLoad {
            message: "ONNX external_data entry is not valid UTF-8".to_owned(),
        })
    }

    fn skip_field(&mut self, wire_type: u32, end: u64) -> Result<(), LlmError> {
        let skip_len = match wire_type {
            WIRE_VARINT => {
                self.read_varint(end)?;
                return Ok(());
            },
            WIRE_64BIT => 8u64,
            WIRE_LEN_DELIMITED => self.read_varint(end)?,
            WIRE_32BIT => 4u64,
            other => {
                return Err(LlmError::ModelLoad {
                    message: format!("unsupported ONNX protobuf wire type {other}"),
                });
            },
        };
        let target = self
            .pos()?
            .checked_add(skip_len)
            .ok_or_else(|| LlmError::ModelLoad {
                message: "ONNX protobuf field offset overflow".to_owned(),
            })?;
        if target > end {
            return Err(LlmError::ModelLoad {
                message: "truncated ONNX protobuf field".to_owned(),
            });
        }
        self.reader.seek(SeekFrom::Start(target)).map_err(LlmError::Io)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_varint(mut val: u64, out: &mut Vec<u8>) {
        loop {
            let byte = (val & 0x7f) as u8;
            val >>= 7;
            if val == 0 {
                out.push(byte);
                break;
            }
            out.push(byte | 0x80);
        }
    }

    fn encode_len_delimited(field_num: u32, payload: &[u8], out: &mut Vec<u8>) {
        encode_varint((u64::from(field_num) << 3) | u64::from(WIRE_LEN_DELIMITED), out);
        encode_varint(payload.len() as u64, out);
        out.extend_from_slice(payload);
    }

    fn encode_varint_field(field_num: u32, val: u64, out: &mut Vec<u8>) {
        encode_varint((u64::from(field_num) << 3) | u64::from(WIRE_VARINT), out);
        encode_varint(val, out);
    }

    fn encode_string_entry(key: &str, value: &str) -> Vec<u8> {
        let mut out = Vec::new();
        encode_len_delimited(1, key.as_bytes(), &mut out);
        encode_len_delimited(2, value.as_bytes(), &mut out);
        out
    }

    fn encode_external_tensor(locations: &[&str]) -> Vec<u8> {
        let mut out = Vec::new();
        for loc in locations {
            encode_len_delimited(13, &encode_string_entry("location", loc), &mut out);
        }
        encode_varint_field(14, DATA_LOCATION_EXTERNAL, &mut out);
        out
    }

    #[test]
    fn attribute_ints_and_strings_are_skipped_while_tensors_and_graphs_are_scanned() {
        // AttributeProto field 8 (`repeated int64 ints` packed) and field 9 (`repeated bytes strings`)
        // contain raw bytes that are NOT valid protobuf messages (e.g. 0x00 invalid field number 0).
        let mut attr = Vec::new();
        encode_len_delimited(8, &[0x00, 0x01, 0x02], &mut attr);
        encode_len_delimited(9, b"\x00raw-string", &mut attr);
        // AttributeProto field 10 (`repeated TensorProto tensors`)
        encode_len_delimited(10, &encode_external_tensor(&["attr_tensors.bin"]), &mut attr);
        // AttributeProto field 11 (`repeated GraphProto graphs`)
        let mut sub_graph = Vec::new();
        encode_len_delimited(5, &encode_external_tensor(&["attr_graphs.bin"]), &mut sub_graph);
        encode_len_delimited(11, &sub_graph, &mut attr);

        let mut node = Vec::new();
        encode_len_delimited(5, &attr, &mut node);
        let mut graph = Vec::new();
        encode_len_delimited(1, &node, &mut graph);
        let mut model = Vec::new();
        encode_len_delimited(7, &graph, &mut model);

        let scan = scan_external_data_bytes(&model).expect("scan should succeed");
        assert!(scan.top_level.is_empty());
        assert_eq!(scan.subgraph, vec!["attr_tensors.bin", "attr_graphs.bin"]);
    }

    #[test]
    fn model_functions_and_training_info_external_data_are_scanned() {
        // FunctionProto node (field 7) + default attribute_proto (field 11)
        let mut fn_node_attr = Vec::new();
        encode_len_delimited(5, &encode_external_tensor(&["fn_node.bin"]), &mut fn_node_attr);
        let mut fn_node = Vec::new();
        encode_len_delimited(5, &fn_node_attr, &mut fn_node);
        let mut fn_default_attr = Vec::new();
        encode_len_delimited(5, &encode_external_tensor(&["fn_attr.bin"]), &mut fn_default_attr);
        let mut function = Vec::new();
        encode_len_delimited(7, &fn_node, &mut function);
        encode_len_delimited(11, &fn_default_attr, &mut function);

        // TrainingInfoProto initialization (field 1) + algorithm (field 2)
        let mut init_graph = Vec::new();
        encode_len_delimited(5, &encode_external_tensor(&["train_init.bin"]), &mut init_graph);
        let mut algo_graph = Vec::new();
        encode_len_delimited(5, &encode_external_tensor(&["train_algo.bin"]), &mut algo_graph);
        let mut training_info = Vec::new();
        encode_len_delimited(1, &init_graph, &mut training_info);
        encode_len_delimited(2, &algo_graph, &mut training_info);

        let mut model = Vec::new();
        encode_len_delimited(20, &training_info, &mut model);
        encode_len_delimited(25, &function, &mut model);

        let scan = scan_external_data_bytes(&model).expect("scan should succeed");
        assert!(scan.top_level.is_empty());
        assert_eq!(
            scan.subgraph,
            vec!["train_init.bin", "train_algo.bin", "fn_node.bin", "fn_attr.bin"]
        );
    }

    #[test]
    fn duplicate_external_data_location_entries_are_rejected() {
        let mut graph = Vec::new();
        encode_len_delimited(5, &encode_external_tensor(&["first.bin", "second.bin"]), &mut graph);
        let mut model = Vec::new();
        encode_len_delimited(7, &graph, &mut model);

        let err = scan_external_data_bytes(&model).expect_err("duplicate location keys must fail");
        assert!(matches!(err, LlmError::ModelLoad { .. }), "got {err:?}");
    }

    #[test]
    fn join_external_data_path_normalizes_windows_verbatim_and_preserves_drive_relative() {
        let verbatim = Path::new(r"\\?\C:\Users\demo\app\models");
        assert_eq!(
            join_external_data_path(verbatim, "sub/weights.bin", true),
            Path::new(r"\\?\C:\Users\demo\app\models\sub\weights.bin")
        );
        assert_eq!(
            join_external_data_path(verbatim, "./weights.bin", true),
            Path::new(r"\\?\C:\Users\demo\app\models\weights.bin")
        );
        assert_eq!(
            join_external_data_path(verbatim, "sub/./weights.bin", true),
            Path::new(r"\\?\C:\Users\demo\app\models\sub\weights.bin")
        );
        assert_eq!(
            join_external_data_path(verbatim, "sub/../weights.bin", true),
            Path::new(r"\\?\C:\Users\demo\app\models\weights.bin")
        );
        assert_eq!(
            join_external_data_path(verbatim, "sub//weights.bin", true),
            Path::new(r"\\?\C:\Users\demo\app\models\sub\weights.bin")
        );
        assert_eq!(
            join_external_data_path(verbatim, "../outside/weights.bin", true),
            Path::new(r"\\?\C:\Users\demo\app\outside\weights.bin")
        );
        assert_eq!(
            join_external_data_path(verbatim, "../../outside/ext_bias.bin", true),
            Path::new(r"\\?\C:\Users\demo\outside\ext_bias.bin")
        );
        assert_eq!(
            join_external_data_path(verbatim, "../../../../../../secret.bin", true),
            Path::new(r"\\?\C:\secret.bin")
        );
        assert_eq!(
            join_external_data_path(verbatim, r"\secret.bin", true),
            Path::new(r"\\?\C:\secret.bin")
        );
        assert_eq!(
            join_external_data_path(verbatim, "C:weights.bin", true),
            Path::new("C:weights.bin")
        );
        assert_eq!(
            join_external_data_path(verbatim, r"D:\foo\weights.bin", true),
            Path::new(r"D:\foo\weights.bin")
        );
        assert_eq!(
            join_external_data_path(verbatim, "D:sub/weights.bin", true),
            Path::new(r"D:sub\weights.bin")
        );
        assert_eq!(
            join_external_data_path(verbatim, r"\\server\share\foo.bin", true),
            Path::new(r"\\server\share\foo.bin")
        );
        assert_eq!(
            join_external_data_path(verbatim, "/top_weights.bin", true),
            Path::new(r"\\?\C:\top_weights.bin")
        );

        let verbatim_unc = Path::new(r"\\?\UNC\server\share\dir\models");
        assert_eq!(
            join_external_data_path(verbatim_unc, "./weights.bin", true),
            Path::new(r"\\?\UNC\server\share\dir\models\weights.bin")
        );
        assert_eq!(
            join_external_data_path(verbatim_unc, "sub/../weights.bin", true),
            Path::new(r"\\?\UNC\server\share\dir\models\weights.bin")
        );
        assert_eq!(
            join_external_data_path(verbatim_unc, "../../../../../../secret.bin", true),
            Path::new(r"\\?\UNC\server\share\secret.bin")
        );
        assert_eq!(
            join_external_data_path(verbatim_unc, r"\secret.bin", true),
            Path::new(r"\\?\UNC\server\share\secret.bin")
        );

        let verbatim_vol = Path::new(r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\models");
        assert_eq!(
            join_external_data_path(verbatim_vol, "../../../../secret.bin", true),
            Path::new(r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\secret.bin")
        );

        for root in [
            r"\\?\GLOBALROOT\Device\HarddiskVolume1",
            r"\\?\GLOBALROOT\DosDevices\C:",
            r"\\?\GLOBALROOT\??\C:",
            r"\\?\GLOBALROOT\GLOBAL??\C:",
            r"\\?\Global\C:",
            r"\\?\Global\Global\C:",
            r"\\?\Global\GLOBALROOT\Device\HarddiskVolume1",
            r"\\?\GLOBALROOT\??\Global\C:",
            r"\\.\C:",
        ] {
            let model_dir = PathBuf::from(format!(r"{root}\models"));
            assert_eq!(
                join_external_data_path(&model_dir, "sub/weights.bin", true),
                PathBuf::from(format!(r"{root}\models\sub\weights.bin"))
            );
            assert_eq!(
                join_external_data_path(&model_dir, "sub/../weights.bin", true),
                PathBuf::from(format!(r"{root}\models\weights.bin"))
            );
            assert_eq!(
                join_external_data_path(&model_dir, "/top_weights.bin", true),
                PathBuf::from(format!(r"{root}\top_weights.bin"))
            );
            assert_eq!(
                join_external_data_path(&model_dir, "../../../../secret.bin", true),
                PathBuf::from(format!(r"{root}\secret.bin"))
            );
        }

        for unc_root in [
            r"\\?\GLOBALROOT\DosDevices\UNC\server\share",
            r"\\?\GLOBALROOT\??\UNC\server\share",
            r"\\?\GLOBALROOT\GLOBAL??\UNC\server\share",
            r"\\?\Global\UNC\server\share",
            r"\\?\GLOBALROOT\??\Global\UNC\server\share",
        ] {
            let model_dir = PathBuf::from(format!(r"{unc_root}\dir\models"));
            assert_eq!(
                join_external_data_path(&model_dir, "../../../../secret.bin", true),
                PathBuf::from(format!(r"{unc_root}\secret.bin"))
            );
            assert_eq!(
                join_external_data_path(&model_dir, "/secret.bin", true),
                PathBuf::from(format!(r"{unc_root}\secret.bin"))
            );
        }

        assert_eq!(
            join_external_data_path(Path::new("/app/models"), "sub/weights.bin", false),
            Path::new("/app/models/sub/weights.bin")
        );
    }

    #[test]
    fn external_location_alias_triggers_on_any_separator_or_special_segment_but_skips_flat_names() {
        for needs_alias in [
            "sub/weights.bin",
            r"sub\weights.bin",
            "./weights.bin",
            "../weights.bin",
            ".",
            "..",
            "C:weights.bin",
            "",
        ] {
            assert!(
                external_location_needs_in_memory_alias(needs_alias),
                "expected alias for '{needs_alias}'"
            );
        }

        for flat_name in ["weights.bin", "model.onnx.data", "layer_0.bin"] {
            assert!(
                !external_location_needs_in_memory_alias(flat_name),
                "expected zero-copy flat filename for '{flat_name}'"
            );
        }
    }

    #[test]
    fn normalize_windows_verbatim_wide_preserves_unpaired_surrogates_and_normalizes_segments() {
        fn wide_with_surrogate(prefix: &str, suffix: &str) -> Vec<u16> {
            let mut out: Vec<u16> = prefix.encode_utf16().collect();
            out.push(0xD800);
            out.extend(suffix.encode_utf16());
            out
        }

        // `\\?\C:\dir_<0xD800>\models`
        let base_c = wide_with_surrogate(r"\\?\C:\dir_", r"\models");
        assert_eq!(
            normalize_windows_verbatim_wide(&base_c, "./weights.bin"),
            Some(wide_with_surrogate(r"\\?\C:\dir_", r"\models\weights.bin"))
        );
        assert_eq!(
            normalize_windows_verbatim_wide(&base_c, "sub/./weights.bin"),
            Some(wide_with_surrogate(r"\\?\C:\dir_", r"\models\sub\weights.bin"))
        );
        assert_eq!(
            normalize_windows_verbatim_wide(&base_c, "sub//weights.bin"),
            Some(wide_with_surrogate(r"\\?\C:\dir_", r"\models\sub\weights.bin"))
        );
        assert_eq!(
            normalize_windows_verbatim_wide(&base_c, "sub/../weights.bin"),
            Some(wide_with_surrogate(r"\\?\C:\dir_", r"\models\weights.bin"))
        );
        assert_eq!(
            normalize_windows_verbatim_wide(&base_c, "../../../../secret.bin"),
            Some(r"\\?\C:\secret.bin".encode_utf16().collect())
        );
        assert_eq!(
            normalize_windows_verbatim_wide(&base_c, r"\secret.bin"),
            Some(r"\\?\C:\secret.bin".encode_utf16().collect())
        );

        // `\\?\UNC\server\share\dir_<0xD800>\models`
        let base_unc = wide_with_surrogate(r"\\?\UNC\server\share\dir_", r"\models");
        assert_eq!(
            normalize_windows_verbatim_wide(&base_unc, "./weights.bin"),
            Some(wide_with_surrogate(r"\\?\UNC\server\share\dir_", r"\models\weights.bin"))
        );
        assert_eq!(
            normalize_windows_verbatim_wide(&base_unc, "sub/../weights.bin"),
            Some(wide_with_surrogate(r"\\?\UNC\server\share\dir_", r"\models\weights.bin"))
        );
        assert_eq!(
            normalize_windows_verbatim_wide(&base_unc, "../../../../secret.bin"),
            Some(r"\\?\UNC\server\share\secret.bin".encode_utf16().collect())
        );

        // `\\.\C:\dir_<0xD800>\models`
        let base_dev = wide_with_surrogate(r"\\.\C:\dir_", r"\models");
        assert_eq!(
            normalize_windows_verbatim_wide(&base_dev, "sub/../weights.bin"),
            Some(wide_with_surrogate(r"\\.\C:\dir_", r"\models\weights.bin"))
        );

        // `Global\` and nested `GLOBALROOT\` roots preserve the full volume/share root across
        // unpaired surrogates for rooted and `..` locations.
        for root in [
            r"\\?\Global\C:",
            r"\\?\Global\Global\C:",
            r"\\?\Global\GLOBALROOT\Device\HarddiskVolume1",
            r"\\?\GLOBALROOT\??\Global\C:",
            r"\\?\Global\UNC\server\share",
        ] {
            let base = wide_with_surrogate(&format!(r"{root}\dir_"), r"\models");
            assert_eq!(
                normalize_windows_verbatim_wide(&base, "sub/../weights.bin"),
                Some(wide_with_surrogate(&format!(r"{root}\dir_"), r"\models\weights.bin"))
            );
            assert_eq!(
                normalize_windows_verbatim_wide(&base, "/top_weights.bin"),
                Some(format!(r"{root}\top_weights.bin").encode_utf16().collect())
            );
            assert_eq!(
                normalize_windows_verbatim_wide(&base, "../../../../secret.bin"),
                Some(format!(r"{root}\secret.bin").encode_utf16().collect())
            );
        }

        // Non-verbatim path returns `None`.
        let non_verbatim = wide_with_surrogate(r"C:\dir_", r"\models");
        assert_eq!(normalize_windows_verbatim_wide(&non_verbatim, "./weights.bin"), None);
    }

    #[cfg(windows)]
    #[test]
    fn windows_join_external_data_path_normalizes_verbatim_unpaired_surrogate_osstring() {
        use std::ffi::OsString;
        use std::os::windows::ffi::OsStringExt as _;

        let mut dir_wide: Vec<u16> = r"\\?\C:\dir_".encode_utf16().collect();
        dir_wide.push(0xD800);
        dir_wide.extend(r"\models".encode_utf16());
        let dir = PathBuf::from(OsString::from_wide(&dir_wide));
        assert!(dir.to_str().is_none(), "expected non-UTF-8 OsString with unpaired surrogate");

        let mut expected_wide: Vec<u16> = r"\\?\C:\dir_".encode_utf16().collect();
        expected_wide.push(0xD800);
        expected_wide.extend(r"\models\weights.bin".encode_utf16());
        let expected = PathBuf::from(OsString::from_wide(&expected_wide));

        assert_eq!(join_external_data_path(&dir, "./weights.bin", true), expected);
        assert_eq!(join_external_data_path(&dir, "sub/../weights.bin", true), expected);
        assert_eq!(
            join_external_data_path(&dir, "../../../../secret.bin", true),
            PathBuf::from(r"\\?\C:\secret.bin")
        );
    }
}
