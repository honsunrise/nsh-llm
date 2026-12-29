//! Pure-Rust structural and byte-length integrity validation for GGML Whisper models.
//!
//! Runs before invoking `whisper.cpp` so truncated weight tensors (which `whisper.cpp` silently
//! short-reads) and corrupt/incomplete tensor tables (which leak GGML contexts and buffers on
//! error in `whisper.cpp`) are rejected deterministically with zero native allocations.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};

use nsh_llm_common::LlmError;

const GGML_FILE_MAGIC: u32 = 0x6767_6d6c;
const GGML_QNT_VERSION_FACTOR: i32 = 1000;
/// `whisper.cpp` allocates fixed-size compute graphs of `WHISPER_MAX_NODES = 4096` tensors
/// (`whisper.cpp:147,558,2065,2496`). Encoder layers create ~30 graph tensors each and decoder
/// layers create ~54 graph tensors each; capping layer counts here prevents GGML metadata-pool
/// assertion aborts inside `whisper_init_state` while comfortably exceeding Whisper Large-v3 (32).
const MAX_WHISPER_AUDIO_LAYERS: i32 = 96;
const MAX_WHISPER_TEXT_LAYERS: i32 = 64;
const MIN_WHISPER_VOCAB_SIZE: i32 = 51_864;
const MAX_WHISPER_VOCAB_SIZE: i32 = 51_866;
const MIN_WHISPER_TEXT_CTX: i32 = 16;
const MAX_WHISPER_AUDIO_CTX: i32 = (i32::MAX / 2) - 256;
const WHISPER_KV_PAD_ALIGN: i32 = 256;
const WHISPER_MAX_KV_FACTOR: i32 = 10;
const MAX_TENSOR_NAME_LEN: i32 = 256;
const WHISPER_FILTER_N_FFT: i32 = 201;

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q4_1: u32 = 3;
const GGML_TYPE_Q5_0: u32 = 6;
const GGML_TYPE_Q5_1: u32 = 7;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_Q8_1: u32 = 9;
const GGML_TYPE_Q2_K: u32 = 10;
const GGML_TYPE_Q3_K: u32 = 11;
const GGML_TYPE_Q4_K: u32 = 12;
const GGML_TYPE_Q5_K: u32 = 13;
const GGML_TYPE_Q6_K: u32 = 14;
const GGML_TYPE_Q8_K: u32 = 15;
const GGML_TYPE_IQ2_XXS: u32 = 16;
const GGML_TYPE_IQ2_XS: u32 = 17;
const GGML_TYPE_IQ3_XXS: u32 = 18;
const GGML_TYPE_IQ1_S: u32 = 19;
const GGML_TYPE_IQ4_NL: u32 = 20;
const GGML_TYPE_IQ3_S: u32 = 21;
const GGML_TYPE_IQ2_S: u32 = 22;
const GGML_TYPE_IQ4_XS: u32 = 23;
const GGML_TYPE_I8: u32 = 24;
const GGML_TYPE_I16: u32 = 25;
const GGML_TYPE_I32: u32 = 26;
const GGML_TYPE_I64: u32 = 27;
const GGML_TYPE_F64: u32 = 28;
const GGML_TYPE_IQ1_M: u32 = 29;
const GGML_TYPE_BF16: u32 = 30;
const GGML_TYPE_TQ1_0: u32 = 34;
const GGML_TYPE_TQ2_0: u32 = 35;
const GGML_TYPE_MXFP4: u32 = 39;

#[derive(Clone, Copy)]
struct ExpectedTensor {
    ne: [i32; 3],
    tensor_type: u32,
}

/// Validates an already-opened GGML Whisper model file without copying tensor weights into RAM,
/// rewinds the file handle back to offset `0`, and returns its verified byte length.
pub(crate) fn validate_ggml_open_file(file: &mut File) -> Result<u64, LlmError> {
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(LlmError::InvalidInput {
            message: "whisper model path is not a regular file".to_owned(),
        });
    }
    let total_len = meta.len();
    file.seek(SeekFrom::Start(0))?;
    {
        let mut reader = BufReader::new(&mut *file);
        validate_ggml_reader(&mut reader, total_len)?;
    }
    file.seek(SeekFrom::Start(0))?;
    Ok(total_len)
}

/// Validates an in-memory GGML Whisper model byte slice.
pub(crate) fn validate_ggml_bytes(bytes: &[u8]) -> Result<(), LlmError> {
    if bytes.is_empty() {
        return Err(LlmError::ModelLoad {
            message: "whisper model buffer is empty".to_owned(),
        });
    }
    let total_len = u64::try_from(bytes.len()).map_err(|_| LlmError::ModelLoad {
        message: "whisper model buffer exceeds addressable length".to_owned(),
    })?;
    let mut cursor = Cursor::new(bytes);
    validate_ggml_reader(&mut cursor, total_len)
}

fn validate_ggml_reader<R: Read + Seek>(reader: &mut R, total_len: u64) -> Result<(), LlmError> {
    let magic = read_u32_le(reader, "GGML magic")?;
    if magic != GGML_FILE_MAGIC {
        return Err(LlmError::ModelLoad {
            message: format!("invalid GGML Whisper model magic 0x{magic:08x}"),
        });
    }

    let n_vocab = read_i32_le(reader, "n_vocab")?;
    if !(MIN_WHISPER_VOCAB_SIZE..=MAX_WHISPER_VOCAB_SIZE).contains(&n_vocab) {
        return Err(LlmError::ModelLoad {
            message: format!(
                "unsupported GGML Whisper vocab size {n_vocab} (supported range: {MIN_WHISPER_VOCAB_SIZE}..={MAX_WHISPER_VOCAB_SIZE})"
            ),
        });
    }
    let n_audio_ctx = read_positive_i32(reader, "n_audio_ctx", MAX_WHISPER_AUDIO_CTX)?;
    let n_audio_state = read_positive_i32(reader, "n_audio_state", i32::MAX / 4)?;
    let n_audio_head = read_positive_i32(reader, "n_audio_head", i32::MAX)?;
    let n_audio_layer = read_positive_i32(reader, "n_audio_layer", MAX_WHISPER_AUDIO_LAYERS)?;
    let n_text_ctx = read_i32_le(reader, "n_text_ctx")?;
    if n_text_ctx < MIN_WHISPER_TEXT_CTX {
        return Err(LlmError::ModelLoad {
            message: format!(
                "invalid GGML Whisper hparam n_text_ctx={n_text_ctx} (minimum supported: {MIN_WHISPER_TEXT_CTX})"
            ),
        });
    }
    let n_text_state = read_positive_i32(reader, "n_text_state", i32::MAX / 4)?;
    let n_text_head = read_positive_i32(reader, "n_text_head", i32::MAX)?;
    let n_text_layer = read_positive_i32(reader, "n_text_layer", MAX_WHISPER_TEXT_LAYERS)?;
    let n_mels = read_positive_i32(reader, "n_mels", i32::MAX)?;
    let raw_ftype = read_i32_le(reader, "ftype")?;

    // Guard native `int32_t` products in `whisper_init_state` / `whisper_kv_cache_init` /
    // `whisper_model_load` (`filters.data.resize(filters.n_mel * filters.n_fft)`).
    let padded_text_ctx = n_text_ctx
        .checked_add(WHISPER_KV_PAD_ALIGN - 1)
        .map(|v| (v / WHISPER_KV_PAD_ALIGN) * WHISPER_KV_PAD_ALIGN);
    if n_vocab.checked_mul(n_text_ctx).is_none()
        || n_audio_ctx.checked_mul(n_audio_state).is_none()
        || n_text_ctx.checked_mul(n_text_state).is_none()
        || n_mels.checked_mul(WHISPER_FILTER_N_FFT).is_none()
        || padded_text_ctx
            .and_then(|p| p.checked_mul(WHISPER_MAX_KV_FACTOR))
            .is_none()
    {
        return Err(LlmError::ModelLoad {
            message: format!(
                "GGML Whisper runtime state dimensions overflow native i32 limits (n_vocab={n_vocab}, n_text_ctx={n_text_ctx}, n_audio_ctx={n_audio_ctx}, n_mels={n_mels})"
            ),
        });
    }

    if n_text_state != n_audio_state {
        return Err(LlmError::ModelLoad {
            message: format!(
                "invalid GGML Whisper hparams: n_text_state ({n_text_state}) != n_audio_state ({n_audio_state})"
            ),
        });
    }
    if n_audio_state % n_audio_head != 0 || n_text_state % n_text_head != 0 {
        return Err(LlmError::ModelLoad {
            message: "invalid GGML Whisper hparams: state size is not divisible by head count".to_owned(),
        });
    }

    if raw_ftype < 0 {
        return Err(LlmError::ModelLoad {
            message: format!("invalid GGML Whisper ftype {raw_ftype}"),
        });
    }
    let ftype = raw_ftype % GGML_QNT_VERSION_FACTOR;
    if ftype == 0 {
        return Err(LlmError::ModelLoad {
            message: "GGML Whisper ALL_F32 (ftype=0) models are unsupported because whisper-rs-sys 0.15.0 CPU conv1d requires F16 convolution weights".to_owned(),
        });
    }
    let wtype = ggml_ftype_to_type(ftype).ok_or_else(|| LlmError::ModelLoad {
        message: format!("unsupported GGML Whisper ftype {ftype}"),
    })?;
    let vtype = GGML_TYPE_F16;

    // Mel filterbank
    let filter_n_mel = read_i32_le(reader, "mel filter n_mel")?;
    let filter_n_fft = read_i32_le(reader, "mel filter n_fft")?;
    if filter_n_mel != n_mels || filter_n_fft != WHISPER_FILTER_N_FFT {
        return Err(LlmError::ModelLoad {
            message: format!(
                "invalid GGML mel filter dimensions ({filter_n_mel}, {filter_n_fft}), expected ({n_mels}, {WHISPER_FILTER_N_FFT})"
            ),
        });
    }
    let filter_bytes = u64::try_from(filter_n_mel)
        .ok()
        .and_then(|m| u64::try_from(filter_n_fft).ok().and_then(|f| m.checked_mul(f)))
        .and_then(|elems| elems.checked_mul(4))
        .ok_or_else(|| LlmError::ModelLoad {
            message: "GGML mel filter byte length overflow".to_owned(),
        })?;
    skip_exact(reader, total_len, filter_bytes, "mel filterbank data")?;

    // Vocabulary
    let file_vocab = read_i32_le(reader, "vocab count")?;
    if !(0..=n_vocab).contains(&file_vocab) {
        return Err(LlmError::ModelLoad {
            message: format!("invalid GGML vocab count {file_vocab} (expected 0..={n_vocab})"),
        });
    }
    let mut has_space_token = false;
    for idx in 0..file_vocab {
        let token_len = read_u32_le(reader, "vocab token length")?;
        if token_len == 1 && !has_space_token {
            let mut byte = [0u8; 1];
            reader.read_exact(&mut byte).map_err(|_| LlmError::ModelLoad {
                message: format!("truncated GGML Whisper model while reading vocab token {idx}"),
            })?;
            if byte[0] == b' ' {
                has_space_token = true;
            }
        } else {
            skip_exact(reader, total_len, u64::from(token_len), &format!("vocab token {idx}"))?;
        }
    }
    if !has_space_token {
        return Err(LlmError::ModelLoad {
            message: "GGML Whisper model vocabulary is missing required ASCII space token \" \"".to_owned(),
        });
    }

    // Build expected Whisper tensor registry matching `whisper.cpp:1730-1845`.
    let expected = build_expected_tensors(
        n_vocab,
        n_audio_ctx,
        n_audio_state,
        n_audio_layer,
        n_text_ctx,
        n_text_state,
        n_text_layer,
        n_mels,
        wtype,
        vtype,
    );

    let mut seen: HashSet<String> = HashSet::with_capacity(expected.len());
    loop {
        let pos = reader.stream_position()?;
        if pos == total_len {
            break;
        }
        if total_len.saturating_sub(pos) < 12 {
            return Err(LlmError::ModelLoad {
                message: "truncated GGML tensor header at end of Whisper model".to_owned(),
            });
        }

        let n_dims = read_i32_le(reader, "tensor n_dims")?;
        let name_len = read_i32_le(reader, "tensor name length")?;
        let ttype_raw = read_i32_le(reader, "tensor type")?;

        if !(1..=4).contains(&n_dims) {
            return Err(LlmError::ModelLoad {
                message: format!("invalid GGML tensor rank {n_dims}"),
            });
        }
        if name_len <= 0 || name_len > MAX_TENSOR_NAME_LEN {
            return Err(LlmError::ModelLoad {
                message: format!("invalid GGML tensor name length {name_len}"),
            });
        }
        let ttype = u32::try_from(ttype_raw)
            .ok()
            .filter(|&t| ggml_type_layout(t).is_some())
            .ok_or_else(|| LlmError::ModelLoad {
                message: format!("unsupported GGML tensor type {ttype_raw}"),
            })?;

        let mut ne = [1_i32; 4];
        let mut nelements = 1_i32;
        for slot in ne.iter_mut().take(n_dims as usize) {
            let dim = read_i32_le(reader, "tensor dimension")?;
            if dim <= 0 {
                return Err(LlmError::ModelLoad {
                    message: format!("invalid non-positive GGML tensor dimension {dim}"),
                });
            }
            nelements = nelements.checked_mul(dim).ok_or_else(|| LlmError::ModelLoad {
                message: "GGML tensor element count overflow".to_owned(),
            })?;
            *slot = dim;
        }

        let mut name_buf = vec![0u8; name_len as usize];
        reader
            .read_exact(&mut name_buf)
            .map_err(|_| LlmError::ModelLoad {
                message: "truncated GGML tensor name".to_owned(),
            })?;
        let name = String::from_utf8(name_buf).map_err(|_| LlmError::ModelLoad {
            message: "GGML tensor name is not valid UTF-8".to_owned(),
        })?;

        let Some(&spec) = expected.get(&name) else {
            return Err(LlmError::ModelLoad {
                message: format!("unknown tensor '{name}' in Whisper GGML model"),
            });
        };
        if !seen.insert(name.clone()) {
            return Err(LlmError::ModelLoad {
                message: format!("duplicate tensor '{name}' in Whisper GGML model"),
            });
        }
        if ne[0] != spec.ne[0] || ne[1] != spec.ne[1] || ne[2] != spec.ne[2] || ne[3] != 1 {
            return Err(LlmError::ModelLoad {
                message: format!(
                    "tensor '{name}' has wrong shape [{}, {}, {}, {}], expected [{}, {}, {}, 1]",
                    ne[0], ne[1], ne[2], ne[3], spec.ne[0], spec.ne[1], spec.ne[2]
                ),
            });
        }

        if ttype != spec.tensor_type {
            return Err(LlmError::ModelLoad {
                message: format!("tensor '{name}' has GGML type {ttype}, expected {}", spec.tensor_type),
            });
        }

        let expected_nbytes =
            ggml_tensor_nbytes(spec.tensor_type, spec.ne).ok_or_else(|| LlmError::ModelLoad {
                message: format!("invalid GGML layout for expected tensor '{name}'"),
            })?;
        let (exp_blck, _) = ggml_type_layout(spec.tensor_type).ok_or_else(|| LlmError::ModelLoad {
            message: format!("unsupported expected GGML type for tensor '{name}'"),
        })?;
        let (_, file_type_size) = ggml_type_layout(ttype).ok_or_else(|| LlmError::ModelLoad {
            message: format!("unsupported GGML tensor type {ttype} for tensor '{name}'"),
        })?;
        let file_nbytes = u64::try_from(nelements)
            .ok()
            .and_then(|el| el.checked_mul(file_type_size))
            .map(|num| num / exp_blck)
            .ok_or_else(|| LlmError::ModelLoad {
                message: format!("tensor '{name}' byte size overflow"),
            })?;
        if file_nbytes != expected_nbytes {
            return Err(LlmError::ModelLoad {
                message: format!(
                    "tensor '{name}' has wrong byte size {file_nbytes}, expected {expected_nbytes}"
                ),
            });
        }

        skip_exact(reader, total_len, expected_nbytes, &format!("weight data for tensor '{name}'"))?;
    }

    if seen.len() != expected.len() {
        return Err(LlmError::ModelLoad {
            message: format!(
                "incomplete Whisper GGML model: expected {} tensors, found {}",
                expected.len(),
                seen.len()
            ),
        });
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_expected_tensors(
    n_vocab: i32,
    n_audio_ctx: i32,
    n_audio_state: i32,
    n_audio_layer: i32,
    n_text_ctx: i32,
    n_text_state: i32,
    n_text_layer: i32,
    n_mels: i32,
    wtype: u32,
    vtype: u32,
) -> HashMap<String, ExpectedTensor> {
    let cap = 11 + 15 * (n_audio_layer as usize) + 24 * (n_text_layer as usize);
    let mut map = HashMap::with_capacity(cap);
    let mut add = |name: String, tensor_type: u32, ne: [i32; 3]| {
        map.insert(name, ExpectedTensor { ne, tensor_type });
    };

    // Encoder top-level tensors
    add(
        "encoder.positional_embedding".to_owned(),
        GGML_TYPE_F32,
        [n_audio_state, n_audio_ctx, 1],
    );
    add("encoder.conv1.weight".to_owned(), vtype, [3, n_mels, n_audio_state]);
    add("encoder.conv1.bias".to_owned(), GGML_TYPE_F32, [1, n_audio_state, 1]);
    add("encoder.conv2.weight".to_owned(), vtype, [3, n_audio_state, n_audio_state]);
    add("encoder.conv2.bias".to_owned(), GGML_TYPE_F32, [1, n_audio_state, 1]);
    add("encoder.ln_post.weight".to_owned(), GGML_TYPE_F32, [n_audio_state, 1, 1]);
    add("encoder.ln_post.bias".to_owned(), GGML_TYPE_F32, [n_audio_state, 1, 1]);

    // Encoder blocks
    for i in 0..n_audio_layer {
        let mlp = 4 * n_audio_state;
        add(
            format!("encoder.blocks.{i}.mlp_ln.weight"),
            GGML_TYPE_F32,
            [n_audio_state, 1, 1],
        );
        add(format!("encoder.blocks.{i}.mlp_ln.bias"), GGML_TYPE_F32, [n_audio_state, 1, 1]);
        add(format!("encoder.blocks.{i}.mlp.0.weight"), wtype, [n_audio_state, mlp, 1]);
        add(format!("encoder.blocks.{i}.mlp.0.bias"), GGML_TYPE_F32, [mlp, 1, 1]);
        add(format!("encoder.blocks.{i}.mlp.2.weight"), wtype, [mlp, n_audio_state, 1]);
        add(format!("encoder.blocks.{i}.mlp.2.bias"), GGML_TYPE_F32, [n_audio_state, 1, 1]);
        add(
            format!("encoder.blocks.{i}.attn_ln.weight"),
            GGML_TYPE_F32,
            [n_audio_state, 1, 1],
        );
        add(format!("encoder.blocks.{i}.attn_ln.bias"), GGML_TYPE_F32, [n_audio_state, 1, 1]);
        add(
            format!("encoder.blocks.{i}.attn.query.weight"),
            wtype,
            [n_audio_state, n_audio_state, 1],
        );
        add(
            format!("encoder.blocks.{i}.attn.query.bias"),
            GGML_TYPE_F32,
            [n_audio_state, 1, 1],
        );
        add(
            format!("encoder.blocks.{i}.attn.key.weight"),
            wtype,
            [n_audio_state, n_audio_state, 1],
        );
        add(
            format!("encoder.blocks.{i}.attn.value.weight"),
            wtype,
            [n_audio_state, n_audio_state, 1],
        );
        add(
            format!("encoder.blocks.{i}.attn.value.bias"),
            GGML_TYPE_F32,
            [n_audio_state, 1, 1],
        );
        add(
            format!("encoder.blocks.{i}.attn.out.weight"),
            wtype,
            [n_audio_state, n_audio_state, 1],
        );
        add(
            format!("encoder.blocks.{i}.attn.out.bias"),
            GGML_TYPE_F32,
            [n_audio_state, 1, 1],
        );
    }

    // Decoder top-level tensors
    add(
        "decoder.positional_embedding".to_owned(),
        GGML_TYPE_F32,
        [n_text_state, n_text_ctx, 1],
    );
    add("decoder.token_embedding.weight".to_owned(), wtype, [n_text_state, n_vocab, 1]);
    add("decoder.ln.weight".to_owned(), GGML_TYPE_F32, [n_text_state, 1, 1]);
    add("decoder.ln.bias".to_owned(), GGML_TYPE_F32, [n_text_state, 1, 1]);

    // Decoder blocks
    for i in 0..n_text_layer {
        let mlp = 4 * n_text_state;
        add(format!("decoder.blocks.{i}.mlp_ln.weight"), GGML_TYPE_F32, [n_text_state, 1, 1]);
        add(format!("decoder.blocks.{i}.mlp_ln.bias"), GGML_TYPE_F32, [n_text_state, 1, 1]);
        add(format!("decoder.blocks.{i}.mlp.0.weight"), wtype, [n_text_state, mlp, 1]);
        add(format!("decoder.blocks.{i}.mlp.0.bias"), GGML_TYPE_F32, [mlp, 1, 1]);
        add(format!("decoder.blocks.{i}.mlp.2.weight"), wtype, [mlp, n_text_state, 1]);
        add(format!("decoder.blocks.{i}.mlp.2.bias"), GGML_TYPE_F32, [n_text_state, 1, 1]);
        add(
            format!("decoder.blocks.{i}.attn_ln.weight"),
            GGML_TYPE_F32,
            [n_text_state, 1, 1],
        );
        add(format!("decoder.blocks.{i}.attn_ln.bias"), GGML_TYPE_F32, [n_text_state, 1, 1]);
        add(
            format!("decoder.blocks.{i}.attn.query.weight"),
            wtype,
            [n_text_state, n_text_state, 1],
        );
        add(
            format!("decoder.blocks.{i}.attn.query.bias"),
            GGML_TYPE_F32,
            [n_text_state, 1, 1],
        );
        add(
            format!("decoder.blocks.{i}.attn.key.weight"),
            wtype,
            [n_text_state, n_text_state, 1],
        );
        add(
            format!("decoder.blocks.{i}.attn.value.weight"),
            wtype,
            [n_text_state, n_text_state, 1],
        );
        add(
            format!("decoder.blocks.{i}.attn.value.bias"),
            GGML_TYPE_F32,
            [n_text_state, 1, 1],
        );
        add(
            format!("decoder.blocks.{i}.attn.out.weight"),
            wtype,
            [n_text_state, n_text_state, 1],
        );
        add(format!("decoder.blocks.{i}.attn.out.bias"), GGML_TYPE_F32, [n_text_state, 1, 1]);
        add(
            format!("decoder.blocks.{i}.cross_attn_ln.weight"),
            GGML_TYPE_F32,
            [n_text_state, 1, 1],
        );
        add(
            format!("decoder.blocks.{i}.cross_attn_ln.bias"),
            GGML_TYPE_F32,
            [n_text_state, 1, 1],
        );
        add(
            format!("decoder.blocks.{i}.cross_attn.query.weight"),
            wtype,
            [n_text_state, n_text_state, 1],
        );
        add(
            format!("decoder.blocks.{i}.cross_attn.query.bias"),
            GGML_TYPE_F32,
            [n_text_state, 1, 1],
        );
        add(
            format!("decoder.blocks.{i}.cross_attn.key.weight"),
            wtype,
            [n_text_state, n_text_state, 1],
        );
        add(
            format!("decoder.blocks.{i}.cross_attn.value.weight"),
            wtype,
            [n_text_state, n_text_state, 1],
        );
        add(
            format!("decoder.blocks.{i}.cross_attn.value.bias"),
            GGML_TYPE_F32,
            [n_text_state, 1, 1],
        );
        add(
            format!("decoder.blocks.{i}.cross_attn.out.weight"),
            wtype,
            [n_text_state, n_text_state, 1],
        );
        add(
            format!("decoder.blocks.{i}.cross_attn.out.bias"),
            GGML_TYPE_F32,
            [n_text_state, 1, 1],
        );
    }

    map
}

const fn ggml_ftype_to_type(ftype: i32) -> Option<u32> {
    match ftype {
        0 => Some(GGML_TYPE_F32),
        1 => Some(GGML_TYPE_F16),
        2 => Some(GGML_TYPE_Q4_0),
        3 => Some(GGML_TYPE_Q4_1),
        7 => Some(GGML_TYPE_Q8_0),
        8 => Some(GGML_TYPE_Q5_0),
        9 => Some(GGML_TYPE_Q5_1),
        10 => Some(GGML_TYPE_Q2_K),
        11 => Some(GGML_TYPE_Q3_K),
        12 => Some(GGML_TYPE_Q4_K),
        13 => Some(GGML_TYPE_Q5_K),
        14 => Some(GGML_TYPE_Q6_K),
        15 => Some(GGML_TYPE_IQ2_XXS),
        16 => Some(GGML_TYPE_IQ2_XS),
        17 => Some(GGML_TYPE_IQ3_XXS),
        18 => Some(GGML_TYPE_IQ1_S),
        19 => Some(GGML_TYPE_IQ4_NL),
        20 => Some(GGML_TYPE_IQ3_S),
        21 => Some(GGML_TYPE_IQ2_S),
        22 => Some(GGML_TYPE_IQ4_XS),
        23 => Some(GGML_TYPE_IQ1_M),
        24 => Some(GGML_TYPE_BF16),
        25 => Some(GGML_TYPE_MXFP4),
        _ => None,
    }
}

/// Returns `(blck_size, type_size)` matching `ggml.c`'s `type_traits` table for `whisper-rs-sys 0.15.0`.
const fn ggml_type_layout(ggml_type: u32) -> Option<(u64, u64)> {
    match ggml_type {
        GGML_TYPE_F32 => Some((1, 4)),
        GGML_TYPE_F16 => Some((1, 2)),
        GGML_TYPE_Q4_0 => Some((32, 18)),
        GGML_TYPE_Q4_1 => Some((32, 20)),
        GGML_TYPE_Q5_0 => Some((32, 22)),
        GGML_TYPE_Q5_1 => Some((32, 24)),
        GGML_TYPE_Q8_0 => Some((32, 34)),
        GGML_TYPE_Q8_1 => Some((32, 36)),
        GGML_TYPE_Q2_K => Some((256, 84)),
        GGML_TYPE_Q3_K => Some((256, 110)),
        GGML_TYPE_Q4_K => Some((256, 144)),
        GGML_TYPE_Q5_K => Some((256, 176)),
        GGML_TYPE_Q6_K => Some((256, 210)),
        GGML_TYPE_Q8_K => Some((256, 292)),
        GGML_TYPE_IQ2_XXS => Some((256, 66)),
        GGML_TYPE_IQ2_XS => Some((256, 74)),
        GGML_TYPE_IQ3_XXS => Some((256, 98)),
        GGML_TYPE_IQ1_S => Some((256, 50)),
        GGML_TYPE_IQ4_NL => Some((32, 18)),
        GGML_TYPE_IQ3_S => Some((256, 110)),
        GGML_TYPE_IQ2_S => Some((256, 82)),
        GGML_TYPE_IQ4_XS => Some((256, 136)),
        GGML_TYPE_I8 => Some((1, 1)),
        GGML_TYPE_I16 => Some((1, 2)),
        GGML_TYPE_I32 => Some((1, 4)),
        GGML_TYPE_I64 => Some((1, 8)),
        GGML_TYPE_F64 => Some((1, 8)),
        GGML_TYPE_IQ1_M => Some((256, 56)),
        GGML_TYPE_BF16 => Some((1, 2)),
        GGML_TYPE_TQ1_0 => Some((256, 54)),
        GGML_TYPE_TQ2_0 => Some((256, 66)),
        GGML_TYPE_MXFP4 => Some((32, 17)),
        _ => None,
    }
}

fn ggml_tensor_nbytes(tensor_type: u32, ne: [i32; 3]) -> Option<u64> {
    let (blck_size, type_size) = ggml_type_layout(tensor_type)?;
    let ne0 = u64::try_from(ne[0]).ok()?;
    let ne1 = u64::try_from(ne[1]).ok()?;
    let ne2 = u64::try_from(ne[2]).ok()?;
    if ne0 == 0 || !ne0.is_multiple_of(blck_size) {
        return None;
    }
    let row_bytes = (ne0 / blck_size).checked_mul(type_size)?;
    row_bytes.checked_mul(ne1)?.checked_mul(ne2)
}

fn read_u32_le<R: Read>(reader: &mut R, field: &str) -> Result<u32, LlmError> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf).map_err(|_| LlmError::ModelLoad {
        message: format!("truncated GGML Whisper model while reading {field}"),
    })?;
    Ok(u32::from_le_bytes(buf))
}

fn read_i32_le<R: Read>(reader: &mut R, field: &str) -> Result<i32, LlmError> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf).map_err(|_| LlmError::ModelLoad {
        message: format!("truncated GGML Whisper model while reading {field}"),
    })?;
    Ok(i32::from_le_bytes(buf))
}

fn read_positive_i32<R: Read>(reader: &mut R, field: &str, max: i32) -> Result<i32, LlmError> {
    let val = read_i32_le(reader, field)?;
    if val <= 0 || val > max {
        return Err(LlmError::ModelLoad {
            message: format!("invalid GGML Whisper hparam {field}={val}"),
        });
    }
    Ok(val)
}

fn skip_exact<R: Seek>(reader: &mut R, total_len: u64, nbytes: u64, what: &str) -> Result<(), LlmError> {
    let pos = reader.stream_position()?;
    let end = pos.checked_add(nbytes).ok_or_else(|| LlmError::ModelLoad {
        message: format!("offset overflow while reading {what}"),
    })?;
    if end > total_len {
        return Err(LlmError::ModelLoad {
            message: format!(
                "truncated GGML Whisper model: expected {nbytes} bytes for {what}, only {} bytes remaining",
                total_len.saturating_sub(pos)
            ),
        });
    }
    reader.seek(SeekFrom::Start(end))?;
    Ok(())
}
