//! Deterministic pure-Rust minimal GGML Whisper model builder for integration tests.

const GGML_FILE_MAGIC: u32 = 0x6767_6d6c;
const GGML_TYPE_F32: i32 = 0;
const GGML_TYPE_F16: i32 = 1;
const GGML_TYPE_Q8_0: i32 = 8;
const GGML_FTYPE_ALL_F32: i32 = 0;
const GGML_FTYPE_MOSTLY_F16: i32 = 1;
const GGML_FTYPE_MOSTLY_Q8_0: i32 = 7;

const N_AUDIO_CTX: i32 = 1500;
const N_STATE: i32 = 4;
const N_HEAD: i32 = 1;
const N_LAYER: i32 = 1;
const N_TEXT_CTX: i32 = 16;
const N_MELS: i32 = 80;
const N_FFT_BINS: i32 = 201;

const F16_TWO_BITS: u16 = 0x4000;

/// Customizable GGML Whisper model specification for structural validation regression tests.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct WhisperGgmlTestSpec<'a> {
    pub n_vocab: i32,
    pub n_text_ctx: i32,
    pub n_text_layer: i32,
    pub n_state: i32,
    pub n_mels: i32,
    pub filter_n_mel: i32,
    pub filter_n_fft: i32,
    pub ftype: i32,
    pub include_space_token: bool,
    pub file_vocab_override: Option<i32>,
    pub token_biases: &'a [(usize, u16)],
    pub token_dim_biases: &'a [(usize, usize, u16)],
    pub override_tensor_type: Option<(&'a str, i32, u16)>,
}

impl Default for WhisperGgmlTestSpec<'_> {
    fn default() -> Self {
        Self {
            n_vocab: 51_864,
            n_text_ctx: N_TEXT_CTX,
            n_text_layer: N_LAYER,
            n_state: N_STATE,
            n_mels: N_MELS,
            filter_n_mel: N_MELS,
            filter_n_fft: N_FFT_BINS,
            ftype: GGML_FTYPE_MOSTLY_F16,
            include_space_token: true,
            file_vocab_override: None,
            token_biases: &[],
            token_dim_biases: &[],
            override_tensor_type: None,
        }
    }
}

/// Builds a minimal, structurally valid GGML Whisper binary accepted by `whisper.cpp`.
pub(crate) fn build_minimal_whisper_ggml(multilingual: bool) -> Vec<u8> {
    let n_vocab: i32 = if multilingual { 51_865 } else { 51_864 };
    build_minimal_whisper_ggml_with_vocab(n_vocab)
}

/// Builds a minimal, structurally valid GGML Whisper binary with an explicit vocabulary size
/// (`51_864` = English-only, `51_865` = 99-language multilingual, `51_866` = 100-language multilingual).
#[allow(dead_code)]
pub(crate) fn build_minimal_whisper_ggml_with_vocab(n_vocab: i32) -> Vec<u8> {
    build_minimal_whisper_ggml_with_token_biases(n_vocab, &[])
}

/// Builds a minimal GGML Whisper binary with custom IEEE 754 binary16 biases placed on dimension 0
/// of `decoder.token_embedding.weight` for specific `(token_id, f16_bits)` pairs.
#[allow(dead_code)]
pub(crate) fn build_minimal_whisper_ggml_with_token_biases(
    n_vocab: i32,
    token_biases: &[(usize, u16)],
) -> Vec<u8> {
    build_custom_whisper_ggml(&WhisperGgmlTestSpec {
        n_vocab,
        token_biases,
        ..WhisperGgmlTestSpec::default()
    })
}

/// Builds a structurally valid (or intentionally perturbed) GGML Whisper model matching `spec`.
#[allow(dead_code)]
pub(crate) fn build_custom_whisper_ggml(spec: &WhisperGgmlTestSpec<'_>) -> Vec<u8> {
    let mut out = Vec::with_capacity(1024 * 1024);

    let (wtype, vtype) = match spec.ftype {
        GGML_FTYPE_ALL_F32 => (GGML_TYPE_F32, GGML_TYPE_F32),
        GGML_FTYPE_MOSTLY_F16 => (GGML_TYPE_F16, GGML_TYPE_F16),
        GGML_FTYPE_MOSTLY_Q8_0 => (GGML_TYPE_Q8_0, GGML_TYPE_F16),
        other => panic!("unsupported test GGML ftype {other}"),
    };

    // 1. Magic
    out.extend_from_slice(&GGML_FILE_MAGIC.to_le_bytes());

    // 2. Hyperparameters (11 x i32)
    for val in [
        spec.n_vocab,
        N_AUDIO_CTX,
        spec.n_state,
        N_HEAD,
        N_LAYER,
        spec.n_text_ctx,
        spec.n_state,
        N_HEAD,
        spec.n_text_layer,
        spec.n_mels,
        spec.ftype,
    ] {
        out.extend_from_slice(&val.to_le_bytes());
    }

    // 3. Mel filterbank
    out.extend_from_slice(&spec.filter_n_mel.to_le_bytes());
    out.extend_from_slice(&spec.filter_n_fft.to_le_bytes());
    let mel_len = (spec.filter_n_mel as usize) * (spec.filter_n_fft as usize);
    let fft_stride = (spec.filter_n_fft as usize).max(1) + 1;
    for idx in 0..mel_len {
        let weight = if idx % fft_stride == 0 {
            0.05_f32
        } else {
            0.001_f32
        };
        out.extend_from_slice(&weight.to_le_bytes());
    }

    // 4. Vocabulary prefix (remaining special/language tokens are auto-populated by whisper.cpp)
    // Include " " when `spec.include_space_token` is true because whisper.cpp looks up
    // `vocab.token_to_id.at(" ")` when `suppress_blank` is true.
    let base_tokens: &[&str] = if spec.include_space_token {
        &[" hello", " world", " test", " ok", " "]
    } else {
        &[" hello", " world", " test", " ok"]
    };
    let file_vocab = spec.file_vocab_override.unwrap_or(base_tokens.len() as i32);
    out.extend_from_slice(&file_vocab.to_le_bytes());
    let written_base = base_tokens.len().min(file_vocab.max(0) as usize);
    for token in &base_tokens[..written_base] {
        let bytes = token.as_bytes();
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(bytes);
    }
    for _ in written_base..(file_vocab.max(0) as usize) {
        out.extend_from_slice(&1_u32.to_le_bytes());
        out.push(b'a');
    }

    // 5. Encoder tensors
    let state = spec.n_state as usize;
    let audio_ctx = N_AUDIO_CTX as usize;
    let text_ctx = spec.n_text_ctx as usize;
    let vocab_sz = spec.n_vocab as usize;
    let mels = spec.n_mels as usize;

    write_zero_f32_tensor(&mut out, "encoder.positional_embedding", &[state, audio_ctx]);
    write_typed_zero_tensor(&mut out, "encoder.conv1.weight", &[3, mels, state], vtype, spec);
    write_zero_f32_tensor(&mut out, "encoder.conv1.bias", &[1, state]);
    write_typed_zero_tensor(&mut out, "encoder.conv2.weight", &[3, state, state], vtype, spec);
    write_zero_f32_tensor(&mut out, "encoder.conv2.bias", &[1, state]);
    write_filled_f32_tensor(&mut out, "encoder.ln_post.weight", &[state], 1.0);
    write_zero_f32_tensor(&mut out, "encoder.ln_post.bias", &[state]);

    write_block_tensors(&mut out, "encoder", 0, false, state, wtype, spec);

    // 6. Decoder tensors
    write_zero_f32_tensor(&mut out, "decoder.positional_embedding", &[state, text_ctx]);
    write_token_embedding_tensor(&mut out, state, vocab_sz, wtype, spec);
    write_filled_f32_tensor(&mut out, "decoder.ln.weight", &[state], 1.0);
    let mut dec_ln_bias = vec![0.0_f32; state];
    dec_ln_bias[0] = 1.0;
    write_f32_tensor_with_data(&mut out, "decoder.ln.bias", &[state], &dec_ln_bias);

    for layer_idx in 0..spec.n_text_layer {
        write_block_tensors(&mut out, "decoder", layer_idx, true, state, wtype, spec);
    }

    out
}

fn write_block_tensors(
    out: &mut Vec<u8>,
    prefix: &str,
    layer_idx: i32,
    with_cross_attn: bool,
    state: usize,
    wtype: i32,
    spec: &WhisperGgmlTestSpec<'_>,
) {
    let mlp_hidden = 4 * state;
    write_filled_f32_tensor(out, &format!("{prefix}.blocks.{layer_idx}.mlp_ln.weight"), &[state], 1.0);
    write_zero_f32_tensor(out, &format!("{prefix}.blocks.{layer_idx}.mlp_ln.bias"), &[state]);
    write_typed_zero_tensor(
        out,
        &format!("{prefix}.blocks.{layer_idx}.mlp.0.weight"),
        &[state, mlp_hidden],
        wtype,
        spec,
    );
    write_zero_f32_tensor(out, &format!("{prefix}.blocks.{layer_idx}.mlp.0.bias"), &[mlp_hidden]);
    write_typed_zero_tensor(
        out,
        &format!("{prefix}.blocks.{layer_idx}.mlp.2.weight"),
        &[mlp_hidden, state],
        wtype,
        spec,
    );
    write_zero_f32_tensor(out, &format!("{prefix}.blocks.{layer_idx}.mlp.2.bias"), &[state]);

    write_filled_f32_tensor(out, &format!("{prefix}.blocks.{layer_idx}.attn_ln.weight"), &[state], 1.0);
    write_zero_f32_tensor(out, &format!("{prefix}.blocks.{layer_idx}.attn_ln.bias"), &[state]);
    write_typed_zero_tensor(
        out,
        &format!("{prefix}.blocks.{layer_idx}.attn.query.weight"),
        &[state, state],
        wtype,
        spec,
    );
    write_zero_f32_tensor(out, &format!("{prefix}.blocks.{layer_idx}.attn.query.bias"), &[state]);
    write_typed_zero_tensor(
        out,
        &format!("{prefix}.blocks.{layer_idx}.attn.key.weight"),
        &[state, state],
        wtype,
        spec,
    );
    write_typed_zero_tensor(
        out,
        &format!("{prefix}.blocks.{layer_idx}.attn.value.weight"),
        &[state, state],
        wtype,
        spec,
    );
    write_zero_f32_tensor(out, &format!("{prefix}.blocks.{layer_idx}.attn.value.bias"), &[state]);
    write_typed_zero_tensor(
        out,
        &format!("{prefix}.blocks.{layer_idx}.attn.out.weight"),
        &[state, state],
        wtype,
        spec,
    );
    write_zero_f32_tensor(out, &format!("{prefix}.blocks.{layer_idx}.attn.out.bias"), &[state]);

    if with_cross_attn {
        write_filled_f32_tensor(
            out,
            &format!("{prefix}.blocks.{layer_idx}.cross_attn_ln.weight"),
            &[state],
            1.0,
        );
        write_zero_f32_tensor(out, &format!("{prefix}.blocks.{layer_idx}.cross_attn_ln.bias"), &[state]);
        write_typed_zero_tensor(
            out,
            &format!("{prefix}.blocks.{layer_idx}.cross_attn.query.weight"),
            &[state, state],
            wtype,
            spec,
        );
        write_zero_f32_tensor(out, &format!("{prefix}.blocks.{layer_idx}.cross_attn.query.bias"), &[state]);
        write_typed_zero_tensor(
            out,
            &format!("{prefix}.blocks.{layer_idx}.cross_attn.key.weight"),
            &[state, state],
            wtype,
            spec,
        );
        write_typed_zero_tensor(
            out,
            &format!("{prefix}.blocks.{layer_idx}.cross_attn.value.weight"),
            &[state, state],
            wtype,
            spec,
        );
        write_zero_f32_tensor(out, &format!("{prefix}.blocks.{layer_idx}.cross_attn.value.bias"), &[state]);
        write_typed_zero_tensor(
            out,
            &format!("{prefix}.blocks.{layer_idx}.cross_attn.out.weight"),
            &[state, state],
            wtype,
            spec,
        );
        write_zero_f32_tensor(out, &format!("{prefix}.blocks.{layer_idx}.cross_attn.out.bias"), &[state]);
    }
}

fn write_token_embedding_tensor(
    out: &mut Vec<u8>,
    state: usize,
    vocab_sz: usize,
    wtype: i32,
    spec: &WhisperGgmlTestSpec<'_>,
) {
    const NAME: &str = "decoder.token_embedding.weight";
    if let Some((target_name, override_type, fill_u16)) = spec.override_tensor_type
        && target_name == NAME
    {
        let count = state * vocab_sz;
        write_tensor_header(out, NAME, &[state, vocab_sz], override_type);
        let fill_bytes = fill_u16.to_le_bytes();
        for _ in 0..count {
            out.extend_from_slice(&fill_bytes);
        }
        return;
    }

    match wtype {
        GGML_TYPE_F16 => {
            let mut data = vec![0_u16; state * vocab_sz];
            // Token 0 (" hello") gets positive projection (2.0 in IEEE 754 binary16) along dimension 0.
            data[0] = F16_TWO_BITS;
            for &(token_id, f16_bits) in spec.token_biases {
                assert!(token_id < vocab_sz, "token_id {token_id} out of range for vocab {vocab_sz}");
                data[token_id * state] = f16_bits;
            }
            for &(token_id, dim_idx, f16_bits) in spec.token_dim_biases {
                assert!(token_id < vocab_sz, "token_id {token_id} out of range for vocab {vocab_sz}");
                assert!(dim_idx < state, "dim_idx {dim_idx} out of range for state {state}");
                data[token_id * state + dim_idx] = f16_bits;
            }
            write_tensor_header(out, NAME, &[state, vocab_sz], GGML_TYPE_F16);
            for val in data {
                out.extend_from_slice(&val.to_le_bytes());
            }
        },
        GGML_TYPE_F32 => {
            let mut data = vec![0.0_f32; state * vocab_sz];
            data[0] = 2.0;
            write_f32_tensor_with_data(out, NAME, &[state, vocab_sz], &data);
        },
        GGML_TYPE_Q8_0 => {
            assert_eq!(state % 32, 0, "Q8_0 requires ne[0] divisible by 32");
            let blocks = (state / 32) * vocab_sz;
            write_tensor_header(out, NAME, &[state, vocab_sz], GGML_TYPE_Q8_0);
            out.resize(out.len() + blocks * 34, 0);
        },
        other => panic!("unsupported token embedding test type {other}"),
    }
}

fn write_typed_zero_tensor(
    out: &mut Vec<u8>,
    name: &str,
    dims: &[usize],
    default_type: i32,
    spec: &WhisperGgmlTestSpec<'_>,
) {
    if let Some((target_name, override_type, fill_u16)) = spec.override_tensor_type
        && target_name == name
    {
        let count: usize = dims.iter().product();
        write_tensor_header(out, name, dims, override_type);
        let fill_bytes = fill_u16.to_le_bytes();
        for _ in 0..count {
            out.extend_from_slice(&fill_bytes);
        }
        return;
    }

    match default_type {
        GGML_TYPE_F32 => write_zero_f32_tensor(out, name, dims),
        GGML_TYPE_F16 => write_zero_f16_tensor(out, name, dims),
        GGML_TYPE_Q8_0 => {
            assert_eq!(dims[0] % 32, 0, "Q8_0 tensor '{name}' requires ne[0] divisible by 32");
            let rows: usize = dims[1..].iter().product();
            let blocks = (dims[0] / 32) * rows;
            write_tensor_header(out, name, dims, GGML_TYPE_Q8_0);
            out.resize(out.len() + blocks * 34, 0);
        },
        other => panic!("unsupported tensor test type {other}"),
    }
}

fn write_zero_f32_tensor(out: &mut Vec<u8>, name: &str, dims: &[usize]) {
    write_filled_f32_tensor(out, name, dims, 0.0);
}

fn write_filled_f32_tensor(out: &mut Vec<u8>, name: &str, dims: &[usize], value: f32) {
    let count: usize = dims.iter().product();
    write_tensor_header(out, name, dims, GGML_TYPE_F32);
    let bytes = value.to_le_bytes();
    for _ in 0..count {
        out.extend_from_slice(&bytes);
    }
}

fn write_f32_tensor_with_data(out: &mut Vec<u8>, name: &str, dims: &[usize], data: &[f32]) {
    let expected: usize = dims.iter().product();
    assert_eq!(expected, data.len());
    write_tensor_header(out, name, dims, GGML_TYPE_F32);
    for &val in data {
        out.extend_from_slice(&val.to_le_bytes());
    }
}

fn write_zero_f16_tensor(out: &mut Vec<u8>, name: &str, dims: &[usize]) {
    let count: usize = dims.iter().product();
    write_tensor_header(out, name, dims, GGML_TYPE_F16);
    out.resize(out.len() + count * 2, 0);
}

fn write_tensor_header(out: &mut Vec<u8>, name: &str, dims: &[usize], ttype: i32) {
    let name_bytes = name.as_bytes();
    out.extend_from_slice(&(dims.len() as i32).to_le_bytes());
    out.extend_from_slice(&(name_bytes.len() as i32).to_le_bytes());
    out.extend_from_slice(&ttype.to_le_bytes());
    for &dim in dims {
        out.extend_from_slice(&(dim as i32).to_le_bytes());
    }
    out.extend_from_slice(name_bytes);
}

#[test]
fn ggml_builder_emits_valid_magic_and_headers() {
    let en = build_minimal_whisper_ggml(false);
    let multi = build_minimal_whisper_ggml(true);
    assert_eq!(&en[0..4], &GGML_FILE_MAGIC.to_le_bytes());
    assert_eq!(&multi[0..4], &GGML_FILE_MAGIC.to_le_bytes());
    assert!(multi.len() > en.len());
}
