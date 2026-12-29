//! Offline Whisper model loading and speech transcription via `whisper-rs`.

use core::ffi::{CStr, c_int, c_void};
#[cfg(feature = "vulkan")]
use std::collections::HashMap;
use std::ffi::CString;
use std::fs::File;
use std::io::{BufRead, BufReader, ErrorKind, Seek, SeekFrom};
use std::path::Path;
#[cfg(any(feature = "vulkan", all(feature = "metal", target_vendor = "apple")))]
use std::sync::OnceLock;
use std::sync::{Mutex, Once, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use nsh_llm_common::{
    AcceleratorConfig, AcceleratorPolicy, ExecutionProvider, LlmError, MAX_INFERENCE_THREADS,
    open_local_file, resolve_execution_providers,
};
use whisper_rs::{WhisperTokenId, whisper_rs_sys};

use crate::audio::{
    AudioInput, WHISPER_SAMPLE_RATE, prepare_whisper_pcm, prepare_whisper_pcm_from_open_file,
};
use crate::ggml::{validate_ggml_bytes, validate_ggml_open_file};

/// Maximum number of concurrent decoders supported by `whisper.cpp` (`WHISPER_MAX_DECODERS`).
const WHISPER_MAX_DECODERS: u32 = 8;
const WHISPER_CHUNK_FRAMES: i32 = 3_000;
const WHISPER_DELTA_MIN: i32 = 10;
const WHISPER_TEMPERATURE_INC: f32 = 0.2;
const WHISPER_NO_SPEECH_THOLD: f32 = 0.6;
const WHISPER_ENTROPY_THOLD: f64 = 2.4;
/// Window duration cap passed to `whisper_full_with_state` (`3000 + 10 + 1 = 3011` frames = 30.11s)
/// so `seek + seek_delta + delta_min >= seek_end` never triggers prematurely on non-final windows
/// while keeping `progress_callback` resolution at ~0.3s across arbitrarily long recordings.
const WHISPER_WINDOW_DURATION_CAP: i32 = WHISPER_CHUNK_FRAMES + WHISPER_DELTA_MIN + 1;

/// Fixed capacity of GGML's internal `vk_instance.devices[GGML_VK_MAX_DEVICES]` table in
/// `whisper-rs-sys 0.15.0` (`ggml-vulkan.h`).
#[cfg(any(feature = "vulkan", all(feature = "metal", target_vendor = "apple"), test))]
const GGML_VK_MAX_DEVICES: usize = 16;

/// Reflective padding (`WHISPER_N_FFT / 2`) added by `whisper.cpp`'s `log_mel_spectrogram`
/// before forwarding `n_samples + stage_2_pad` as a signed C `int`.
const WHISPER_LOG_MEL_STAGE_2_PAD: usize = 200;

/// Maximum 16 kHz mono PCM sample count safe across `whisper.cpp`'s signed `c_int` API.
pub(crate) const MAX_WHISPER_PCM_SAMPLES: usize = (i32::MAX as usize) - WHISPER_LOG_MEL_STAGE_2_PAD;

#[cfg(any(feature = "vulkan", all(feature = "metal", target_vendor = "apple"), test))]
#[derive(Clone, Debug, PartialEq, Eq)]
struct GpuProbeResult {
    gpu_backends: Vec<String>,
    vulkan_init_error: Option<String>,
}

/// Returns the Whisper execution providers actually compiled into `nsh-whisper` for this target,
/// immune to Cargo feature unification on `nsh-llm-common`.
#[must_use]
pub fn compiled_execution_providers() -> Vec<ExecutionProvider> {
    let mut eps = Vec::new();
    if cfg!(all(feature = "metal", target_vendor = "apple")) {
        eps.push(ExecutionProvider::Metal);
    }
    if cfg!(feature = "vulkan") {
        eps.push(ExecutionProvider::Vulkan);
    }
    eps.push(ExecutionProvider::Cpu);
    eps
}

static LOGGING_HOOKS_ONCE: Once = Once::new();
static WHISPER_GGML_LOG_LOCK: RwLock<()> = RwLock::new(());
#[cfg(any(feature = "vulkan", all(feature = "metal", target_vendor = "apple")))]
static GGML_GPU_BACKENDS: OnceLock<GpuProbeResult> = OnceLock::new();
#[cfg(feature = "vulkan")]
static VK_DEVICE_PROBES: OnceLock<Mutex<HashMap<usize, Result<(), String>>>> = OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SamplingKey {
    Greedy { best_of: i32 },
    BeamSearch { beam_size: i32, best_of: i32 },
}

fn lock_ggml_log_read() -> RwLockReadGuard<'static, ()> {
    WHISPER_GGML_LOG_LOCK
        .read()
        .unwrap_or_else(PoisonError::into_inner)
}

fn lock_ggml_log_write() -> RwLockWriteGuard<'static, ()> {
    WHISPER_GGML_LOG_LOCK
        .write()
        .unwrap_or_else(PoisonError::into_inner)
}

fn install_logging_hooks_once() {
    LOGGING_HOOKS_ONCE.call_once(|| {
        let _write = lock_ggml_log_write();
        whisper_rs::install_logging_hooks();
    });
}

/// Configuration for initializing a [`WhisperSession`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WhisperConfig {
    /// Hardware execution provider and fallback policy configuration.
    pub accelerator: AcceleratorConfig,
    /// Enable FlashAttention inside `whisper.cpp` when supported by the backend.
    pub flash_attention: bool,
}

/// Per-call decoding and formatting options for Whisper transcription.
#[derive(Clone, Debug, PartialEq)]
pub struct TranscribeOptions {
    /// Target language code (`None` or `"auto"` for auto-detection, or e.g. `"en"`, `"zh"`).
    pub language: Option<String>,
    /// Translate non-English speech into English when supported by the model.
    pub translate: bool,
    /// Number of CPU threads to use during inference (`None` selects up to 4 host threads).
    pub threads: Option<u32>,
    /// Initial sampling temperature in `0.0..=1.0` (default `0.0`).
    pub temperature: f32,
    /// Beam width when using beam search (`1..=8`; `> 1` enables beam search, otherwise greedy decoding).
    pub beam_size: Option<u32>,
    /// Number of candidates for greedy decoding, or positive-temperature decoder width when beam
    /// search is active (`1..=8`; defaults to `beam_size` for beam search and `1` for greedy).
    pub best_of: Option<u32>,
    /// Disable segment timestamp generation when `true`.
    pub no_timestamps: bool,
    /// Suppress blank outputs at the start of sampling (default `true`).
    pub suppress_blank: bool,
    /// Optional initial prompt text conditioned into the decoder.
    pub initial_prompt: Option<String>,
}

impl Default for TranscribeOptions {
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

/// A single timestamped transcript segment produced by Whisper.
#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptSegment {
    /// Segment start time in milliseconds relative to the input audio.
    pub start_ms: i64,
    /// Segment end time in milliseconds relative to the input audio.
    pub end_ms: i64,
    /// Decoded segment text.
    pub text: String,
    /// Model-estimated probability that the segment contains no speech.
    pub no_speech_prob: f32,
}

/// Full output returned by [`WhisperSession::transcribe`] and [`WhisperSession::transcribe_pcm_16k`].
#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptionResult {
    /// Concatenated transcript text across all segments.
    pub text: String,
    /// Detected or selected language code, if known.
    pub language: Option<String>,
    /// Ordered list of decoded transcript segments.
    pub segments: Vec<TranscriptSegment>,
    /// Duration of the unpadded input audio in milliseconds.
    pub duration_ms: u64,
    /// Execution provider active on the session that produced this result.
    pub active_provider: ExecutionProvider,
}

#[allow(unsafe_code)]
struct RawWhisperContext {
    ptr: *mut whisper_rs_sys::whisper_context,
}

// SAFETY: `whisper_context` holds immutable model weights and vocabulary after initialization;
// mutable inference state lives exclusively in per-call `RawWhisperState` instances.
#[allow(unsafe_code)]
unsafe impl Send for RawWhisperContext {}
#[allow(unsafe_code)]
unsafe impl Sync for RawWhisperContext {}

#[allow(unsafe_code)]
impl RawWhisperContext {
    fn default_params(
        use_gpu: bool,
        flash_attn: bool,
        gpu_device: Option<i32>,
    ) -> whisper_rs_sys::whisper_context_params {
        // SAFETY: `whisper_context_default_params` is a pure value-returning C function.
        let mut params = unsafe { whisper_rs_sys::whisper_context_default_params() };
        params.use_gpu = use_gpu;
        params.flash_attn = flash_attn;
        if let Some(dev) = gpu_device {
            params.gpu_device = dev as c_int;
        }
        params
    }

    fn from_file_handle(
        file: &mut File,
        expected_len: u64,
        params: whisper_rs_sys::whisper_context_params,
    ) -> Result<Self, String> {
        file.seek(SeekFrom::Start(0))
            .map_err(|err| format!("failed to rewind Whisper model file: {err}"))?;

        struct FileLoaderContext<'a> {
            reader: BufReader<&'a mut File>,
            bytes_read: u64,
            eof: bool,
            had_short_read: bool,
            had_io_error: bool,
        }

        unsafe extern "C" fn file_loader_read(
            ctx: *mut c_void,
            output: *mut c_void,
            read_size: usize,
        ) -> usize {
            if ctx.is_null() || read_size == 0 {
                return 0;
            }
            // SAFETY: `ctx` points to our live `FileLoaderContext` on the caller stack.
            let state = unsafe { &mut *ctx.cast::<FileLoaderContext<'_>>() };
            if output.is_null() || read_size > isize::MAX as usize {
                state.eof = true;
                state.had_io_error = true;
                return 0;
            }

            let out_ptr = output.cast::<u8>();
            if state.had_io_error {
                // SAFETY: `output` is a valid writable C buffer of `read_size <= isize::MAX` bytes.
                unsafe { core::ptr::write_bytes(out_ptr, 0, read_size) };
                return 0;
            }

            // Copy directly from `BufRead::fill_buf` (initialized `&[u8]`) using raw pointers
            // so we never materialize a Rust `&mut [u8]` over uninitialized C++ stack/tensor memory.
            let mut filled = 0usize;
            while filled < read_size {
                match state.reader.fill_buf() {
                    Ok([]) => {
                        state.eof = true;
                        break;
                    },
                    Ok(available) => {
                        let to_copy = available.len().min(read_size - filled);
                        // SAFETY: `available[..to_copy]` is initialized and disjoint from
                        // `out_ptr.add(filled)..out_ptr.add(filled + to_copy)` inside the C buffer.
                        unsafe {
                            core::ptr::copy_nonoverlapping(available.as_ptr(), out_ptr.add(filled), to_copy);
                        }
                        state.reader.consume(to_copy);
                        filled += to_copy;
                    },
                    Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => {
                        state.eof = true;
                        state.had_io_error = true;
                        break;
                    },
                }
            }

            state.bytes_read = state.bytes_read.saturating_add(filled as u64);
            if filled < read_size {
                // Zero remaining bytes so `whisper.cpp` never inspects uninitialized stack or
                // tensor memory after an EOF, short read, or I/O error.
                // SAFETY: `filled < read_size <= isize::MAX` within the writable C buffer.
                unsafe { core::ptr::write_bytes(out_ptr.add(filled), 0, read_size - filled) };
                if state.had_io_error {
                    return 0;
                }
                if filled > 0 {
                    state.had_short_read = true;
                }
            }
            filled
        }

        unsafe extern "C" fn file_loader_eof(ctx: *mut c_void) -> bool {
            if ctx.is_null() {
                return true;
            }
            // SAFETY: `ctx` points to our live `FileLoaderContext` on the caller stack.
            let state = unsafe { &*ctx.cast::<FileLoaderContext<'_>>() };
            state.eof
        }

        unsafe extern "C" fn file_loader_close(_ctx: *mut c_void) {
            // Rust retains ownership of `File` so fallback EP retries can rewind and reuse it.
        }

        let mut loader_ctx = FileLoaderContext {
            reader: BufReader::new(file),
            bytes_read: 0,
            eof: false,
            had_short_read: false,
            had_io_error: false,
        };
        let mut loader = whisper_rs_sys::whisper_model_loader {
            context: (&raw mut loader_ctx).cast::<c_void>(),
            read: Some(file_loader_read),
            eof: Some(file_loader_eof),
            close: Some(file_loader_close),
        };

        // SAFETY: `loader` and `loader_ctx` remain valid for the entire synchronous call to
        // `whisper_init_with_params_no_state`; callbacks never unwind across the C ABI boundary.
        let ptr = unsafe { whisper_rs_sys::whisper_init_with_params_no_state(&raw mut loader, params) };
        if loader_ctx.had_io_error || loader_ctx.had_short_read || loader_ctx.bytes_read != expected_len {
            if !ptr.is_null() {
                // SAFETY: `ptr` was just returned by `whisper_init_with_params_no_state` and is owned exclusively here.
                unsafe { whisper_rs_sys::whisper_free(ptr) };
            }
            if loader_ctx.had_io_error {
                return Err("I/O error while streaming Whisper model file".to_owned());
            }
            return Err(format!(
                "incomplete Whisper model stream: expected {expected_len} bytes, read {} bytes (short_read={})",
                loader_ctx.bytes_read, loader_ctx.had_short_read
            ));
        }
        if ptr.is_null() {
            Err("whisper_init_with_params_no_state returned null".to_owned())
        } else {
            Ok(Self { ptr })
        }
    }

    fn from_buffer(bytes: &[u8], params: whisper_rs_sys::whisper_context_params) -> Result<Self, String> {
        // SAFETY: `bytes` is a valid readable slice of length `bytes.len()` for the duration of the call.
        let ptr = unsafe {
            whisper_rs_sys::whisper_init_from_buffer_with_params_no_state(
                bytes.as_ptr().cast_mut().cast::<c_void>(),
                bytes.len(),
                params,
            )
        };
        if ptr.is_null() {
            Err("whisper_init_from_buffer_with_params_no_state returned null".to_owned())
        } else {
            Ok(Self { ptr })
        }
    }

    fn create_state(&self) -> Result<RawWhisperState, String> {
        // SAFETY: `self.ptr` is a valid non-null `whisper_context`.
        let ptr = unsafe { whisper_rs_sys::whisper_init_state(self.ptr) };
        if ptr.is_null() {
            Err("whisper_init_state returned null".to_owned())
        } else {
            Ok(RawWhisperState { ptr })
        }
    }

    fn is_multilingual(&self) -> bool {
        // SAFETY: `self.ptr` is a valid non-null `whisper_context`.
        unsafe { whisper_rs_sys::whisper_is_multilingual(self.ptr) != 0 }
    }

    fn n_vocab(&self) -> i32 {
        // SAFETY: `self.ptr` is a valid non-null `whisper_context`.
        unsafe { whisper_rs_sys::whisper_n_vocab(self.ptr) }
    }

    fn token_eot(&self) -> WhisperTokenId {
        // SAFETY: `self.ptr` is a valid non-null `whisper_context`.
        unsafe { whisper_rs_sys::whisper_token_eot(self.ptr) }
    }

    fn token_to_bytes(&self, token: WhisperTokenId) -> &[u8] {
        // SAFETY: `self.ptr` is valid; `whisper_token_to_str` returns a static or context-owned NUL-terminated string (or null).
        let ptr = unsafe { whisper_rs_sys::whisper_token_to_str(self.ptr, token) };
        if ptr.is_null() {
            &[]
        } else {
            // SAFETY: `ptr` is non-null and NUL-terminated for the lifetime of `&self`.
            unsafe { CStr::from_ptr(ptr) }.to_bytes()
        }
    }

    fn model_n_vocab(&self) -> i32 {
        // SAFETY: `self.ptr` is a valid non-null `whisper_context`.
        unsafe { whisper_rs_sys::whisper_model_n_vocab(self.ptr) }
    }

    fn model_n_text_ctx(&self) -> i32 {
        // SAFETY: `self.ptr` is a valid non-null `whisper_context`.
        unsafe { whisper_rs_sys::whisper_n_text_ctx(self.ptr) }
    }

    fn model_n_text_layer(&self) -> i32 {
        // SAFETY: `self.ptr` is a valid non-null `whisper_context`.
        unsafe { whisper_rs_sys::whisper_model_n_text_layer(self.ptr) }
    }

    fn model_n_mels(&self) -> i32 {
        // SAFETY: `self.ptr` is a valid non-null `whisper_context`.
        unsafe { whisper_rs_sys::whisper_model_n_mels(self.ptr) }
    }

    fn token_sot(&self) -> WhisperTokenId {
        // SAFETY: `self.ptr` is a valid non-null `whisper_context`.
        unsafe { whisper_rs_sys::whisper_token_sot(self.ptr) }
    }

    fn token_nosp(&self) -> WhisperTokenId {
        // SAFETY: `self.ptr` is a valid non-null `whisper_context`.
        unsafe { whisper_rs_sys::whisper_token_nosp(self.ptr) }
    }

    fn token_beg(&self) -> WhisperTokenId {
        // SAFETY: `self.ptr` is a valid non-null `whisper_context`.
        unsafe { whisper_rs_sys::whisper_token_beg(self.ptr) }
    }

    fn token_lang(&self, id: i32) -> WhisperTokenId {
        // SAFETY: `self.ptr` is a valid non-null `whisper_context`.
        unsafe { whisper_rs_sys::whisper_token_lang(self.ptr, id as c_int) }
    }

    fn token_translate(&self) -> WhisperTokenId {
        // SAFETY: `self.ptr` is a valid non-null `whisper_context`.
        unsafe { whisper_rs_sys::whisper_token_translate(self.ptr) }
    }

    fn tokenize(&self, text: &str, max_tokens: usize) -> Result<Vec<WhisperTokenId>, String> {
        let c_text = CString::new(text).map_err(|_| "prompt contains interior NUL byte".to_owned())?;
        let cap = c_int::try_from(max_tokens).map_err(|_| "prompt token limit exceeds c_int".to_owned())?;
        let mut tokens: Vec<WhisperTokenId> = vec![0; max_tokens];
        // SAFETY: `self.ptr`, `c_text`, and `tokens` (`cap` elements) are valid for the FFI call.
        let count =
            unsafe { whisper_rs_sys::whisper_tokenize(self.ptr, c_text.as_ptr(), tokens.as_mut_ptr(), cap) };
        if count < 0 {
            return Err(format!("whisper_tokenize failed with code {count}"));
        }
        tokens.truncate(count as usize);
        Ok(tokens)
    }
}

#[allow(unsafe_code)]
impl Drop for RawWhisperContext {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _read = lock_ggml_log_read();
            // SAFETY: `self.ptr` is owned exclusively by `RawWhisperContext` and non-null.
            unsafe { whisper_rs_sys::whisper_free(self.ptr) };
            self.ptr = core::ptr::null_mut();
        }
    }
}

#[allow(unsafe_code)]
struct RawWhisperState {
    ptr: *mut whisper_rs_sys::whisper_state,
}

#[allow(unsafe_code)]
impl RawWhisperState {
    fn pcm_to_mel(&mut self, ctx: &RawWhisperContext, pcm: &[f32], threads: i32) -> Result<(), LlmError> {
        let n_samples = c_int::try_from(pcm.len()).map_err(|_| LlmError::InvalidInput {
            message: "audio PCM sample count exceeds c_int".to_owned(),
        })?;
        // SAFETY: `ctx.ptr`, `self.ptr`, and `pcm` are valid for the call duration.
        let rc = unsafe {
            whisper_rs_sys::whisper_pcm_to_mel_with_state(
                ctx.ptr,
                self.ptr,
                pcm.as_ptr(),
                n_samples,
                threads as c_int,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(LlmError::InferenceFailed {
                message: format!("Whisper spectrogram failed with code {rc}"),
            })
        }
    }

    fn n_len(&self) -> i32 {
        // SAFETY: `self.ptr` is a valid non-null `whisper_state`.
        unsafe { whisper_rs_sys::whisper_n_len_from_state(self.ptr) }
    }

    fn encode(&mut self, ctx: &RawWhisperContext, offset: i32, threads: i32) -> Result<(), LlmError> {
        // SAFETY: `ctx.ptr` and `self.ptr` are valid non-null pointers.
        let rc = unsafe {
            whisper_rs_sys::whisper_encode_with_state(ctx.ptr, self.ptr, offset as c_int, threads as c_int)
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(LlmError::InferenceFailed {
                message: format!("Whisper encoder failed with code {rc}"),
            })
        }
    }

    fn decode(
        &mut self,
        ctx: &RawWhisperContext,
        tokens: &[WhisperTokenId],
        n_past: i32,
        threads: i32,
    ) -> Result<(), LlmError> {
        let n_tokens = c_int::try_from(tokens.len()).map_err(|_| LlmError::InferenceFailed {
            message: "Whisper decode token batch exceeds c_int".to_owned(),
        })?;
        // SAFETY: `ctx.ptr`, `self.ptr`, and `tokens` are valid for the call duration.
        let rc = unsafe {
            whisper_rs_sys::whisper_decode_with_state(
                ctx.ptr,
                self.ptr,
                tokens.as_ptr(),
                n_tokens,
                n_past as c_int,
                threads as c_int,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(LlmError::InferenceFailed {
                message: format!("Whisper decode failed with code {rc}"),
            })
        }
    }

    fn copy_row0_logits(&self, n_vocab: usize) -> Result<Vec<f32>, LlmError> {
        // SAFETY: `self.ptr` is a valid `whisper_state` after at least one `decode`.
        let ptr = unsafe { whisper_rs_sys::whisper_get_logits_from_state(self.ptr) };
        if ptr.is_null() {
            return Err(LlmError::InferenceFailed {
                message: "Whisper logits pointer unavailable".to_owned(),
            });
        }
        // SAFETY: `whisper_decode_with_state` populated at least `n_vocab` floats at `ptr`.
        Ok(unsafe { core::slice::from_raw_parts(ptr, n_vocab) }.to_vec())
    }

    fn full_precomputed_mel(
        &mut self,
        ctx: &RawWhisperContext,
        params: whisper_rs_sys::whisper_full_params,
    ) -> Result<(), LlmError> {
        // SAFETY: `ctx.ptr` and `self.ptr` are valid; `n_samples == 0` instructs
        // `whisper_full_with_state` to reuse the already-computed mel spectrogram without reading `samples`.
        let rc = unsafe {
            whisper_rs_sys::whisper_full_with_state(ctx.ptr, self.ptr, params, core::ptr::null(), 0)
        };
        if rc == -7 {
            // `whisper.cpp:7135` frees `state` before returning `-7` on KV-cache init failure.
            self.ptr = core::ptr::null_mut();
        }
        if rc == 0 {
            Ok(())
        } else {
            Err(LlmError::InferenceFailed {
                message: format!("Whisper transcription failed with code {rc}"),
            })
        }
    }

    fn full_n_segments(&self) -> i32 {
        // SAFETY: `self.ptr` is a valid non-null `whisper_state`.
        unsafe { whisper_rs_sys::whisper_full_n_segments_from_state(self.ptr) }
    }

    fn segment_t0(&self, segment: i32) -> i64 {
        // SAFETY: `segment` is verified in `0..self.full_n_segments()` by caller.
        unsafe { whisper_rs_sys::whisper_full_get_segment_t0_from_state(self.ptr, segment as c_int) }
    }

    fn segment_t1(&self, segment: i32) -> i64 {
        // SAFETY: `segment` is verified in `0..self.full_n_segments()` by caller.
        unsafe { whisper_rs_sys::whisper_full_get_segment_t1_from_state(self.ptr, segment as c_int) }
    }

    fn segment_n_tokens(&self, segment: i32) -> i32 {
        // SAFETY: `segment` is verified in `0..self.full_n_segments()` by caller.
        unsafe { whisper_rs_sys::whisper_full_n_tokens_from_state(self.ptr, segment as c_int) }
    }

    fn segment_token_data(&self, segment: i32, token: i32) -> whisper_rs_sys::whisper_token_data {
        // SAFETY: `segment` and `token` are bounds-checked by caller.
        unsafe {
            whisper_rs_sys::whisper_full_get_token_data_from_state(self.ptr, segment as c_int, token as c_int)
        }
    }
}

#[allow(unsafe_code)]
impl Drop for RawWhisperState {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` is owned exclusively by `RawWhisperState` and non-null.
            // Callers hold `WHISPER_GGML_LOG_LOCK` read or write guard during state teardown.
            unsafe { whisper_rs_sys::whisper_free_state(self.ptr) };
            self.ptr = core::ptr::null_mut();
        }
    }
}

/// Loaded offline Whisper model session backed by `whisper.cpp`.
pub struct WhisperSession {
    ctx: RawWhisperContext,
    active_provider: ExecutionProvider,
    default_threads: Option<u32>,
}

impl WhisperSession {
    /// Loads a GGML Whisper model from a validated local file path.
    pub fn load_file(path: impl AsRef<Path>, config: WhisperConfig) -> Result<Self, LlmError> {
        let file = open_local_file(path)?;
        Self::load_open_file(file, config)
    }

    /// Loads a GGML Whisper model by streaming directly from an already-opened regular [`File`]
    /// handle, avoiding any path re-open TOCTOU or full-file RAM copy.
    pub fn load_open_file(mut file: File, config: WhisperConfig) -> Result<Self, LlmError> {
        let expected_len = validate_ggml_open_file(&mut file)?;
        Self::init_with_loader(config, |params| {
            RawWhisperContext::from_file_handle(&mut file, expected_len, params)
        })
    }

    /// Loads a GGML Whisper model strictly from an in-memory byte slice.
    pub fn load_bytes(bytes: &[u8], config: WhisperConfig) -> Result<Self, LlmError> {
        validate_ggml_bytes(bytes)?;
        Self::init_with_loader(config, |params| RawWhisperContext::from_buffer(bytes, params))
    }

    fn init_with_loader<F>(config: WhisperConfig, mut loader: F) -> Result<Self, LlmError>
    where
        F: FnMut(whisper_rs_sys::whisper_context_params) -> Result<RawWhisperContext, String>,
    {
        config.accelerator.validate()?;
        let candidates = resolve_execution_providers(&config.accelerator, &compiled_execution_providers())?;
        install_logging_hooks_once();

        let mut last_err: Option<(ExecutionProvider, String)> = None;
        for (idx, ep) in candidates.iter().copied().enumerate() {
            let resolved_gpu_device = match resolve_hardware_gpu_device(ep, config.accelerator.device_id) {
                Ok(dev) => dev,
                Err(reason) => {
                    last_err = Some((ep, reason));
                    continue;
                },
            };

            let params = RawWhisperContext::default_params(
                is_gpu_provider(ep),
                config.flash_attention,
                resolved_gpu_device,
            );

            // Serialize cold-start model loading and GGML backend initialization under the
            // process-wide write lock so concurrent loads cannot race on `ggml_vk_instance_init`
            // or shared GGML backend device tables.
            let loaded = {
                let _write = lock_ggml_log_write();
                loader(params)
            };

            match loaded {
                Ok(ctx) => {
                    if ep.is_hardware() {
                        // Validate eager backend state creation so hardware init failures are surfaced
                        // during load rather than silently falling back or failing later.
                        let state_res = {
                            let _write = lock_ggml_log_write();
                            ctx.create_state()
                        };
                        match state_res {
                            Ok(state) => {
                                let _read = lock_ggml_log_read();
                                drop(state);
                            },
                            Err(err) => {
                                drop(ctx);
                                last_err = Some((ep, format!("failed to initialize backend state: {err}")));
                                continue;
                            },
                        }
                    }

                    return Ok(Self {
                        ctx,
                        active_provider: ep,
                        default_threads: config.accelerator.num_threads,
                    });
                },
                Err(err) => {
                    let has_more_candidates = idx + 1 < candidates.len();
                    if ep.is_hardware()
                        && !has_more_candidates
                        && config.accelerator.policy == AcceleratorPolicy::Strict
                    {
                        let cpu_params = RawWhisperContext::default_params(false, false, None);
                        let cpu_probe = {
                            let _write = lock_ggml_log_write();
                            loader(cpu_params)
                        };
                        match cpu_probe {
                            Ok(cpu_ctx) => {
                                drop(cpu_ctx);
                            },
                            Err(_) => {
                                return Err(LlmError::ModelLoad {
                                    message: format!("failed to load Whisper model: {err}"),
                                });
                            },
                        }
                    }
                    last_err = Some((ep, err));
                },
            }
        }

        let (failed_ep, err) = last_err.ok_or_else(|| LlmError::ModelLoad {
            message: "no Whisper execution provider candidates were attempted".to_owned(),
        })?;

        if config.accelerator.policy == AcceleratorPolicy::Strict && config.accelerator.provider.is_hardware()
        {
            return Err(LlmError::AcceleratorUnavailable {
                requested: config.accelerator.provider,
                reason: format!("failed to initialize Whisper context with '{failed_ep}': {err}"),
            });
        }

        Err(LlmError::ModelLoad {
            message: format!("failed to load Whisper model with '{failed_ep}': {err}"),
        })
    }

    /// Returns the execution provider active for this session.
    #[must_use]
    pub const fn active_provider(&self) -> ExecutionProvider {
        self.active_provider
    }

    /// Returns `true` when the loaded model supports multiple languages.
    #[must_use]
    pub fn is_multilingual(&self) -> bool {
        self.ctx.is_multilingual()
    }

    /// Decodes, resamples, and transcribes an already-opened local audio [`File`] handle without
    /// re-opening any path from disk.
    pub fn transcribe_open_file(
        &self,
        file: File,
        hint: Option<&str>,
        options: &TranscribeOptions,
    ) -> Result<TranscriptionResult, LlmError> {
        let pcm = prepare_whisper_pcm_from_open_file(file, hint)?;
        self.transcribe_pcm_16k(&pcm, options)
    }

    /// Transcribes pre-normalized 16 kHz mono `f32` PCM samples.
    pub fn transcribe_pcm_16k(
        &self,
        pcm_16k_mono: &[f32],
        options: &TranscribeOptions,
    ) -> Result<TranscriptionResult, LlmError> {
        validate_pcm_16k(pcm_16k_mono)?;
        let validated = validate_transcribe_options(&self.ctx, options, self.default_threads)?;
        let prompt_tokens = tokenize_initial_prompt(&self.ctx, validated.initial_prompt)?;

        let duration_ms = ((pcm_16k_mono.len() as u128 * 1_000) / u128::from(WHISPER_SAMPLE_RATE)) as u64;
        let min_samples = WHISPER_SAMPLE_RATE as usize;
        let was_padded = pcm_16k_mono.len() < min_samples;
        let padded_buf = was_padded.then(|| {
            let mut padded = Vec::with_capacity(min_samples);
            padded.extend_from_slice(pcm_16k_mono);
            padded.resize(min_samples, 0.0);
            padded
        });
        let audio_slice = padded_buf.as_deref().unwrap_or(pcm_16k_mono);

        // `whisper_init_state` calls `whisper_backend_init_gpu` -> `ggml_log_set`, which mutates
        // global non-atomic `g_logger_state`. Serialize state creation with a write lock and guard
        // inference/teardown with a shared read lock so parallel inference stays concurrent.
        let mut state = {
            let _write = lock_ggml_log_write();
            self.ctx.create_state().map_err(|err| LlmError::InferenceFailed {
                message: format!("failed to create Whisper inference state: {err}"),
            })?
        };

        let _read = lock_ggml_log_read();
        let result = run_transcribe_windows(
            &self.ctx,
            &mut state,
            audio_slice,
            &validated,
            prompt_tokens.unwrap_or_default(),
            duration_ms,
            was_padded,
            self.active_provider,
        );
        drop(state);
        result
    }

    /// Decodes, normalizes to 16 kHz mono `f32` PCM, and transcribes `audio`.
    pub fn transcribe(
        &self,
        audio: AudioInput<'_>,
        options: &TranscribeOptions,
    ) -> Result<TranscriptionResult, LlmError> {
        let pcm_16k = prepare_whisper_pcm(audio)?;
        self.transcribe_pcm_16k(&pcm_16k, options)
    }
}

const fn is_gpu_provider(ep: ExecutionProvider) -> bool {
    matches!(ep, ExecutionProvider::Metal | ExecutionProvider::Vulkan)
}

/// Validates that a 16 kHz mono PCM sample length fits within `whisper.cpp`'s native `c_int` API
/// including `log_mel_spectrogram`'s `stage_2_pad = 200` reflective padding.
pub(crate) fn validate_pcm_sample_count(len: usize) -> Result<(), LlmError> {
    if len == 0 {
        return Err(LlmError::AudioDecode {
            message: "audio PCM buffer is empty".to_owned(),
        });
    }
    if len > MAX_WHISPER_PCM_SAMPLES {
        return Err(LlmError::InvalidInput {
            message: format!(
                "audio PCM sample count {len} exceeds maximum supported Whisper length ({MAX_WHISPER_PCM_SAMPLES})"
            ),
        });
    }
    Ok(())
}

fn validate_pcm_16k(pcm: &[f32]) -> Result<(), LlmError> {
    validate_pcm_sample_count(pcm.len())?;
    if pcm.iter().any(|sample| !sample.is_finite()) {
        return Err(LlmError::AudioDecode {
            message: "audio PCM contains non-finite (NaN or Inf) samples".to_owned(),
        });
    }
    Ok(())
}

/// Enumerates GGML's global GPU/IGPU device list in the exact order scanned by
/// `whisper_backend_init_gpu`, recording Vulkan initialization failure separately so an
/// unavailable Vulkan driver never blocks Metal or other compiled GPU backends.
#[cfg(any(feature = "vulkan", all(feature = "metal", target_vendor = "apple")))]
#[allow(unsafe_code)]
fn probe_ggml_gpu_backends() -> &'static GpuProbeResult {
    GGML_GPU_BACKENDS.get_or_init(|| {
        use core::ffi::CStr;

        let _write = lock_ggml_log_write();

        #[cfg(feature = "vulkan")]
        let vulkan_init_error = match validate_vulkan_instance_envs() {
            Err(reason) => Some(reason),
            Ok(()) => {
                unsafe extern "C" {
                    fn nsh_whisper_probe_vk_reg() -> *mut core::ffi::c_void;
                }
                // SAFETY: `nsh_whisper_probe_vk_reg` forwards to `ggml_backend_vk_reg`, which
                // catches all C++ Vulkan exceptions internally (returning null on failure) and
                // initializes `vk_instance` once under the process-wide write lock. Calling via
                // the C shim also avoids depending on optional bindgen Vulkan declarations.
                if unsafe { nsh_whisper_probe_vk_reg() }.is_null() {
                    Some("Vulkan backend initialization failed".to_owned())
                } else {
                    None
                }
            },
        };
        #[cfg(not(feature = "vulkan"))]
        let vulkan_init_error: Option<String> = None;

        // SAFETY: Holding `WHISPER_GGML_LOG_LOCK` write lock serializes GGML's global backend
        // registry initialization (`ggml_backend_dev_count` / `ggml_backend_dev_get`) against
        // concurrent model loads and state creation.
        let dev_count = unsafe { whisper_rs::whisper_rs_sys::ggml_backend_dev_count() };
        let mut gpu_backends = Vec::new();
        for idx in 0..dev_count {
            let dev = unsafe { whisper_rs::whisper_rs_sys::ggml_backend_dev_get(idx) };
            if dev.is_null() {
                continue;
            }
            let dev_type = unsafe { whisper_rs::whisper_rs_sys::ggml_backend_dev_type(dev) };
            if dev_type == whisper_rs::whisper_rs_sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU
                || dev_type == whisper_rs::whisper_rs_sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU
            {
                let reg = unsafe { whisper_rs::whisper_rs_sys::ggml_backend_dev_backend_reg(dev) };
                let name = if reg.is_null() {
                    String::new()
                } else {
                    let ptr = unsafe { whisper_rs::whisper_rs_sys::ggml_backend_reg_name(reg) };
                    if ptr.is_null() {
                        String::new()
                    } else {
                        unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
                    }
                };
                gpu_backends.push(name);
            }
        }

        GpuProbeResult {
            gpu_backends,
            vulkan_init_error,
        }
    })
}

#[cfg(any(feature = "vulkan", test))]
const VULKAN_PERF_FREQ_ENV: &str = "GGML_VK_PERF_LOGGER_FREQUENCY";

#[cfg(any(feature = "vulkan", test))]
const VULKAN_U64_ENV_VARS: &[&str] = &[
    "GGML_VK_FORCE_MAX_ALLOCATION_SIZE",
    "GGML_VK_FORCE_MAX_BUFFER_SIZE",
    "GGML_VK_SUBALLOCATION_BLOCK_SIZE",
];

/// Trims only the 6 ASCII whitespace characters recognized by C `isspace()` in the `"C"` locale,
/// ensuring Rust validation never accepts Unicode whitespace (such as U+00A0) that C++
/// `std::stoul` / `std::stoull` rejects with `std::invalid_argument`.
#[cfg(any(feature = "vulkan", test))]
fn trim_c_locale_space(text: &str) -> &str {
    text.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c'))
}

#[cfg(any(feature = "vulkan", test))]
fn validate_vulkan_u32_nonzero_env_value(name: &str, value: Option<&std::ffi::OsStr>) -> Result<(), String> {
    let Some(raw) = value else {
        return Ok(());
    };
    let text = raw
        .to_str()
        .ok_or_else(|| format!("invalid non-UTF-8 value for Vulkan environment variable {name}"))?;
    let trimmed = trim_c_locale_space(text);
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "invalid positive u32 value '{text}' for Vulkan environment variable {name}"
        ));
    }
    match trimmed.parse::<u32>() {
        Ok(val) if val >= 1 => Ok(()),
        _ => Err(format!(
            "invalid positive u32 value '{text}' for Vulkan environment variable {name}"
        )),
    }
}

#[cfg(any(feature = "vulkan", test))]
fn validate_vulkan_u64_env_value(name: &str, value: Option<&std::ffi::OsStr>) -> Result<(), String> {
    let Some(raw) = value else {
        return Ok(());
    };
    let text = raw
        .to_str()
        .ok_or_else(|| format!("invalid non-UTF-8 value for Vulkan environment variable {name}"))?;
    let trimmed = trim_c_locale_space(text);
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "invalid positive u64 value '{text}' for Vulkan environment variable {name}"
        ));
    }
    match trimmed.parse::<u64>() {
        Ok(val) if val >= 1 => Ok(()),
        _ => Err(format!(
            "invalid positive u64 value '{text}' for Vulkan environment variable {name}"
        )),
    }
}

#[cfg(feature = "vulkan")]
fn validate_vulkan_instance_envs() -> Result<(), String> {
    let freq = std::env::var_os(VULKAN_PERF_FREQ_ENV);
    validate_vulkan_u32_nonzero_env_value(VULKAN_PERF_FREQ_ENV, freq.as_deref())
}

#[cfg(feature = "vulkan")]
fn validate_vulkan_device_envs() -> Result<(), String> {
    validate_vulkan_instance_envs()?;
    for &name in VULKAN_U64_ENV_VARS {
        let val = std::env::var_os(name);
        validate_vulkan_u64_env_value(name, val.as_deref())?;
    }
    Ok(())
}

/// Initializes and validates the Vulkan device buffer type behind a C++ preflight and `try/catch`
/// boundary so unsupported devices or uncaught exceptions inside `ggml_vk_get_device` never unwind
/// across `extern "C"` into Rust or leave partially-initialized devices in GGML's global table.
#[cfg(feature = "vulkan")]
#[allow(unsafe_code)]
fn probe_vulkan_device_ready(local_device_id: usize) -> Result<(), String> {
    use core::ffi::{CStr, c_char, c_int};

    if local_device_id >= GGML_VK_MAX_DEVICES {
        return Err(format!(
            "Vulkan device {local_device_id} exceeds GGML_VK_MAX_DEVICES ({GGML_VK_MAX_DEVICES})"
        ));
    }

    unsafe extern "C" {
        fn nsh_whisper_probe_vk_device(dev_num: usize, err_buf: *mut c_char, err_buf_len: usize) -> c_int;
    }

    let _write = lock_ggml_log_write();
    let cache = VK_DEVICE_PROBES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(cached) = guard.get(&local_device_id) {
        return cached.clone();
    }

    // Validate numeric GGML_VK_* env vars before invoking `ggml_vk_get_device`, avoiding
    // leaving a partially-initialized `vk_instance.devices[idx]` entry on bad env config.
    validate_vulkan_device_envs()?;

    let mut err_buf = [0 as c_char; 512];
    // SAFETY: Holding `WHISPER_GGML_LOG_LOCK` write lock serializes Vulkan device initialization;
    // `nsh_whisper_probe_vk_device` bounds-checks `dev_num < GGML_VK_MAX_DEVICES`, preflights the
    // physical device with temporary handles, catches all C++ exceptions, and NUL-terminates `err_buf`.
    let rc = unsafe { nsh_whisper_probe_vk_device(local_device_id, err_buf.as_mut_ptr(), err_buf.len()) };
    let outcome = if rc == 0 {
        Ok(())
    } else {
        // SAFETY: `err_buf` is zero-initialized and NUL-terminated by `snprintf`.
        let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        if msg.is_empty() {
            Err(format!("Vulkan device {local_device_id} initialization failed"))
        } else {
            Err(format!("Vulkan device {local_device_id} initialization failed: {msg}"))
        }
    };
    guard.insert(local_device_id, outcome.clone());
    outcome
}

/// Probes actual Metal backend initialization (`ggml_backend_dev_init`) on the resolved global
/// GPU ordinal and immediately releases the temporary backend so Metal command-queue or shader
/// compilation failures are surfaced before `whisper.cpp` allocates model weights on Metal buffers.
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[allow(unsafe_code)]
fn probe_metal_device_ready(global_gpu_idx: i32) -> Result<(), String> {
    let target_idx = usize::try_from(global_gpu_idx)
        .map_err(|_| format!("Metal device index must be >= 0 (got {global_gpu_idx})"))?;
    let _write = lock_ggml_log_write();

    // SAFETY: Holding `WHISPER_GGML_LOG_LOCK` write lock serializes GGML's backend registry
    // enumeration and Metal backend initialization/teardown against concurrent model loads and
    // state creation.
    let dev_count = unsafe { whisper_rs::whisper_rs_sys::ggml_backend_dev_count() };
    let mut gpu_ord = 0usize;
    for idx in 0..dev_count {
        let dev = unsafe { whisper_rs::whisper_rs_sys::ggml_backend_dev_get(idx) };
        if dev.is_null() {
            continue;
        }
        let dev_type = unsafe { whisper_rs::whisper_rs_sys::ggml_backend_dev_type(dev) };
        if dev_type == whisper_rs::whisper_rs_sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU
            || dev_type == whisper_rs::whisper_rs_sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU
        {
            if gpu_ord == target_idx {
                let backend =
                    unsafe { whisper_rs::whisper_rs_sys::ggml_backend_dev_init(dev, core::ptr::null()) };
                if backend.is_null() {
                    return Err(format!(
                        "Metal backend initialization failed for GPU device index {global_gpu_idx}"
                    ));
                }
                unsafe { whisper_rs::whisper_rs_sys::ggml_backend_free(backend) };
                return Ok(());
            }
            gpu_ord += 1;
        }
    }

    Err(format!(
        "Metal GPU device index {global_gpu_idx} is unavailable in GGML backend registry"
    ))
}

#[cfg(any(feature = "vulkan", all(feature = "metal", target_vendor = "apple"), test))]
fn resolve_backend_gpu_index(
    probe: &GpuProbeResult,
    target_backend: &str,
    local_device_id: i32,
) -> Result<i32, String> {
    if target_backend.eq_ignore_ascii_case("Vulkan") {
        if let Some(reason) = &probe.vulkan_init_error {
            return Err(reason.clone());
        }
        if local_device_id >= 0 && (local_device_id as usize) >= GGML_VK_MAX_DEVICES {
            return Err(format!(
                "Vulkan device {local_device_id} exceeds GGML_VK_MAX_DEVICES ({GGML_VK_MAX_DEVICES})"
            ));
        }
    }
    resolve_global_gpu_index(probe.gpu_backends.iter().map(String::as_str), target_backend, local_device_id)
}

/// Maps a backend-local `local_device_id` to GGML's global GPU/IGPU ordinal used by
/// `whisper_context_params::gpu_device`, guaranteeing multi-GPU-backend builds (e.g. `cuda` +
/// `vulkan`) target the requested backend instead of colliding on local index `0`.
#[cfg_attr(
    not(any(feature = "vulkan", all(feature = "metal", target_vendor = "apple"), test)),
    allow(dead_code)
)]
fn resolve_global_gpu_index<'a>(
    gpu_backends: impl IntoIterator<Item = &'a str>,
    target_backend: &str,
    local_device_id: i32,
) -> Result<i32, String> {
    if local_device_id < 0 {
        return Err(format!("{target_backend} device_id must be >= 0 (got {local_device_id})"));
    }

    let mut local_count = 0i32;
    for (global_idx, backend_name) in gpu_backends.into_iter().enumerate() {
        if backend_name.eq_ignore_ascii_case(target_backend) {
            if local_count == local_device_id {
                return i32::try_from(global_idx)
                    .map_err(|_| format!("{target_backend} device index exceeds i32::MAX"));
            }
            local_count = local_count.saturating_add(1);
        }
    }

    if local_count == 0 {
        Err(format!("no {target_backend} GPU devices detected"))
    } else {
        Err(format!(
            "{target_backend} device {local_device_id} is unavailable (detected {local_count} device(s))"
        ))
    }
}

fn resolve_hardware_gpu_device(ep: ExecutionProvider, device_id: Option<i32>) -> Result<Option<i32>, String> {
    let target_device = device_id.unwrap_or(0);
    match ep {
        ExecutionProvider::Cpu => Ok(None),
        ExecutionProvider::Vulkan => {
            #[cfg(feature = "vulkan")]
            {
                let probe = probe_ggml_gpu_backends();
                let global_idx = resolve_backend_gpu_index(probe, "Vulkan", target_device)?;
                let local_usize = usize::try_from(target_device)
                    .map_err(|_| format!("Vulkan device_id must be >= 0 (got {target_device})"))?;
                probe_vulkan_device_ready(local_usize)?;
                Ok(Some(global_idx))
            }
            #[cfg(not(feature = "vulkan"))]
            {
                let _ = target_device;
                Err("Vulkan execution provider is not compiled for this target".to_owned())
            }
        },
        ExecutionProvider::Metal => {
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            {
                let probe = probe_ggml_gpu_backends();
                let global_idx = resolve_backend_gpu_index(probe, "Metal", target_device)?;
                probe_metal_device_ready(global_idx)?;
                Ok(Some(global_idx))
            }
            #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
            {
                let _ = target_device;
                Err("Metal execution provider is not compiled for this target".to_owned())
            }
        },
        other => {
            let _ = target_device;
            Err(format!("execution provider '{other}' is unsupported by Whisper"))
        },
    }
}

#[derive(Clone, Copy)]
enum LanguageSetting {
    Auto,
    Fixed { id: i32, code: &'static str },
}

struct ValidatedTranscribeOptions<'a> {
    language: LanguageSetting,
    translate: bool,
    threads: i32,
    temperature: f32,
    sampling: SamplingKey,
    no_timestamps: bool,
    suppress_blank: bool,
    initial_prompt: Option<&'a str>,
}

fn validate_transcribe_options<'a>(
    ctx: &RawWhisperContext,
    options: &'a TranscribeOptions,
    session_threads: Option<u32>,
) -> Result<ValidatedTranscribeOptions<'a>, LlmError> {
    if let Some(threads) = options.threads
        && (threads == 0 || threads > MAX_INFERENCE_THREADS)
    {
        return Err(LlmError::InvalidInput {
            message: format!("transcribe threads must be within 1..={MAX_INFERENCE_THREADS} when specified"),
        });
    }
    if let Some(beam_size) = options.beam_size
        && (beam_size == 0 || beam_size > WHISPER_MAX_DECODERS)
    {
        return Err(LlmError::InvalidInput {
            message: format!("transcribe beam_size must be within 1..={WHISPER_MAX_DECODERS} when specified"),
        });
    }
    if let Some(best_of) = options.best_of
        && (best_of == 0 || best_of > WHISPER_MAX_DECODERS)
    {
        return Err(LlmError::InvalidInput {
            message: format!("transcribe best_of must be within 1..={WHISPER_MAX_DECODERS} when specified"),
        });
    }
    if !options.temperature.is_finite() || !(0.0..=1.0).contains(&options.temperature) {
        return Err(LlmError::InvalidInput {
            message: "transcribe temperature must be finite and within 0.0..=1.0".to_owned(),
        });
    }

    let initial_prompt = match options.initial_prompt.as_deref() {
        Some(prompt) if prompt.contains('\0') => {
            return Err(LlmError::InvalidInput {
                message: "transcribe initial_prompt must not contain NUL bytes".to_owned(),
            });
        },
        Some(prompt) if !prompt.is_empty() => {
            if i32::try_from(prompt.len()).is_err() {
                return Err(LlmError::InvalidInput {
                    message: "transcribe initial_prompt length exceeds i32::MAX".to_owned(),
                });
            }
            Some(prompt)
        },
        _ => None,
    };

    let language = parse_language_setting(ctx, options.language.as_deref())?;

    let threads = options
        .threads
        .or(session_threads)
        .unwrap_or_else(default_thread_count);
    if threads == 0 || threads > MAX_INFERENCE_THREADS {
        return Err(LlmError::InvalidInput {
            message: format!("transcribe threads must be within 1..={MAX_INFERENCE_THREADS} when specified"),
        });
    }
    let threads_i32 = threads as i32;

    let sampling = match options.beam_size {
        Some(beam_size) if beam_size > 1 => SamplingKey::BeamSearch {
            beam_size: beam_size as i32,
            best_of: options.best_of.unwrap_or(beam_size) as i32,
        },
        _ => SamplingKey::Greedy {
            best_of: options.best_of.unwrap_or(1) as i32,
        },
    };

    Ok(ValidatedTranscribeOptions {
        language,
        translate: options.translate,
        threads: threads_i32,
        temperature: options.temperature,
        sampling,
        no_timestamps: options.no_timestamps,
        suppress_blank: options.suppress_blank,
        initial_prompt,
    })
}

fn tokenize_initial_prompt(
    ctx: &RawWhisperContext,
    prompt: Option<&str>,
) -> Result<Option<Vec<WhisperTokenId>>, LlmError> {
    let Some(prompt) = prompt else {
        return Ok(None);
    };
    // `whisper.cpp`'s BPE tokenizer emits at most 1 token per input byte, so sizing `max_tokens`
    // to `prompt.len()` guarantees `whisper_tokenize` never returns a negative length error.
    let max_tokens = prompt.len().max(1);
    let tokens = {
        let _read = lock_ggml_log_read();
        ctx.tokenize(prompt, max_tokens)
            .map_err(|err| LlmError::InvalidInput {
                message: format!("failed to tokenize transcribe initial_prompt: {err}"),
            })?
    };
    Ok((!tokens.is_empty()).then_some(tokens))
}

#[derive(Clone, Debug)]
struct ObservedSequence {
    tokens: Vec<whisper_rs_sys::whisper_token_data>,
    is_decoder0: bool,
    first_seen_order: usize,
}

struct ObservedPassState {
    decoder0_logits_ptr: usize,
    next_order: usize,
    /// Per-decoder latest sequence keyed by each decoder's stable `logits` buffer address
    /// (`state->decoders[j].logits.data()`), preserving exact `decoder 0` identity without
    /// prefix collisions across decoders.
    decoders: std::collections::BTreeMap<usize, ObservedSequence>,
}

struct WindowProgressHook {
    encoder_calls: u32,
    progress_after: Option<i32>,
    /// Per-decoder sequences observed read-only by `logits_filter_callback` during the final
    /// temperature pass of this window (protected by `Mutex` because `whisper.cpp:7494` dispatches
    /// multi-decoder `whisper_process_logits` across worker threads).
    observed: Mutex<ObservedPassState>,
}

#[allow(unsafe_code)]
unsafe extern "C" fn window_encoder_begin_cb(
    _ctx: *mut whisper_rs_sys::whisper_context,
    _state: *mut whisper_rs_sys::whisper_state,
    user_data: *mut c_void,
) -> bool {
    if user_data.is_null() {
        return false;
    }
    // SAFETY: `user_data` points to the stack-pinned `WindowProgressHook` for this synchronous
    // single-window `whisper_full_with_state` call on the main thread.
    let hook = unsafe { &mut *user_data.cast::<WindowProgressHook>() };
    hook.encoder_calls = hook.encoder_calls.saturating_add(1);
    hook.encoder_calls == 1
}

#[allow(unsafe_code)]
unsafe extern "C" fn window_progress_cb(
    _ctx: *mut whisper_rs_sys::whisper_context,
    _state: *mut whisper_rs_sys::whisper_state,
    progress: c_int,
    user_data: *mut c_void,
) {
    if user_data.is_null() {
        return;
    }
    // SAFETY: `progress_callback` in `whisper.cpp:7003` runs synchronously on the main thread
    // before each window begins (first with `encoder_calls == 0`, then after `seek += seek_delta`
    // with `encoder_calls == 1`).
    let hook = unsafe { &mut *user_data.cast::<WindowProgressHook>() };
    if hook.encoder_calls > 0 {
        hook.progress_after = Some(progress);
    }
}

#[allow(unsafe_code)]
unsafe extern "C" fn window_logits_filter_cb(
    _ctx: *mut whisper_rs_sys::whisper_context,
    _state: *mut whisper_rs_sys::whisper_state,
    tokens: *const whisper_rs_sys::whisper_token_data,
    n_tokens: c_int,
    logits: *mut f32,
    user_data: *mut c_void,
) {
    if user_data.is_null() || n_tokens < 0 {
        return;
    }
    // SAFETY: `user_data` points to the live `WindowProgressHook` for this synchronous
    // `whisper_full_with_state` call; interior state is synchronized via `Mutex`.
    let hook = unsafe { &*user_data.cast::<WindowProgressHook>() };
    let Ok(mut state) = hook.observed.lock() else {
        return;
    };
    if n_tokens == 0 {
        // `whisper.cpp:7168` calls `whisper_process_logits` with `tokens_cur.size() == 0` on
        // `state->decoders[0]` once on the main thread at the start of every temperature retry
        // `it`; record `decoder 0`'s stable `logits` buffer address and reset so only sequences
        // from the final winning temperature pass are retained.
        state.decoder0_logits_ptr = logits as usize;
        state.next_order = 0;
        state.decoders.clear();
        return;
    }
    if tokens.is_null() {
        return;
    }
    let len = n_tokens as usize;
    // SAFETY: `tokens` points to `tokens_cur.data()` of length `n_tokens` inside `whisper.cpp`.
    let slice = unsafe { core::slice::from_raw_parts(tokens, len) };

    // Strictly read-only observation: never mutate `logits`, preserving native `whisper.cpp`
    // greedy, temperature, and beam-search sampling distributions verbatim.
    let state = &mut *state;
    let logits_key = logits as usize;
    let is_decoder0 = logits_key != 0 && logits_key == state.decoder0_logits_ptr;
    let next_order = state.next_order;
    match state.decoders.entry(logits_key) {
        std::collections::btree_map::Entry::Occupied(mut occ) => {
            let entry = occ.get_mut();
            entry.tokens.clear();
            entry.tokens.extend_from_slice(slice);
            entry.is_decoder0 = is_decoder0;
        },
        std::collections::btree_map::Entry::Vacant(vac) => {
            state.next_order = next_order.saturating_add(1);
            vac.insert(ObservedSequence {
                tokens: slice.to_vec(),
                is_decoder0,
                first_seen_order: next_order,
            });
        },
    }
}

#[allow(unsafe_code, clippy::too_many_arguments)]
fn build_raw_full_params(
    sampling: SamplingKey,
    threads: i32,
    translate: bool,
    temperature: f32,
    no_timestamps: bool,
    suppress_blank: bool,
    lang_id: i32,
    offset_ms: i32,
    duration_ms: i32,
    no_context: bool,
    no_speech_thold: f32,
    prompt_tokens: &[WhisperTokenId],
) -> whisper_rs_sys::whisper_full_params {
    let strategy = match sampling {
        SamplingKey::Greedy { .. } => whisper_rs_sys::whisper_sampling_strategy_WHISPER_SAMPLING_GREEDY,
        SamplingKey::BeamSearch { .. } => {
            whisper_rs_sys::whisper_sampling_strategy_WHISPER_SAMPLING_BEAM_SEARCH
        },
    };
    // SAFETY: `whisper_full_default_params` is a pure value-returning C function.
    let mut fp = unsafe { whisper_rs_sys::whisper_full_default_params(strategy) };
    match sampling {
        SamplingKey::Greedy { best_of } => {
            fp.greedy.best_of = best_of as c_int;
        },
        SamplingKey::BeamSearch { beam_size, best_of } => {
            fp.beam_search.beam_size = beam_size as c_int;
            fp.beam_search.patience = -1.0;
            // `whisper.cpp:7048` selects `params.greedy.best_of` as `n_decoders_cur` whenever
            // `t_cur > 0.0` (explicit positive temperature or temperature fallback retries).
            fp.greedy.best_of = best_of as c_int;
        },
    }

    fp.n_threads = threads as c_int;
    fp.translate = translate;
    fp.temperature = temperature;
    fp.temperature_inc = WHISPER_TEMPERATURE_INC;
    fp.no_context = no_context;
    fp.no_timestamps = no_timestamps;
    fp.suppress_blank = suppress_blank;
    fp.print_progress = false;
    fp.print_realtime = false;
    // Emit special tokens into `state->result_all` (`whisper.cpp:7615` only) so pure-timestamp
    // windows and empty-text (`50256`) segments still expose the winning decoder's timestamps;
    // user-facing segment text is assembled solely from non-special tokens (`id < token_eot`).
    fp.print_special = true;
    fp.print_timestamps = false;
    fp.detect_language = false;
    fp.offset_ms = offset_ms as c_int;
    fp.duration_ms = duration_ms as c_int;
    fp.no_speech_thold = no_speech_thold;

    // SAFETY: `whisper_lang_str` returns a static NUL-terminated C literal owned by `whisper.cpp`.
    let lang_ptr = unsafe { whisper_rs_sys::whisper_lang_str(lang_id as c_int) };
    if !lang_ptr.is_null() {
        fp.language = lang_ptr;
    }

    if !prompt_tokens.is_empty() {
        fp.prompt_tokens = prompt_tokens.as_ptr();
        fp.prompt_n_tokens = prompt_tokens.len() as c_int;
    }

    fp
}

#[allow(clippy::too_many_arguments)]
fn run_transcribe_windows(
    ctx: &RawWhisperContext,
    state: &mut RawWhisperState,
    audio_slice: &[f32],
    validated: &ValidatedTranscribeOptions<'_>,
    initial_prompt_tokens: Vec<WhisperTokenId>,
    duration_ms: u64,
    was_padded: bool,
    active_provider: ExecutionProvider,
) -> Result<TranscriptionResult, LlmError> {
    validate_pcm_mel_allocation(ctx.model_n_mels(), audio_slice.len())?;
    state.pcm_to_mel(ctx, audio_slice, validated.threads)?;
    let seek_end = state.n_len();
    let n_vocab = usize::try_from(ctx.n_vocab()).map_err(|_| LlmError::InferenceFailed {
        message: "invalid Whisper model vocabulary size".to_owned(),
    })?;
    let token_sot = ctx.token_sot();
    let token_eot = ctx.token_eot();
    let token_nosp = usize::try_from(ctx.token_nosp()).map_err(|_| LlmError::InferenceFailed {
        message: "invalid Whisper no-speech token id".to_owned(),
    })?;
    let token_beg = ctx.token_beg();

    let (lang_id, lang_code, mut initial_sot_logits) = match validated.language {
        LanguageSetting::Fixed { id, code } => (id, code, None),
        LanguageSetting::Auto => {
            state.encode(ctx, 0, validated.threads)?;
            state.decode(ctx, &[token_sot], 0, validated.threads)?;
            let sot_logits = state.copy_row0_logits(n_vocab)?;
            let (id, code) = select_supported_language_from_logits(ctx, &sot_logits)?;
            (id, code, Some(sot_logits))
        },
    };

    if seek_end < WHISPER_DELTA_MIN {
        return Ok(TranscriptionResult {
            text: String::new(),
            language: Some(lang_code.to_owned()),
            segments: Vec::new(),
            duration_ms,
            active_provider,
        });
    }

    // Matches `whisper.cpp:6969`: first-release distilled models force `no_timestamps = true`.
    let effective_no_timestamps =
        validated.no_timestamps || (ctx.model_n_text_layer() == 2 && ctx.model_n_vocab() != 51_866);
    let max_ms = i64::try_from(duration_ms).unwrap_or(i64::MAX);

    let mut segments = Vec::new();
    let mut joined_parts = Vec::new();
    let mut seek: i32 = 0;

    while seek + WHISPER_DELTA_MIN < seek_end {
        // Compute a fresh `[SOT]` `no_speech_prob` for this audio window before invoking
        // `whisper_full_with_state`, then map `window_no_speech_prob` onto `fp.no_speech_thold`
        // (`-1.0` when `> 0.6`, `2.0` otherwise) so every temperature retry and decoder inside
        // `whisper.cpp` evaluates the exact same no-speech predicate even after row 0 of
        // `state->logits` is overwritten during token-by-token decoding.
        let window_sot_logits = if seek == 0
            && let Some(initial) = initial_sot_logits.take()
            && initial.len() == n_vocab
        {
            initial
        } else {
            state.encode(ctx, seek, validated.threads)?;
            state.decode(ctx, &[token_sot], 0, validated.threads)?;
            state.copy_row0_logits(n_vocab)?
        };
        let window_no_speech_prob = compute_no_speech_prob(&window_sot_logits, token_nosp);
        let mapped_no_speech_thold = if window_no_speech_prob > WHISPER_NO_SPEECH_THOLD {
            -1.0_f32
        } else {
            2.0_f32
        };

        let remaining = seek_end - seek;
        let window_duration_frames = remaining.min(WHISPER_WINDOW_DURATION_CAP);
        // Preserve `state->prompt_past1` natively inside `whisper.cpp` across windows, clearing it
        // on the first window and within 5s of audio end (`whisper.cpp:7027`).
        let no_context = seek == 0 || (seek + 500 >= seek_end);
        let prompt_slice = if seek == 0 {
            initial_prompt_tokens.as_slice()
        } else {
            &[]
        };

        // Matches `whisper.cpp:7184`: `n_max = whisper_n_text_ctx(ctx) / 2 - 4`.
        let n_max = usize::try_from((ctx.model_n_text_ctx() / 2) - 4).unwrap_or(0);
        let mut hook = WindowProgressHook {
            encoder_calls: 0,
            progress_after: None,
            observed: Mutex::new(ObservedPassState {
                decoder0_logits_ptr: 0,
                next_order: 0,
                decoders: std::collections::BTreeMap::new(),
            }),
        };
        let mut fp = build_raw_full_params(
            validated.sampling,
            validated.threads,
            validated.translate,
            validated.temperature,
            validated.no_timestamps,
            validated.suppress_blank,
            lang_id,
            seek.saturating_mul(10),
            window_duration_frames.saturating_mul(10),
            no_context,
            mapped_no_speech_thold,
            prompt_slice,
        );
        fp.encoder_begin_callback = Some(window_encoder_begin_cb);
        fp.encoder_begin_callback_user_data = (&raw mut hook).cast::<c_void>();
        fp.progress_callback = Some(window_progress_cb);
        fp.progress_callback_user_data = (&raw mut hook).cast::<c_void>();
        fp.logits_filter_callback = Some(window_logits_filter_cb);
        fp.logits_filter_callback_user_data = (&raw mut hook).cast::<c_void>();

        state.full_precomputed_mel(ctx, fp)?;

        let n_seg = state.full_n_segments();
        let window_start_ms = i64::from(seek).saturating_mul(10).clamp(0, max_ms);
        let mut emitted_tokens = Vec::new();
        let mut raw_text_bytes = Vec::new();

        for seg_idx in 0..n_seg {
            let n_tok = state.segment_n_tokens(seg_idx);
            raw_text_bytes.clear();
            for tok_idx in 0..n_tok {
                let tok = state.segment_token_data(seg_idx, tok_idx);
                emitted_tokens.push(tok);
                if tok.id < token_eot {
                    raw_text_bytes.extend_from_slice(ctx.token_to_bytes(tok.id));
                }
            }
            if raw_text_bytes.is_empty() {
                continue;
            }

            let raw_start = if effective_no_timestamps {
                window_start_ms
            } else {
                state.segment_t0(seg_idx).saturating_mul(10)
            };
            let raw_end = state.segment_t1(seg_idx).saturating_mul(10);

            if was_padded && max_ms > 0 && raw_start >= max_ms && raw_end > max_ms {
                continue;
            }

            let end_ms = raw_end.clamp(0, max_ms);
            let start_ms = if raw_start < 0 {
                window_start_ms.min(end_ms)
            } else {
                raw_start.clamp(0, end_ms)
            };
            let text = String::from_utf8_lossy(&raw_text_bytes).trim().to_owned();
            if !text.is_empty() {
                joined_parts.push(text.clone());
            }

            segments.push(TranscriptSegment {
                start_ms,
                end_ms,
                text,
                no_speech_prob: window_no_speech_prob,
            });
        }

        // If `whisper_full_with_state` exited its loop naturally (`seek + delta_min >= seek_end`)
        // before attempting a second window (`encoder_calls <= 1`), the recording is complete.
        if hook.encoder_calls <= 1 {
            break;
        }

        let mut observed_sequences: Vec<ObservedSequence> = hook
            .observed
            .into_inner()
            .map(|s| s.decoders.into_values().collect())
            .unwrap_or_default();
        observed_sequences.sort_by_key(|seq| (!seq.is_decoder0, seq.first_seen_order));
        let seek_delta = resolve_window_seek_delta(
            &emitted_tokens,
            &observed_sequences,
            token_beg,
            n_max,
            effective_no_timestamps,
            remaining,
            window_duration_frames,
            hook.progress_after,
        );
        seek = seek.saturating_add(seek_delta.max(1));
    }

    Ok(TranscriptionResult {
        text: joined_parts.join(" "),
        language: Some(lang_code.to_owned()),
        segments,
        duration_ms,
        active_provider,
    })
}

fn validate_pcm_mel_allocation(n_mels: i32, n_samples: usize) -> Result<(), LlmError> {
    // Mirrors `whisper.cpp:3186-3209`: `samples_padded.size() = n_samples + 480_000 + 400`,
    // `mel.n_len = (samples_padded.size() - 400) / 160`, and `mel.data.resize(mel.n_mel * mel.n_len)`
    // in signed 32-bit `int` arithmetic.
    const STAGE_1_PAD: u64 = 30 * (WHISPER_SAMPLE_RATE as u64);
    const HOP_LENGTH: u64 = 160;
    let mel_n_len = (n_samples as u64)
        .checked_add(STAGE_1_PAD)
        .map(|v| v / HOP_LENGTH)
        .filter(|&v| v <= i32::MAX as u64)
        .ok_or_else(|| LlmError::InvalidInput {
            message: format!("PCM sample count {n_samples} overflows native Whisper mel length"),
        })?;
    let n_mels_u64 = u64::try_from(n_mels).map_err(|_| LlmError::InferenceFailed {
        message: format!("invalid Whisper model n_mels={n_mels}"),
    })?;
    let mel_elems = n_mels_u64
        .checked_mul(mel_n_len)
        .ok_or_else(|| LlmError::InvalidInput {
            message: format!("Whisper mel spectrogram ({n_mels} x {mel_n_len}) overflows native limits"),
        })?;
    if mel_elems > i32::MAX as u64 {
        return Err(LlmError::InvalidInput {
            message: format!(
                "Whisper mel spectrogram elements ({n_mels} x {mel_n_len} = {mel_elems}) exceed native i32::MAX limit"
            ),
        });
    }
    Ok(())
}

/// Computes the exact `whisper.cpp` window `seek_delta` from a raw decoder token sequence
/// (`whisper.cpp:7341-7354, 7521, 7725-7731`).
fn exact_sequence_seek_delta(
    seq: &[whisper_rs_sys::whisper_token_data],
    token_beg: WhisperTokenId,
    remaining_frames: i32,
) -> (i32, usize) {
    let full_delta = remaining_frames.clamp(1, WHISPER_CHUNK_FRAMES);
    let Some(last_ts_idx) = seq.iter().rposition(|tok| tok.id > token_beg) else {
        return (full_delta, 0);
    };
    let result_len = last_ts_idx + 1;
    let trimmed = &seq[..result_len];
    let single_ts = trimmed.len() > 1
        && trimmed[trimmed.len() - 2].id < token_beg
        && trimmed[trimmed.len() - 1].id > token_beg;
    if single_ts {
        (full_delta, result_len)
    } else {
        let delta = trimmed[last_ts_idx]
            .id
            .saturating_sub(token_beg)
            .saturating_mul(2)
            .clamp(1, full_delta);
        (delta, result_len)
    }
}

/// Returns `true` when `seq[..result_len]` projects to `emitted_tokens` under `whisper.cpp:7610-7690`
/// (with `print_special = true`), which emits every token except consecutive `> token_beg`
/// timestamps skipped by `whisper.cpp:7662-7665`.
fn sequence_matches_emitted_tokens(
    seq: &[whisper_rs_sys::whisper_token_data],
    emitted_tokens: &[whisper_rs_sys::whisper_token_data],
    token_beg: WhisperTokenId,
) -> bool {
    let mut emitted_idx = 0usize;
    let mut i = 0usize;
    while i < seq.len() {
        let Some(em) = emitted_tokens.get(emitted_idx) else {
            return false;
        };
        if seq[i].id != em.id || seq[i].p.to_bits() != em.p.to_bits() {
            return false;
        }
        emitted_idx += 1;
        if seq[i].id > token_beg {
            while i + 1 < seq.len() && seq[i + 1].id > token_beg {
                i += 1;
            }
        }
        i += 1;
    }
    emitted_idx == emitted_tokens.len()
}

/// Mirrors `whisper.cpp:6560-6606` and `7527` (`length_penalty == -1.0`, `entropy_thold == 2.4`):
/// returns `(score, passes_entropy_check)` where `score == avg_logprob` over `tokens[..result_len]`
/// and `passes_entropy_check` is `false` when `result_len > 32` and the Shannon entropy of the
/// last 32 token IDs is `< 2.4`.
fn whisper_sequence_score_and_entropy(
    tokens: &[whisper_rs_sys::whisper_token_data],
    result_len: usize,
) -> (f64, bool) {
    let slice = &tokens[..result_len];
    let avg_logprob = slice.iter().map(|t| f64::from(t.plog)).sum::<f64>() / (result_len as f64);
    if result_len <= 32 {
        return (avg_logprob, true);
    }
    let tail = &slice[result_len - 32..];
    let mut counts: std::collections::BTreeMap<WhisperTokenId, usize> = std::collections::BTreeMap::new();
    for tok in tail {
        *counts.entry(tok.id).or_insert(0) += 1;
    }
    let cnt = tail.len() as f64;
    let mut entropy = 0.0_f64;
    for &count in counts.values() {
        let p = (count as f64) / cnt;
        entropy -= p * p.ln();
    }
    (avg_logprob, entropy >= WHISPER_ENTROPY_THOLD)
}

fn is_better_scored_candidate(
    score: f64,
    is_decoder0: bool,
    order: usize,
    best: Option<(f64, bool, usize, i32)>,
) -> bool {
    match best {
        None => true,
        Some((best_score, best_is_decoder0, best_order, _)) => {
            score > best_score
                || (score == best_score
                    && ((is_decoder0 && !best_is_decoder0)
                        || (is_decoder0 == best_is_decoder0 && order < best_order)))
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_window_seek_delta(
    emitted_tokens: &[whisper_rs_sys::whisper_token_data],
    observed_sequences: &[ObservedSequence],
    token_beg: WhisperTokenId,
    n_max: usize,
    effective_no_timestamps: bool,
    remaining_frames: i32,
    window_duration_frames: i32,
    progress_after: Option<i32>,
) -> i32 {
    if effective_no_timestamps {
        return WHISPER_CHUNK_FRAMES;
    }
    let full_delta = remaining_frames.clamp(1, WHISPER_CHUNK_FRAMES);
    let denom = window_duration_frames.max(1);
    let progress_for = |delta: i32| (100 * i64::from(delta) / i64::from(denom)) as i32;
    let expected_full_progress = progress_for(full_delta);

    // First, match against exact per-decoder sequences captured read-only by
    // `logits_filter_callback` during the final temperature pass, recovering exact `seek_delta`
    // whenever `whisper.cpp:7662` skips a trailing paired timestamp (`[ts_5s, ts_8s]`) or
    // `is_no_speech` suppresses `result_all`.
    if !observed_sequences.is_empty() {
        let may_have_failed_rep = |seq: &ObservedSequence, delta: i32| {
            n_max >= 2
                && seq.tokens.len() + 1 == n_max
                && delta < WHISPER_CHUNK_FRAMES / 2
                && delta.saturating_add(WHISPER_DELTA_MIN) < remaining_frames
        };

        if !emitted_tokens.is_empty() {
            // Rank all matching sequences using `whisper.cpp:7514-7540`'s score + entropy filter
            // (breaking ties in favor of `decoder 0`, then earliest seen decoder) rather than
            // returning the first map entry by heap address.
            let mut best_valid: Option<(f64, bool, usize, i32)> = None;
            let mut best_terminal_valid: Option<(f64, bool, usize, i32)> = None;
            let mut failed_decoder0: Option<i32> = None;
            let mut best_failed: Option<(f64, bool, usize, i32)> = None;
            for seq in observed_sequences {
                let (delta, result_len) = exact_sequence_seek_delta(&seq.tokens, token_beg, remaining_frames);
                if result_len == 0 {
                    continue;
                }
                if !sequence_matches_emitted_tokens(&seq.tokens[..result_len], emitted_tokens, token_beg) {
                    continue;
                }
                if !progress_after.is_none_or(|progress| progress_for(delta) == progress) {
                    continue;
                }
                let (score, passes_entropy) = whisper_sequence_score_and_entropy(&seq.tokens, result_len);
                if passes_entropy {
                    if !may_have_failed_rep(seq, delta) {
                        if is_better_scored_candidate(
                            score,
                            seq.is_decoder0,
                            seq.first_seen_order,
                            best_valid,
                        ) {
                            best_valid = Some((score, seq.is_decoder0, seq.first_seen_order, delta));
                        }
                    } else if is_better_scored_candidate(
                        score,
                        seq.is_decoder0,
                        seq.first_seen_order,
                        best_terminal_valid,
                    ) {
                        best_terminal_valid = Some((score, seq.is_decoder0, seq.first_seen_order, delta));
                    }
                } else {
                    if seq.is_decoder0 {
                        failed_decoder0 = Some(delta);
                    }
                    if is_better_scored_candidate(score, seq.is_decoder0, seq.first_seen_order, best_failed) {
                        best_failed = Some((score, seq.is_decoder0, seq.first_seen_order, delta));
                    }
                }
            }
            if let Some((_, _, _, delta)) = best_valid {
                return delta;
            }
            if let Some((_, _, _, delta)) = best_terminal_valid {
                return delta;
            }
            if let Some(delta) = failed_decoder0 {
                return delta;
            }
            if let Some((_, _, _, delta)) = best_failed {
                return delta;
            }
        } else if let Some(progress) = progress_after {
            // Check observed sequences even when `progress == expected_full_progress` (e.g. `2982`
            // frames in a `3011`-frame window also reports `99%`). Consider non-repetition-failing
            // sequences that pass `whisper.cpp:7527`'s entropy check (`result_len <= 32 || entropy >= 2.4`),
            // ranked by `avg_logprob` with `decoder 0` tie-break (`whisper.cpp:7537`).
            let mut best_completed: Option<(f64, bool, usize, i32)> = None;
            for seq in observed_sequences {
                let (delta, result_len) = exact_sequence_seek_delta(&seq.tokens, token_beg, remaining_frames);
                if result_len == 0 || progress_for(delta) != progress || may_have_failed_rep(seq, delta) {
                    continue;
                }
                let (score, passes_entropy) = whisper_sequence_score_and_entropy(&seq.tokens, result_len);
                if passes_entropy
                    && is_better_scored_candidate(
                        score,
                        seq.is_decoder0,
                        seq.first_seen_order,
                        best_completed,
                    )
                {
                    best_completed = Some((score, seq.is_decoder0, seq.first_seen_order, delta));
                }
            }
            if let Some((_, _, _, delta)) = best_completed {
                return delta;
            }

            // If every matching candidate failed entropy or hit `n_max - 1`, prefer `decoder 0`
            // (matching `whisper.cpp:7514-7540` retaining `state->decoders[0]` when all decoders
            // fail), then lowest `first_seen_order` so selection never depends on heap pointer order.
            let terminal_delta = |seq: &ObservedSequence| -> Option<i32> {
                let (delta, result_len) = exact_sequence_seek_delta(&seq.tokens, token_beg, remaining_frames);
                if (result_len > 0 || seq.is_decoder0) && progress_for(delta) == progress {
                    return Some(delta);
                }
                if seq.tokens.len() >= 2
                    && seq.tokens[seq.tokens.len() - 2].id < token_beg
                    && seq.tokens[seq.tokens.len() - 1].id > token_beg
                {
                    let ts_delta = seq.tokens[seq.tokens.len() - 1]
                        .id
                        .saturating_sub(token_beg)
                        .saturating_mul(2)
                        .clamp(1, full_delta);
                    if progress_for(ts_delta) == progress {
                        return Some(ts_delta);
                    }
                }
                None
            };
            if let Some(delta) = observed_sequences
                .iter()
                .filter_map(|seq| terminal_delta(seq).map(|d| (!seq.is_decoder0, seq.first_seen_order, d)))
                .min_by_key(|&(not_d0, order, _)| (not_d0, order))
                .map(|(_, _, d)| d)
            {
                return delta;
            }
        }
    }

    let last_ts_delta = emitted_tokens
        .iter()
        .rev()
        .find(|tok| tok.id > token_beg)
        .map(|tok| tok.id.saturating_sub(token_beg).saturating_mul(2))
        .filter(|&delta| delta > 0);

    let progress_to_even_delta = |progress: i32, min_delta: i32| -> i32 {
        let raw = ((i64::from(progress) * i64::from(denom) + 99) / 100)
            .clamp(i64::from(min_delta), i64::from(full_delta)) as i32;
        ((raw + 1) & !1).clamp(min_delta, full_delta)
    };

    match (last_ts_delta, progress_after) {
        (Some(ts_delta), _) if ts_delta >= full_delta => ts_delta,
        (Some(ts_delta), Some(progress)) => {
            let expected_ts_progress = progress_for(ts_delta);
            if expected_ts_progress == expected_full_progress {
                let single_ts = emitted_tokens.len() > 1
                    && emitted_tokens[emitted_tokens.len() - 2].id < token_beg
                    && emitted_tokens[emitted_tokens.len() - 1].id > token_beg;
                if single_ts { full_delta } else { ts_delta }
            } else if progress >= expected_full_progress {
                full_delta
            } else if progress <= expected_ts_progress {
                ts_delta
            } else {
                progress_to_even_delta(progress, (ts_delta + 2).min(full_delta))
            }
        },
        (Some(ts_delta), None) => {
            let single_ts = emitted_tokens.len() > 1
                && emitted_tokens[emitted_tokens.len() - 2].id < token_beg
                && emitted_tokens[emitted_tokens.len() - 1].id > token_beg;
            if single_ts { full_delta } else { ts_delta }
        },
        (None, Some(progress)) if progress >= 0 && progress < expected_full_progress => {
            progress_to_even_delta(progress, 2.min(full_delta))
        },
        (None, _) => full_delta,
    }
}

fn compute_no_speech_prob(sot_logits: &[f32], token_nosp: usize) -> f32 {
    let Some(&nosp_logit) = sot_logits.get(token_nosp) else {
        return 0.0;
    };
    if !nosp_logit.is_finite() {
        return 0.0;
    }
    let max_logit = sot_logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_logit.is_finite() {
        return 0.0;
    }
    let sum_exp: f64 = sot_logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| f64::from(v - max_logit).exp())
        .sum();
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return 0.0;
    }
    let prob = f64::from(nosp_logit - max_logit).exp() / sum_exp;
    (prob as f32).clamp(0.0, 1.0)
}

fn model_supports_lang_id(ctx: &RawWhisperContext, id: i32) -> bool {
    if !ctx.is_multilingual() {
        return whisper_rs::get_lang_str(id) == Some("en");
    }
    let lang_token = ctx.token_lang(id);
    let min_lang_token = ctx.token_sot().saturating_add(1);
    let translate_token = ctx.token_translate();
    lang_token >= min_lang_token && lang_token < translate_token
}

fn select_supported_language_from_logits(
    ctx: &RawWhisperContext,
    logits: &[f32],
) -> Result<(i32, &'static str), LlmError> {
    let max_id = whisper_rs::get_lang_max_id();
    let mut best: Option<(i32, &'static str, f32)> = None;
    for id in 0..=max_id {
        if !model_supports_lang_id(ctx, id) {
            continue;
        }
        let Some(code) = whisper_rs::get_lang_str(id) else {
            continue;
        };
        let Ok(token_idx) = usize::try_from(ctx.token_lang(id)) else {
            continue;
        };
        let Some(&logit) = logits.get(token_idx) else {
            continue;
        };
        if !logit.is_finite() {
            continue;
        }
        if best.is_none_or(|(_, _, best_logit)| logit > best_logit) {
            best = Some((id, code, logit));
        }
    }

    let (id, code, _) = best.ok_or_else(|| LlmError::InferenceFailed {
        message: "loaded Whisper model vocabulary contains no supported language tokens".to_owned(),
    })?;
    Ok((id, code))
}

fn parse_language_setting(ctx: &RawWhisperContext, raw: Option<&str>) -> Result<LanguageSetting, LlmError> {
    let auto_setting = || {
        if !ctx.is_multilingual() {
            LanguageSetting::Fixed { id: 0, code: "en" }
        } else {
            LanguageSetting::Auto
        }
    };
    let Some(lang) = raw.map(str::trim) else {
        return Ok(auto_setting());
    };
    if lang.is_empty() || lang.eq_ignore_ascii_case("auto") {
        return Ok(auto_setting());
    }
    if lang.contains('\0') {
        return Err(LlmError::InvalidInput {
            message: "transcribe language must not contain NUL bytes".to_owned(),
        });
    }
    let Some(id) = whisper_rs::get_lang_id(lang) else {
        return Err(LlmError::InvalidInput {
            message: format!("unsupported Whisper language: {lang}"),
        });
    };
    let Some(code) = whisper_rs::get_lang_str(id) else {
        return Err(LlmError::InvalidInput {
            message: format!("unsupported Whisper language: {lang}"),
        });
    };

    if !model_supports_lang_id(ctx, id) {
        if !ctx.is_multilingual() {
            return Err(LlmError::InvalidInput {
                message: format!("loaded English-only Whisper model does not support language '{lang}'"),
            });
        }
        return Err(LlmError::InvalidInput {
            message: format!("loaded Whisper model vocabulary does not support language '{lang}' (id={id})"),
        });
    }

    Ok(LanguageSetting::Fixed { id, code })
}

fn default_thread_count() -> u32 {
    std::thread::available_parallelism()
        .map(|n| u32::try_from(n.get()).unwrap_or(4).min(4))
        .unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use nsh_llm_common::LlmError;

    use super::{
        GGML_VK_MAX_DEVICES, GpuProbeResult, MAX_WHISPER_PCM_SAMPLES, SamplingKey, VULKAN_PERF_FREQ_ENV,
        VULKAN_U64_ENV_VARS, WHISPER_CHUNK_FRAMES, WHISPER_WINDOW_DURATION_CAP, build_raw_full_params,
        compute_no_speech_prob, resolve_backend_gpu_index, resolve_global_gpu_index,
        resolve_window_seek_delta, validate_pcm_mel_allocation, validate_pcm_sample_count,
        validate_vulkan_u32_nonzero_env_value, validate_vulkan_u64_env_value,
    };

    #[test]
    fn resolve_window_seek_delta_tracks_whisper_progress_across_timestamp_and_silent_windows() {
        use whisper_rs::whisper_rs_sys::whisper_token_data;

        const TOKEN_BEG: i32 = 50_364;
        let tok = |id: i32| whisper_token_data {
            id,
            tid: id,
            p: 1.0,
            plog: 0.0,
            pt: 0.0,
            ptsum: 0.0,
            t0: 0,
            t1: 0,
            t_dtw: 0,
            vlen: 0.0,
        };

        let ts_0s = tok(TOKEN_BEG);
        let text_hello = tok(0);
        let ts_0_2s = tok(TOKEN_BEG + 10);
        let ts_5s = tok(TOKEN_BEG + 250);
        let ts_8s = tok(TOKEN_BEG + 400);
        let ts_15s = tok(TOKEN_BEG + 750);
        let win_dur = WHISPER_WINDOW_DURATION_CAP; // 3011

        let obs = |tokens: Vec<whisper_token_data>| super::ObservedSequence {
            tokens,
            is_decoder0: true,
            first_seen_order: 0,
        };

        // 1. Paired timestamp ending `[<|0.00|>, " hello", <|5.00|>, <|5.00|>]`: `result_all` omits
        //    the second `<|5.00|>`, and callback sequence + `progress = 16` yield exact `500`.
        let emitted = vec![ts_0s, text_hello, ts_5s];
        let paired_5s = vec![obs(vec![ts_0s, text_hello, ts_5s, ts_5s])];
        assert_eq!(
            resolve_window_seek_delta(&emitted, &paired_5s, TOKEN_BEG, 220, false, 3_500, win_dur, Some(16)),
            500
        );

        // 2. Single-timestamp ending `[<|0.00|>, " hello", <|5.00|>]`: `whisper.cpp` skips the full
        //    chunk (`3000` frames, `progress = 99`).
        let single_5s = vec![obs(vec![ts_0s, text_hello, ts_5s])];
        assert_eq!(
            resolve_window_seek_delta(&emitted, &single_5s, TOKEN_BEG, 220, false, 3_500, win_dur, Some(99)),
            WHISPER_CHUNK_FRAMES
        );

        // 3. Strictly increasing trailing paired timestamps `[<|0.00|>, " hello", <|5.00|>, <|8.00|>]`:
        //    `whisper.cpp:7662` omits `<|8.00|>` from `result_all` and truncates `progress` to `26`,
        //    while `logits_filter_callback` captures the full sequence and recovers exact `800`.
        let paired_8s = vec![obs(vec![ts_0s, text_hello, ts_5s, ts_8s])];
        assert_eq!(
            resolve_window_seek_delta(&emitted, &paired_8s, TOKEN_BEG, 220, false, 3_500, win_dur, Some(26)),
            800
        );

        // 4. Pure-timestamp window (`print_special = true` preserves `[<|0.00|>, <|5.00|>]`).
        assert_eq!(
            resolve_window_seek_delta(&[ts_0s, ts_5s], &[], TOKEN_BEG, 220, false, 3_500, win_dur, Some(16)),
            500
        );

        // 5. End-of-audio pure-timestamp window `[<|0.00|>, <|15.00|>]` on 15s remaining.
        assert_eq!(
            resolve_window_seek_delta(&[ts_0s, ts_15s], &[], TOKEN_BEG, 220, false, 1_500, 1_500, Some(100),),
            1_500
        );

        // 6. `is_no_speech` window (`emitted == []`): full chunk skip (`progress == 99`), exact
        //    small paired-timestamp advance (`progress == 0`, `[<|0.00|>, <|0.20|>]` -> exact `20`),
        //    and terminal `n_max - 1` candidates preferring `decoder 0` (`1400`) over `decoder 1`
        //    (`1410`) in the same `46%` bucket.
        assert_eq!(
            resolve_window_seek_delta(&[], &[], TOKEN_BEG, 220, false, 3_500, win_dur, Some(99)),
            WHISPER_CHUNK_FRAMES
        );
        let silent_20 = vec![obs(vec![ts_0s, ts_0_2s])];
        assert_eq!(
            resolve_window_seek_delta(&[], &silent_20, TOKEN_BEG, 220, false, 3_500, win_dur, Some(0)),
            20
        );
        let ts_14s = tok(TOKEN_BEG + 700);
        let ts_14_1s = tok(TOKEN_BEG + 705);
        let terminal_pair = vec![
            super::ObservedSequence {
                tokens: vec![ts_0s, ts_14_1s, ts_14_1s, text_hello],
                is_decoder0: false,
                first_seen_order: 1,
            },
            super::ObservedSequence {
                tokens: vec![ts_0s, text_hello, ts_14s, ts_14s],
                is_decoder0: true,
                first_seen_order: 0,
            },
        ];
        assert_eq!(
            resolve_window_seek_delta(&[], &terminal_pair, TOKEN_BEG, 5, false, 3_500, win_dur, Some(46)),
            1_400
        );

        // 6b. Multiple decoders emitting identical visible tokens with different un-emitted second
        //     timestamps in the same progress bucket (`46%`): rank by `avg_logprob` (`1410` > `1400`),
        //     and break exact `avg_logprob` ties in favor of `decoder 0` regardless of slice order.
        let mut ts_14s_low = ts_14s;
        ts_14s_low.plog = -1.5;
        let mut ts_14_1s_high = ts_14_1s;
        ts_14_1s_high.plog = -0.1;
        let multi_emitted_candidates = vec![
            super::ObservedSequence {
                tokens: vec![ts_0s, text_hello, ts_14s, ts_14s_low],
                is_decoder0: true,
                first_seen_order: 0,
            },
            super::ObservedSequence {
                tokens: vec![ts_0s, text_hello, ts_14s, ts_14_1s_high],
                is_decoder0: false,
                first_seen_order: 1,
            },
        ];
        assert_eq!(
            resolve_window_seek_delta(
                &[ts_0s, text_hello, ts_14s],
                &multi_emitted_candidates,
                TOKEN_BEG,
                220,
                false,
                3_500,
                win_dur,
                Some(46),
            ),
            1_410
        );
        let tied_candidates = vec![
            super::ObservedSequence {
                tokens: vec![ts_0s, text_hello, ts_14s, ts_14_1s_high],
                is_decoder0: false,
                first_seen_order: 1,
            },
            super::ObservedSequence {
                tokens: vec![ts_0s, text_hello, ts_14s, {
                    let mut t = ts_14s;
                    t.plog = -0.1;
                    t
                }],
                is_decoder0: true,
                first_seen_order: 0,
            },
        ];
        assert_eq!(
            resolve_window_seek_delta(
                &[ts_0s, text_hello, ts_14s],
                &tied_candidates,
                TOKEN_BEG,
                220,
                false,
                3_500,
                win_dur,
                Some(46),
            ),
            1_400
        );
        assert_eq!(
            resolve_window_seek_delta(&[], &tied_candidates, TOKEN_BEG, 220, false, 3_500, win_dur, Some(46)),
            1_400
        );

        // 6c. Silent window entropy filter (`result_len > 32 && entropy < 2.4` eliminated) and
        //     `progress == expected_full_progress` (`99%`) paired `2982`-frame recovery.
        let mut low_entropy_tokens = vec![ts_0s];
        for _ in 0..32 {
            let mut t = tok(1);
            t.plog = -0.01;
            low_entropy_tokens.push(t);
        }
        low_entropy_tokens.push(ts_14_1s_high);
        low_entropy_tokens.push(ts_14_1s_high);

        let mut high_entropy_tokens = vec![ts_0s];
        for id in 0..32 {
            let mut t = tok(id);
            t.plog = -0.4;
            high_entropy_tokens.push(t);
        }
        high_entropy_tokens.push(ts_14s_low);
        high_entropy_tokens.push(ts_14s_low);

        let entropy_pair = vec![
            super::ObservedSequence {
                tokens: low_entropy_tokens,
                is_decoder0: true,
                first_seen_order: 0,
            },
            super::ObservedSequence {
                tokens: high_entropy_tokens,
                is_decoder0: false,
                first_seen_order: 1,
            },
        ];
        assert_eq!(
            resolve_window_seek_delta(&[], &entropy_pair, TOKEN_BEG, 220, false, 3_500, win_dur, Some(46)),
            1_400
        );

        let ts_29_82s = tok(TOKEN_BEG + 1_491);
        let silent_2982 = vec![obs(vec![ts_0s, text_hello, ts_29_82s, ts_29_82s])];
        assert_eq!(
            resolve_window_seek_delta(&[], &silent_2982, TOKEN_BEG, 220, false, 3_500, win_dur, Some(99)),
            2_982
        );

        // 7. `no_timestamps = true` always advances a full chunk.
        assert_eq!(
            resolve_window_seek_delta(&[], &[], TOKEN_BEG, 220, true, 3_500, win_dur, Some(99)),
            WHISPER_CHUNK_FRAMES
        );

        // 8. Native `mel.n_mel * mel.n_len` signed `int` overflow guard (`65_536 * 32_768 > i32::MAX`).
        assert!(validate_pcm_mel_allocation(80, MAX_WHISPER_PCM_SAMPLES).is_ok());
        assert!(validate_pcm_mel_allocation(65_536, 4_762_880).is_err());
        assert!(validate_pcm_mel_allocation(65_536, 4_762_719).is_ok());
    }

    #[test]
    fn beam_search_params_preserve_decoder_width_at_positive_temperature() {
        let beam_default_best_of = build_raw_full_params(
            SamplingKey::BeamSearch {
                beam_size: 4,
                best_of: 4,
            },
            2,
            false,
            0.5,
            false,
            true,
            0,
            0,
            30_110,
            true,
            2.0,
            &[],
        );
        assert_eq!(
            beam_default_best_of.strategy,
            whisper_rs::whisper_rs_sys::whisper_sampling_strategy_WHISPER_SAMPLING_BEAM_SEARCH
        );
        assert_eq!(beam_default_best_of.beam_search.beam_size, 4);
        assert_eq!(beam_default_best_of.greedy.best_of, 4);

        let beam_explicit_best_of = build_raw_full_params(
            SamplingKey::BeamSearch {
                beam_size: 4,
                best_of: 3,
            },
            2,
            false,
            0.5,
            false,
            true,
            0,
            0,
            30_110,
            true,
            2.0,
            &[],
        );
        assert_eq!(beam_explicit_best_of.beam_search.beam_size, 4);
        assert_eq!(beam_explicit_best_of.greedy.best_of, 3);

        let greedy = build_raw_full_params(
            SamplingKey::Greedy { best_of: 5 },
            2,
            false,
            0.4,
            false,
            true,
            0,
            0,
            30_110,
            true,
            2.0,
            &[],
        );
        assert_eq!(
            greedy.strategy,
            whisper_rs::whisper_rs_sys::whisper_sampling_strategy_WHISPER_SAMPLING_GREEDY
        );
        assert_eq!(greedy.greedy.best_of, 5);

        let mut logits = vec![0.0_f32; 51_865];
        logits[0] = 2.0;
        logits[50_362] = 10.0;
        let prob = compute_no_speech_prob(&logits, 50_362);
        assert!((0.25..=0.35).contains(&prob), "unexpected no_speech_prob={prob}");
    }

    #[test]
    fn pcm_sample_count_bounds_match_whisper_c_int_limit() {
        assert!(matches!(validate_pcm_sample_count(0), Err(LlmError::AudioDecode { .. })));
        assert!(validate_pcm_sample_count(1).is_ok());
        assert!(validate_pcm_sample_count(MAX_WHISPER_PCM_SAMPLES).is_ok());
        assert!(matches!(
            validate_pcm_sample_count(MAX_WHISPER_PCM_SAMPLES + 1),
            Err(LlmError::InvalidInput { .. })
        ));
        assert!(matches!(
            validate_pcm_sample_count(i32::MAX as usize),
            Err(LlmError::InvalidInput { .. })
        ));
        #[cfg(target_pointer_width = "64")]
        assert!(matches!(
            validate_pcm_sample_count((i32::MAX as usize) + 1),
            Err(LlmError::InvalidInput { .. })
        ));
    }

    #[test]
    fn global_gpu_index_maps_backend_local_ordinals_past_preceding_backends() {
        let mixed = ["CUDA", "CUDA", "Vulkan", "Vulkan"];
        assert_eq!(resolve_global_gpu_index(mixed, "Vulkan", 0), Ok(2));
        assert_eq!(resolve_global_gpu_index(mixed, "Vulkan", 1), Ok(3));
        assert!(resolve_global_gpu_index(mixed, "Vulkan", 2).is_err());
        assert!(resolve_global_gpu_index(mixed, "Metal", 0).is_err());

        let apple = ["Metal"];
        assert_eq!(resolve_global_gpu_index(apple, "Metal", 0), Ok(0));
        assert!(resolve_global_gpu_index(apple, "Metal", 1).is_err());
        assert!(resolve_global_gpu_index(apple, "Metal", -1).is_err());
    }

    #[test]
    fn vulkan_init_failure_does_not_disable_metal_backend_resolution() {
        let probe = GpuProbeResult {
            gpu_backends: vec!["Metal".to_owned()],
            vulkan_init_error: Some("Vulkan backend initialization failed".to_owned()),
        };
        assert_eq!(resolve_backend_gpu_index(&probe, "Metal", 0), Ok(0));
        assert!(resolve_backend_gpu_index(&probe, "Vulkan", 0).is_err());
    }

    #[test]
    fn vulkan_device_index_rejects_ordinals_beyond_ggml_max_devices() {
        let probe = GpuProbeResult {
            gpu_backends: vec!["Vulkan".to_owned(); GGML_VK_MAX_DEVICES + 4],
            vulkan_init_error: None,
        };
        assert_eq!(
            resolve_backend_gpu_index(&probe, "Vulkan", (GGML_VK_MAX_DEVICES - 1) as i32),
            Ok((GGML_VK_MAX_DEVICES - 1) as i32)
        );
        assert!(resolve_backend_gpu_index(&probe, "Vulkan", GGML_VK_MAX_DEVICES as i32).is_err());
        assert!(resolve_backend_gpu_index(&probe, "Vulkan", (GGML_VK_MAX_DEVICES + 1) as i32).is_err());
    }

    #[test]
    fn vulkan_numeric_env_validator_rejects_malformed_and_zero_values() {
        assert!(validate_vulkan_u32_nonzero_env_value(VULKAN_PERF_FREQ_ENV, None).is_ok());
        assert!(validate_vulkan_u32_nonzero_env_value(VULKAN_PERF_FREQ_ENV, Some(OsStr::new("1"))).is_ok());
        assert!(
            validate_vulkan_u32_nonzero_env_value(VULKAN_PERF_FREQ_ENV, Some(OsStr::new("\t 100 \n")))
                .is_ok()
        );
        for invalid in [
            "",
            "   ",
            "0",
            "-1",
            "+1",
            "4294967296",
            "invalid",
            "\u{00A0}100",
            "100\u{00A0}",
        ] {
            assert!(
                validate_vulkan_u32_nonzero_env_value(VULKAN_PERF_FREQ_ENV, Some(OsStr::new(invalid)))
                    .is_err(),
                "expected {VULKAN_PERF_FREQ_ENV}='{invalid}' to be rejected"
            );
        }

        for &name in VULKAN_U64_ENV_VARS {
            assert!(validate_vulkan_u64_env_value(name, None).is_ok());
            assert!(validate_vulkan_u64_env_value(name, Some(OsStr::new("1073741824"))).is_ok());
            assert!(validate_vulkan_u64_env_value(name, Some(OsStr::new("\t 4096 \r\n"))).is_ok());

            for invalid in [
                "",
                "   ",
                "0",
                "invalid",
                "-1",
                "+4096",
                "18446744073709551616",
                "1024mb",
                "\u{00A0}4096",
                "4096\u{00A0}",
            ] {
                assert!(
                    validate_vulkan_u64_env_value(name, Some(OsStr::new(invalid))).is_err(),
                    "expected Vulkan env validation to reject {name}='{invalid}'"
                );
            }
        }
    }

    #[test]
    fn from_file_handle_rejects_short_reads_zero_tensor_truncation_and_rewinds_on_fallback() {
        use std::fs::File;

        use nsh_llm_common::{AcceleratorConfig, AcceleratorPolicy, ExecutionProvider};

        use super::{
            RawWhisperContext, TranscribeOptions, WHISPER_SAMPLE_RATE, WhisperConfig, WhisperSession,
            install_logging_hooks_once, lock_ggml_log_write,
        };
        use crate::test_ggml_builder;

        install_logging_hooks_once();

        let full_model = test_ggml_builder::build_minimal_whisper_ggml(false);
        let full_len = full_model.len() as u64;
        let first_tensor_name = b"encoder.positional_embedding";
        let name_pos = full_model
            .windows(first_tensor_name.len())
            .position(|w| w == first_tensor_name)
            .expect("find first tensor name in minimal GGML model");
        // First tensor header is 12 bytes (n_dims, name_len, ttype) + 2*4 bytes dims = 20 bytes before name.
        let header_mel_vocab_end = name_pos - 20;

        let tmp = tempfile::tempdir().expect("create tempdir");
        let cpu_params = RawWhisperContext::default_params(false, false, None);

        // 1. Complete GGML file succeeds.
        let full_path = tmp.path().join("full.bin");
        std::fs::write(&full_path, &full_model).expect("write full GGML");
        {
            let mut file = File::open(&full_path).expect("open full GGML");
            let ctx = {
                let _write = lock_ggml_log_write();
                RawWhisperContext::from_file_handle(&mut file, full_len, cpu_params)
            }
            .expect("complete GGML file must load via from_file_handle");
            assert!(!ctx.is_multilingual());
        }

        // 2. Last tensor truncated by 1 byte and by 16 bytes must be rejected.
        for trim in [1usize, 16usize] {
            let trunc_path = tmp.path().join(format!("trunc_{trim}.bin"));
            std::fs::write(&trunc_path, &full_model[..full_model.len() - trim]).expect("write truncated");
            let mut file = File::open(&trunc_path).expect("open truncated");
            let res = {
                let _write = lock_ggml_log_write();
                RawWhisperContext::from_file_handle(&mut file, full_len, cpu_params)
            };
            let err = res
                .err()
                .unwrap_or_else(|| panic!("truncating {trim} byte(s) from last tensor must fail"));
            assert!(
                err.contains("incomplete") || err.contains("null"),
                "unexpected error for {trim}-byte truncation: {err}"
            );
        }

        // 3. Header + mel + vocab only (truncated right before first tensor -> n_loaded == 0)
        //    must be rejected rather than returning an empty whisper_context.
        let zero_tensor_path = tmp.path().join("zero_tensors.bin");
        std::fs::write(&zero_tensor_path, &full_model[..header_mel_vocab_end])
            .expect("write zero-tensor truncated GGML");
        {
            let mut file = File::open(&zero_tensor_path).expect("open zero-tensor GGML");
            let res = {
                let _write = lock_ggml_log_write();
                RawWhisperContext::from_file_handle(&mut file, full_len, cpu_params)
            };
            let err = res.err().expect("zero-tensor truncated GGML must fail");
            assert!(
                err.contains("incomplete"),
                "expected incomplete stream error for zero-tensor truncation, got: {err}"
            );
        }

        // 4. `WhisperSession::load_file` with Vulkan(device_id=99) + Fallback rewinds and falls back to CPU.
        let fallback_cfg = WhisperConfig {
            accelerator: AcceleratorConfig {
                provider: ExecutionProvider::Vulkan,
                policy: AcceleratorPolicy::Fallback,
                device_id: Some(99),
                num_threads: Some(1),
            },
            flash_attention: false,
        };
        let session = WhisperSession::load_file(&full_path, fallback_cfg)
            .expect("Vulkan(device_id=99) + Fallback should cleanly fall back to CPU");
        assert_eq!(session.active_provider(), ExecutionProvider::Cpu);
        let pcm = vec![0.0_f32; WHISPER_SAMPLE_RATE as usize];
        let res = session
            .transcribe_pcm_16k(&pcm, &TranscribeOptions::default())
            .expect("fallback CPU session should transcribe cleanly");
        assert_eq!(res.duration_ms, 1_000);
    }
}
