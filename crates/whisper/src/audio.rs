//! Offline audio decoding, validation, mono downmixing, and 16 kHz resampling for Whisper.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Cursor, ErrorKind, Read, Seek, SeekFrom};
use std::mem::size_of;
use std::path::Path;

use nsh_llm_common::{LlmError, open_local_file};
use rubato::audioadapter_buffers::direct::SequentialSliceOfVecs;
use rubato::{
    Async, Fft, FixedAsync, FixedSync, Resampler, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;

use crate::whisper::MAX_WHISPER_PCM_SAMPLES;

/// Target sample rate (16 kHz) required by Whisper models.
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;

const RESAMPLE_CHUNK_FRAMES: usize = 1_024;
const MAX_FFT_MIN_CHUNK: usize = 1_024;
const MAX_FFT_SIZE_OUT: usize = 16_384;

/// Audio input accepted by [`prepare_whisper_pcm`] and [`crate::WhisperSession::transcribe`].
#[derive(Clone, Copy, Debug)]
pub enum AudioInput<'a> {
    /// Local audio file on disk (`WAV`, `FLAC`, `OGG/Vorbis`).
    File(&'a Path),
    /// In-memory encoded audio container bytes (`WAV`, `FLAC`, `OGG/Vorbis`) with optional format hint.
    EncodedBytes {
        /// Encoded container bytes.
        bytes: &'a [u8],
        /// Optional format or extension hint (e.g. `"wav"`, `"flac"`, `"ogg"`).
        hint: Option<&'a str>,
    },
    /// Raw interleaved 32-bit floating-point PCM samples.
    PcmF32 {
        /// Interleaved PCM samples in `[-1.0, 1.0]`.
        samples: &'a [f32],
        /// Input sample rate in Hz.
        sample_rate: u32,
        /// Number of interleaved audio channels.
        channels: u16,
    },
}

struct DecodedPcm {
    samples: Vec<f32>,
    sample_rate: u32,
    channels: u16,
}

/// Decodes, validates, downmixes to mono, and resamples `input` to 16 kHz `f32` PCM.
pub fn prepare_whisper_pcm(input: AudioInput<'_>) -> Result<Vec<f32>, LlmError> {
    match input {
        AudioInput::PcmF32 {
            samples,
            sample_rate,
            channels,
        } => normalize_pcm(samples, sample_rate, channels),
        AudioInput::EncodedBytes { bytes, hint } => {
            let decoded = decode_encoded_bytes(bytes, hint)?;
            normalize_pcm(&decoded.samples, decoded.sample_rate, decoded.channels)
        },
        AudioInput::File(path) => {
            let hint = path.extension().and_then(|ext| ext.to_str());
            let decoded = decode_local_file(path, hint)?;
            normalize_pcm(&decoded.samples, decoded.sample_rate, decoded.channels)
        },
    }
}

/// Decodes, validates, downmixes to mono, and resamples an already-opened regular audio [`File`]
/// handle to 16 kHz `f32` PCM without re-opening any path from disk.
pub fn prepare_whisper_pcm_from_open_file(file: File, hint: Option<&str>) -> Result<Vec<f32>, LlmError> {
    let decoded = decode_open_file(file, hint)?;
    normalize_pcm(&decoded.samples, decoded.sample_rate, decoded.channels)
}

fn normalize_pcm(samples: &[f32], sample_rate: u32, channels: u16) -> Result<Vec<f32>, LlmError> {
    if sample_rate == 0 {
        return Err(LlmError::AudioDecode {
            message: "audio sample rate must be greater than zero".to_owned(),
        });
    }
    if channels == 0 {
        return Err(LlmError::AudioDecode {
            message: "audio channel count must be greater than zero".to_owned(),
        });
    }
    if samples.is_empty() {
        return Err(LlmError::AudioDecode {
            message: "audio input contains zero samples".to_owned(),
        });
    }
    let ch = usize::from(channels);
    if !samples.len().is_multiple_of(ch) {
        return Err(LlmError::AudioDecode {
            message: format!(
                "interleaved PCM sample count {} is not divisible by channel count {ch}",
                samples.len()
            ),
        });
    }
    let input_frames = samples.len() / ch;
    validate_projected_output_frames(input_frames, sample_rate)?;

    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(LlmError::AudioDecode {
            message: "audio PCM contains non-finite (NaN or Inf) samples".to_owned(),
        });
    }

    let mono = downmix_to_mono(samples, ch);
    if sample_rate == WHISPER_SAMPLE_RATE {
        return Ok(mono);
    }
    resample_mono_to_16k(mono, sample_rate)
}

fn validate_projected_output_frames(input_frames: usize, sample_rate: u32) -> Result<usize, LlmError> {
    let projected =
        (input_frames as u128 * u128::from(WHISPER_SAMPLE_RATE)).div_ceil(u128::from(sample_rate));
    let max_whisper = MAX_WHISPER_PCM_SAMPLES as u128;
    let max_alloc_samples = (isize::MAX as u128) / (size_of::<f32>() as u128);
    if projected > max_whisper || projected > max_alloc_samples {
        return Err(LlmError::InvalidInput {
            message: format!(
                "resampled 16 kHz PCM length ({projected} samples from {input_frames} frames at {sample_rate} Hz) exceeds maximum supported Whisper length ({MAX_WHISPER_PCM_SAMPLES})"
            ),
        });
    }
    Ok(projected as usize)
}

fn validate_resampler_buffer_budget(
    input_frames: usize,
    sample_rate: u32,
    resampler: &mut impl Resampler<f32>,
) -> Result<(), LlmError> {
    let projected =
        (input_frames as u128 * u128::from(WHISPER_SAMPLE_RATE)).div_ceil(u128::from(sample_rate));
    let overhead = (resampler.output_delay() as u128).saturating_add(resampler.output_frames_max() as u128);
    let needed = resampler.process_all_needed_output_len(input_frames) as u128;
    let max_whisper = MAX_WHISPER_PCM_SAMPLES as u128;
    let max_alloc_samples = (isize::MAX as u128) / (size_of::<f32>() as u128);
    if projected > max_whisper
        || projected.saturating_add(overhead) > max_alloc_samples
        || needed > max_alloc_samples
    {
        return Err(LlmError::InvalidInput {
            message: format!(
                "resampler output buffer ({projected} + {overhead} samples at {sample_rate} Hz -> 16000 Hz) exceeds supported limit"
            ),
        });
    }
    Ok(())
}

fn downmix_to_mono(samples: &[f32], channels: usize) -> Vec<f32> {
    if channels == 1 {
        return samples.to_vec();
    }
    let channel_divisor = channels as f64;
    samples
        .chunks_exact(channels)
        .map(|frame| (frame.iter().map(|&s| f64::from(s)).sum::<f64>() / channel_divisor) as f32)
        .collect()
}

fn resample_mono_to_16k(mono: Vec<f32>, sample_rate: u32) -> Result<Vec<f32>, LlmError> {
    let input_rate = sample_rate as usize;
    let output_rate = WHISPER_SAMPLE_RATE as usize;
    let input_frames = mono.len();
    let expected_output_frames = validate_projected_output_frames(input_frames, sample_rate)?;
    let input_channels = vec![mono];
    let adapter_in = SequentialSliceOfVecs::new(&input_channels, 1, input_frames).map_err(|err| {
        LlmError::AudioDecode {
            message: format!("failed to prepare resampling input buffer: {err}"),
        }
    })?;

    let common = gcd(input_rate, output_rate);
    let min_chunk_in = input_rate / common;
    let min_chunk_out = output_rate / common;
    let fft_chunks = (RESAMPLE_CHUNK_FRAMES / 4).div_ceil(min_chunk_in).max(1);
    let fft_size_out = fft_chunks.saturating_mul(min_chunk_out);

    let resampled =
        if min_chunk_in <= MAX_FFT_MIN_CHUNK && fft_size_out <= MAX_FFT_SIZE_OUT {
            let mut resampler =
                Fft::<f32>::new(input_rate, output_rate, RESAMPLE_CHUNK_FRAMES, 1, FixedSync::Input)
                    .map_err(|err| LlmError::AudioDecode {
                        message: format!(
                            "failed to construct FFT resampler ({sample_rate} Hz -> 16000 Hz): {err}"
                        ),
                    })?;
            validate_resampler_buffer_budget(input_frames, sample_rate, &mut resampler)?;
            resampler.process_all(&adapter_in, input_frames, None)
        } else {
            let ratio = f64::from(WHISPER_SAMPLE_RATE) / f64::from(sample_rate);
            let sinc_params = SincInterpolationParameters {
                sinc_len: 256,
                f_cutoff: None,
                oversampling_factor: 128,
                interpolation: SincInterpolationType::Cubic,
                window: WindowFunction::BlackmanHarris2,
            };
            let fixed_async = if input_rate < output_rate {
                FixedAsync::Output
            } else {
                FixedAsync::Input
            };
            let mut resampler =
                Async::<f32>::new_sinc(ratio, 1.0, &sinc_params, RESAMPLE_CHUNK_FRAMES, 1, fixed_async)
                    .map_err(|err| LlmError::AudioDecode {
                        message: format!(
                            "failed to construct sinc resampler ({sample_rate} Hz -> 16000 Hz): {err}"
                        ),
                    })?;
            validate_resampler_buffer_budget(input_frames, sample_rate, &mut resampler)?;
            resampler.process_all(&adapter_in, input_frames, None)
        }
        .map_err(|err| LlmError::AudioDecode {
            message: format!("audio resampling failed ({sample_rate} Hz -> 16000 Hz): {err}"),
        })?;

    let mut output = resampled.take_data();
    // Rubato's `process_all` computes output length using `f64` ratio multiplication + `ceil`,
    // which can overshoot exact rational products by 1 frame (e.g. `87 * (16000 / 92800) -> 16`
    // instead of `15`); trim to the exact integer frame ceiling.
    output.truncate(expected_output_frames);
    if output.is_empty() {
        return Err(LlmError::AudioDecode {
            message: "resampling produced zero output samples".to_owned(),
        });
    }
    if output.len() > MAX_WHISPER_PCM_SAMPLES {
        return Err(LlmError::InvalidInput {
            message: format!(
                "resampled 16 kHz PCM sample count {} exceeds maximum supported Whisper length ({MAX_WHISPER_PCM_SAMPLES})",
                output.len()
            ),
        });
    }
    if output.iter().any(|sample| !sample.is_finite()) {
        return Err(LlmError::AudioDecode {
            message: "resampling produced non-finite samples".to_owned(),
        });
    }
    Ok(output)
}

const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let rem = a % b;
        a = b;
        b = rem;
    }
    a
}

fn decode_local_file(path: &Path, hint: Option<&str>) -> Result<DecodedPcm, LlmError> {
    let file = open_local_file(path)?;
    decode_open_file(file, hint)
}

fn decode_open_file(mut file: File, hint: Option<&str>) -> Result<DecodedPcm, LlmError> {
    let meta = file.metadata()?;
    if meta.is_dir() {
        return Err(LlmError::Io(std::io::Error::from(ErrorKind::IsADirectory)));
    }
    if !meta.is_file() {
        return Err(LlmError::InvalidInput {
            message: "audio handle is not a regular file".to_owned(),
        });
    }
    if meta.len() == 0 {
        return Err(LlmError::AudioDecode {
            message: "audio file is empty".to_owned(),
        });
    }
    file.seek(SeekFrom::Start(0))?;

    let mut magic = [0u8; 12];
    let magic_len = read_prefix(&mut file, &mut magic)?;
    file.seek(SeekFrom::Start(0))?;

    let is_riff_wave = is_wav_magic(&magic[..magic_len]);
    let mut wav_unknown_data_size = false;
    let mut wav_fact_frames: Option<u64> = None;
    if is_riff_wave {
        let wav_info = inspect_wav_stream(&mut file)?;
        wav_unknown_data_size = wav_info.unknown_data_size;
        wav_fact_frames = wav_info.fact_frames;
        if let Some(layout) = wav_info.extensible_left_justified_pcm {
            let mut reader = BufReader::new(file);
            return decode_extensible_left_justified_pcm(&mut reader, layout);
        }
        file.seek(SeekFrom::Start(0))?;
    }

    let is_ogg = is_ogg_magic(&magic[..magic_len]);
    if is_ogg {
        validate_ogg_container(&mut BufReader::new(&mut file))?;
        file.seek(SeekFrom::Start(0))?;
        return decode_with_symphonia(Box::new(file), Some("ogg"), false, true, false, None);
    }

    let flac_audio_bytes = if !is_riff_wave {
        let len = inspect_flac_audio_byte_len(&mut file)?;
        file.seek(SeekFrom::Start(0))?;
        len
    } else {
        None
    };

    let try_hound = is_wav_hint(hint) || is_riff_wave;
    if try_hound {
        let mut fallback_file = file.try_clone()?;
        let reader = BufReader::new(file);
        match decode_wav_with_hound(reader) {
            Ok(decoded) => {
                validate_decoded_wav_fact_frames(&decoded, wav_fact_frames)?;
                return Ok(decoded);
            },
            Err(hound_err) => {
                fallback_file.seek(SeekFrom::Start(0))?;
                let decoded = decode_with_symphonia(
                    Box::new(fallback_file),
                    hint,
                    wav_unknown_data_size,
                    false,
                    is_riff_wave,
                    flac_audio_bytes,
                )
                .map_err(|symphonia_err| LlmError::AudioDecode {
                    message: format!(
                        "failed to decode audio file (WAV: {hound_err}; container: {symphonia_err})"
                    ),
                })?;
                validate_decoded_wav_fact_frames(&decoded, wav_fact_frames)?;
                return Ok(decoded);
            },
        }
    }

    decode_with_symphonia(
        Box::new(file),
        hint,
        wav_unknown_data_size,
        false,
        is_riff_wave,
        flac_audio_bytes,
    )
}

fn decode_encoded_bytes(bytes: &[u8], hint: Option<&str>) -> Result<DecodedPcm, LlmError> {
    if bytes.is_empty() {
        return Err(LlmError::AudioDecode {
            message: "encoded audio buffer is empty".to_owned(),
        });
    }

    let is_riff_wave = is_wav_magic(bytes);
    let mut wav_unknown_data_size = false;
    let mut wav_fact_frames: Option<u64> = None;
    if is_riff_wave {
        let mut cursor = Cursor::new(bytes);
        let wav_info = inspect_wav_stream(&mut cursor)?;
        wav_unknown_data_size = wav_info.unknown_data_size;
        wav_fact_frames = wav_info.fact_frames;
        if let Some(layout) = wav_info.extensible_left_justified_pcm {
            return decode_extensible_left_justified_pcm(&mut cursor, layout);
        }
    }

    let is_ogg = is_ogg_magic(bytes);
    if is_ogg {
        validate_ogg_container(&mut Cursor::new(bytes))?;
        return decode_with_symphonia(
            Box::new(Cursor::new(bytes.to_vec())),
            Some("ogg"),
            false,
            true,
            false,
            None,
        );
    }

    let flac_audio_bytes = if !is_riff_wave {
        inspect_flac_audio_byte_len(&mut Cursor::new(bytes))?
    } else {
        None
    };

    if is_wav_hint(hint) || is_riff_wave {
        match decode_wav_with_hound(Cursor::new(bytes)) {
            Ok(decoded) => {
                validate_decoded_wav_fact_frames(&decoded, wav_fact_frames)?;
                return Ok(decoded);
            },
            Err(hound_err) => {
                let decoded = decode_with_symphonia(
                    Box::new(Cursor::new(bytes.to_vec())),
                    hint,
                    wav_unknown_data_size,
                    false,
                    is_riff_wave,
                    flac_audio_bytes,
                )
                .map_err(|symphonia_err| LlmError::AudioDecode {
                    message: format!(
                        "failed to decode encoded audio (WAV: {hound_err}; container: {symphonia_err})"
                    ),
                })?;
                validate_decoded_wav_fact_frames(&decoded, wav_fact_frames)?;
                return Ok(decoded);
            },
        }
    }

    decode_with_symphonia(
        Box::new(Cursor::new(bytes.to_vec())),
        hint,
        wav_unknown_data_size,
        false,
        is_riff_wave,
        flac_audio_bytes,
    )
}

fn validate_decoded_wav_fact_frames(decoded: &DecodedPcm, fact_frames: Option<u64>) -> Result<(), LlmError> {
    if let Some(expected) = fact_frames {
        let actual_frames = (decoded.samples.len() / usize::from(decoded.channels)) as u64;
        if actual_frames != expected {
            return Err(LlmError::AudioDecode {
                message: format!(
                    "WAV fact chunk declares {expected} frames, but decoded {actual_frames} frames"
                ),
            });
        }
    }
    Ok(())
}

fn read_prefix<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<usize, std::io::Error> {
    let mut read_total = 0;
    while read_total < buf.len() {
        match reader.read(&mut buf[read_total..])? {
            0 => break,
            n => read_total += n,
        }
    }
    Ok(read_total)
}

struct WavInspection {
    extensible_left_justified_pcm: Option<ExtensiblePcmLayout>,
    unknown_data_size: bool,
    fact_frames: Option<u64>,
}

struct ExtensiblePcmLayout {
    channels: u16,
    sample_rate: u32,
    container_bits: u16,
    valid_bits: u16,
    data_offset: u64,
    data_size: u32,
    fact_frames: Option<u64>,
}

/// Validates uncompressed PCM/IEEE-float RIFF WAVE `block_align` and `data` chunk alignment before
/// Hound/Symphonia dispatch, and detects left-justified `WAVE_FORMAT_EXTENSIBLE` integer PCM
/// containers (`wValidBitsPerSample < wBitsPerSample`) that `hound` decodes from the low bits.
fn inspect_wav_stream<R: Read + Seek>(reader: &mut R) -> Result<WavInspection, LlmError> {
    const WAVE_FORMAT_PCM: u16 = 0x0001;
    const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
    const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
    const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];
    const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
        0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];

    let mut header = [0u8; 12];
    if read_prefix(reader, &mut header)? < 12 || !is_wav_magic(&header) {
        return Ok(WavInspection {
            extensible_left_justified_pcm: None,
            unknown_data_size: false,
            fact_frames: None,
        });
    }

    let total_len = reader.seek(SeekFrom::End(0))?;
    reader.seek(SeekFrom::Start(12))?;
    let riff_size = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    let container_end = if riff_size == u32::MAX {
        total_len
    } else {
        if riff_size < 4 {
            return Err(LlmError::AudioDecode {
                message: format!("invalid WAV RIFF chunk size {riff_size} (expected >= 4)"),
            });
        }
        let declared_end = 8u64 + u64::from(riff_size);
        if declared_end > total_len {
            return Err(LlmError::AudioDecode {
                message: format!(
                    "truncated WAV RIFF container: declared {declared_end} bytes, only {total_len} bytes available"
                ),
            });
        }
        if total_len > declared_end {
            return Err(LlmError::AudioDecode {
                message: format!(
                    "WAV stream contains {} unexpected trailing byte(s) past declared RIFF container boundary ({declared_end})",
                    total_len - declared_end
                ),
            });
        }
        declared_end
    };

    let mut saw_fmt = false;
    let mut pcm_frame_bytes: Option<u32> = None;
    let mut extensible_fmt: Option<(u16, u32, u16, u16)> = None;
    let mut fact_frames: Option<u64> = None;
    let mut data_chunk: Option<(u64, u32)> = None;
    let mut chunk_hdr = [0u8; 8];
    loop {
        let pos = reader.stream_position()?;
        if pos >= container_end {
            break;
        }
        if container_end - pos < 8 {
            return Err(LlmError::AudioDecode {
                message: "truncated WAV subchunk header inside RIFF container".to_owned(),
            });
        }
        let got = read_prefix(reader, &mut chunk_hdr)?;
        if got < 8 {
            return Err(LlmError::AudioDecode {
                message: "truncated WAV subchunk header".to_owned(),
            });
        }
        let id = &chunk_hdr[0..4];
        let size = u32::from_le_bytes([chunk_hdr[4], chunk_hdr[5], chunk_hdr[6], chunk_hdr[7]]);
        let payload_start = pos + 8;
        let is_streaming_data = id == b"data" && size == u32::MAX;
        let next_chunk_pos = if !is_streaming_data {
            let payload_end = payload_start + u64::from(size);
            if payload_end > container_end {
                return Err(LlmError::AudioDecode {
                    message: format!(
                        "WAV subchunk extends past declared RIFF container boundary ({payload_end} > {container_end})"
                    ),
                });
            }
            // Odd-sized final chunks in WAV files (e.g. packed 24-bit PCM) may end at
            // `container_end` without a trailing pad byte; only advance past the pad byte when
            // still within `container_end`.
            (payload_end + u64::from(size & 1)).min(container_end)
        } else {
            container_end
        };

        if id == b"fmt " {
            if saw_fmt {
                return Err(LlmError::AudioDecode {
                    message: "WAV RIFF container contains duplicate fmt chunks".to_owned(),
                });
            }
            if data_chunk.is_some() {
                return Err(LlmError::AudioDecode {
                    message: "WAV fmt chunk appears after data chunk".to_owned(),
                });
            }
            saw_fmt = true;
            let to_read = usize::try_from(size).unwrap_or(40).min(40);
            let mut fmt_buf = [0u8; 40];
            if read_prefix(reader, &mut fmt_buf[..to_read])? < 16 {
                return Err(LlmError::AudioDecode {
                    message: "truncated WAV fmt chunk".to_owned(),
                });
            }
            let format_tag = u16::from_le_bytes([fmt_buf[0], fmt_buf[1]]);
            let channels = u16::from_le_bytes([fmt_buf[2], fmt_buf[3]]);
            let sample_rate = u32::from_le_bytes([fmt_buf[4], fmt_buf[5], fmt_buf[6], fmt_buf[7]]);
            let block_align = u16::from_le_bytes([fmt_buf[12], fmt_buf[13]]);
            let bits_per_sample = u16::from_le_bytes([fmt_buf[14], fmt_buf[15]]);
            let (is_uncompressed, is_extensible_pcm) = match format_tag {
                WAVE_FORMAT_PCM | WAVE_FORMAT_IEEE_FLOAT => (true, false),
                WAVE_FORMAT_EXTENSIBLE if to_read >= 40 => {
                    let sub = &fmt_buf[24..40];
                    if sub == KSDATAFORMAT_SUBTYPE_PCM {
                        (true, true)
                    } else if sub == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
                        (true, false)
                    } else {
                        (false, false)
                    }
                },
                _ => (false, false),
            };
            if is_uncompressed {
                if channels == 0 || bits_per_sample == 0 || bits_per_sample > 64 {
                    return Err(LlmError::AudioDecode {
                        message: format!(
                            "invalid uncompressed WAV format (channels={channels}, bits_per_sample={bits_per_sample})"
                        ),
                    });
                }
                let bytes_per_sample = u32::from(bits_per_sample.div_ceil(8));
                let expected_frame_bytes = u32::from(channels) * bytes_per_sample;
                if u32::from(block_align) != expected_frame_bytes {
                    return Err(LlmError::AudioDecode {
                        message: format!(
                            "WAV block_align {block_align} does not match expected frame size {expected_frame_bytes} ({channels} ch * {bits_per_sample} bits)"
                        ),
                    });
                }
                pcm_frame_bytes = Some(expected_frame_bytes);

                if is_extensible_pcm {
                    let raw_valid_bits = u16::from_le_bytes([fmt_buf[18], fmt_buf[19]]);
                    if raw_valid_bits > bits_per_sample {
                        return Err(LlmError::AudioDecode {
                            message: format!(
                                "WAV valid_bits_per_sample {raw_valid_bits} exceeds container bits_per_sample {bits_per_sample}"
                            ),
                        });
                    }
                    if raw_valid_bits > 0 && raw_valid_bits < bits_per_sample {
                        extensible_fmt = Some((channels, sample_rate, bits_per_sample, raw_valid_bits));
                    }
                }
            }
            reader.seek(SeekFrom::Start(next_chunk_pos))?;
        } else if id == b"fact" {
            if fact_frames.is_some() {
                return Err(LlmError::AudioDecode {
                    message: "WAV RIFF container contains duplicate fact chunks".to_owned(),
                });
            }
            if size < 4 {
                return Err(LlmError::AudioDecode {
                    message: format!("invalid WAV fact chunk size {size} (expected >= 4 bytes)"),
                });
            }
            let mut fact_buf = [0u8; 4];
            let n = read_prefix(reader, &mut fact_buf)?;
            if n < 4 {
                return Err(LlmError::AudioDecode {
                    message: format!("truncated WAV fact chunk: expected 4 bytes, got {n}"),
                });
            }
            fact_frames = Some(u64::from(u32::from_le_bytes(fact_buf)));
            reader.seek(SeekFrom::Start(next_chunk_pos))?;
        } else if id == b"data" {
            if !saw_fmt {
                return Err(LlmError::AudioDecode {
                    message: "WAV data chunk appears before fmt chunk".to_owned(),
                });
            }
            if data_chunk.is_some() {
                return Err(LlmError::AudioDecode {
                    message: "WAV RIFF container contains duplicate data chunks".to_owned(),
                });
            }
            data_chunk = Some((payload_start, size));
            if size == u32::MAX {
                break;
            }
            reader.seek(SeekFrom::Start(next_chunk_pos))?;
        } else {
            reader.seek(SeekFrom::Start(next_chunk_pos))?;
        }
    }

    if data_chunk.is_none() {
        return Err(LlmError::AudioDecode {
            message: "WAV RIFF container is missing a data chunk within declared bounds".to_owned(),
        });
    }

    if let (Some(frame_bytes), Some((data_offset, size))) = (pcm_frame_bytes, data_chunk) {
        if size == u32::MAX {
            let actual_bytes = container_end.saturating_sub(data_offset);
            if actual_bytes == 0 {
                return Err(LlmError::AudioDecode {
                    message: "WAV stream contains zero samples".to_owned(),
                });
            }
            if !actual_bytes.is_multiple_of(u64::from(frame_bytes)) {
                return Err(LlmError::AudioDecode {
                    message: format!(
                        "unknown-length WAV data size {actual_bytes} is not divisible by frame size {frame_bytes}"
                    ),
                });
            }
            if let Some(expected) = fact_frames {
                let actual_frames = actual_bytes / u64::from(frame_bytes);
                if actual_frames != expected {
                    return Err(LlmError::AudioDecode {
                        message: format!(
                            "WAV fact chunk declares {expected} frames, but streaming data contains {actual_frames} frames"
                        ),
                    });
                }
            }
        } else {
            let available_bytes = container_end.saturating_sub(data_offset);
            if size != 0 && !size.is_multiple_of(frame_bytes) {
                return Err(LlmError::AudioDecode {
                    message: format!(
                        "WAV data chunk size {size} is not divisible by frame size {frame_bytes}"
                    ),
                });
            }
            if u64::from(size) > available_bytes {
                return Err(LlmError::AudioDecode {
                    message: format!(
                        "truncated WAV data chunk: declared {size} bytes, only {available_bytes} bytes available"
                    ),
                });
            }
            if let Some(expected) = fact_frames {
                let declared_frames = u64::from(size) / u64::from(frame_bytes);
                if declared_frames != expected {
                    return Err(LlmError::AudioDecode {
                        message: format!(
                            "WAV fact chunk declares {expected} frames, but data chunk contains {declared_frames} frames"
                        ),
                    });
                }
            }
        }
    }

    let extensible_left_justified_pcm = match (extensible_fmt, data_chunk) {
        (Some((channels, sample_rate, container_bits, valid_bits)), Some((data_offset, data_size))) => {
            Some(ExtensiblePcmLayout {
                channels,
                sample_rate,
                container_bits,
                valid_bits,
                data_offset,
                data_size,
                fact_frames,
            })
        },
        _ => None,
    };

    let unknown_data_size = data_chunk.is_some_and(|(_, size)| size == u32::MAX);
    Ok(WavInspection {
        extensible_left_justified_pcm,
        unknown_data_size,
        fact_frames: pcm_frame_bytes.and(fact_frames),
    })
}

fn decode_extensible_left_justified_pcm<R: Read + Seek>(
    reader: &mut R,
    layout: ExtensiblePcmLayout,
) -> Result<DecodedPcm, LlmError> {
    if layout.sample_rate == 0 || layout.channels == 0 {
        return Err(LlmError::AudioDecode {
            message: format!(
                "invalid WAV header (sample_rate={}, channels={})",
                layout.sample_rate, layout.channels
            ),
        });
    }
    if !matches!(layout.container_bits, 16 | 24 | 32)
        || layout.valid_bits == 0
        || layout.valid_bits >= layout.container_bits
    {
        return Err(LlmError::AudioDecode {
            message: format!(
                "unsupported WAVE_FORMAT_EXTENSIBLE PCM bit layout (valid_bits={}, container_bits={})",
                layout.valid_bits, layout.container_bits
            ),
        });
    }
    if layout.data_size == 0 {
        return Err(LlmError::AudioDecode {
            message: "WAV stream contains zero samples".to_owned(),
        });
    }

    reader.seek(SeekFrom::Start(layout.data_offset))?;

    let container_bytes = usize::from(layout.container_bits / 8);
    let frame_bytes = usize::from(layout.channels) * container_bytes;
    let shift = layout.container_bits - layout.valid_bits;
    let scale = (1_u64 << (layout.valid_bits - 1)) as f32;

    let decode_sample = |buf: &[u8]| -> f32 {
        let raw = match container_bytes {
            2 => i32::from(i16::from_le_bytes([buf[0], buf[1]])),
            3 => {
                let packed = i32::from(buf[0]) | (i32::from(buf[1]) << 8) | (i32::from(buf[2]) << 16);
                (packed << 8) >> 8
            },
            4 => i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
            _ => unreachable!("validated container_bits in {{16, 24, 32}}"),
        };
        ((raw >> shift) as f32) / scale
    };

    let mut samples = Vec::new();
    let mut sample_buf = [0u8; 4];

    if layout.data_size == u32::MAX {
        let mut frame_buf = vec![0u8; frame_bytes];
        loop {
            let got = read_prefix(reader, &mut frame_buf)?;
            if got == 0 {
                break;
            }
            if got < frame_bytes {
                return Err(LlmError::AudioDecode {
                    message: format!("truncated WAV frame: expected {frame_bytes} bytes, got {got}"),
                });
            }
            for chunk in frame_buf.chunks_exact(container_bytes) {
                samples.push(decode_sample(chunk));
            }
        }
    } else {
        let total_bytes = usize::try_from(layout.data_size).map_err(|_| LlmError::AudioDecode {
            message: "WAV data chunk size exceeds addressable memory".to_owned(),
        })?;
        let total_frames = total_bytes / frame_bytes;
        validate_projected_output_frames(total_frames, layout.sample_rate)?;
        let total_samples = total_bytes / container_bytes;
        samples.reserve(total_samples.min(65_536));

        for sample_idx in 0..total_samples {
            if read_prefix(reader, &mut sample_buf[..container_bytes])? < container_bytes {
                return Err(LlmError::AudioDecode {
                    message: format!(
                        "truncated WAV stream: expected {total_samples} samples, decoded {sample_idx}"
                    ),
                });
            }
            samples.push(decode_sample(&sample_buf[..container_bytes]));
        }
    }

    if samples.is_empty() {
        return Err(LlmError::AudioDecode {
            message: "WAV stream contains zero samples".to_owned(),
        });
    }
    if let Some(expected) = layout.fact_frames {
        let decoded_frames = (samples.len() / usize::from(layout.channels)) as u64;
        if decoded_frames != expected {
            return Err(LlmError::AudioDecode {
                message: format!(
                    "WAV fact chunk declares {expected} frames, but decoded {decoded_frames} frames"
                ),
            });
        }
    }

    Ok(DecodedPcm {
        samples,
        sample_rate: layout.sample_rate,
        channels: layout.channels,
    })
}

fn is_wav_hint(hint: Option<&str>) -> bool {
    hint.is_some_and(|raw| {
        let normalized = raw.trim().trim_start_matches('.');
        normalized.eq_ignore_ascii_case("wav") || normalized.eq_ignore_ascii_case("wave")
    })
}

fn is_wav_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
}

fn decode_wav_with_hound<R: Read>(reader: R) -> Result<DecodedPcm, LlmError> {
    let mut wav = hound::WavReader::new(reader).map_err(|err| LlmError::AudioDecode {
        message: format!("invalid WAV stream: {err}"),
    })?;
    let spec = wav.spec();
    if spec.sample_rate == 0 || spec.channels == 0 {
        return Err(LlmError::AudioDecode {
            message: format!(
                "invalid WAV header (sample_rate={}, channels={})",
                spec.sample_rate, spec.channels
            ),
        });
    }

    let samples = match spec.sample_format {
        hound::SampleFormat::Float => {
            if spec.bits_per_sample != 32 {
                return Err(LlmError::AudioDecode {
                    message: format!("unsupported float WAV bit depth: {}", spec.bits_per_sample),
                });
            }
            wav.samples::<f32>()
                .collect::<Result<Vec<f32>, _>>()
                .map_err(|err| LlmError::AudioDecode {
                    message: format!("failed reading float WAV samples: {err}"),
                })?
        },
        hound::SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            if bits == 0 || bits > 32 {
                return Err(LlmError::AudioDecode {
                    message: format!("unsupported integer WAV bit depth: {bits}"),
                });
            }
            let scale = (1u64 << (bits - 1)) as f32;
            wav.samples::<i32>()
                .map(|sample| {
                    sample
                        .map(|val| (val as f32) / scale)
                        .map_err(|err| LlmError::AudioDecode {
                            message: format!("failed reading PCM WAV samples: {err}"),
                        })
                })
                .collect::<Result<Vec<f32>, _>>()?
        },
    };

    if samples.is_empty() {
        return Err(LlmError::AudioDecode {
            message: "WAV stream contains zero samples".to_owned(),
        });
    }

    Ok(DecodedPcm {
        samples,
        sample_rate: spec.sample_rate,
        channels: spec.channels,
    })
}

fn decode_with_symphonia(
    source: Box<dyn MediaSource>,
    hint: Option<&str>,
    wav_unknown_data_size: bool,
    ogg_validated: bool,
    wav_validated: bool,
    flac_expected_audio_bytes: Option<u64>,
) -> Result<DecodedPcm, LlmError> {
    let mss = MediaSourceStream::new(source, Default::default());
    let mut probe_hint = Hint::new();
    if let Some(ext) = hint
        .map(|raw| raw.trim().trim_start_matches('.'))
        .filter(|ext| !ext.is_empty())
    {
        probe_hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(&probe_hint, mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(|err| LlmError::AudioDecode {
            message: format!("unsupported or corrupt audio container: {err}"),
        })?;

    let format_name = format.format_info().short_name;
    let is_wave = format_name == "wave";
    let is_flac = format_name == "flac";
    let is_ogg = format_name == "ogg";
    if is_ogg && !ogg_validated {
        return Err(LlmError::AudioDecode {
            message: "OGG stream must begin with OggS capture pattern without leading garbage".to_owned(),
        });
    }
    if is_wave && !wav_validated {
        return Err(LlmError::AudioDecode {
            message: "WAV stream must begin with RIFF/WAVE header without leading garbage".to_owned(),
        });
    }
    if is_flac && flac_expected_audio_bytes.is_none() {
        return Err(LlmError::AudioDecode {
            message: "FLAC stream must begin with fLaC header without leading garbage".to_owned(),
        });
    }
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| LlmError::AudioDecode {
            message: "audio container has no audio track".to_owned(),
        })?;
    let mut track_id = track.id;
    let mut expected_frames = track.num_frames;
    let mut segment_start_ts = track.start_ts;
    let mut segment_delay = track.delay.unwrap_or(0);
    let mut segment_frames: u64 = 0;

    let codec_params = track
        .codec_params
        .as_ref()
        .and_then(|params| params.audio())
        .ok_or_else(|| LlmError::AudioDecode {
            message: "audio track is missing codec parameters".to_owned(),
        })?;

    let mut sample_rate = codec_params.sample_rate;
    let mut channels = codec_params
        .channels
        .as_ref()
        .and_then(|ch| u16::try_from(ch.count()).ok());

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(codec_params, &AudioDecoderOptions::default())
        .map_err(|err| LlmError::AudioDecode {
            message: format!("failed to initialize audio decoder: {err}"),
        })?;

    let mut samples = Vec::new();
    let mut scratch = Vec::new();
    let mut next_flac_pts = symphonia::core::units::Timestamp::ZERO;
    let mut flac_decoded_packet_bytes: u64 = 0;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(SymphoniaError::ResetRequired) => {
                if is_ogg
                    && let Some(expected) = expected_frames
                        .and_then(|n| ogg_min_expected_frames(n, segment_start_ts, segment_delay))
                    && segment_frames < expected
                {
                    return Err(LlmError::AudioDecode {
                        message: format!(
                            "incomplete OGG stream segment: expected {expected} frames, decoded {segment_frames}"
                        ),
                    });
                }
                let next_track =
                    format
                        .default_track(TrackType::Audio)
                        .ok_or_else(|| LlmError::AudioDecode {
                            message: "chained audio stream segment has no audio track".to_owned(),
                        })?;
                let next_codec_params = next_track
                    .codec_params
                    .as_ref()
                    .and_then(|params| params.audio())
                    .ok_or_else(|| LlmError::AudioDecode {
                        message: "chained audio stream segment is missing codec parameters".to_owned(),
                    })?;
                let next_rate = next_codec_params.sample_rate;
                let next_channels = next_codec_params
                    .channels
                    .as_ref()
                    .and_then(|ch| u16::try_from(ch.count()).ok());
                if let (Some(prev_rate), Some(new_rate)) = (sample_rate, next_rate)
                    && prev_rate != new_rate
                {
                    return Err(LlmError::AudioDecode {
                        message: format!(
                            "mid-stream sample rate change ({prev_rate} Hz -> {new_rate} Hz) is not supported"
                        ),
                    });
                }
                if let (Some(prev_ch), Some(new_ch)) = (channels, next_channels)
                    && prev_ch != new_ch
                {
                    return Err(LlmError::AudioDecode {
                        message: format!(
                            "mid-stream channel count change ({prev_ch} ch -> {new_ch} ch) is not supported"
                        ),
                    });
                }
                if sample_rate.is_none() {
                    sample_rate = next_rate;
                }
                if channels.is_none() {
                    channels = next_channels;
                }
                track_id = next_track.id;
                expected_frames = next_track.num_frames;
                segment_start_ts = next_track.start_ts;
                segment_delay = next_track.delay.unwrap_or(0);
                segment_frames = 0;
                decoder = symphonia::default::get_codecs()
                    .make_audio_decoder(next_codec_params, &AudioDecoderOptions::default())
                    .map_err(|err| LlmError::AudioDecode {
                        message: format!("failed to reinitialize audio decoder after stream reset: {err}"),
                    })?;
                continue;
            },
            Err(SymphoniaError::IoError(io_err))
                if io_err.kind() == ErrorKind::UnexpectedEof
                    && is_wave
                    && (expected_frames.is_none() || wav_unknown_data_size) =>
            {
                break;
            },
            Err(SymphoniaError::IoError(io_err)) if io_err.kind() == ErrorKind::UnexpectedEof => {
                return Err(LlmError::AudioDecode {
                    message: format!("unexpected end of audio stream before declared length: {io_err}"),
                });
            },
            Err(err) => {
                return Err(LlmError::AudioDecode {
                    message: format!("failed reading audio packet: {err}"),
                });
            },
        };

        if packet.track_id != track_id {
            continue;
        }

        if is_flac && packet.pts != next_flac_pts {
            return Err(LlmError::AudioDecode {
                message: format!(
                    "discontinuous FLAC stream: expected sample timestamp {}, got {}",
                    next_flac_pts.get(),
                    packet.pts.get()
                ),
            });
        }

        let decoded = decoder.decode(&packet).map_err(|err| LlmError::AudioDecode {
            message: format!("failed decoding audio packet: {err}"),
        })?;

        let spec = decoded.spec();
        let pkt_rate = spec.rate();
        let pkt_channels = u16::try_from(spec.channels().count()).map_err(|_| LlmError::AudioDecode {
            message: "audio channel count exceeds u16 range".to_owned(),
        })?;

        match (sample_rate, channels) {
            (Some(expected_rate), Some(expected_ch)) => {
                if pkt_rate != expected_rate || pkt_channels != expected_ch {
                    return Err(LlmError::AudioDecode {
                        message: format!(
                            "mid-stream audio format change ({expected_rate} Hz/{expected_ch} ch -> {pkt_rate} Hz/{pkt_channels} ch) is not supported"
                        ),
                    });
                }
            },
            _ => {
                sample_rate = Some(pkt_rate);
                channels = Some(pkt_channels);
            },
        }

        scratch.clear();
        decoded.copy_to_vec_interleaved(&mut scratch);
        let pkt_frames = (scratch.len() / usize::from(pkt_channels)) as u64;
        segment_frames = segment_frames.saturating_add(pkt_frames);
        if is_flac {
            // RFC 9639 §9.1: a valid FLAC frame ends with `0..=7` alignment bits followed by a
            // 2-byte CRC16 footer, so byte `len - 3` always holds subframe bits. Symphonia's
            // `FlacDecoder` does not inspect the CRC16 footer and accepts appended trailing bytes
            // whose CRC16 remainder stays 0 (e.g. `[0x00, 0x00]`); verify that trimming 3 bytes
            // causes subframe decoding to fail, proving zero trailing bytes exist past the CRC16.
            if packet.data.len() < 3 {
                return Err(LlmError::AudioDecode {
                    message: "truncated FLAC frame packet".to_owned(),
                });
            }
            let trimmed_pkt = symphonia::core::packet::PacketRef::new(
                track_id,
                packet.pts,
                packet.dur,
                &packet.data[..packet.data.len() - 3],
            );
            if decoder.decode_ref(&trimmed_pkt).is_ok() {
                return Err(LlmError::AudioDecode {
                    message: "FLAC frame contains unexpected trailing bytes after CRC16 footer".to_owned(),
                });
            }
            flac_decoded_packet_bytes = flac_decoded_packet_bytes.saturating_add(packet.data.len() as u64);
            next_flac_pts = next_flac_pts
                .checked_add(symphonia::core::units::Duration::from(pkt_frames))
                .ok_or_else(|| LlmError::AudioDecode {
                    message: "FLAC sample timestamp overflow".to_owned(),
                })?;
        }
        samples.extend_from_slice(&scratch);
    }

    let final_rate = sample_rate.ok_or_else(|| LlmError::AudioDecode {
        message: "audio stream sample rate could not be determined".to_owned(),
    })?;
    let final_channels = channels.ok_or_else(|| LlmError::AudioDecode {
        message: "audio stream channel count could not be determined".to_owned(),
    })?;
    if samples.is_empty() {
        return Err(LlmError::AudioDecode {
            message: "audio stream contains zero decoded samples".to_owned(),
        });
    }
    if (is_wave || is_flac || is_ogg)
        && let Some(expected) = expected_frames
    {
        let decoded_frames = (samples.len() / usize::from(final_channels)) as u64;
        if is_flac && decoded_frames != expected {
            return Err(LlmError::AudioDecode {
                message: format!(
                    "incomplete FLAC stream: expected {expected} frames, decoded {decoded_frames}"
                ),
            });
        }
        if is_wave && decoded_frames < expected {
            return Err(LlmError::AudioDecode {
                message: format!(
                    "truncated WAV stream: expected {expected} frames, decoded {decoded_frames}"
                ),
            });
        }
        if is_ogg
            && let Some(min_expected) = ogg_min_expected_frames(expected, segment_start_ts, segment_delay)
            && segment_frames < min_expected
        {
            return Err(LlmError::AudioDecode {
                message: format!(
                    "incomplete OGG stream: expected {min_expected} frames, decoded {segment_frames}"
                ),
            });
        }
    }

    if is_flac
        && let Some(expected_audio_bytes) = flac_expected_audio_bytes
        && flac_decoded_packet_bytes != expected_audio_bytes
    {
        return Err(LlmError::AudioDecode {
            message: format!(
                "corrupt or truncated FLAC frame stream: decoded {flac_decoded_packet_bytes} frame bytes out of {expected_audio_bytes}"
            ),
        });
    }

    Ok(DecodedPcm {
        samples,
        sample_rate: final_rate,
        channels: final_channels,
    })
}

/// Computes the minimum number of decoded frames expected for an OGG logical bitstream segment.
///
/// Symphonia computes `track.start_ts = G0 - delay` and `track.delay = Some(delay)` (with
/// `delay = 0` for Ogg/FLAC and `delay > 0` for Ogg/Vorbis initial overlap-add discard), so the
/// logical playback start granule `G0` is always `start_ts + delay` and the expected decoded
/// frame count is `expected_end_frames - G0`.
fn ogg_min_expected_frames(
    expected_end_frames: u64,
    start_ts: symphonia::core::units::Timestamp,
    delay: u32,
) -> Option<u64> {
    let logical_start = start_ts.get().checked_add(i64::from(delay))?;
    let start = u64::try_from(logical_start).ok()?;
    expected_end_frames.checked_sub(start)
}

fn is_ogg_magic(prefix: &[u8]) -> bool {
    prefix.len() >= 4 && &prefix[..4] == b"OggS"
}

const OGG_CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            crc = if (crc & 0x8000_0000) != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

fn ogg_crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        let idx = ((crc >> 24) as u8 ^ b) as usize;
        crc = (crc << 8) ^ OGG_CRC32_TABLE[idx];
    }
    crc
}

/// Validates RFC 3533 OGG page framing, CRC-32 checksums, BOS/EOS pairing, per-serial page
/// sequence continuity, and packet continuation flags so corrupt or dropped pages are never
/// silently skipped by `symphonia-format-ogg`.
fn validate_ogg_container<R: Read>(reader: &mut R) -> Result<(), LlmError> {
    struct StreamState {
        next_seq: u32,
        expect_continuation: bool,
    }

    let mut active: HashMap<u32, StreamState> = HashMap::new();
    let mut page_count: u64 = 0;
    let mut header = [0u8; 27];
    let mut lacing = [0u8; 255];
    let mut body = Vec::new();

    loop {
        let mut first = [0u8; 1];
        let got_byte = loop {
            match reader.read(&mut first) {
                Ok(0) => break false,
                Ok(_) => break true,
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) => return Err(LlmError::Io(err)),
            }
        };
        if !got_byte {
            break;
        }
        header[0] = first[0];
        reader
            .read_exact(&mut header[1..])
            .map_err(|err| LlmError::AudioDecode {
                message: format!("truncated OGG page header: {err}"),
            })?;

        if &header[0..4] != b"OggS" {
            return Err(LlmError::AudioDecode {
                message: "invalid OGG capture pattern (unexpected trailing or corrupt bytes)".to_owned(),
            });
        }
        if header[4] != 0 {
            return Err(LlmError::AudioDecode {
                message: format!("unsupported OGG page structure version {}", header[4]),
            });
        }
        let flags = header[5];
        if (flags & 0xf8) != 0 {
            return Err(LlmError::AudioDecode {
                message: format!("invalid OGG page header flags {flags:#04x}"),
            });
        }

        let is_continuation = (flags & 0x01) != 0;
        let is_bos = (flags & 0x02) != 0;
        let is_eos = (flags & 0x04) != 0;
        let serial = u32::from_le_bytes(header[14..18].try_into().unwrap());
        let seq = u32::from_le_bytes(header[18..22].try_into().unwrap());
        let expected_crc = u32::from_le_bytes(header[22..26].try_into().unwrap());
        let n_segments = usize::from(header[26]);

        let lacing_slice = &mut lacing[..n_segments];
        reader
            .read_exact(lacing_slice)
            .map_err(|err| LlmError::AudioDecode {
                message: format!("truncated OGG segment table: {err}"),
            })?;
        let body_len: usize = lacing_slice.iter().map(|&b| usize::from(b)).sum();
        body.resize(body_len, 0);
        reader
            .read_exact(&mut body)
            .map_err(|err| LlmError::AudioDecode {
                message: format!("truncated OGG page payload: {err}"),
            })?;

        let mut header_for_crc = header;
        header_for_crc[22..26].fill(0);
        let mut crc = ogg_crc32_update(0, &header_for_crc);
        crc = ogg_crc32_update(crc, lacing_slice);
        crc = ogg_crc32_update(crc, &body);
        if crc != expected_crc {
            return Err(LlmError::AudioDecode {
                message: format!(
                    "corrupt OGG page CRC mismatch (expected {expected_crc:#010x}, computed {crc:#010x})"
                ),
            });
        }

        let ends_incomplete = lacing_slice.last().copied() == Some(255);
        if is_bos {
            if seq != 0 || is_continuation || active.contains_key(&serial) {
                return Err(LlmError::AudioDecode {
                    message: format!("invalid OGG BOS page for serial {serial:#x} (seq={seq})"),
                });
            }
            if is_eos {
                if ends_incomplete {
                    return Err(LlmError::AudioDecode {
                        message: format!("truncated OGG packet on EOS page for serial {serial:#x}"),
                    });
                }
            } else {
                active.insert(
                    serial,
                    StreamState {
                        next_seq: 1,
                        expect_continuation: ends_incomplete,
                    },
                );
            }
        } else {
            let Some(state) = active.get_mut(&serial) else {
                return Err(LlmError::AudioDecode {
                    message: format!("unexpected OGG page without active BOS for serial {serial:#x}"),
                });
            };
            if seq != state.next_seq {
                return Err(LlmError::AudioDecode {
                    message: format!(
                        "discontinuous OGG page sequence for serial {serial:#x}: expected {}, got {seq}",
                        state.next_seq
                    ),
                });
            }
            if is_continuation != state.expect_continuation {
                return Err(LlmError::AudioDecode {
                    message: format!("inconsistent OGG packet continuation flag on page {seq}"),
                });
            }
            if is_eos {
                let final_incomplete = if n_segments > 0 {
                    ends_incomplete
                } else {
                    state.expect_continuation
                };
                if final_incomplete {
                    return Err(LlmError::AudioDecode {
                        message: format!("truncated OGG packet on EOS page for serial {serial:#x}"),
                    });
                }
                active.remove(&serial);
            } else {
                state.next_seq = seq.checked_add(1).ok_or_else(|| LlmError::AudioDecode {
                    message: "OGG page sequence number overflow".to_owned(),
                })?;
                // RFC 3533 §6: a 0-segment page has no lacing values and cannot terminate an
                // ongoing continued packet; preserve `expect_continuation` until a segment exists.
                if n_segments > 0 {
                    state.expect_continuation = ends_incomplete;
                }
            }
        }

        page_count += 1;
    }

    if page_count == 0 {
        return Err(LlmError::AudioDecode {
            message: "OGG stream contains no pages".to_owned(),
        });
    }
    if !active.is_empty() {
        return Err(LlmError::AudioDecode {
            message: "truncated OGG stream: missing EOS page".to_owned(),
        });
    }
    Ok(())
}

/// Validates a native FLAC metadata block chain (skipping optional leading ID3v2 tags) and returns
/// the exact byte length of the contiguous audio frame section from the end of the last metadata
/// block to EOF, or `Ok(None)` when the stream does not begin with a native FLAC header.
fn inspect_flac_audio_byte_len<R: Read + Seek>(reader: &mut R) -> Result<Option<u64>, LlmError> {
    let total_len = reader.seek(SeekFrom::End(0))?;
    reader.seek(SeekFrom::Start(0))?;

    loop {
        let pos = reader.stream_position()?;
        if total_len.saturating_sub(pos) < 4 {
            return Ok(None);
        }
        let mut magic = [0u8; 4];
        if read_prefix(reader, &mut magic)? < 4 {
            return Ok(None);
        }
        if &magic == b"fLaC" {
            break;
        }
        if &magic[0..3] == b"ID3" {
            if total_len.saturating_sub(pos) < 10 {
                return Ok(None);
            }
            let mut rest = [0u8; 6];
            if read_prefix(reader, &mut rest)? < 6 {
                return Ok(None);
            }
            let flags = rest[1];
            let size_bytes = &rest[2..6];
            if size_bytes.iter().any(|&b| (b & 0x80) != 0) {
                return Ok(None);
            }
            let tag_size = (u64::from(size_bytes[0]) << 21)
                | (u64::from(size_bytes[1]) << 14)
                | (u64::from(size_bytes[2]) << 7)
                | u64::from(size_bytes[3]);
            let footer_len = if (flags & 0x10) != 0 { 10u64 } else { 0u64 };
            let next_pos = pos
                .checked_add(10)
                .and_then(|v| v.checked_add(tag_size))
                .and_then(|v| v.checked_add(footer_len));
            match next_pos {
                Some(offset) if offset <= total_len => {
                    reader.seek(SeekFrom::Start(offset))?;
                },
                _ => return Ok(None),
            }
        } else {
            return Ok(None);
        }
    }

    let mut is_first = true;
    loop {
        let pos = reader.stream_position()?;
        if total_len.saturating_sub(pos) < 4 {
            return Err(LlmError::AudioDecode {
                message: "truncated FLAC metadata block header".to_owned(),
            });
        }
        let mut hdr = [0u8; 4];
        if read_prefix(reader, &mut hdr)? < 4 {
            return Err(LlmError::AudioDecode {
                message: "truncated FLAC metadata block header".to_owned(),
            });
        }
        let is_last = (hdr[0] & 0x80) != 0;
        let block_type = hdr[0] & 0x7F;
        let block_len = (u64::from(hdr[1]) << 16) | (u64::from(hdr[2]) << 8) | u64::from(hdr[3]);
        if block_type == 127 {
            return Err(LlmError::AudioDecode {
                message: "invalid FLAC metadata block type 127".to_owned(),
            });
        }
        if is_first && (block_type != 0 || block_len != 34) {
            return Err(LlmError::AudioDecode {
                message: format!("invalid initial FLAC metadata block (type={block_type}, len={block_len})"),
            });
        }
        is_first = false;
        let next_pos = pos + 4 + block_len;
        if next_pos > total_len {
            return Err(LlmError::AudioDecode {
                message: format!(
                    "truncated FLAC metadata block: declared end {next_pos} exceeds stream length {total_len}"
                ),
            });
        }
        reader.seek(SeekFrom::Start(next_pos))?;
        if is_last {
            return Ok(Some(total_len - next_pos));
        }
    }
}
