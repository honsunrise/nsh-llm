//! Real integration tests for `nsh-whisper` audio decoding/resampling and Whisper inference.

mod ggml_builder;

use std::f32::consts::TAU;
use std::io::Cursor;
use std::path::Path;

use ggml_builder::{
    WhisperGgmlTestSpec, build_custom_whisper_ggml, build_minimal_whisper_ggml,
    build_minimal_whisper_ggml_with_token_biases, build_minimal_whisper_ggml_with_vocab,
};
use hound::{SampleFormat, WavSpec, WavWriter};
use nsh_llm_common::{
    AcceleratorConfig, AcceleratorPolicy, ExecutionProvider, LlmError, MAX_INFERENCE_THREADS,
    compiled_whisper_eps,
};
use nsh_whisper::{
    AudioInput, TranscribeOptions, WHISPER_SAMPLE_RATE, WhisperConfig, WhisperSession, prepare_whisper_pcm,
};

fn encode_wav_i16(samples: &[i16], sample_rate: u32, channels: u16) -> Vec<u8> {
    let mut buf = Vec::new();
    let spec = WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::new(Cursor::new(&mut buf), spec).expect("create wav writer");
    for &sample in samples {
        writer.write_sample(sample).expect("write wav sample");
    }
    writer.finalize().expect("finalize wav writer");
    buf
}

fn encode_wav_f32(samples: &[f32], sample_rate: u32, channels: u16) -> Vec<u8> {
    let mut buf = Vec::new();
    let spec = WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::new(Cursor::new(&mut buf), spec).expect("create float wav writer");
    for &sample in samples {
        writer.write_sample(sample).expect("write float wav sample");
    }
    writer.finalize().expect("finalize float wav writer");
    buf
}

fn sine_wave_i16_stereo(sample_rate: u32, duration_secs: f32, freq_hz: f32, amp: f32) -> Vec<i16> {
    let total_frames = (sample_rate as f32 * duration_secs).round() as usize;
    let mut out = Vec::with_capacity(total_frames * 2);
    for idx in 0..total_frames {
        let t = idx as f32 / sample_rate as f32;
        let val = (TAU * freq_hz * t).sin() * amp;
        let q = (val * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16;
        out.push(q);
        out.push(q);
    }
    out
}

#[test]
fn prepare_whisper_pcm_passes_through_16k_mono_wav() {
    let frames = 16_000;
    let samples: Vec<f32> = (0..frames)
        .map(|i| 0.5 * (TAU * 440.0 * (i as f32 / 16_000.0)).sin())
        .collect();
    let wav_bytes = encode_wav_f32(&samples, WHISPER_SAMPLE_RATE, 1);

    let pcm = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &wav_bytes,
        hint: Some("wav"),
    })
    .expect("16k mono wav should decode without error");

    assert_eq!(pcm.len(), frames);
    for (actual, expected) in pcm.iter().zip(samples.iter()) {
        assert!((actual - expected).abs() < 1e-6);
    }
}

#[test]
fn prepare_whisper_pcm_downmixes_and_resamples_48k_stereo_wav_bytes_and_file() {
    let stereo_48k = sine_wave_i16_stereo(48_000, 1.0, 440.0, 0.5);
    let wav_bytes = encode_wav_i16(&stereo_48k, 48_000, 2);

    let pcm_from_bytes = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &wav_bytes,
        hint: None,
    })
    .expect("48k stereo wav bytes should resample cleanly");

    assert_eq!(pcm_from_bytes.len(), WHISPER_SAMPLE_RATE as usize);
    assert!(pcm_from_bytes.iter().all(|s| s.is_finite()));

    let peak = pcm_from_bytes
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    assert!(
        (0.4..=0.6).contains(&peak),
        "expected resampled 440 Hz peak near 0.5, got {peak}"
    );

    let mut temp_file = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .expect("create temp wav");
    std::io::Write::write_all(&mut temp_file, &wav_bytes).expect("write temp wav");

    let pcm_from_file =
        prepare_whisper_pcm(AudioInput::File(temp_file.path())).expect("48k stereo wav file should work");
    assert_eq!(pcm_from_bytes, pcm_from_file);
}

#[test]
fn prepare_whisper_pcm_handles_arbitrary_prime_rate_via_sinc_resampler() {
    let input_rate = 44_101_u32;
    let frames = 22_050;
    let samples: Vec<f32> = (0..frames)
        .map(|i| 0.25 * (TAU * 300.0 * (i as f32 / input_rate as f32)).sin())
        .collect();

    let pcm = prepare_whisper_pcm(AudioInput::PcmF32 {
        samples: &samples,
        sample_rate: input_rate,
        channels: 1,
    })
    .expect("sinc resampler should handle non-FFT prime ratio");

    let expected_approx = ((frames as f64) * (16_000.0 / f64::from(input_rate))).ceil() as usize;
    assert_eq!(pcm.len(), expected_approx);
    assert!(pcm.iter().all(|s| s.is_finite()));
}

#[test]
fn prepare_whisper_pcm_downmixes_multichannel_exactly() {
    let interleaved = [0.8_f32, -0.2, 0.5, 0.5, -0.4, 0.0];
    let mono = prepare_whisper_pcm(AudioInput::PcmF32 {
        samples: &interleaved,
        sample_rate: WHISPER_SAMPLE_RATE,
        channels: 2,
    })
    .expect("2ch 16k PCM should downmix");

    assert_eq!(mono.len(), 3);
    assert!((mono[0] - 0.3).abs() < 1e-6);
    assert!((mono[1] - 0.5).abs() < 1e-6);
    assert!((mono[2] - (-0.2)).abs() < 1e-6);

    // Extreme finite stereo values must not overflow f32 accumulation to Inf.
    let extreme_mono = prepare_whisper_pcm(AudioInput::PcmF32 {
        samples: &[f32::MAX, f32::MAX, f32::MIN, f32::MIN],
        sample_rate: WHISPER_SAMPLE_RATE,
        channels: 2,
    })
    .expect("extreme finite stereo PCM should downmix without overflow");
    assert_eq!(extreme_mono, vec![f32::MAX, f32::MIN]);
}

#[test]
fn prepare_whisper_pcm_rejects_invalid_and_corrupt_inputs() {
    let empty_err = prepare_whisper_pcm(AudioInput::PcmF32 {
        samples: &[],
        sample_rate: 16_000,
        channels: 1,
    })
    .unwrap_err();
    assert!(matches!(empty_err, LlmError::AudioDecode { .. }));

    let nan_err = prepare_whisper_pcm(AudioInput::PcmF32 {
        samples: &[0.0, f32::NAN],
        sample_rate: 16_000,
        channels: 1,
    })
    .unwrap_err();
    assert!(matches!(nan_err, LlmError::AudioDecode { .. }));

    let inf_err = prepare_whisper_pcm(AudioInput::PcmF32 {
        samples: &[f32::INFINITY, 0.0],
        sample_rate: 16_000,
        channels: 1,
    })
    .unwrap_err();
    assert!(matches!(inf_err, LlmError::AudioDecode { .. }));

    let odd_ch_err = prepare_whisper_pcm(AudioInput::PcmF32 {
        samples: &[0.1, 0.2, 0.3],
        sample_rate: 16_000,
        channels: 2,
    })
    .unwrap_err();
    assert!(matches!(odd_ch_err, LlmError::AudioDecode { .. }));

    let zero_rate_err = prepare_whisper_pcm(AudioInput::PcmF32 {
        samples: &[0.1],
        sample_rate: 0,
        channels: 1,
    })
    .unwrap_err();
    assert!(matches!(zero_rate_err, LlmError::AudioDecode { .. }));

    let zero_ch_err = prepare_whisper_pcm(AudioInput::PcmF32 {
        samples: &[0.1],
        sample_rate: 16_000,
        channels: 0,
    })
    .unwrap_err();
    assert!(matches!(zero_ch_err, LlmError::AudioDecode { .. }));

    let corrupt_bytes_err = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: b"RIFF\x10\x00\x00\x00WAVEfmt_corrupt",
        hint: Some("wav"),
    })
    .unwrap_err();
    assert!(matches!(corrupt_bytes_err, LlmError::AudioDecode { .. }));

    let empty_bytes_err = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &[],
        hint: None,
    })
    .unwrap_err();
    assert!(matches!(empty_bytes_err, LlmError::AudioDecode { .. }));

    let uri_err =
        prepare_whisper_pcm(AudioInput::File(Path::new("https://example.com/audio.wav"))).unwrap_err();
    assert!(matches!(uri_err, LlmError::OfflinePolicyViolation { .. }));
}

#[test]
fn prepare_whisper_pcm_rejects_truncated_wav_and_accepts_unknown_length_stream() {
    let frames = 16_000;
    let samples: Vec<i16> = (0..frames)
        .map(|i| {
            let t = i as f32 / WHISPER_SAMPLE_RATE as f32;
            ((TAU * 440.0 * t).sin() * 0.25 * 32_767.0).round() as i16
        })
        .collect();
    let full_wav = encode_wav_i16(&samples, WHISPER_SAMPLE_RATE, 1);

    // Complete WAV retains all 16,000 samples.
    let decoded_full = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &full_wav,
        hint: Some("wav"),
    })
    .expect("complete WAV should decode");
    assert_eq!(decoded_full.len(), frames);

    // Truncated WAVs keeping multiple complete Symphonia packets (and near-complete tails) must fail.
    for truncated_len in [12_000_usize, full_wav.len() - 10, full_wav.len() - 1] {
        let truncated = &full_wav[..truncated_len];

        for hint in [Some("wav"), None] {
            let err = prepare_whisper_pcm(AudioInput::EncodedBytes {
                bytes: truncated,
                hint,
            })
            .expect_err("truncated WAV bytes must return AudioDecode");
            assert!(
                matches!(err, LlmError::AudioDecode { .. }),
                "expected AudioDecode for len={truncated_len}, hint={hint:?}, got {err:?}"
            );
        }

        let mut temp_file = tempfile::Builder::new()
            .suffix(".wav")
            .tempfile()
            .expect("create temp truncated wav");
        std::io::Write::write_all(&mut temp_file, truncated).expect("write truncated wav");
        let file_err = prepare_whisper_pcm(AudioInput::File(temp_file.path()))
            .expect_err("truncated WAV file must return AudioDecode");
        assert!(
            matches!(file_err, LlmError::AudioDecode { .. }),
            "expected AudioDecode for truncated file len={truncated_len}, got {file_err:?}"
        );
    }

    // Valid unknown-length streaming WAV (RIFF len = u32::MAX, data len = u32::MAX) must decode cleanly.
    let mut streaming_wav = full_wav.clone();
    streaming_wav[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    let data_pos = streaming_wav
        .windows(4)
        .position(|w| w == b"data")
        .expect("find data chunk");
    streaming_wav[data_pos + 4..data_pos + 8].copy_from_slice(&u32::MAX.to_le_bytes());

    let decoded_stream = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &streaming_wav,
        hint: Some("wav"),
    })
    .expect("unknown-length streaming WAV should decode");
    assert!(!decoded_stream.is_empty());
    assert!(decoded_stream.iter().all(|s| s.is_finite()));

    // Known-length 16-bit stereo PCM WAV (`block_align = 4`):
    // 4 bytes (1 frame) and 8 bytes (2 frames) must succeed; 6 bytes (1.5 frames) must be rejected.
    let valid_1_frame = encode_wav_i16(&[100, -100], WHISPER_SAMPLE_RATE, 2);
    assert_eq!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &valid_1_frame,
            hint: Some("wav"),
        })
        .expect("4-byte 1-frame stereo WAV must decode")
        .len(),
        1
    );

    let valid_2_frames = encode_wav_i16(&[100, -100, 200, -200], WHISPER_SAMPLE_RATE, 2);
    assert_eq!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &valid_2_frames,
            hint: Some("wav"),
        })
        .expect("8-byte 2-frame stereo WAV must decode")
        .len(),
        2
    );

    let mut unaligned_6_bytes = valid_2_frames.clone();
    let stereo_data_pos = unaligned_6_bytes
        .windows(4)
        .position(|w| w == b"data")
        .expect("find stereo data chunk");
    unaligned_6_bytes.truncate(stereo_data_pos + 8 + 6);
    let riff_len = (unaligned_6_bytes.len() - 8) as u32;
    unaligned_6_bytes[4..8].copy_from_slice(&riff_len.to_le_bytes());
    unaligned_6_bytes[stereo_data_pos + 4..stereo_data_pos + 8].copy_from_slice(&6_u32.to_le_bytes());

    let unaligned_err = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &unaligned_6_bytes,
        hint: Some("wav"),
    })
    .expect_err("6-byte stereo 16-bit WAV with incomplete frame must be rejected");
    assert!(matches!(unaligned_err, LlmError::AudioDecode { .. }));

    let mut temp_unaligned = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .expect("create temp unaligned wav");
    std::io::Write::write_all(&mut temp_unaligned, &unaligned_6_bytes).expect("write unaligned wav");
    let unaligned_file_err = prepare_whisper_pcm(AudioInput::File(temp_unaligned.path()))
        .expect_err("unaligned WAV file must be rejected");
    assert!(matches!(unaligned_file_err, LlmError::AudioDecode { .. }));

    // Forged `block_align = 2` on a 16-bit stereo 6-byte WAV (true frame size = 4 bytes) must also fail.
    let mut forged_block_align = unaligned_6_bytes.clone();
    let fmt_pos = forged_block_align
        .windows(4)
        .position(|w| w == b"fmt ")
        .expect("find fmt chunk");
    forged_block_align[fmt_pos + 8 + 12..fmt_pos + 8 + 14].copy_from_slice(&2_u16.to_le_bytes());
    let forged_err = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &forged_block_align,
        hint: Some("wav"),
    })
    .expect_err("WAV with inconsistent block_align must be rejected");
    assert!(matches!(forged_err, LlmError::AudioDecode { .. }));

    // Unknown-length streaming WAV (`RIFF = u32::MAX`, `data = u32::MAX`):
    // 8 bytes (2 complete stereo frames) must decode; 6 bytes (1.5 frames) must be rejected.
    let mut streaming_2_frames = valid_2_frames.clone();
    streaming_2_frames[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    streaming_2_frames[stereo_data_pos + 4..stereo_data_pos + 8].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &streaming_2_frames,
            hint: Some("wav"),
        })
        .expect("complete 8-byte unknown-length stereo WAV must decode")
        .len(),
        2
    );

    let mut streaming_partial_6_bytes = streaming_2_frames.clone();
    streaming_partial_6_bytes.truncate(stereo_data_pos + 8 + 6);
    assert!(matches!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &streaming_partial_6_bytes,
            hint: Some("wav"),
        }),
        Err(LlmError::AudioDecode { .. })
    ));
    let mut temp_stream_partial = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .expect("create temp streaming partial wav");
    std::io::Write::write_all(&mut temp_stream_partial, &streaming_partial_6_bytes)
        .expect("write streaming partial wav");
    assert!(matches!(
        prepare_whisper_pcm(AudioInput::File(temp_stream_partial.path())),
        Err(LlmError::AudioDecode { .. })
    ));
}

#[test]
fn whisper_session_load_bytes_and_file_and_offline_policy() {
    let en_model = build_minimal_whisper_ggml(false);
    let session = WhisperSession::load_bytes(&en_model, WhisperConfig::default())
        .expect("minimal English GGML model should load from bytes");
    assert!(compiled_whisper_eps().contains(&session.active_provider()));
    assert!(!session.is_multilingual());

    let multi_model = build_minimal_whisper_ggml(true);
    let mut temp_model = tempfile::NamedTempFile::new().expect("create temp model file");
    std::io::Write::write_all(&mut temp_model, &multi_model).expect("write temp model file");

    let file_session = WhisperSession::load_file(temp_model.path(), WhisperConfig::default())
        .expect("minimal multilingual GGML model should load from file");
    assert!(compiled_whisper_eps().contains(&file_session.active_provider()));
    assert!(file_session.is_multilingual());

    let uri_err = WhisperSession::load_file("https://example.com/ggml.bin", WhisperConfig::default())
        .err()
        .expect("URI must be rejected");
    assert!(matches!(uri_err, LlmError::OfflinePolicyViolation { .. }));

    let empty_err = WhisperSession::load_bytes(&[], WhisperConfig::default())
        .err()
        .expect("empty model bytes must fail");
    assert!(matches!(empty_err, LlmError::ModelLoad { .. }));

    let corrupt_err = WhisperSession::load_bytes(b"not-a-ggml-model", WhisperConfig::default())
        .err()
        .expect("corrupt model bytes must fail");
    assert!(matches!(corrupt_err, LlmError::ModelLoad { .. }));

    // Truncated final weight tensor (by 1 byte, 4 bytes, or 16 bytes) must fail on both bytes and file.
    for cut in [1_usize, 4, 16] {
        let truncated = &en_model[..en_model.len() - cut];
        assert!(
            matches!(
                WhisperSession::load_bytes(truncated, WhisperConfig::default()),
                Err(LlmError::ModelLoad { .. })
            ),
            "expected ModelLoad for GGML truncated by {cut} byte(s)"
        );

        let mut temp_trunc = tempfile::NamedTempFile::new().expect("create temp truncated model");
        std::io::Write::write_all(&mut temp_trunc, truncated).expect("write truncated model");
        assert!(
            matches!(
                WhisperSession::load_file(temp_trunc.path(), WhisperConfig::default()),
                Err(LlmError::ModelLoad { .. })
            ),
            "expected ModelLoad for GGML file truncated by {cut} byte(s)"
        );
    }

    // Corrupting a tensor name inside an otherwise valid GGML model must fail cleanly before native alloc.
    let needle = b"decoder.blocks.0.cross_attn.out.bias";
    let pos = en_model
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("locate final tensor name in minimal GGML");
    let mut bad_name = en_model.clone();
    bad_name[pos] = b'X';
    assert!(matches!(
        WhisperSession::load_bytes(&bad_name, WhisperConfig::default()),
        Err(LlmError::ModelLoad { .. })
    ));

    // Dropping the entire final tensor (clean EOF before all tensors are present) must also fail.
    let missing_last_tensor = &en_model[..pos - 16];
    assert!(matches!(
        WhisperSession::load_bytes(missing_last_tensor, WhisperConfig::default()),
        Err(LlmError::ModelLoad { .. })
    ));
}

#[test]
fn whisper_session_transcribe_wav_and_options() {
    let model = build_minimal_whisper_ggml(true);
    let session = WhisperSession::load_bytes(&model, WhisperConfig::default()).expect("load GGML model");

    let stereo_48k = sine_wave_i16_stereo(48_000, 1.25, 440.0, 0.25);
    let wav_bytes = encode_wav_i16(&stereo_48k, 48_000, 2);

    let options = TranscribeOptions {
        language: Some("en".to_owned()),
        translate: false,
        threads: Some(2),
        temperature: 0.0,
        beam_size: None,
        best_of: Some(1),
        no_timestamps: false,
        suppress_blank: true,
        initial_prompt: Some("test prompt".to_owned()),
    };

    let result = session
        .transcribe(
            AudioInput::EncodedBytes {
                bytes: &wav_bytes,
                hint: Some("wav"),
            },
            &options,
        )
        .expect("transcribe 48k stereo wav");

    assert_eq!(result.duration_ms, 1_250);
    assert_eq!(result.active_provider, session.active_provider());
    assert!(compiled_whisper_eps().contains(&result.active_provider));
    assert_eq!(result.language.as_deref(), Some("en"));
    for seg in &result.segments {
        assert!(seg.start_ms >= 0);
        assert!(seg.start_ms <= seg.end_ms);
        assert!(seg.end_ms <= result.duration_ms as i64);
        assert!(seg.no_speech_prob.is_finite());
    }

    let beam_opts = TranscribeOptions {
        language: Some("auto".to_owned()),
        beam_size: Some(2),
        no_timestamps: true,
        ..TranscribeOptions::default()
    };
    let pcm_16k = vec![0.0_f32; 24_000];
    let beam_res = session
        .transcribe_pcm_16k(&pcm_16k, &beam_opts)
        .expect("beam search transcription on 16k pcm");
    assert_eq!(beam_res.duration_ms, 1_500);
    for seg in &beam_res.segments {
        assert!(seg.start_ms >= 0);
        assert!(seg.start_ms <= seg.end_ms);
        assert!(seg.end_ms <= beam_res.duration_ms as i64);
    }
}

#[test]
fn whisper_session_pads_short_audio_and_clamps_segment_timestamps() {
    let model = build_minimal_whisper_ggml(false);
    let session = WhisperSession::load_bytes(&model, WhisperConfig::default()).expect("load GGML model");

    // 250 ms at 16 kHz (< 16_000 samples).
    let short_pcm: Vec<f32> = (0..4_000)
        .map(|i| 0.2 * (TAU * 300.0 * (i as f32 / 16_000.0)).sin())
        .collect();

    let result = session
        .transcribe_pcm_16k(&short_pcm, &TranscribeOptions::default())
        .expect("short <1s audio should pad internally and succeed");

    assert_eq!(result.duration_ms, 250);
    for seg in &result.segments {
        assert!(seg.start_ms >= 0);
        assert!(seg.start_ms <= seg.end_ms);
        assert!(seg.end_ms <= 250, "segment end_ms {} exceeded true duration 250 ms", seg.end_ms);
    }
}

#[test]
fn whisper_session_validates_transcribe_options() {
    let model = build_minimal_whisper_ggml(false);
    let session = WhisperSession::load_bytes(&model, WhisperConfig::default()).expect("load GGML model");
    let pcm = vec![0.0_f32; 16_000];

    let bad_threads = TranscribeOptions {
        threads: Some(0),
        ..TranscribeOptions::default()
    };
    assert!(matches!(
        session.transcribe_pcm_16k(&pcm, &bad_threads),
        Err(LlmError::InvalidInput { .. })
    ));

    for excessive in [MAX_INFERENCE_THREADS + 1, i32::MAX as u32, u32::MAX] {
        let excessive_opts = TranscribeOptions {
            threads: Some(excessive),
            ..TranscribeOptions::default()
        };
        assert!(
            matches!(
                session.transcribe_pcm_16k(&pcm, &excessive_opts),
                Err(LlmError::InvalidInput { .. })
            ),
            "expected InvalidInput for excessive transcribe threads={excessive}"
        );

        let excessive_cfg = WhisperConfig {
            accelerator: AcceleratorConfig {
                num_threads: Some(excessive),
                ..AcceleratorConfig::default()
            },
            flash_attention: false,
        };
        assert!(
            matches!(
                WhisperSession::load_bytes(&model, excessive_cfg),
                Err(LlmError::InvalidInput { .. })
            ),
            "expected InvalidInput for excessive session num_threads={excessive}"
        );
    }

    let bad_lang = TranscribeOptions {
        language: Some("not_a_real_whisper_lang".to_owned()),
        ..TranscribeOptions::default()
    };
    assert!(matches!(
        session.transcribe_pcm_16k(&pcm, &bad_lang),
        Err(LlmError::InvalidInput { .. })
    ));

    let bad_temp = TranscribeOptions {
        temperature: -0.5,
        ..TranscribeOptions::default()
    };
    assert!(matches!(
        session.transcribe_pcm_16k(&pcm, &bad_temp),
        Err(LlmError::InvalidInput { .. })
    ));

    let bad_prompt = TranscribeOptions {
        initial_prompt: Some("bad\0prompt".to_owned()),
        ..TranscribeOptions::default()
    };
    assert!(matches!(
        session.transcribe_pcm_16k(&pcm, &bad_prompt),
        Err(LlmError::InvalidInput { .. })
    ));

    // Temperature upper bound (> 1.0) and non-finite temperatures must return InvalidInput.
    for invalid_temp in [1.01_f32, 1.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let opts = TranscribeOptions {
            temperature: invalid_temp,
            ..TranscribeOptions::default()
        };
        assert!(
            matches!(session.transcribe_pcm_16k(&pcm, &opts), Err(LlmError::InvalidInput { .. })),
            "temperature {invalid_temp} should be rejected with InvalidInput"
        );
    }

    // Valid temperatures at boundaries (0.0, 0.5, 1.0) must succeed cleanly.
    for valid_temp in [0.0_f32, 0.5, 1.0] {
        let opts = TranscribeOptions {
            temperature: valid_temp,
            threads: Some(1),
            ..TranscribeOptions::default()
        };
        let res = session
            .transcribe_pcm_16k(&pcm, &opts)
            .unwrap_or_else(|err| panic!("temperature {valid_temp} should succeed: {err:?}"));
        assert_eq!(res.duration_ms, 1_000);
    }

    // Decoder limits (WHISPER_MAX_DECODERS = 8): 0 and > 8 must return InvalidInput before state init.
    for bad_opts in [
        TranscribeOptions {
            beam_size: Some(0),
            ..TranscribeOptions::default()
        },
        TranscribeOptions {
            beam_size: Some(9),
            ..TranscribeOptions::default()
        },
        TranscribeOptions {
            best_of: Some(0),
            ..TranscribeOptions::default()
        },
        TranscribeOptions {
            best_of: Some(9),
            ..TranscribeOptions::default()
        },
    ] {
        assert!(
            matches!(session.transcribe_pcm_16k(&pcm, &bad_opts), Err(LlmError::InvalidInput { .. })),
            "options {bad_opts:?} should be rejected with InvalidInput"
        );
    }

    // Upper boundary (8) for both greedy best_of and beam_size must succeed.
    let greedy_max = session
        .transcribe_pcm_16k(
            &pcm,
            &TranscribeOptions {
                best_of: Some(8),
                threads: Some(1),
                ..TranscribeOptions::default()
            },
        )
        .expect("best_of=8 should succeed");
    assert_eq!(greedy_max.duration_ms, 1_000);

    let beam_max = session
        .transcribe_pcm_16k(
            &pcm,
            &TranscribeOptions {
                beam_size: Some(8),
                threads: Some(1),
                ..TranscribeOptions::default()
            },
        )
        .expect("beam_size=8 should succeed");
    assert_eq!(beam_max.duration_ms, 1_000);

    // Session remains healthy after invalid option rejections.
    let recovery = session
        .transcribe_pcm_16k(&pcm, &TranscribeOptions::default())
        .expect("session must still transcribe after invalid option rejections");
    assert_eq!(recovery.duration_ms, 1_000);
}

#[test]
fn whisper_session_repeated_fixed_language_and_initial_prompt_transcriptions() {
    let model = build_minimal_whisper_ggml(true);
    let session = WhisperSession::load_bytes(&model, WhisperConfig::default()).expect("load GGML model");
    let pcm = vec![0.0_f32; 16_000];

    for iter in 0..8 {
        let lang = match iter % 4 {
            0 => None,
            1 => Some("en".to_owned()),
            2 => Some("zh".to_owned()),
            _ => Some("fr".to_owned()),
        };
        let opts = TranscribeOptions {
            language: lang.clone(),
            threads: Some(1),
            beam_size: if iter % 2 == 0 { None } else { Some(2) },
            initial_prompt: Some(" hello world test ok ".to_owned()),
            ..TranscribeOptions::default()
        };
        let res = session
            .transcribe_pcm_16k(&pcm, &opts)
            .unwrap_or_else(|err| panic!("iteration {iter} (lang={lang:?}) failed: {err:?}"));
        assert_eq!(res.duration_ms, 1_000);
        if let Some(expected_lang) = lang {
            assert_eq!(res.language.as_deref(), Some(expected_lang.as_str()));
        }
    }
}

#[test]
fn whisper_session_validates_language_against_loaded_model_vocabulary() {
    let pcm = vec![0.0_f32; 16_000];

    // 1. 51,864-vocab English-only model: accepts "en"/auto, rejects "zh", recovers cleanly.
    let en_model = build_minimal_whisper_ggml_with_vocab(51_864);
    let en_session = WhisperSession::load_bytes(&en_model, WhisperConfig::default()).expect("load 51864");
    assert!(!en_session.is_multilingual());

    let en_ok = en_session
        .transcribe_pcm_16k(
            &pcm,
            &TranscribeOptions {
                language: Some("en".to_owned()),
                threads: Some(1),
                ..TranscribeOptions::default()
            },
        )
        .expect("en on English-only model must succeed");
    assert_eq!(en_ok.duration_ms, 1_000);

    let zh_on_en = en_session.transcribe_pcm_16k(
        &pcm,
        &TranscribeOptions {
            language: Some("zh".to_owned()),
            threads: Some(1),
            ..TranscribeOptions::default()
        },
    );
    assert!(
        matches!(zh_on_en, Err(LlmError::InvalidInput { .. })),
        "expected InvalidInput for zh on English-only model, got {zh_on_en:?}"
    );
    assert!(
        en_session
            .transcribe_pcm_16k(&pcm, &TranscribeOptions::default())
            .is_ok(),
        "English-only session must stay healthy after language rejection"
    );

    // 2. 51,865-vocab 99-language multilingual model (ids 0..=98): accepts "zh" and "su" (98),
    //    rejects "yue" (99, which collides with token_translate), recovers cleanly.
    let multi_99_model = build_minimal_whisper_ggml_with_vocab(51_865);
    let multi_99 = WhisperSession::load_bytes(&multi_99_model, WhisperConfig::default()).expect("load 51865");
    assert!(multi_99.is_multilingual());

    for valid_lang in ["zh", "su"] {
        let res = multi_99
            .transcribe_pcm_16k(
                &pcm,
                &TranscribeOptions {
                    language: Some(valid_lang.to_owned()),
                    threads: Some(1),
                    ..TranscribeOptions::default()
                },
            )
            .unwrap_or_else(|err| panic!("{valid_lang} on 51865 model should succeed: {err:?}"));
        assert_eq!(res.language.as_deref(), Some(valid_lang));
    }

    let yue_on_99 = multi_99.transcribe_pcm_16k(
        &pcm,
        &TranscribeOptions {
            language: Some("yue".to_owned()),
            threads: Some(1),
            ..TranscribeOptions::default()
        },
    );
    assert!(
        matches!(yue_on_99, Err(LlmError::InvalidInput { .. })),
        "expected InvalidInput for yue (id=99) on 51865 model, got {yue_on_99:?}"
    );
    assert!(
        multi_99
            .transcribe_pcm_16k(
                &pcm,
                &TranscribeOptions {
                    language: Some("zh".to_owned()),
                    threads: Some(1),
                    ..TranscribeOptions::default()
                },
            )
            .is_ok(),
        "51865 session must stay healthy after yue rejection"
    );

    // 3. 51,866-vocab 100-language multilingual model (ids 0..=99): accepts "yue" (99).
    let multi_100_model = build_minimal_whisper_ggml_with_vocab(51_866);
    let multi_100 =
        WhisperSession::load_bytes(&multi_100_model, WhisperConfig::default()).expect("load 51866");
    let yue_ok = multi_100
        .transcribe_pcm_16k(
            &pcm,
            &TranscribeOptions {
                language: Some("yue".to_owned()),
                threads: Some(1),
                ..TranscribeOptions::default()
            },
        )
        .expect("yue on 100-language 51866 model must succeed");
    assert_eq!(yue_ok.language.as_deref(), Some("yue"));
}

#[test]
fn whisper_session_enforces_strict_vs_fallback_accelerator_policy() {
    let model = build_minimal_whisper_ggml(false);

    for unsupported_ep in [
        ExecutionProvider::CoreMl,
        ExecutionProvider::DirectMl,
        ExecutionProvider::Nnapi,
    ] {
        let strict_cfg = WhisperConfig {
            accelerator: AcceleratorConfig {
                provider: unsupported_ep,
                policy: AcceleratorPolicy::Strict,
                device_id: None,
                num_threads: None,
            },
            flash_attention: false,
        };
        let strict_err = WhisperSession::load_bytes(&model, strict_cfg)
            .err()
            .expect("unsupported Whisper EP under Strict must fail");
        assert!(matches!(
            strict_err,
            LlmError::AcceleratorUnavailable { requested, .. } if requested == unsupported_ep
        ));

        let fallback_cfg = WhisperConfig {
            accelerator: AcceleratorConfig {
                provider: unsupported_ep,
                policy: AcceleratorPolicy::Fallback,
                device_id: None,
                num_threads: Some(2),
            },
            flash_attention: false,
        };
        let fallback_session = WhisperSession::load_bytes(&model, fallback_cfg)
            .expect("unsupported Whisper EP under Fallback should degrade to CPU");
        assert_eq!(fallback_session.active_provider(), ExecutionProvider::Cpu);
    }

    if !cfg!(target_vendor = "apple") {
        let metal_strict = WhisperConfig {
            accelerator: AcceleratorConfig {
                provider: ExecutionProvider::Metal,
                policy: AcceleratorPolicy::Strict,
                device_id: None,
                num_threads: None,
            },
            flash_attention: false,
        };
        assert!(matches!(
            WhisperSession::load_bytes(&model, metal_strict),
            Err(LlmError::AcceleratorUnavailable {
                requested: ExecutionProvider::Metal,
                ..
            })
        ));
    }

    // Negative device_id must be rejected as InvalidInput.
    let neg_dev = WhisperConfig {
        accelerator: AcceleratorConfig {
            provider: ExecutionProvider::Auto,
            policy: AcceleratorPolicy::Fallback,
            device_id: Some(-1),
            num_threads: None,
        },
        flash_attention: false,
    };
    assert!(matches!(
        WhisperSession::load_bytes(&model, neg_dev),
        Err(LlmError::InvalidInput { .. })
    ));

    // Vulkan with a non-existent device ordinal must fail under Strict and degrade cleanly to CPU under Fallback.
    let missing_vk_strict = WhisperConfig {
        accelerator: AcceleratorConfig {
            provider: ExecutionProvider::Vulkan,
            policy: AcceleratorPolicy::Strict,
            device_id: Some(99),
            num_threads: None,
        },
        flash_attention: false,
    };
    assert!(matches!(
        WhisperSession::load_bytes(&model, missing_vk_strict),
        Err(LlmError::AcceleratorUnavailable {
            requested: ExecutionProvider::Vulkan,
            ..
        })
    ));

    let missing_vk_fallback = WhisperConfig {
        accelerator: AcceleratorConfig {
            provider: ExecutionProvider::Vulkan,
            policy: AcceleratorPolicy::Fallback,
            device_id: Some(99),
            num_threads: Some(1),
        },
        flash_attention: false,
    };
    let vk_fallback_session = WhisperSession::load_bytes(&model, missing_vk_fallback)
        .expect("missing Vulkan device under Fallback should degrade to CPU");
    assert_eq!(vk_fallback_session.active_provider(), ExecutionProvider::Cpu);
    let res = vk_fallback_session
        .transcribe_pcm_16k(&vec![0.0_f32; 16_000], &TranscribeOptions::default())
        .expect("transcribe after Vulkan fallback");
    assert_eq!(res.active_provider, ExecutionProvider::Cpu);
}

#[test]
fn prepare_whisper_pcm_rejects_oversized_resampled_length_before_allocation() {
    // 2,160,000 samples at 16 Hz would resample to 2,160,000,000 samples (~8.05 GiB) at 16 kHz,
    // exceeding Whisper's `c_int` limit; this must fail with `InvalidInput` before resampling allocates.
    let samples = vec![0.0_f32; 2_160_000];
    let err = prepare_whisper_pcm(AudioInput::PcmF32 {
        samples: &samples,
        sample_rate: 16,
        channels: 1,
    })
    .expect_err("oversized projected 16 kHz PCM must return InvalidInput before allocation");
    assert!(matches!(err, LlmError::InvalidInput { .. }), "got {err:?}");

    let model = build_minimal_whisper_ggml(false);
    let session = WhisperSession::load_bytes(&model, WhisperConfig::default()).expect("load GGML model");
    let transcribe_err = session
        .transcribe(
            AudioInput::PcmF32 {
                samples: &samples,
                sample_rate: 16,
                channels: 1,
            },
            &TranscribeOptions::default(),
        )
        .expect_err("session.transcribe must propagate pre-resampler InvalidInput");
    assert!(matches!(transcribe_err, LlmError::InvalidInput { .. }));

    // Valid resampled audio still succeeds cleanly on the same session afterward.
    let valid_48k: Vec<f32> = sine_wave_i16_stereo(48_000, 0.5, 440.0, 0.25)
        .into_iter()
        .map(|s| f32::from(s) / 32_768.0)
        .collect();
    let ok = session
        .transcribe(
            AudioInput::PcmF32 {
                samples: &valid_48k,
                sample_rate: 48_000,
                channels: 2,
            },
            &TranscribeOptions::default(),
        )
        .expect("valid 48 kHz PCM transcription should succeed");
    assert_eq!(ok.duration_ms, 500);
}

#[test]
fn prepare_whisper_pcm_decodes_extensible_left_justified_pcm_accurately() {
    const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];

    // 16 kHz mono WAVE_FORMAT_EXTENSIBLE with 24 valid bits left-justified inside a 32-bit container.
    let raw_samples: [i32; 3] = [0x4000_0000_u32 as i32, 0xC000_0000_u32 as i32, 0];
    let data_bytes: Vec<u8> = raw_samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    let mut wav = Vec::new();
    let riff_size = 4u32 + (8 + 40) + (8 + data_bytes.len() as u32);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&40u32.to_le_bytes());
    wav.extend_from_slice(&0xFFFEu16.to_le_bytes()); // WAVE_FORMAT_EXTENSIBLE
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&WHISPER_SAMPLE_RATE.to_le_bytes());
    wav.extend_from_slice(&(WHISPER_SAMPLE_RATE * 4).to_le_bytes()); // byte rate
    wav.extend_from_slice(&4u16.to_le_bytes()); // block align
    wav.extend_from_slice(&32u16.to_le_bytes()); // container bits per sample
    wav.extend_from_slice(&22u16.to_le_bytes()); // cbSize
    wav.extend_from_slice(&24u16.to_le_bytes()); // wValidBitsPerSample
    wav.extend_from_slice(&4u32.to_le_bytes()); // channel mask (front center)
    wav.extend_from_slice(&KSDATAFORMAT_SUBTYPE_PCM);
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data_bytes.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data_bytes);

    let expected = [0.5_f32, -0.5_f32, 0.0_f32];
    for hint in [Some("wav"), None] {
        let pcm = prepare_whisper_pcm(AudioInput::EncodedBytes { bytes: &wav, hint })
            .expect("24-in-32 WAVE_FORMAT_EXTENSIBLE bytes should decode");
        assert_eq!(pcm.len(), expected.len());
        for (actual, exp) in pcm.iter().zip(expected) {
            assert!((actual - exp).abs() < 1e-6, "actual={actual}, expected={exp}");
        }
    }

    let mut temp_file = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .expect("create temp extensible wav");
    std::io::Write::write_all(&mut temp_file, &wav).expect("write extensible wav");
    let pcm_file =
        prepare_whisper_pcm(AudioInput::File(temp_file.path())).expect("24-in-32 WAV file should decode");
    assert_eq!(pcm_file.len(), expected.len());
    for (actual, exp) in pcm_file.iter().zip(expected) {
        assert!((actual - exp).abs() < 1e-6, "file actual={actual}, expected={exp}");
    }

    // Truncated 24-in-32 extensible WAV must still fail with AudioDecode.
    let truncated_err = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &wav[..wav.len() - 2],
        hint: Some("wav"),
    })
    .expect_err("truncated extensible WAV must fail");
    assert!(matches!(truncated_err, LlmError::AudioDecode { .. }));

    // Control: standard packed 24-bit PCM WAV must continue decoding accurately.
    let mut cursor = std::io::Cursor::new(Vec::new());
    let spec24 = hound::WavSpec {
        channels: 1,
        sample_rate: WHISPER_SAMPLE_RATE,
        bits_per_sample: 24,
        sample_format: hound::SampleFormat::Int,
    };
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec24).expect("create 24-bit wav");
        writer.write_sample(0x0040_0000_i32).expect("write +0.5");
        writer.write_sample(-0x0040_0000_i32).expect("write -0.5");
        writer.write_sample(0_i32).expect("write 0.0");
        writer.finalize().expect("finalize 24-bit wav");
    }
    let packed_pcm = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: cursor.get_ref(),
        hint: Some("wav"),
    })
    .expect("packed 24-bit PCM WAV should decode");
    assert_eq!(packed_pcm.len(), expected.len());
    for (actual, exp) in packed_pcm.iter().zip(expected) {
        assert!((actual - exp).abs() < 1e-6, "packed 24-bit actual={actual}, expected={exp}");
    }
}

#[test]
fn prepare_whisper_pcm_rejects_malformed_wav_block_align_before_hound() {
    // 16 kHz, 16-bit, 2-channel PCM WAV has true frame size = 4 bytes.
    // Setting blockAlign = 5 with dataSize = 20 previously slipped past Hound (`5 / 2 = 2`).
    let mut wav = encode_wav_i16(&[100, -100, 200, -200, 300, -300, 400, -400, 500, -500], 16_000, 2);
    let fmt_pos = wav.windows(4).position(|w| w == b"fmt ").expect("find fmt chunk");

    let mut malformed = wav.clone();
    malformed[fmt_pos + 8 + 8..fmt_pos + 8 + 12].copy_from_slice(&80_000_u32.to_le_bytes()); // byteRate
    malformed[fmt_pos + 8 + 12..fmt_pos + 8 + 14].copy_from_slice(&5_u16.to_le_bytes()); // blockAlign

    for hint in [Some("wav"), None] {
        let err = prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &malformed,
            hint,
        })
        .expect_err("WAV with blockAlign=5 for 2ch 16-bit PCM must be rejected");
        assert!(matches!(err, LlmError::AudioDecode { .. }), "got {err:?}");
    }

    let mut temp_file = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .expect("create temp malformed blockAlign wav");
    std::io::Write::write_all(&mut temp_file, &malformed).expect("write malformed blockAlign wav");
    let file_err = prepare_whisper_pcm(AudioInput::File(temp_file.path()))
        .expect_err("file WAV with blockAlign=5 must be rejected");
    assert!(matches!(file_err, LlmError::AudioDecode { .. }));

    // Control: valid blockAlign = 4 / byteRate = 64_000 on the same 20-byte payload succeeds (5 frames).
    wav[fmt_pos + 8 + 8..fmt_pos + 8 + 12].copy_from_slice(&64_000_u32.to_le_bytes());
    wav[fmt_pos + 8 + 12..fmt_pos + 8 + 14].copy_from_slice(&4_u16.to_le_bytes());
    let decoded = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &wav,
        hint: Some("wav"),
    })
    .expect("valid blockAlign=4 stereo 16-bit WAV should decode");
    assert_eq!(decoded.len(), 5);
}

#[test]
fn prepare_whisper_pcm_decodes_streaming_float32_wav_with_fact_chunk_and_rejects_truncated() {
    let expected_frames: usize = 16_000;
    let expected_samples: Vec<f32> = (0..expected_frames)
        .map(|idx| ((idx as f32) * 0.05).sin() * 0.5)
        .collect();

    // Streaming 16 kHz mono IEEE Float32 WAV: RIFF size = u32::MAX, data size = u32::MAX,
    // with a valid `fact` chunk declaring 16,000 frames.
    let mut wav = Vec::with_capacity(64 + expected_frames * 4);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&u32::MAX.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&3u16.to_le_bytes()); // WAVE_FORMAT_IEEE_FLOAT
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&WHISPER_SAMPLE_RATE.to_le_bytes());
    wav.extend_from_slice(&(WHISPER_SAMPLE_RATE * 4).to_le_bytes()); // byte rate
    wav.extend_from_slice(&4u16.to_le_bytes()); // block align
    wav.extend_from_slice(&32u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"fact");
    wav.extend_from_slice(&4u32.to_le_bytes());
    wav.extend_from_slice(&(expected_frames as u32).to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&u32::MAX.to_le_bytes());
    for &sample in &expected_samples {
        wav.extend_from_slice(&sample.to_le_bytes());
    }

    for hint in [Some("wav"), None] {
        let pcm = prepare_whisper_pcm(AudioInput::EncodedBytes { bytes: &wav, hint })
            .expect("streaming Float32 WAV with matching fact chunk should decode");
        assert_eq!(pcm.len(), expected_frames);
        for (idx, (&actual, &exp)) in pcm.iter().zip(&expected_samples).enumerate() {
            assert!((actual - exp).abs() < 1e-6, "mismatch at sample {idx}: {actual} vs {exp}");
        }
    }

    let mut temp_file = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .expect("create temp streaming float32 wav");
    std::io::Write::write_all(&mut temp_file, &wav).expect("write streaming float32 wav");
    let file_pcm = prepare_whisper_pcm(AudioInput::File(temp_file.path()))
        .expect("streaming Float32 WAV file with matching fact chunk should decode");
    assert_eq!(file_pcm.len(), expected_frames);
    assert!((file_pcm[0] - expected_samples[0]).abs() < 1e-6);
    assert!((file_pcm[expected_frames - 1] - expected_samples[expected_frames - 1]).abs() < 1e-6);

    // Deleting the final frame while retaining `fact = 16,000` must fail with AudioDecode.
    let truncated = &wav[..wav.len() - 4];
    let trunc_bytes_err = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: truncated,
        hint: Some("wav"),
    })
    .expect_err("streaming Float32 WAV missing last frame vs fact chunk must fail");
    assert!(matches!(trunc_bytes_err, LlmError::AudioDecode { .. }));

    let mut trunc_file = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .expect("create temp truncated streaming float32 wav");
    std::io::Write::write_all(&mut trunc_file, truncated).expect("write truncated streaming float32 wav");
    let trunc_file_err = prepare_whisper_pcm(AudioInput::File(trunc_file.path()))
        .expect_err("truncated streaming Float32 WAV file must fail");
    assert!(matches!(trunc_file_err, LlmError::AudioDecode { .. }));
}

#[test]
fn whisper_auto_language_respects_loaded_model_vocabulary() {
    const F16_FOUR_BITS: u16 = 0x4400;
    const F16_EIGHT_BITS: u16 = 0x4800;

    let pcm = vec![0.0_f32; 16_000];
    let zh_id = whisper_rs::get_lang_id("zh").expect("zh lang id") as usize;
    let yue_id = whisper_rs::get_lang_id("yue").expect("yue lang id") as usize;

    // 1. 51,864 English-only model: even when non-English token slots have the highest logit,
    // `None` and `"auto"` must resolve directly to `"en"`.
    let en_only_bytes = build_minimal_whisper_ggml_with_token_biases(
        51_864,
        &[(50_258 + zh_id, F16_EIGHT_BITS), (50_258 + 2, F16_FOUR_BITS)],
    );
    let en_only =
        WhisperSession::load_bytes(&en_only_bytes, WhisperConfig::default()).expect("load 51864 model");
    for lang in [None, Some("auto".to_owned())] {
        let res = en_only
            .transcribe_pcm_16k(
                &pcm,
                &TranscribeOptions {
                    language: lang.clone(),
                    ..TranscribeOptions::default()
                },
            )
            .expect("English-only auto-detect should succeed");
        assert_eq!(
            res.language.as_deref(),
            Some("en"),
            "English-only model must resolve {lang:?} to 'en'"
        );
    }

    // 2. 51,865 99-language multilingual model: token_sot = 50258, token_translate = 50358 == token_lang(99).
    // Biasing token 50358 highest and `zh` second-highest must pick `"zh"`, never `"yue"`.
    let m99_bytes = build_minimal_whisper_ggml_with_token_biases(
        51_865,
        &[(50_259 + yue_id, F16_EIGHT_BITS), (50_259 + zh_id, F16_FOUR_BITS)],
    );
    let m99 = WhisperSession::load_bytes(&m99_bytes, WhisperConfig::default()).expect("load 51865 model");
    for lang in [None, Some("auto".to_owned())] {
        let res = m99
            .transcribe_pcm_16k(
                &pcm,
                &TranscribeOptions {
                    language: lang.clone(),
                    ..TranscribeOptions::default()
                },
            )
            .expect("99-lang multilingual auto-detect should succeed");
        assert_eq!(
            res.language.as_deref(),
            Some("zh"),
            "99-lang model must exclude token_translate collision and select 'zh' for {lang:?}"
        );
    }

    // 3. 51,866 100-language multilingual model: token_lang(99) = 50358 < token_translate = 50359,
    // so biasing `"yue"` highest must detect `"yue"`.
    let m100_bytes = build_minimal_whisper_ggml_with_token_biases(
        51_866,
        &[(50_259 + yue_id, F16_EIGHT_BITS), (50_259 + zh_id, F16_FOUR_BITS)],
    );
    let m100 = WhisperSession::load_bytes(&m100_bytes, WhisperConfig::default()).expect("load 51866 model");
    for lang in [None, Some("auto".to_owned())] {
        let res = m100
            .transcribe_pcm_16k(
                &pcm,
                &TranscribeOptions {
                    language: lang.clone(),
                    ..TranscribeOptions::default()
                },
            )
            .expect("100-lang multilingual auto-detect should succeed");
        assert_eq!(
            res.language.as_deref(),
            Some("yue"),
            "100-lang model should detect 'yue' for {lang:?}"
        );
    }
}

#[test]
fn whisper_ggml_missing_space_child_probe() {
    if std::env::var_os("NSH_WHISPER_SPACE_PROBE").is_none() {
        return;
    }

    let missing_space = build_custom_whisper_ggml(&WhisperGgmlTestSpec {
        include_space_token: false,
        ..WhisperGgmlTestSpec::default()
    });
    let bytes_err = WhisperSession::load_bytes(&missing_space, WhisperConfig::default())
        .err()
        .expect("GGML model missing space token must fail load_bytes");
    assert!(matches!(bytes_err, LlmError::ModelLoad { .. }));
    assert_eq!(bytes_err.domain_code(), Some(nsh_llm_common::codes::ERR_LLM_MODEL_LOAD));

    let mut missing_file = tempfile::NamedTempFile::new().expect("create temp missing-space model");
    std::io::Write::write_all(&mut missing_file, &missing_space).expect("write missing-space model");
    let file_err = WhisperSession::load_file(missing_file.path(), WhisperConfig::default())
        .err()
        .expect("GGML model missing space token must fail load_file");
    assert!(matches!(file_err, LlmError::ModelLoad { .. }));
    assert_eq!(file_err.domain_code(), Some(nsh_llm_common::codes::ERR_LLM_MODEL_LOAD));

    // Control: model containing standalone ASCII space token loads and transcribes cleanly with default options.
    let valid_model = build_custom_whisper_ggml(&WhisperGgmlTestSpec::default());
    let pcm = vec![0.0_f32; 16_000];
    let bytes_session =
        WhisperSession::load_bytes(&valid_model, WhisperConfig::default()).expect("load valid bytes");
    let bytes_out = bytes_session
        .transcribe_pcm_16k(&pcm, &TranscribeOptions::default())
        .expect("transcribe valid bytes with default suppress_blank=true");
    assert_eq!(bytes_out.duration_ms, 1_000);

    let mut valid_file = tempfile::NamedTempFile::new().expect("create temp valid model");
    std::io::Write::write_all(&mut valid_file, &valid_model).expect("write valid model");
    let file_session =
        WhisperSession::load_file(valid_file.path(), WhisperConfig::default()).expect("load valid file");
    let file_out = file_session
        .transcribe_pcm_16k(&pcm, &TranscribeOptions::default())
        .expect("transcribe valid file with default suppress_blank=true");
    assert_eq!(file_out.duration_ms, 1_000);
}

#[test]
fn whisper_ggml_rejects_missing_space_token_in_isolated_subprocess() {
    let exe = std::env::current_exe().expect("current test executable");
    let output = std::process::Command::new(exe)
        .args(["--exact", "whisper_ggml_missing_space_child_probe", "--nocapture"])
        .env("NSH_WHISPER_SPACE_PROBE", "1")
        .output()
        .expect("spawn isolated whisper space-token probe subprocess");
    assert!(
        output.status.success(),
        "isolated space-token probe subprocess failed (status={:?}):\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn whisper_ggml_validates_mel_filterbank_dimensions() {
    let pcm = vec![0.0_f32; 16_000];

    // Mismatched filter_n_mel (40 vs n_mels=80) and invalid filter_n_fft (128 vs 201) must both fail
    // via load_bytes and load_file even when the filterbank payload length matches its own header.
    let bad_specs = [
        (
            "mismatched_n_mel",
            WhisperGgmlTestSpec {
                n_mels: 80,
                filter_n_mel: 40,
                filter_n_fft: 201,
                ..WhisperGgmlTestSpec::default()
            },
        ),
        (
            "wrong_n_fft",
            WhisperGgmlTestSpec {
                n_mels: 80,
                filter_n_mel: 80,
                filter_n_fft: 128,
                ..WhisperGgmlTestSpec::default()
            },
        ),
    ];

    for (label, spec) in bad_specs {
        let model = build_custom_whisper_ggml(&spec);
        let bytes_err = WhisperSession::load_bytes(&model, WhisperConfig::default())
            .err()
            .unwrap_or_else(|| panic!("{label} must fail load_bytes"));
        assert!(matches!(bytes_err, LlmError::ModelLoad { .. }), "{label}: {bytes_err:?}");

        let mut temp = tempfile::NamedTempFile::new().expect("create temp bad mel model");
        std::io::Write::write_all(&mut temp, &model).expect("write bad mel model");
        let file_err = WhisperSession::load_file(temp.path(), WhisperConfig::default())
            .err()
            .unwrap_or_else(|| panic!("{label} must fail load_file"));
        assert!(matches!(file_err, LlmError::ModelLoad { .. }), "{label}: {file_err:?}");
    }

    // Valid controls: both 80-mel and 128-mel models with filter_n_fft = 201 must load and transcribe.
    for n_mels in [80, 128] {
        let model = build_custom_whisper_ggml(&WhisperGgmlTestSpec {
            n_mels,
            filter_n_mel: n_mels,
            filter_n_fft: 201,
            ..WhisperGgmlTestSpec::default()
        });
        let session = WhisperSession::load_bytes(&model, WhisperConfig::default())
            .unwrap_or_else(|err| panic!("valid {n_mels}-mel model failed to load: {err:?}"));
        let out = session
            .transcribe_pcm_16k(&pcm, &TranscribeOptions::default())
            .unwrap_or_else(|err| panic!("valid {n_mels}-mel model failed to transcribe: {err:?}"));
        assert_eq!(out.duration_ms, 1_000);
    }
}

#[test]
fn whisper_ggml_rejects_mismatched_tensor_dtype_and_accepts_f16_f32_q8_0() {
    const GGML_TYPE_BF16: i32 = 30;
    const BF16_ONE_BITS: u16 = 0x3f80;
    let pcm = vec![0.0_f32; 16_000];

    // Global F16 model whose `decoder.token_embedding.weight` is encoded/declared as BF16 (same 2-byte
    // element width, incompatible encoding) must be rejected by both load_bytes and load_file.
    let bf16_in_f16 = build_custom_whisper_ggml(&WhisperGgmlTestSpec {
        ftype: 1,
        override_tensor_type: Some(("decoder.token_embedding.weight", GGML_TYPE_BF16, BF16_ONE_BITS)),
        ..WhisperGgmlTestSpec::default()
    });
    let bytes_err = WhisperSession::load_bytes(&bf16_in_f16, WhisperConfig::default())
        .err()
        .expect("BF16 tensor inside F16 Whisper model must fail load_bytes");
    assert!(matches!(bytes_err, LlmError::ModelLoad { .. }));

    let mut temp = tempfile::NamedTempFile::new().expect("create temp bf16-in-f16 model");
    std::io::Write::write_all(&mut temp, &bf16_in_f16).expect("write bf16-in-f16 model");
    let file_err = WhisperSession::load_file(temp.path(), WhisperConfig::default())
        .err()
        .expect("BF16 tensor inside F16 Whisper model must fail load_file");
    assert!(matches!(file_err, LlmError::ModelLoad { .. }));

    // Controls: valid F16 and Q8_0 quantized models load and transcribe cleanly.
    let valid_transcribe_cases = [
        (
            "f16",
            WhisperGgmlTestSpec {
                ftype: 1,
                ..WhisperGgmlTestSpec::default()
            },
        ),
        (
            "q8_0",
            WhisperGgmlTestSpec {
                ftype: 7,
                n_state: 32,
                ..WhisperGgmlTestSpec::default()
            },
        ),
    ];
    for (label, spec) in valid_transcribe_cases {
        let model = build_custom_whisper_ggml(&spec);
        let session = WhisperSession::load_bytes(&model, WhisperConfig::default())
            .unwrap_or_else(|err| panic!("valid {label} model failed to load: {err:?}"));
        let out = session
            .transcribe_pcm_16k(&pcm, &TranscribeOptions::default())
            .unwrap_or_else(|err| panic!("valid {label} model failed to transcribe: {err:?}"));
        assert_eq!(out.duration_ms, 1_000);
    }
}

#[test]
fn whisper_ggml_all_f32_child_probe() {
    if std::env::var_os("NSH_WHISPER_ALL_F32_PROBE").is_none() {
        return;
    }

    let all_f32 = build_custom_whisper_ggml(&WhisperGgmlTestSpec {
        ftype: 0,
        ..WhisperGgmlTestSpec::default()
    });
    let bytes_err = WhisperSession::load_bytes(&all_f32, WhisperConfig::default())
        .err()
        .expect("ALL_F32 (ftype=0) model must be rejected by load_bytes");
    assert!(matches!(bytes_err, LlmError::ModelLoad { .. }), "got {bytes_err:?}");
    assert_eq!(bytes_err.domain_code(), Some(nsh_llm_common::codes::ERR_LLM_MODEL_LOAD));

    let mut temp = tempfile::NamedTempFile::new().expect("create temp all-f32 model");
    std::io::Write::write_all(&mut temp, &all_f32).expect("write all-f32 model");
    let file_err = WhisperSession::load_file(temp.path(), WhisperConfig::default())
        .err()
        .expect("ALL_F32 (ftype=0) model must be rejected by load_file");
    assert!(matches!(file_err, LlmError::ModelLoad { .. }), "got {file_err:?}");
    assert_eq!(file_err.domain_code(), Some(nsh_llm_common::codes::ERR_LLM_MODEL_LOAD));
}

#[test]
fn whisper_ggml_rejects_all_f32_in_isolated_subprocess() {
    let exe = std::env::current_exe().expect("current test executable");
    let output = std::process::Command::new(exe)
        .args(["--exact", "whisper_ggml_all_f32_child_probe", "--nocapture"])
        .env("NSH_WHISPER_ALL_F32_PROBE", "1")
        .output()
        .expect("spawn isolated whisper ALL_F32 probe subprocess");
    assert!(
        output.status.success(),
        "isolated ALL_F32 probe subprocess failed (status={:?}):\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn prepare_whisper_pcm_extensible_streaming_validates_fact_frames_and_accepts_no_fact() {
    const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];

    let build_streaming_24_in_32 = |n_frames: usize, fact_frames: Option<u32>| -> Vec<u8> {
        let mut wav = Vec::with_capacity(96 + n_frames * 4);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&u32::MAX.to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&40u32.to_le_bytes());
        wav.extend_from_slice(&0xFFFEu16.to_le_bytes()); // WAVE_FORMAT_EXTENSIBLE
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&WHISPER_SAMPLE_RATE.to_le_bytes());
        wav.extend_from_slice(&(WHISPER_SAMPLE_RATE * 4).to_le_bytes()); // byte rate
        wav.extend_from_slice(&4u16.to_le_bytes()); // block align
        wav.extend_from_slice(&32u16.to_le_bytes()); // container bits
        wav.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        wav.extend_from_slice(&24u16.to_le_bytes()); // valid bits
        wav.extend_from_slice(&4u32.to_le_bytes()); // channel mask
        wav.extend_from_slice(&KSDATAFORMAT_SUBTYPE_PCM);
        if let Some(declared) = fact_frames {
            wav.extend_from_slice(b"fact");
            wav.extend_from_slice(&4u32.to_le_bytes());
            wav.extend_from_slice(&declared.to_le_bytes());
        }
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&u32::MAX.to_le_bytes());
        for idx in 0..n_frames {
            let sample: i32 = match idx % 3 {
                0 => 0x4000_0000_u32 as i32, // +0.5
                1 => 0xC000_0000_u32 as i32, // -0.5
                _ => 0,                      // 0.0
            };
            wav.extend_from_slice(&sample.to_le_bytes());
        }
        wav
    };

    let expected_frames = 16_000usize;
    let complete = build_streaming_24_in_32(expected_frames, Some(expected_frames as u32));

    // Complete streaming 24-in-32 WAV with matching `fact` succeeds via bytes and file.
    let pcm_bytes = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &complete,
        hint: Some("wav"),
    })
    .expect("complete streaming 24-in-32 WAV with fact should decode");
    assert_eq!(pcm_bytes.len(), expected_frames);
    assert!((pcm_bytes[0] - 0.5).abs() < 1e-6);
    assert!((pcm_bytes[1] + 0.5).abs() < 1e-6);
    assert!(pcm_bytes[2].abs() < 1e-6);

    let mut temp_complete = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .expect("create temp complete streaming extensible wav");
    std::io::Write::write_all(&mut temp_complete, &complete).expect("write complete wav");
    let pcm_file = prepare_whisper_pcm(AudioInput::File(temp_complete.path()))
        .expect("complete streaming 24-in-32 WAV file with fact should decode");
    assert_eq!(pcm_file.len(), expected_frames);

    // Deleting the last complete frame while retaining `fact = 16,000` must fail with AudioDecode.
    let truncated = &complete[..complete.len() - 4];
    let trunc_bytes_err = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: truncated,
        hint: Some("wav"),
    })
    .expect_err("streaming 24-in-32 WAV missing last complete frame vs fact must fail");
    assert!(matches!(trunc_bytes_err, LlmError::AudioDecode { .. }));

    let mut temp_trunc = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .expect("create temp truncated streaming extensible wav");
    std::io::Write::write_all(&mut temp_trunc, truncated).expect("write truncated wav");
    let trunc_file_err = prepare_whisper_pcm(AudioInput::File(temp_trunc.path()))
        .expect_err("truncated streaming 24-in-32 WAV file must fail");
    assert!(matches!(trunc_file_err, LlmError::AudioDecode { .. }));

    // Control: unknown-length 24-in-32 WAV without a `fact` chunk continues to decode cleanly.
    let no_fact = build_streaming_24_in_32(64, None);
    let no_fact_pcm = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &no_fact,
        hint: Some("wav"),
    })
    .expect("streaming 24-in-32 WAV without fact should decode");
    assert_eq!(no_fact_pcm.len(), 64);
    assert!((no_fact_pcm[0] - 0.5).abs() < 1e-6);
}

#[test]
fn whisper_ggml_rejects_unsupported_vocab_text_ctx_and_overflow_hparams() {
    let pcm = vec![0.0_f32; 16_000];

    let rejected_specs = [
        (
            "vocab_too_small_50361",
            WhisperGgmlTestSpec {
                n_vocab: 50_361,
                ..WhisperGgmlTestSpec::default()
            },
        ),
        (
            "vocab_below_min_51863",
            WhisperGgmlTestSpec {
                n_vocab: 51_863,
                ..WhisperGgmlTestSpec::default()
            },
        ),
        (
            "vocab_above_max_51867",
            WhisperGgmlTestSpec {
                n_vocab: 51_867,
                ..WhisperGgmlTestSpec::default()
            },
        ),
        (
            "text_ctx_too_small_2",
            WhisperGgmlTestSpec {
                n_text_ctx: 2,
                ..WhisperGgmlTestSpec::default()
            },
        ),
        (
            "text_ctx_below_min_15",
            WhisperGgmlTestSpec {
                n_text_ctx: 15,
                ..WhisperGgmlTestSpec::default()
            },
        ),
        (
            "file_vocab_exceeds_n_vocab",
            WhisperGgmlTestSpec {
                n_vocab: 51_864,
                file_vocab_override: Some(51_865),
                ..WhisperGgmlTestSpec::default()
            },
        ),
    ];

    for (label, spec) in rejected_specs {
        let model = build_custom_whisper_ggml(&spec);
        let bytes_err = WhisperSession::load_bytes(&model, WhisperConfig::default())
            .err()
            .unwrap_or_else(|| panic!("{label} must fail load_bytes"));
        assert!(matches!(bytes_err, LlmError::ModelLoad { .. }), "{label}: {bytes_err:?}");

        let mut temp = tempfile::NamedTempFile::new().expect("create temp invalid hparam model");
        std::io::Write::write_all(&mut temp, &model).expect("write invalid hparam model");
        let file_err = WhisperSession::load_file(temp.path(), WhisperConfig::default())
            .err()
            .unwrap_or_else(|| panic!("{label} must fail load_file"));
        assert!(matches!(file_err, LlmError::ModelLoad { .. }), "{label}: {file_err:?}");
    }

    // Header-only (48-byte) GGML buffers whose native `i32` state products overflow (`n_vocab * n_text_ctx`
    // and `n_audio_ctx * n_audio_state`) must be rejected specifically by the overflow guard before mel
    // filterbank or tensor shape checks.
    let overflow_headers = [
        ("n_vocab_times_n_text_ctx", [51_864_i32, 1_500, 4, 1, 1, 45_000, 4, 1, 1, 80, 1]),
        (
            "n_audio_ctx_times_n_audio_state",
            [51_864_i32, 1_000_000, 4_000, 1, 1, 16, 4_000, 1, 1, 80, 1],
        ),
        ("n_mels_times_n_fft", [51_864_i32, 1_500, 4, 1, 1, 16, 4, 1, 1, 10_684_000, 1]),
    ];
    for (label, hparams) in overflow_headers {
        let mut header_only = Vec::with_capacity(48);
        header_only.extend_from_slice(&0x6767_6d6c_u32.to_le_bytes());
        for val in hparams {
            header_only.extend_from_slice(&val.to_le_bytes());
        }
        match WhisperSession::load_bytes(&header_only, WhisperConfig::default()).err() {
            Some(LlmError::ModelLoad { message }) => assert!(
                message.to_ascii_lowercase().contains("overflow"),
                "{label}: expected overflow rejection, got '{message}'"
            ),
            other => panic!("{label}: expected ModelLoad overflow error from load_bytes, got {other:?}"),
        }
        let mut overflow_file = tempfile::NamedTempFile::new().expect("create temp overflow header");
        std::io::Write::write_all(&mut overflow_file, &header_only).expect("write overflow header");
        match WhisperSession::load_file(overflow_file.path(), WhisperConfig::default()).err() {
            Some(LlmError::ModelLoad { message }) => assert!(
                message.to_ascii_lowercase().contains("overflow"),
                "{label}: expected overflow rejection from load_file, got '{message}'"
            ),
            other => panic!("{label}: expected ModelLoad overflow error from load_file, got {other:?}"),
        }
    }

    // Controls: all three valid Whisper vocab sizes (`51_864`, `51_865`, `51_866`) with minimum
    // `n_text_ctx = 16` must load and transcribe cleanly.
    for n_vocab in [51_864, 51_865, 51_866] {
        let model = build_custom_whisper_ggml(&WhisperGgmlTestSpec {
            n_vocab,
            n_text_ctx: 16,
            ..WhisperGgmlTestSpec::default()
        });
        let session = WhisperSession::load_bytes(&model, WhisperConfig::default())
            .unwrap_or_else(|err| panic!("valid n_vocab={n_vocab} failed to load: {err:?}"));
        let out = session
            .transcribe_pcm_16k(&pcm, &TranscribeOptions::default())
            .unwrap_or_else(|err| panic!("valid n_vocab={n_vocab} failed to transcribe: {err:?}"));
        assert_eq!(out.duration_ms, 1_000);
    }
}

#[test]
fn whisper_fixed_language_and_no_timestamps_compute_real_no_speech_prob() {
    // IEEE 754 binary16 representation of 10.0: `e^10 / (e^10 + e^2 + 51863) ~= 0.298`
    // (below Whisper's 0.6 no-speech suppression threshold so segments are emitted, yet ~15,000x
    // larger than the uniform `1 / n_vocab ~= 1.9e-5` produced by uninitialized zero logits).
    const F16_TEN_BITS: u16 = 0x4900;
    const TOKEN_NOSP_EN: usize = 50_361;
    const TOKEN_NOSP_MULTI_99: usize = 50_362;

    let pcm = vec![0.0_f32; 16_000];

    let multi_bytes =
        build_minimal_whisper_ggml_with_token_biases(51_865, &[(TOKEN_NOSP_MULTI_99, F16_TEN_BITS)]);
    let multi_session = WhisperSession::load_bytes(&multi_bytes, WhisperConfig::default())
        .expect("load multilingual model with biased token_nosp");

    let auto_out = multi_session
        .transcribe_pcm_16k(
            &pcm,
            &TranscribeOptions {
                language: None,
                ..TranscribeOptions::default()
            },
        )
        .expect("auto-language transcription should succeed");
    assert!(!auto_out.segments.is_empty(), "expected at least one decoded segment");
    let auto_nosp = auto_out.segments[0].no_speech_prob;
    assert!(
        (0.2..=0.4).contains(&auto_nosp),
        "expected auto-language no_speech_prob near 0.298 from biased token_nosp, got {auto_nosp}"
    );

    let fixed_out = multi_session
        .transcribe_pcm_16k(
            &pcm,
            &TranscribeOptions {
                language: Some("en".to_owned()),
                ..TranscribeOptions::default()
            },
        )
        .expect("fixed-language multilingual transcription should succeed");
    assert!(!fixed_out.segments.is_empty());
    let fixed_nosp = fixed_out.segments[0].no_speech_prob;
    assert!(
        (0.2..=0.4).contains(&fixed_nosp) && (fixed_nosp - auto_nosp).abs() < 1e-3,
        "expected fixed-language no_speech_prob ({fixed_nosp}) to match auto-detect ({auto_nosp})"
    );

    let prompted_out = multi_session
        .transcribe_pcm_16k(
            &pcm,
            &TranscribeOptions {
                language: Some("en".to_owned()),
                no_timestamps: true,
                initial_prompt: Some(" hello".to_owned()),
                ..TranscribeOptions::default()
            },
        )
        .expect("fixed-language + no_timestamps + initial_prompt transcription should succeed");
    assert!(!prompted_out.segments.is_empty());
    let prompted_nosp = prompted_out.segments[0].no_speech_prob;
    assert!(
        (0.2..=0.4).contains(&prompted_nosp),
        "expected prompted no_timestamps no_speech_prob near 0.298, got {prompted_nosp}"
    );

    let en_bytes = build_minimal_whisper_ggml_with_token_biases(51_864, &[(TOKEN_NOSP_EN, F16_TEN_BITS)]);
    let en_session = WhisperSession::load_bytes(&en_bytes, WhisperConfig::default())
        .expect("load English-only model with biased token_nosp");
    let en_not_out = en_session
        .transcribe_pcm_16k(
            &pcm,
            &TranscribeOptions {
                no_timestamps: true,
                ..TranscribeOptions::default()
            },
        )
        .expect("English-only no_timestamps transcription should succeed");
    assert!(!en_not_out.segments.is_empty());
    let en_not_nosp = en_not_out.segments[0].no_speech_prob;
    assert!(
        (0.2..=0.4).contains(&en_not_nosp),
        "expected English-only no_timestamps no_speech_prob near 0.298, got {en_not_nosp}"
    );
}

#[test]
fn whisper_multi_window_retries_distilled_and_positive_temp_beam_preserve_sot_no_speech_prob() {
    // IEEE 754 binary16 values: 1.0 = 0x3C00, 5.75 = 0x45C0, 10.0 = 0x4900.
    // Token `[SOT]` has dim 1 = 1.0 (after LayerNorm -> cur[1] = +1.732), while regular token 0
    // (" hello") has dim 0 = 2.0, dim 1 = 0.0 (after LayerNorm -> cur[1] = -0.577).
    // Placing 5.75 on dim 1 of `token_nosp` gives:
    //   - `[SOT]` step: logit[nosp] ~= +9.96 -> no_speech_prob ~= 0.29 (real SOT)
    //   - token-0 step: logit[nosp] ~= -3.32 -> no_speech_prob ~= 7e-7 (stale overwritten row 0!)
    // Since avg_logprobs ~= -8.8 < -1.0 and 0.29 < 0.6, Whisper triggers temperature retries on
    // every window, proving both temperature retries and subsequent (>30s) windows recompute fresh
    // `[SOT]` logits instead of reusing overwritten row-0 token logits.
    const F16_ONE: u16 = 0x3C00;
    const F16_FIVE_POINT_SEVEN_FIVE: u16 = 0x45C0;
    const F16_TEN: u16 = 0x4900;
    const TOKEN_SOT_MULTI: usize = 50_258;
    const TOKEN_NOSP_EN: usize = 50_361;
    const TOKEN_NOSP_MULTI_99: usize = 50_362;

    let distinct_sot_model = build_custom_whisper_ggml(&WhisperGgmlTestSpec {
        n_vocab: 51_865,
        token_dim_biases: &[
            (TOKEN_SOT_MULTI, 1, F16_ONE),
            (TOKEN_NOSP_MULTI_99, 1, F16_FIVE_POINT_SEVEN_FIVE),
        ],
        ..WhisperGgmlTestSpec::default()
    });
    let session = WhisperSession::load_bytes(&distinct_sot_model, WhisperConfig::default())
        .expect("load distinct-SOT multilingual model");

    // 1. 35-second audio spans 2 windows (0..30s and 30..35s) and triggers temperature retries on
    // both windows. Every window must report real `[SOT]` no_speech_prob (~0.29), never ~7e-7.
    let pcm_35s = vec![0.0_f32; (WHISPER_SAMPLE_RATE as usize) * 35];
    let multi_win_out = session
        .transcribe_pcm_16k(
            &pcm_35s,
            &TranscribeOptions {
                language: Some("en".to_owned()),
                no_timestamps: true,
                temperature: 0.0,
                threads: Some(2),
                ..TranscribeOptions::default()
            },
        )
        .expect("35s multi-window transcription should succeed");
    assert!(
        multi_win_out.segments.len() >= 2,
        "expected >= 2 segments across 35s audio, got {}",
        multi_win_out.segments.len()
    );
    assert_eq!(multi_win_out.segments[0].start_ms, 0);
    assert!(
        multi_win_out.segments[1].start_ms >= 30_000,
        "expected second window segment to start >= 30_000ms, got {}ms",
        multi_win_out.segments[1].start_ms
    );
    for (idx, seg) in multi_win_out.segments.iter().enumerate() {
        assert!(
            (0.2..=0.45).contains(&seg.no_speech_prob),
            "segment {idx} (start={}ms, end={}ms) used stale no_speech_prob={}",
            seg.start_ms,
            seg.end_ms,
            seg.no_speech_prob
        );
    }

    // 2. Beam search at positive temperature (`temperature = 0.5`) and zero-temperature fallback
    // (`temperature = 0.0`) with multi-thread decoders must succeed and keep fresh `[SOT]` probability.
    let pcm_1s = vec![0.0_f32; WHISPER_SAMPLE_RATE as usize];
    for (temp, best_of) in [(0.0_f32, None), (0.5_f32, None), (0.5_f32, Some(3))] {
        let beam_out = session
            .transcribe_pcm_16k(
                &pcm_1s,
                &TranscribeOptions {
                    language: Some("en".to_owned()),
                    temperature: temp,
                    beam_size: Some(4),
                    best_of,
                    threads: Some(2),
                    ..TranscribeOptions::default()
                },
            )
            .unwrap_or_else(|err| panic!("beam_size=4 temp={temp} best_of={best_of:?} failed: {err:?}"));
        assert!(!beam_out.segments.is_empty());
        let p = beam_out.segments[0].no_speech_prob;
        assert!(
            (0.2..=0.45).contains(&p),
            "beam search temp={temp} best_of={best_of:?} produced stale no_speech_prob={p}"
        );
    }

    // 3. English distilled model (`n_vocab = 51_864`, `n_text_layer = 2`) with default
    // `no_timestamps = false` (which `whisper.cpp:6969` forces to `true`) must compute real `[SOT]`
    // no_speech_prob rather than uniform `1 / 51864`.
    let distilled_en = build_custom_whisper_ggml(&WhisperGgmlTestSpec {
        n_vocab: 51_864,
        n_text_layer: 2,
        token_biases: &[(TOKEN_NOSP_EN, F16_TEN)],
        ..WhisperGgmlTestSpec::default()
    });
    let distil_session = WhisperSession::load_bytes(&distilled_en, WhisperConfig::default())
        .expect("load 2-layer English distilled model");
    let distil_out = distil_session
        .transcribe_pcm_16k(&pcm_1s, &TranscribeOptions::default())
        .expect("distilled English model default transcription should succeed");
    assert!(!distil_out.segments.is_empty());
    let distil_nosp = distil_out.segments[0].no_speech_prob;
    assert!(
        (0.2..=0.4).contains(&distil_nosp),
        "expected distilled English model no_speech_prob near 0.298, got {distil_nosp}"
    );
}

#[test]
fn prepare_whisper_pcm_known_length_float32_wav_validates_fact_frame_count() {
    let build_known_length_float32_wav = |fact_frames: u32, data_frames: usize| -> Vec<u8> {
        let data_bytes = (data_frames * 4) as u32;
        let riff_size = 4u32 + (8 + 16) + (8 + 4) + (8 + data_bytes);
        let mut wav = Vec::with_capacity((riff_size + 8) as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&riff_size.to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&3u16.to_le_bytes()); // WAVE_FORMAT_IEEE_FLOAT
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&WHISPER_SAMPLE_RATE.to_le_bytes());
        wav.extend_from_slice(&(WHISPER_SAMPLE_RATE * 4).to_le_bytes()); // byte rate
        wav.extend_from_slice(&4u16.to_le_bytes()); // block align
        wav.extend_from_slice(&32u16.to_le_bytes()); // bits per sample
        wav.extend_from_slice(b"fact");
        wav.extend_from_slice(&4u32.to_le_bytes());
        wav.extend_from_slice(&fact_frames.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for idx in 0..data_frames {
            let sample = ((idx as f32) * 0.05).sin() * 0.5;
            wav.extend_from_slice(&sample.to_le_bytes());
        }
        wav
    };

    // Known-length Float32 WAV where `fact = 16,000` but `data` declares/contains 15,999 frames
    // must be rejected via both bytes (with and without WAV hint) and file paths.
    let short_wav = build_known_length_float32_wav(16_000, 15_999);
    for hint in [Some("wav"), None] {
        let err = prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &short_wav,
            hint,
        })
        .expect_err("known-length Float32 WAV with fewer data frames than fact must fail");
        assert!(matches!(err, LlmError::AudioDecode { .. }), "hint={hint:?}: {err:?}");
    }
    let mut short_file = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .expect("create temp short float32 wav");
    std::io::Write::write_all(&mut short_file, &short_wav).expect("write short float32 wav");
    assert!(matches!(
        prepare_whisper_pcm(AudioInput::File(short_file.path())),
        Err(LlmError::AudioDecode { .. })
    ));

    // Control: matching `fact = 16,000` and `data = 16,000` frames decodes cleanly.
    let matching_wav = build_known_length_float32_wav(16_000, 16_000);
    let pcm = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &matching_wav,
        hint: Some("wav"),
    })
    .expect("known-length Float32 WAV matching fact chunk should decode");
    assert_eq!(pcm.len(), 16_000);

    // Streaming WAV (`data = u32::MAX`) with `fact = 16,000` but 16,001 frames (extra trailing 4
    // bytes) must be rejected on both bytes and file (strict equality with `fact`).
    let mut streaming_extra = build_known_length_float32_wav(16_000, 16_001);
    streaming_extra[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    let data_pos = streaming_extra
        .windows(4)
        .position(|w| w == b"data")
        .expect("find data chunk");
    streaming_extra[data_pos + 4..data_pos + 8].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &streaming_extra,
            hint: Some("wav"),
        }),
        Err(LlmError::AudioDecode { .. })
    ));
    let mut extra_file = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .expect("create temp extra streaming wav");
    std::io::Write::write_all(&mut extra_file, &streaming_extra).expect("write extra streaming wav");
    assert!(matches!(
        prepare_whisper_pcm(AudioInput::File(extra_file.path())),
        Err(LlmError::AudioDecode { .. })
    ));

    // Malformed (`size = 2`) and EOF-truncated (`size = 4` with only 2 payload bytes) trailing
    // `fact` chunks after `data` must fail with `AudioDecode` rather than being silently ignored.
    let valid_pcm_wav = encode_wav_i16(&[100, -100, 200, -200], WHISPER_SAMPLE_RATE, 1);
    let mut short_fact_size = valid_pcm_wav.clone();
    short_fact_size.extend_from_slice(b"fact");
    short_fact_size.extend_from_slice(&2u32.to_le_bytes());
    short_fact_size.extend_from_slice(&[0x04, 0x00]);
    let new_riff_len = (short_fact_size.len() - 8) as u32;
    short_fact_size[4..8].copy_from_slice(&new_riff_len.to_le_bytes());
    assert!(matches!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &short_fact_size,
            hint: Some("wav"),
        }),
        Err(LlmError::AudioDecode { .. })
    ));

    let mut truncated_fact_eof = valid_pcm_wav;
    truncated_fact_eof.extend_from_slice(b"fact");
    truncated_fact_eof.extend_from_slice(&4u32.to_le_bytes());
    truncated_fact_eof.extend_from_slice(&[0x04, 0x00]); // missing 2 bytes at EOF
    assert!(matches!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &truncated_fact_eof,
            hint: Some("wav"),
        }),
        Err(LlmError::AudioDecode { .. })
    ));
}

#[test]
fn prepare_whisper_pcm_rejects_ogg_flac_with_corrupt_or_missing_middle_page() {
    fn flac_crc8(data: &[u8]) -> u8 {
        let mut crc = 0u8;
        for &byte in data {
            crc ^= byte;
            for _ in 0..8 {
                crc = if (crc & 0x80) != 0 {
                    (crc << 1) ^ 0x07
                } else {
                    crc << 1
                };
            }
        }
        crc
    }

    fn flac_crc16(data: &[u8]) -> u16 {
        let mut crc = 0u16;
        for &byte in data {
            crc ^= u16::from(byte) << 8;
            for _ in 0..8 {
                crc = if (crc & 0x8000) != 0 {
                    (crc << 1) ^ 0x8005
                } else {
                    crc << 1
                };
            }
        }
        crc
    }

    fn ogg_crc32(data: &[u8]) -> u32 {
        let mut crc = 0u32;
        for &byte in data {
            crc ^= u32::from(byte) << 24;
            for _ in 0..8 {
                crc = if (crc & 0x8000_0000) != 0 {
                    (crc << 1) ^ 0x04C1_1DB7
                } else {
                    crc << 1
                };
            }
        }
        crc
    }

    fn make_ogg_page(header_type: u8, granule: u64, serial: u32, seq: u32, payload: &[u8]) -> Vec<u8> {
        let mut lacing = Vec::new();
        let mut rem = payload.len();
        while rem >= 255 {
            lacing.push(255u8);
            rem -= 255;
        }
        lacing.push(rem as u8);

        let mut page = Vec::with_capacity(27 + lacing.len() + payload.len());
        page.extend_from_slice(b"OggS");
        page.push(0); // version
        page.push(header_type);
        page.extend_from_slice(&granule.to_le_bytes());
        page.extend_from_slice(&serial.to_le_bytes());
        page.extend_from_slice(&seq.to_le_bytes());
        page.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder
        page.push(lacing.len() as u8);
        page.extend_from_slice(&lacing);
        page.extend_from_slice(payload);
        let crc = ogg_crc32(&page);
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        page
    }

    const BLOCK_SIZE: usize = 4_096;
    const TOTAL_SAMPLES: usize = BLOCK_SIZE * 3;
    let pcm_i16: Vec<i16> = (0..TOTAL_SAMPLES)
        .map(|i| (((i as f32) * 0.04).sin() * 16_384.0) as i16)
        .collect();

    // Ogg FLAC mapping v1.0 BOS packet: 0x7F + "FLAC" + 0x01 0x00 + 0x00 0x00 (0 extra headers) + native STREAMINFO.
    let mut bos = Vec::with_capacity(51);
    bos.push(0x7F);
    bos.extend_from_slice(b"FLAC");
    bos.extend_from_slice(&[0x01, 0x00, 0x00, 0x00]);
    bos.extend_from_slice(b"fLaC");
    bos.push(0x80);
    bos.extend_from_slice(&[0x00, 0x00, 34]);
    bos.extend_from_slice(&(BLOCK_SIZE as u16).to_be_bytes());
    bos.extend_from_slice(&(BLOCK_SIZE as u16).to_be_bytes());
    bos.extend_from_slice(&[0u8; 6]);
    let packed: u64 = (u64::from(WHISPER_SAMPLE_RATE) << 44)
        | (15u64 << 36)
        | ((TOTAL_SAMPLES as u64) & ((1u64 << 36) - 1));
    bos.extend_from_slice(&packed.to_be_bytes());
    bos.extend_from_slice(&[0u8; 16]);

    let make_flac_frame = |frame_idx: usize, chunk: &[i16]| -> Vec<u8> {
        let mut frame = Vec::with_capacity(16 + chunk.len() * 2);
        let hdr = [0xFFu8, 0xF8, 0xC5, 0x08, frame_idx as u8];
        frame.extend_from_slice(&hdr);
        frame.push(flac_crc8(&hdr));
        frame.push(0x02); // VERBATIM
        for &s in chunk {
            frame.extend_from_slice(&s.to_be_bytes());
        }
        let crc16 = flac_crc16(&frame);
        frame.extend_from_slice(&crc16.to_be_bytes());
        frame
    };

    let serial = 0x1234_5678u32;
    let page_bos = make_ogg_page(0x02, 0, serial, 0, &bos);
    let page_1 =
        make_ogg_page(0x00, BLOCK_SIZE as u64, serial, 1, &make_flac_frame(0, &pcm_i16[0..BLOCK_SIZE]));
    let page_2 = make_ogg_page(
        0x00,
        (BLOCK_SIZE * 2) as u64,
        serial,
        2,
        &make_flac_frame(1, &pcm_i16[BLOCK_SIZE..BLOCK_SIZE * 2]),
    );
    let page_3 = make_ogg_page(
        0x04,
        TOTAL_SAMPLES as u64,
        serial,
        3,
        &make_flac_frame(2, &pcm_i16[BLOCK_SIZE * 2..TOTAL_SAMPLES]),
    );

    let mut valid_ogg = Vec::new();
    valid_ogg.extend_from_slice(&page_bos);
    valid_ogg.extend_from_slice(&page_1);
    valid_ogg.extend_from_slice(&page_2);
    valid_ogg.extend_from_slice(&page_3);

    let decoded = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &valid_ogg,
        hint: Some("ogg"),
    })
    .expect("complete multi-page OGG/FLAC should decode");
    assert_eq!(decoded.len(), TOTAL_SAMPLES);

    // Dropping middle page (page_2) while keeping BOS + EOS must be rejected.
    let mut missing_middle = Vec::new();
    missing_middle.extend_from_slice(&page_bos);
    missing_middle.extend_from_slice(&page_1);
    missing_middle.extend_from_slice(&page_3);
    assert!(matches!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &missing_middle,
            hint: Some("ogg"),
        }),
        Err(LlmError::AudioDecode { .. })
    ));

    // Flipping 1 byte inside middle page (CRC mismatch) must also be rejected.
    let mut corrupt_middle = valid_ogg;
    let corrupt_offset = page_bos.len() + page_1.len() + page_2.len() - 4;
    corrupt_middle[corrupt_offset] ^= 0xFF;
    assert!(matches!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &corrupt_middle,
            hint: Some("ogg"),
        }),
        Err(LlmError::AudioDecode { .. })
    ));
}

#[test]
fn whisper_distilled_two_layer_english_model_computes_real_no_speech_prob() {
    // IEEE 754 binary16 encodings for 12.0 and 14.0.
    const F16_TWELVE_BITS: u16 = 0x4A00;
    const F16_FOURTEEN_BITS: u16 = 0x4B00;
    const TOKEN_EOT_EN: usize = 50_256;
    const TOKEN_NOSP_EN: usize = 50_361;

    // 2-layer English-only distilled model (n_vocab = 51,864, n_text_layer = 2):
    // whisper.cpp:6969 forces `no_timestamps = true` internally even when the caller uses defaults.
    let model = build_custom_whisper_ggml(&WhisperGgmlTestSpec {
        n_vocab: 51_864,
        n_text_layer: 2,
        token_biases: &[
            (0, F16_TWELVE_BITS),
            (TOKEN_EOT_EN, F16_FOURTEEN_BITS),
            (TOKEN_NOSP_EN, F16_TWELVE_BITS),
        ],
        ..WhisperGgmlTestSpec::default()
    });
    let session = WhisperSession::load_bytes(&model, WhisperConfig::default())
        .expect("load 2-layer English distilled GGML model");
    let pcm = vec![0.0_f32; 16_000];

    let default_out = session
        .transcribe_pcm_16k(&pcm, &TranscribeOptions::default())
        .expect("default options transcription on 2-layer English model");
    let explicit_no_ts_out = session
        .transcribe_pcm_16k(
            &pcm,
            &TranscribeOptions {
                no_timestamps: true,
                ..TranscribeOptions::default()
            },
        )
        .expect("explicit no_timestamps=true transcription on 2-layer English model");

    assert!(!default_out.segments.is_empty(), "expected at least one segment");
    assert!(!explicit_no_ts_out.segments.is_empty(), "expected at least one segment");
    let default_nosp = default_out.segments[0].no_speech_prob;
    let explicit_nosp = explicit_no_ts_out.segments[0].no_speech_prob;
    // True SOT softmax probability for token_nosp (~0.103), far above uniform 1/51864 (~0.0000193).
    assert!(
        default_nosp > 0.08 && default_nosp < 0.13,
        "expected real SOT no_speech_prob (~0.103) under default options, got {default_nosp}"
    );
    assert!(
        (default_nosp - explicit_nosp).abs() < 1e-5,
        "default ({default_nosp}) and explicit no_timestamps=true ({explicit_nosp}) should agree"
    );
}

#[test]
fn prepare_whisper_pcm_known_length_float32_wav_validates_fact_frames() {
    let build_known_len_float32_wav = |actual_frames: usize, fact_frames: Option<u32>| -> Vec<u8> {
        let data_bytes_len = (actual_frames * 4) as u32;
        let fact_chunk_len: u32 = if fact_frames.is_some() { 12 } else { 0 };
        let riff_size = 4 + (8 + 16) + fact_chunk_len + (8 + data_bytes_len);

        let mut wav = Vec::with_capacity((riff_size + 8) as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&riff_size.to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&3u16.to_le_bytes()); // WAVE_FORMAT_IEEE_FLOAT
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&WHISPER_SAMPLE_RATE.to_le_bytes());
        wav.extend_from_slice(&(WHISPER_SAMPLE_RATE * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&32u16.to_le_bytes());
        if let Some(declared) = fact_frames {
            wav.extend_from_slice(b"fact");
            wav.extend_from_slice(&4u32.to_le_bytes());
            wav.extend_from_slice(&declared.to_le_bytes());
        }
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes_len.to_le_bytes());
        for idx in 0..actual_frames {
            let sample = ((idx as f32) * 0.05).sin() * 0.5;
            wav.extend_from_slice(&sample.to_le_bytes());
        }
        wav
    };

    // 1. fact = 16000, actual = 16000 frames: succeeds via bytes and file.
    let valid_wav = build_known_len_float32_wav(16_000, Some(16_000));
    let pcm_bytes = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &valid_wav,
        hint: Some("wav"),
    })
    .expect("known-length Float32 WAV with matching fact=16000 should decode");
    assert_eq!(pcm_bytes.len(), 16_000);

    let mut temp_valid = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .expect("create temp valid float32 wav");
    std::io::Write::write_all(&mut temp_valid, &valid_wav).expect("write valid float32 wav");
    let pcm_file = prepare_whisper_pcm(AudioInput::File(temp_valid.path()))
        .expect("known-length Float32 WAV file with matching fact=16000 should decode");
    assert_eq!(pcm_file.len(), 16_000);

    // 2. fact = 16000, actual = 8000 frames (consistent RIFF/data sizes): rejected with AudioDecode.
    let mismatch_wav = build_known_len_float32_wav(8_000, Some(16_000));
    let bytes_err = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &mismatch_wav,
        hint: Some("wav"),
    })
    .expect_err("known-length Float32 WAV with fact=16000 but 8000 actual frames must fail");
    assert!(matches!(bytes_err, LlmError::AudioDecode { .. }));

    let mut temp_mismatch = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .expect("create temp mismatched float32 wav");
    std::io::Write::write_all(&mut temp_mismatch, &mismatch_wav).expect("write mismatched float32 wav");
    let file_err = prepare_whisper_pcm(AudioInput::File(temp_mismatch.path()))
        .expect_err("known-length Float32 WAV file with mismatched fact must fail");
    assert!(matches!(file_err, LlmError::AudioDecode { .. }));

    // 3. Control: ordinary PCM WAV without a `fact` chunk succeeds via bytes and file.
    let plain_pcm_wav = encode_wav_i16(&vec![1000_i16; 8_000], WHISPER_SAMPLE_RATE, 1);
    assert_eq!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &plain_pcm_wav,
            hint: Some("wav"),
        })
        .expect("plain PCM WAV without fact should decode")
        .len(),
        8_000
    );
    let mut temp_plain = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .expect("create temp plain pcm wav");
    std::io::Write::write_all(&mut temp_plain, &plain_pcm_wav).expect("write plain pcm wav");
    assert_eq!(
        prepare_whisper_pcm(AudioInput::File(temp_plain.path()))
            .expect("plain PCM WAV file without fact should decode")
            .len(),
        8_000
    );
}

#[test]
fn prepare_whisper_pcm_rejects_flac_with_missing_middle_frame_and_accepts_complete_flac() {
    fn flac_crc8(data: &[u8]) -> u8 {
        let mut crc = 0u8;
        for &byte in data {
            crc ^= byte;
            for _ in 0..8 {
                if (crc & 0x80) != 0 {
                    crc = (crc << 1) ^ 0x07;
                } else {
                    crc <<= 1;
                }
            }
        }
        crc
    }

    fn flac_crc16(data: &[u8]) -> u16 {
        let mut crc = 0u16;
        for &byte in data {
            crc ^= u16::from(byte) << 8;
            for _ in 0..8 {
                if (crc & 0x8000) != 0 {
                    crc = (crc << 1) ^ 0x8005;
                } else {
                    crc <<= 1;
                }
            }
        }
        crc
    }

    // Encodes 16 kHz mono 16-bit PCM into valid RFC 9639 FLAC with fixed 4096-sample VERBATIM frames,
    // returning both the full byte stream and each frame's exact byte range.
    let encode_flac_16k_mono_4096 =
        |samples: &[i16], declare_total_samples: bool| -> (Vec<u8>, Vec<std::ops::Range<usize>>) {
            const BLOCK_SIZE: usize = 4_096;
            assert_eq!(samples.len() % BLOCK_SIZE, 0);
            let mut out = Vec::with_capacity(42 + samples.len() * 2 + 64);

            // Stream marker + last STREAMINFO metadata block (34 bytes).
            out.extend_from_slice(b"fLaC");
            out.push(0x80); // is_last = 1, type = 0 (STREAMINFO)
            out.extend_from_slice(&[0x00, 0x00, 34]);
            out.extend_from_slice(&(BLOCK_SIZE as u16).to_be_bytes());
            out.extend_from_slice(&(BLOCK_SIZE as u16).to_be_bytes());
            out.extend_from_slice(&[0u8; 6]); // min/max frame size unknown
            let total = if declare_total_samples {
                samples.len() as u64
            } else {
                0
            };
            let packed: u64 =
                (u64::from(WHISPER_SAMPLE_RATE) << 44) | (15u64 << 36) | (total & ((1u64 << 36) - 1));
            out.extend_from_slice(&packed.to_be_bytes());
            out.extend_from_slice(&[0u8; 16]); // MD5 unset

            let mut frame_ranges = Vec::new();
            for (frame_idx, chunk) in samples.as_chunks::<BLOCK_SIZE>().0.iter().enumerate() {
                assert!(frame_idx < 128);
                let start = out.len();
                // Sync 0xFFF8 (fixed blocksize), blocksize=4096 (0xC) + rate=16kHz (0x5), mono 16-bit (0x08).
                let header = [0xFFu8, 0xF8, 0xC5, 0x08, frame_idx as u8];
                out.extend_from_slice(&header);
                out.push(flac_crc8(&header));
                // VERBATIM subframe header (type 0b000001, no wasted bits).
                out.push(0x02);
                for &s in chunk {
                    out.extend_from_slice(&s.to_be_bytes());
                }
                let crc16 = flac_crc16(&out[start..]);
                out.extend_from_slice(&crc16.to_be_bytes());
                frame_ranges.push(start..out.len());
            }
            (out, frame_ranges)
        };

    // 4 frames x 4096 samples = 16,384 samples at 16 kHz.
    let pcm_i16: Vec<i16> = (0..16_384_usize)
        .map(|i| (((i as f32) * 0.03).sin() * 16_384.0) as i16)
        .collect();

    for declare_total_samples in [true, false] {
        let (full_flac, ranges) = encode_flac_16k_mono_4096(&pcm_i16, declare_total_samples);
        assert_eq!(ranges.len(), 4);

        // Complete 4-frame FLAC decodes to all 16,384 samples via bytes and file.
        let decoded_bytes = prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &full_flac,
            hint: Some("flac"),
        })
        .unwrap_or_else(|err| panic!("valid FLAC (declare_total={declare_total_samples}) failed: {err:?}"));
        assert_eq!(decoded_bytes.len(), 16_384);

        let mut temp_full = tempfile::Builder::new()
            .suffix(".flac")
            .tempfile()
            .expect("create temp full flac");
        std::io::Write::write_all(&mut temp_full, &full_flac).expect("write full flac");
        let decoded_file =
            prepare_whisper_pcm(AudioInput::File(temp_full.path())).expect("valid FLAC file should decode");
        assert_eq!(decoded_file.len(), 16_384);

        // Delete the 2nd complete frame (index 1) while retaining STREAMINFO and frames 0, 2, 3.
        let mut missing_frame_flac = Vec::with_capacity(full_flac.len());
        missing_frame_flac.extend_from_slice(&full_flac[..ranges[1].start]);
        missing_frame_flac.extend_from_slice(&full_flac[ranges[1].end..]);

        let bytes_err = prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &missing_frame_flac,
            hint: Some("flac"),
        })
        .expect_err("FLAC missing middle frame must fail via EncodedBytes");
        assert!(
            matches!(bytes_err, LlmError::AudioDecode { .. }),
            "declare_total={declare_total_samples}: expected AudioDecode, got {bytes_err:?}"
        );

        let mut temp_bad = tempfile::Builder::new()
            .suffix(".flac")
            .tempfile()
            .expect("create temp missing-frame flac");
        std::io::Write::write_all(&mut temp_bad, &missing_frame_flac).expect("write bad flac");
        let file_err = prepare_whisper_pcm(AudioInput::File(temp_bad.path()))
            .expect_err("FLAC missing middle frame must fail via File");
        assert!(
            matches!(file_err, LlmError::AudioDecode { .. }),
            "declare_total={declare_total_samples}: expected AudioDecode, got {file_err:?}"
        );

        // Verify the same WhisperSession rejects the broken FLAC and still transcribes the valid FLAC.
        let model = build_minimal_whisper_ggml(false);
        let session = WhisperSession::load_bytes(&model, WhisperConfig::default()).expect("load whisper");
        assert!(matches!(
            session.transcribe(
                AudioInput::EncodedBytes {
                    bytes: &missing_frame_flac,
                    hint: Some("flac"),
                },
                &TranscribeOptions::default()
            ),
            Err(LlmError::AudioDecode { .. })
        ));
        let ok = session
            .transcribe(AudioInput::File(temp_full.path()), &TranscribeOptions::default())
            .expect("same WhisperSession must transcribe valid FLAC cleanly");
        assert_eq!(ok.duration_ms, 1_024);

        // Corrupt the final frame's CRC16 byte: must fail for BOTH declared and unknown (0) total_samples.
        let mut corrupt_last_flac = full_flac.clone();
        *corrupt_last_flac.last_mut().expect("non-empty flac") ^= 0xFF;
        let last_err = prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &corrupt_last_flac,
            hint: Some("flac"),
        })
        .expect_err("FLAC with corrupted last-frame CRC16 must fail even when total_samples=0");
        assert!(
            matches!(last_err, LlmError::AudioDecode { .. }),
            "declare_total={declare_total_samples}: expected AudioDecode, got {last_err:?}"
        );

        // Trailing `[0x00, 0x00]` appended after the final frame's CRC16 preserves zero CRC16
        // remainder and must still be rejected rather than accepted as trailing frame bytes.
        let mut trailing_zero_flac = full_flac.clone();
        trailing_zero_flac.extend_from_slice(&[0x00, 0x00]);
        let trail_err = prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &trailing_zero_flac,
            hint: Some("flac"),
        })
        .expect_err("FLAC with trailing [0x00, 0x00] after final frame CRC16 must fail");
        assert!(
            matches!(trail_err, LlmError::AudioDecode { .. }),
            "declare_total={declare_total_samples}: expected AudioDecode, got {trail_err:?}"
        );
    }
}

#[test]
fn whisper_session_optional_real_speech_accuracy() {
    let (Ok(model_path), Ok(wav_path)) =
        (std::env::var("NSH_WHISPER_TEST_MODEL"), std::env::var("NSH_WHISPER_TEST_WAV"))
    else {
        return;
    };

    let session = WhisperSession::load_file(Path::new(&model_path), WhisperConfig::default())
        .expect("load real Whisper model from NSH_WHISPER_TEST_MODEL");
    let result = session
        .transcribe(AudioInput::File(Path::new(&wav_path)), &TranscribeOptions::default())
        .expect("transcribe real WAV from NSH_WHISPER_TEST_WAV");

    assert!(!result.text.trim().is_empty());
    assert!(result.duration_ms > 0);
}

#[test]
fn prepare_whisper_pcm_decodes_chained_ogg_vorbis_and_rejects_midstream_rate_change() {
    let seg1 = include_bytes!("fixtures/vorbis_seg1.ogg");
    let seg2 = include_bytes!("fixtures/vorbis_seg2.ogg");
    let seg_24k = include_bytes!("fixtures/vorbis_24k.ogg");

    // Verify the two Ogg logical streams genuinely carry distinct serial numbers.
    assert_ne!(&seg1[14..18], &seg2[14..18]);

    let pcm1 = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: seg1,
        hint: Some("ogg"),
    })
    .expect("decode first Ogg/Vorbis segment");
    let pcm2 = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: seg2,
        hint: Some("ogg"),
    })
    .expect("decode second Ogg/Vorbis segment");
    assert!(!pcm1.is_empty());
    assert!(!pcm2.is_empty());

    let mut expected_chained = Vec::with_capacity(pcm1.len() + pcm2.len());
    expected_chained.extend_from_slice(&pcm1);
    expected_chained.extend_from_slice(&pcm2);

    let mut chained_bytes = Vec::with_capacity(seg1.len() + seg2.len());
    chained_bytes.extend_from_slice(seg1);
    chained_bytes.extend_from_slice(seg2);

    let decoded_bytes = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &chained_bytes,
        hint: Some("ogg"),
    })
    .expect("chained Ogg/Vorbis bytes must decode all segments across ResetRequired");
    assert_eq!(decoded_bytes, expected_chained);

    let mut temp_chained = tempfile::Builder::new()
        .suffix(".ogg")
        .tempfile()
        .expect("create temp chained ogg");
    std::io::Write::write_all(&mut temp_chained, &chained_bytes).expect("write chained ogg");
    let decoded_file = prepare_whisper_pcm(AudioInput::File(temp_chained.path()))
        .expect("chained Ogg/Vorbis file must decode all segments");
    assert_eq!(decoded_file, expected_chained);

    // Chained Ogg/Vorbis switching sample rate (16 kHz -> 24 kHz) must reject with AudioDecode.
    let mut mismatch_bytes = Vec::with_capacity(seg1.len() + seg_24k.len());
    mismatch_bytes.extend_from_slice(seg1);
    mismatch_bytes.extend_from_slice(seg_24k);
    let err = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &mismatch_bytes,
        hint: Some("ogg"),
    })
    .expect_err("chained Ogg/Vorbis with mid-stream sample rate change must fail");
    assert!(matches!(err, LlmError::AudioDecode { .. }), "got {err:?}");

    // End-to-end WhisperSession transcription on the chained Ogg/Vorbis file succeeds.
    let model = build_minimal_whisper_ggml(false);
    let session = WhisperSession::load_bytes(&model, WhisperConfig::default()).expect("load whisper");
    let res = session
        .transcribe(AudioInput::File(temp_chained.path()), &TranscribeOptions::default())
        .expect("transcribe chained Ogg/Vorbis file");
    let expected_ms = ((expected_chained.len() as u64) * 1_000) / u64::from(WHISPER_SAMPLE_RATE);
    assert_eq!(res.duration_ms, expected_ms);
}

#[test]
fn prepare_whisper_pcm_rejects_multipage_ogg_vorbis_with_corrupt_or_missing_middle_page() {
    fn ogg_crc32(data: &[u8]) -> u32 {
        let mut crc = 0u32;
        for &byte in data {
            crc ^= u32::from(byte) << 24;
            for _ in 0..8 {
                crc = if (crc & 0x8000_0000) != 0 {
                    (crc << 1) ^ 0x04C1_1DB7
                } else {
                    crc << 1
                };
            }
        }
        crc
    }

    fn parse_ogg_pages(mut data: &[u8]) -> Vec<(&[u8], Vec<&[u8]>)> {
        let mut pages = Vec::new();
        while !data.is_empty() {
            assert_eq!(&data[0..4], b"OggS");
            let n_segs = usize::from(data[26]);
            let lacing = &data[27..27 + n_segs];
            let body_len: usize = lacing.iter().map(|&b| usize::from(b)).sum();
            let page_len = 27 + n_segs + body_len;
            let page_bytes = &data[..page_len];
            let body = &page_bytes[27 + n_segs..];

            let mut packets = Vec::new();
            let mut offset = 0usize;
            let mut pkt_start = 0usize;
            for &seg in lacing {
                offset += usize::from(seg);
                if seg < 255 {
                    packets.push(&body[pkt_start..offset]);
                    pkt_start = offset;
                }
            }
            pages.push((page_bytes, packets));
            data = &data[page_len..];
        }
        pages
    }

    fn make_ogg_page(header_type: u8, granule: u64, serial: u32, seq: u32, packets: &[&[u8]]) -> Vec<u8> {
        let mut lacing = Vec::new();
        let mut body = Vec::new();
        for pkt in packets {
            let mut rem = pkt.len();
            while rem >= 255 {
                lacing.push(255u8);
                rem -= 255;
            }
            lacing.push(rem as u8);
            body.extend_from_slice(pkt);
        }
        let mut page = Vec::with_capacity(27 + lacing.len() + body.len());
        page.extend_from_slice(b"OggS");
        page.push(0);
        page.push(header_type);
        page.extend_from_slice(&granule.to_le_bytes());
        page.extend_from_slice(&serial.to_le_bytes());
        page.extend_from_slice(&seq.to_le_bytes());
        page.extend_from_slice(&0u32.to_le_bytes());
        page.push(lacing.len() as u8);
        page.extend_from_slice(&lacing);
        page.extend_from_slice(&body);
        let crc = ogg_crc32(&page);
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        page
    }

    let seg1 = include_bytes!("fixtures/vorbis_seg1.ogg");
    let seg2 = include_bytes!("fixtures/vorbis_seg2.ogg");
    let pages = parse_ogg_pages(seg1);
    assert_eq!(pages.len(), 3, "vorbis_seg1.ogg fixture has 2 header pages + 1 audio page");
    let header_bos = pages[0].0;
    let header_setup = pages[1].0;
    let audio_packets = &pages[2].1;
    assert_eq!(audio_packets.len(), 3);
    let serial = u32::from_le_bytes(header_bos[14..18].try_into().unwrap());

    // Repackage the real Vorbis audio packets across 3 audio pages (repeating pkt 1 so each page
    // advances exact Vorbis overlap-add PCM frames: `pkt0(512)->pkt1(1024)` = 384, `pkt1->pkt1` = 512,
    // `pkt1->pkt2(1024)` = 512; total = 1920; standard Vorbis has `start_ts = -delay < 0`).
    let pkt0 = audio_packets[0];
    let pkt1 = audio_packets[1];
    let pkt2 = audio_packets[2];
    const PAGE_A_FRAMES: u64 = 384;
    const PAGE_AB_FRAMES: u64 = 1_408;
    const TOTAL_FRAMES: u64 = 1_920;

    let page_a = make_ogg_page(0x00, PAGE_A_FRAMES, serial, 2, &[pkt0, pkt1]);
    let page_b = make_ogg_page(0x00, PAGE_AB_FRAMES, serial, 3, &[pkt1, pkt1]);
    let page_c = make_ogg_page(0x04, TOTAL_FRAMES, serial, 4, &[pkt2]);

    let mut valid_multipage = Vec::new();
    valid_multipage.extend_from_slice(header_bos);
    valid_multipage.extend_from_slice(header_setup);
    valid_multipage.extend_from_slice(&page_a);
    valid_multipage.extend_from_slice(&page_b);
    valid_multipage.extend_from_slice(&page_c);

    let full_pcm = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &valid_multipage,
        hint: Some("ogg"),
    })
    .expect("complete multi-page Ogg/Vorbis stream must decode");
    assert_eq!(full_pcm.len() as u64, TOTAL_FRAMES);

    // 1. Missing middle page (sequence gap) on standalone multi-page Ogg/Vorbis must fail.
    let mut missing_middle = Vec::new();
    missing_middle.extend_from_slice(header_bos);
    missing_middle.extend_from_slice(header_setup);
    missing_middle.extend_from_slice(&page_a);
    missing_middle.extend_from_slice(&page_c);
    let err_missing = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &missing_middle,
        hint: Some("ogg"),
    })
    .expect_err("Ogg/Vorbis missing middle page must fail");
    assert!(matches!(err_missing, LlmError::AudioDecode { .. }), "got {err_missing:?}");

    // 2. Corrupt CRC on middle page must fail with AudioDecode.
    let mut corrupt_page_b = page_b.clone();
    corrupt_page_b[22] ^= 0xFF;
    let mut corrupt_middle = Vec::new();
    corrupt_middle.extend_from_slice(header_bos);
    corrupt_middle.extend_from_slice(header_setup);
    corrupt_middle.extend_from_slice(&page_a);
    corrupt_middle.extend_from_slice(&corrupt_page_b);
    corrupt_middle.extend_from_slice(&page_c);
    let err_corrupt = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &corrupt_middle,
        hint: Some("ogg"),
    })
    .expect_err("Ogg/Vorbis with corrupt middle page CRC must fail");
    assert!(matches!(err_corrupt, LlmError::AudioDecode { .. }), "got {err_corrupt:?}");

    // 3. Renumbered missing middle page (valid CRCs and consecutive seq 0..=3, standard Vorbis
    //    `start_ts = -delay < 0`, but decoded frames < declared granule) must fail via frame check.
    let page_c_renumbered = make_ogg_page(0x04, TOTAL_FRAMES, serial, 3, &[pkt2]);
    let mut renumbered_missing = Vec::new();
    renumbered_missing.extend_from_slice(header_bos);
    renumbered_missing.extend_from_slice(header_setup);
    renumbered_missing.extend_from_slice(&page_a);
    renumbered_missing.extend_from_slice(&page_c_renumbered);
    let err_renumbered = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &renumbered_missing,
        hint: Some("ogg"),
    })
    .expect_err("renumbered incomplete Ogg/Vorbis must fail frame completeness check");
    assert!(matches!(err_renumbered, LlmError::AudioDecode { .. }), "got {err_renumbered:?}");

    // 4. Chained Ogg/Vorbis where segment 1 is renumbered-incomplete must fail at ResetRequired.
    let mut chained_missing = renumbered_missing;
    chained_missing.extend_from_slice(seg2);
    let err_chained = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &chained_missing,
        hint: Some("ogg"),
    })
    .expect_err("chained Ogg/Vorbis with incomplete first segment must fail");
    assert!(matches!(err_chained, LlmError::AudioDecode { .. }), "got {err_chained:?}");

    // 5. Misleading `.wav` hint / file extension and leading junk bytes must NOT bypass OGG validation.
    let mut trailing_garbage = valid_multipage.clone();
    trailing_garbage.extend_from_slice(b"CORRUPT_TAIL");
    for (label, buf) in [
        ("corrupt_middle_wav_hint", &corrupt_middle),
        ("missing_middle_wav_hint", &missing_middle),
        ("trailing_garbage_wav_hint", &trailing_garbage),
    ] {
        let err = prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: buf,
            hint: Some("wav"),
        })
        .expect_err(&format!("{label} must fail with AudioDecode"));
        assert!(matches!(err, LlmError::AudioDecode { .. }), "{label}: got {err:?}");

        let mut tmp_wav = tempfile::Builder::new()
            .suffix(".wav")
            .tempfile()
            .expect("create temp .wav file");
        std::io::Write::write_all(&mut tmp_wav, buf).expect("write temp .wav");
        let file_err = prepare_whisper_pcm(AudioInput::File(tmp_wav.path()))
            .expect_err(&format!("{label} via .wav file must fail"));
        assert!(matches!(file_err, LlmError::AudioDecode { .. }), "{label}: got {file_err:?}");
    }

    let mut leading_junk = b"JUNK".to_vec();
    leading_junk.extend_from_slice(&valid_multipage);
    for hint in [None, Some("ogg"), Some("wav")] {
        let err = prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &leading_junk,
            hint,
        })
        .expect_err("leading junk before OggS must be rejected");
        assert!(matches!(err, LlmError::AudioDecode { .. }), "hint={hint:?}: got {err:?}");
    }

    // 6. Zero-segment continuation page mid-packet must NOT clear `expect_continuation`, while
    //    a valid zero-segment EOS flush page (when no packet is continued) remains accepted.
    fn make_raw_ogg_page(
        header_type: u8,
        granule: u64,
        serial: u32,
        seq: u32,
        lacing: &[u8],
        body: &[u8],
    ) -> Vec<u8> {
        let mut page = Vec::with_capacity(27 + lacing.len() + body.len());
        page.extend_from_slice(b"OggS");
        page.push(0);
        page.push(header_type);
        page.extend_from_slice(&granule.to_le_bytes());
        page.extend_from_slice(&serial.to_le_bytes());
        page.extend_from_slice(&seq.to_le_bytes());
        page.extend_from_slice(&0u32.to_le_bytes());
        page.push(lacing.len() as u8);
        page.extend_from_slice(lacing);
        page.extend_from_slice(body);
        let crc = ogg_crc32(&page);
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        page
    }

    // Split a 255-byte incomplete page -> 0-segment continuation page -> non-continuation page.
    let continued_body = vec![0u8; 255];
    let page_split_start = make_raw_ogg_page(0x00, u64::MAX, serial, 2, &[255], &continued_body);
    let page_zero_seg_cont = make_raw_ogg_page(0x01, u64::MAX, serial, 3, &[], &[]);
    let page_after_zero = make_ogg_page(0x04, TOTAL_FRAMES, serial, 4, &[pkt2]);
    let mut bad_zero_cont = Vec::new();
    bad_zero_cont.extend_from_slice(header_bos);
    bad_zero_cont.extend_from_slice(header_setup);
    bad_zero_cont.extend_from_slice(&page_split_start);
    bad_zero_cont.extend_from_slice(&page_zero_seg_cont);
    bad_zero_cont.extend_from_slice(&page_after_zero);
    let err_zero_cont = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &bad_zero_cont,
        hint: Some("ogg"),
    })
    .expect_err("0-segment continuation page mid-packet followed by non-continuation must fail");
    assert!(matches!(err_zero_cont, LlmError::AudioDecode { .. }), "got {err_zero_cont:?}");

    // Valid control: 0-segment EOS flush page after a completed packet page succeeds.
    let page_c_non_eos = make_ogg_page(0x00, TOTAL_FRAMES, serial, 4, &[pkt2]);
    let page_d_empty_eos = make_raw_ogg_page(0x04, TOTAL_FRAMES, serial, 5, &[], &[]);
    let mut valid_empty_eos = Vec::new();
    valid_empty_eos.extend_from_slice(header_bos);
    valid_empty_eos.extend_from_slice(header_setup);
    valid_empty_eos.extend_from_slice(&page_a);
    valid_empty_eos.extend_from_slice(&page_b);
    valid_empty_eos.extend_from_slice(&page_c_non_eos);
    valid_empty_eos.extend_from_slice(&page_d_empty_eos);
    let empty_eos_pcm = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &valid_empty_eos,
        hint: Some("ogg"),
    })
    .expect("0-segment EOS flush page when no packet is continued must succeed");
    assert_eq!(empty_eos_pcm.len() as u64, TOTAL_FRAMES);
}

#[test]
fn prepare_whisper_pcm_handles_positive_offset_sliced_ogg_vorbis_and_rejects_truncation() {
    fn ogg_crc32(data: &[u8]) -> u32 {
        let mut crc = 0u32;
        for &byte in data {
            crc ^= u32::from(byte) << 24;
            for _ in 0..8 {
                crc = if (crc & 0x8000_0000) != 0 {
                    (crc << 1) ^ 0x04C1_1DB7
                } else {
                    crc << 1
                };
            }
        }
        crc
    }

    fn parse_ogg_pages(mut data: &[u8]) -> Vec<(&[u8], Vec<&[u8]>)> {
        let mut pages = Vec::new();
        while !data.is_empty() {
            assert_eq!(&data[0..4], b"OggS");
            let n_segs = usize::from(data[26]);
            let lacing = &data[27..27 + n_segs];
            let body_len: usize = lacing.iter().map(|&b| usize::from(b)).sum();
            let page_len = 27 + n_segs + body_len;
            let page_bytes = &data[..page_len];
            let body = &page_bytes[27 + n_segs..];

            let mut packets = Vec::new();
            let mut offset = 0usize;
            let mut pkt_start = 0usize;
            for &seg in lacing {
                offset += usize::from(seg);
                if seg < 255 {
                    packets.push(&body[pkt_start..offset]);
                    pkt_start = offset;
                }
            }
            pages.push((page_bytes, packets));
            data = &data[page_len..];
        }
        pages
    }

    fn make_ogg_page(header_type: u8, granule: u64, serial: u32, seq: u32, packets: &[&[u8]]) -> Vec<u8> {
        let mut lacing = Vec::new();
        let mut body = Vec::new();
        for pkt in packets {
            let mut rem = pkt.len();
            while rem >= 255 {
                lacing.push(255u8);
                rem -= 255;
            }
            lacing.push(rem as u8);
            body.extend_from_slice(pkt);
        }
        let mut page = Vec::with_capacity(27 + lacing.len() + body.len());
        page.extend_from_slice(b"OggS");
        page.push(0);
        page.push(header_type);
        page.extend_from_slice(&granule.to_le_bytes());
        page.extend_from_slice(&serial.to_le_bytes());
        page.extend_from_slice(&seq.to_le_bytes());
        page.extend_from_slice(&0u32.to_le_bytes());
        page.push(lacing.len() as u8);
        page.extend_from_slice(&lacing);
        page.extend_from_slice(&body);
        let crc = ogg_crc32(&page);
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        page
    }

    fn rewrite_serial(page: &[u8], serial: u32) -> Vec<u8> {
        let mut out = page.to_vec();
        out[14..18].copy_from_slice(&serial.to_le_bytes());
        out[22..26].copy_from_slice(&0u32.to_le_bytes());
        let crc = ogg_crc32(&out);
        out[22..26].copy_from_slice(&crc.to_le_bytes());
        out
    }

    let seg1 = include_bytes!("fixtures/vorbis_seg1.ogg");
    let pages = parse_ogg_pages(seg1);
    let header_bos = pages[0].0;
    let header_setup = pages[1].0;
    let audio_packets = &pages[2].1;
    let pkt0 = audio_packets[0];
    let pkt1 = audio_packets[1];
    let pkt2 = audio_packets[2];
    let serial_a = u32::from_le_bytes(header_bos[14..18].try_into().unwrap());
    let serial_b = serial_a.wrapping_add(1);

    const PAGE_A_FRAMES: u64 = 384;
    const PAGE_AB_FRAMES: u64 = 1_408;
    const TOTAL_FRAMES: u64 = 1_920;

    let build_shifted_stream = |serial: u32, g0: u64, include_middle: bool, renumber_eos: bool| -> Vec<u8> {
        let bos = rewrite_serial(header_bos, serial);
        let setup = rewrite_serial(header_setup, serial);
        let page_a = make_ogg_page(0x00, g0 + PAGE_A_FRAMES, serial, 2, &[pkt0, pkt1]);
        let page_b = make_ogg_page(0x00, g0 + PAGE_AB_FRAMES, serial, 3, &[pkt1, pkt1]);
        let eos_seq = if include_middle || !renumber_eos { 4 } else { 3 };
        let page_c = make_ogg_page(0x04, g0 + TOTAL_FRAMES, serial, eos_seq, &[pkt2]);

        let mut out = Vec::new();
        out.extend_from_slice(&bos);
        out.extend_from_slice(&setup);
        out.extend_from_slice(&page_a);
        if include_middle {
            out.extend_from_slice(&page_b);
        }
        out.extend_from_slice(&page_c);
        out
    };

    // Baseline unshifted stream (G0 = 0) and exact Symphonia-computed initial Vorbis delay.
    let baseline_ogg = build_shifted_stream(serial_a, 0, true, false);
    let baseline_pcm = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &baseline_ogg,
        hint: Some("ogg"),
    })
    .expect("baseline multi-page Ogg/Vorbis must decode");
    assert_eq!(baseline_pcm.len() as u64, TOTAL_FRAMES);

    let probed = symphonia::default::get_probe()
        .probe(
            &symphonia::core::formats::probe::Hint::new(),
            symphonia::core::io::MediaSourceStream::new(
                Box::new(Cursor::new(baseline_ogg)),
                Default::default(),
            ),
            Default::default(),
            Default::default(),
        )
        .expect("probe baseline multi-page Ogg/Vorbis");
    let track = probed
        .default_track(symphonia::core::formats::TrackType::Audio)
        .expect("audio track");
    let delay = u64::from(track.delay.expect("multi-page Vorbis stream must report delay"));
    assert!(delay >= 2, "expected non-trivial Vorbis delay, got {delay}");

    // Cover all three positive-offset regimes: G0 > delay, G0 == delay, and 0 < G0 < delay.
    for g0 in [10_000_u64, delay, delay / 2] {
        let valid = build_shifted_stream(serial_a, g0, true, false);
        let decoded = prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &valid,
            hint: Some("ogg"),
        })
        .unwrap_or_else(|err| panic!("positive-offset Ogg/Vorbis (G0={g0}, delay={delay}) failed: {err:?}"));
        assert_eq!(decoded.len() as u64, TOTAL_FRAMES);
        assert_eq!(decoded, baseline_pcm);

        // Missing middle page (sequence gap) must fail.
        let missing_gap = build_shifted_stream(serial_a, g0, false, false);
        let err_gap = prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &missing_gap,
            hint: Some("ogg"),
        })
        .expect_err("positive-offset Ogg/Vorbis missing middle page (seq gap) must fail");
        assert!(matches!(err_gap, LlmError::AudioDecode { .. }), "G0={g0}: got {err_gap:?}");

        // Missing middle page with renumbered consecutive sequences + valid CRCs must fail via
        // frame-count validation (especially verifying 0 < G0 < delay does not silently bypass).
        let missing_renumbered = build_shifted_stream(serial_a, g0, false, true);
        let err_renum = prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &missing_renumbered,
            hint: Some("ogg"),
        })
        .expect_err("positive-offset Ogg/Vorbis missing renumbered middle page must fail");
        assert!(matches!(err_renum, LlmError::AudioDecode { .. }), "G0={g0}: got {err_renum:?}");

        // Chained positive-offset Ogg/Vorbis stream (distinct serials, both shifted) succeeds
        // and rejects truncation in the first segment.
        let seg_b = build_shifted_stream(serial_b, g0 + 5_000, true, false);
        let mut chained_valid = Vec::with_capacity(valid.len() + seg_b.len());
        chained_valid.extend_from_slice(&valid);
        chained_valid.extend_from_slice(&seg_b);
        let chained_pcm = prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &chained_valid,
            hint: Some("ogg"),
        })
        .unwrap_or_else(|err| panic!("chained positive-offset Ogg/Vorbis (G0={g0}) failed: {err:?}"));
        assert_eq!(chained_pcm.len() as u64, TOTAL_FRAMES * 2);

        let mut chained_truncated = Vec::with_capacity(missing_renumbered.len() + seg_b.len());
        chained_truncated.extend_from_slice(&missing_renumbered);
        chained_truncated.extend_from_slice(&seg_b);
        let err_chained = prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &chained_truncated,
            hint: Some("ogg"),
        })
        .expect_err("chained positive-offset Ogg/Vorbis with truncated first segment must fail");
        assert!(
            matches!(err_chained, LlmError::AudioDecode { .. }),
            "G0={g0}: got {err_chained:?}"
        );
    }
}

#[test]
fn prepare_whisper_pcm_handles_ultra_low_sample_rate_without_oversized_fft() {
    // 1-sample / 46-byte 1 Hz mono PCM16 WAV (ratio 1 -> 16,000) must bypass FFT and use
    // FixedAsync::Output sinc upsampling without allocating an oversized FFT.
    let wav_1hz_i16 = encode_wav_i16(&[8_192_i16], 1, 1);
    assert_eq!(wav_1hz_i16.len(), 46, "expected 46-byte 1-sample PCM16 WAV");
    let pcm_from_i16_wav = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: &wav_1hz_i16,
        hint: Some("wav"),
    })
    .expect("1 Hz single-sample PCM16 WAV should resample cleanly to 16 kHz");
    assert_eq!(pcm_from_i16_wav.len(), WHISPER_SAMPLE_RATE as usize);
    assert!(pcm_from_i16_wav.iter().all(|s| s.is_finite()));

    // Controls at standard rates (0.1 s -> 1,600 samples at 16 kHz).
    for rate in [8_000_u32, 22_050, 44_100, 48_000] {
        let frames = (rate / 10) as usize;
        let samples: Vec<f32> = (0..frames)
            .map(|i| 0.3 * (TAU * 440.0 * (i as f32 / rate as f32)).sin())
            .collect();
        let resampled = prepare_whisper_pcm(AudioInput::PcmF32 {
            samples: &samples,
            sample_rate: rate,
            channels: 1,
        })
        .unwrap_or_else(|err| panic!("standard rate {rate} Hz failed: {err:?}"));
        assert_eq!(
            resampled.len(),
            1_600,
            "expected 1600 resampled frames for 0.1s at {rate} Hz, got {}",
            resampled.len()
        );
        assert!(resampled.iter().all(|s| s.is_finite()));
    }
}

#[test]
fn prepare_whisper_pcm_blocks_wav_hint_and_leading_garbage_bypass_for_ogg_and_wav() {
    let seg1 = include_bytes!("fixtures/vorbis_seg1.ogg");
    let seg2 = include_bytes!("fixtures/vorbis_seg2.ogg");

    let expected_seg1 = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: seg1,
        hint: Some("ogg"),
    })
    .expect("valid Ogg/Vorbis should decode normally");

    // 1. Valid Ogg/Vorbis mislabeled with `.wav` hint or extension still decodes cleanly.
    let mislabeled_valid_bytes = prepare_whisper_pcm(AudioInput::EncodedBytes {
        bytes: seg1,
        hint: Some("wav"),
    })
    .expect("valid Ogg/Vorbis with wav hint must still decode");
    assert_eq!(mislabeled_valid_bytes, expected_seg1);

    let mut temp_valid_wav_ext = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .expect("create temp .wav-named valid ogg");
    std::io::Write::write_all(&mut temp_valid_wav_ext, seg1).expect("write valid ogg");
    let mislabeled_valid_file = prepare_whisper_pcm(AudioInput::File(temp_valid_wav_ext.path()))
        .expect("valid Ogg/Vorbis file with .wav extension must still decode");
    assert_eq!(mislabeled_valid_file, expected_seg1);

    // 2. Corrupt OGG (trailing garbage OR corrupt chained link 2) disguised with `.wav` hint/ext
    //    must be rejected with AudioDecode by validate_ogg_container.
    let mut trailing_garbage_ogg = seg1.to_vec();
    trailing_garbage_ogg.extend_from_slice(b"CORRUPT_TAIL");

    let mut corrupt_link2_ogg = Vec::with_capacity(seg1.len() + seg2.len());
    corrupt_link2_ogg.extend_from_slice(seg1);
    corrupt_link2_ogg.extend_from_slice(seg2);
    let last_idx = corrupt_link2_ogg.len() - 1;
    corrupt_link2_ogg[last_idx] ^= 0xFF;

    for (label, corrupt_ogg) in [
        ("trailing garbage OGG", &trailing_garbage_ogg),
        ("corrupt chained link 2 OGG", &corrupt_link2_ogg),
    ] {
        let bytes_err = prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: corrupt_ogg,
            hint: Some("wav"),
        })
        .unwrap_err();
        assert!(
            matches!(bytes_err, LlmError::AudioDecode { .. }),
            "{label} bytes with wav hint must return AudioDecode, got {bytes_err:?}"
        );

        let mut temp_corrupt_wav_ext = tempfile::Builder::new()
            .suffix(".wav")
            .tempfile()
            .expect("create temp .wav-named corrupt ogg");
        std::io::Write::write_all(&mut temp_corrupt_wav_ext, corrupt_ogg).expect("write corrupt ogg");
        let file_err = prepare_whisper_pcm(AudioInput::File(temp_corrupt_wav_ext.path())).unwrap_err();
        assert!(
            matches!(file_err, LlmError::AudioDecode { .. }),
            "{label} .wav file must return AudioDecode, got {file_err:?}"
        );

        // 3. Prefixing `[0x00]` leading non-magic byte must NOT bypass validate_ogg_container.
        let mut prefixed_ogg = Vec::with_capacity(1 + corrupt_ogg.len());
        prefixed_ogg.push(0x00);
        prefixed_ogg.extend_from_slice(corrupt_ogg);
        let prefixed_bytes_err = prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &prefixed_ogg,
            hint: None,
        })
        .unwrap_err();
        assert!(
            matches!(prefixed_bytes_err, LlmError::AudioDecode { .. }),
            "{label} with leading [0x00] bytes must return AudioDecode, got {prefixed_bytes_err:?}"
        );

        let mut temp_prefixed_ogg = tempfile::Builder::new()
            .suffix(".bin")
            .tempfile()
            .expect("create temp prefixed ogg");
        std::io::Write::write_all(&mut temp_prefixed_ogg, &prefixed_ogg).expect("write prefixed ogg");
        let prefixed_file_err = prepare_whisper_pcm(AudioInput::File(temp_prefixed_ogg.path())).unwrap_err();
        assert!(
            matches!(prefixed_file_err, LlmError::AudioDecode { .. }),
            "{label} with leading [0x00] file must return AudioDecode, got {prefixed_file_err:?}"
        );
    }

    // 4. Prefixing `[0x00]` leading non-magic byte onto malformed WAV (bad block_align or wrong
    //    `fact` frame count) must NOT bypass inspect_wav_stream.
    let stereo_pcm = sine_wave_i16_stereo(WHISPER_SAMPLE_RATE, 0.1, 440.0, 0.25);
    let mut bad_align_wav = encode_wav_i16(&stereo_pcm, WHISPER_SAMPLE_RATE, 2);
    // Offset 32..34 in standard 44-byte PCM WAV header is `wBlockAlign` (valid = 4, corrupt = 5).
    bad_align_wav[32..34].copy_from_slice(&5_u16.to_le_bytes());

    let actual_frames = 1_600_usize;
    let data_bytes_len = (actual_frames * 4) as u32;
    let riff_size = 4 + (8 + 16) + 12 + (8 + data_bytes_len);
    let mut bad_fact_wav = Vec::with_capacity((riff_size + 8) as usize);
    bad_fact_wav.extend_from_slice(b"RIFF");
    bad_fact_wav.extend_from_slice(&riff_size.to_le_bytes());
    bad_fact_wav.extend_from_slice(b"WAVE");
    bad_fact_wav.extend_from_slice(b"fmt ");
    bad_fact_wav.extend_from_slice(&16u32.to_le_bytes());
    bad_fact_wav.extend_from_slice(&3u16.to_le_bytes()); // WAVE_FORMAT_IEEE_FLOAT
    bad_fact_wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    bad_fact_wav.extend_from_slice(&WHISPER_SAMPLE_RATE.to_le_bytes());
    bad_fact_wav.extend_from_slice(&(WHISPER_SAMPLE_RATE * 4).to_le_bytes());
    bad_fact_wav.extend_from_slice(&4u16.to_le_bytes());
    bad_fact_wav.extend_from_slice(&32u16.to_le_bytes());
    bad_fact_wav.extend_from_slice(b"fact");
    bad_fact_wav.extend_from_slice(&4u32.to_le_bytes());
    bad_fact_wav.extend_from_slice(&9_999_u32.to_le_bytes()); // mismatched fact frame count
    bad_fact_wav.extend_from_slice(b"data");
    bad_fact_wav.extend_from_slice(&data_bytes_len.to_le_bytes());
    for i in 0..actual_frames {
        let sample = 0.25 * (TAU * 440.0 * (i as f32 / WHISPER_SAMPLE_RATE as f32)).sin();
        bad_fact_wav.extend_from_slice(&sample.to_le_bytes());
    }

    for (label, malformed_wav) in [
        ("bad block_align WAV", &bad_align_wav),
        ("mismatched fact WAV", &bad_fact_wav),
    ] {
        let mut prefixed_wav = Vec::with_capacity(1 + malformed_wav.len());
        prefixed_wav.push(0x00);
        prefixed_wav.extend_from_slice(malformed_wav);

        let bytes_err = prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &prefixed_wav,
            hint: None,
        })
        .unwrap_err();
        assert!(
            matches!(bytes_err, LlmError::AudioDecode { .. }),
            "{label} with leading [0x00] bytes must return AudioDecode, got {bytes_err:?}"
        );

        let mut temp_prefixed_wav = tempfile::Builder::new()
            .suffix(".bin")
            .tempfile()
            .expect("create temp prefixed wav");
        std::io::Write::write_all(&mut temp_prefixed_wav, &prefixed_wav).expect("write prefixed wav");
        let file_err = prepare_whisper_pcm(AudioInput::File(temp_prefixed_wav.path())).unwrap_err();
        assert!(
            matches!(file_err, LlmError::AudioDecode { .. }),
            "{label} with leading [0x00] file must return AudioDecode, got {file_err:?}"
        );
    }
}

#[test]
fn whisper_session_load_file_handles_bmp_and_non_bmp_unicode_paths_and_rejects_truncated() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let unicode_dir = tmp.path().join("模型_😀_𠮷");
    std::fs::create_dir_all(&unicode_dir).expect("create BMP + non-BMP Unicode directory");

    let valid_model_bytes = build_minimal_whisper_ggml(false);
    let valid_path = unicode_dir.join("ggml-tiny.bin");
    std::fs::write(&valid_path, &valid_model_bytes).expect("write valid GGML model at Unicode path");

    let session = WhisperSession::load_file(&valid_path, WhisperConfig::default())
        .expect("WhisperSession::load_file must stream valid GGML model from non-BMP Unicode path");
    assert_eq!(session.active_provider(), ExecutionProvider::Cpu);

    let pcm_1s = vec![0.0_f32; WHISPER_SAMPLE_RATE as usize];
    let result = session
        .transcribe_pcm_16k(&pcm_1s, &TranscribeOptions::default())
        .expect("transcribing 1s 16 kHz PCM from Unicode-path session must succeed");
    assert_eq!(result.duration_ms, 1_000);

    // Control: truncated GGML model at the exact same Unicode path must fail cleanly with ModelLoad.
    let truncated_path = unicode_dir.join("ggml-tiny-truncated.bin");
    std::fs::write(&truncated_path, &valid_model_bytes[..valid_model_bytes.len() / 2])
        .expect("write truncated GGML model at Unicode path");
    let err = WhisperSession::load_file(&truncated_path, WhisperConfig::default())
        .err()
        .expect("truncated GGML model at Unicode path must fail");
    assert!(matches!(err, LlmError::ModelLoad { .. }), "got {err:?}");
}

#[test]
fn whisper_audio_and_ggml_regressions_riff_bounds_ogg_eos_rubato_and_graph_layer_limit() {
    // 1. Rubato FFT resampling of 87 frames at 92,800 Hz must match exact integer target (15 frames, not 16).
    let pcm_92800 = vec![0.1_f32; 87];
    let resampled = prepare_whisper_pcm(AudioInput::PcmF32 {
        samples: &pcm_92800,
        sample_rate: 92_800,
        channels: 1,
    })
    .expect("87 frames at 92800 Hz should resample cleanly");
    assert_eq!(resampled.len(), 15);

    // 2. WAV whose declared RIFF size is 4 (placing fmt/data outside declared container bounds) must fail.
    let mut bad_riff_wav = Vec::new();
    {
        let spec = WavSpec {
            channels: 1,
            sample_rate: WHISPER_SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut writer = WavWriter::new(Cursor::new(&mut bad_riff_wav), spec).expect("wav writer");
        for _ in 0..320 {
            writer.write_sample(0_i16).expect("write sample");
        }
        writer.finalize().expect("finalize wav");
    }
    bad_riff_wav[4..8].copy_from_slice(&4u32.to_le_bytes());
    assert!(matches!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &bad_riff_wav,
            hint: Some("wav"),
        }),
        Err(LlmError::AudioDecode { .. })
    ));

    // 2b. Non-`data` subchunk (`JUNK`) declaring `u32::MAX` size past RIFF bounds must fail.
    let mut bad_junk_wav = Vec::new();
    {
        let spec = WavSpec {
            channels: 1,
            sample_rate: WHISPER_SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut writer = WavWriter::new(Cursor::new(&mut bad_junk_wav), spec).expect("wav writer");
        for _ in 0..320 {
            writer.write_sample(0_i16).expect("write sample");
        }
        writer.finalize().expect("finalize wav");
    }
    bad_junk_wav.extend_from_slice(b"JUNK");
    bad_junk_wav.extend_from_slice(&u32::MAX.to_le_bytes());
    let new_riff_size = (bad_junk_wav.len() - 8) as u32;
    bad_junk_wav[4..8].copy_from_slice(&new_riff_size.to_le_bytes());
    assert!(matches!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &bad_junk_wav,
            hint: Some("wav"),
        }),
        Err(LlmError::AudioDecode { .. })
    ));

    // 3. Ogg EOS page ending with an incomplete packet (trailing 255 lacing byte) must be rejected.
    let make_ogg_crc = |page: &[u8]| -> u32 {
        let mut crc = 0u32;
        for &byte in page {
            crc ^= u32::from(byte) << 24;
            for _ in 0..8 {
                crc = if (crc & 0x8000_0000) != 0 {
                    (crc << 1) ^ 0x04c1_1db7
                } else {
                    crc << 1
                };
            }
        }
        crc
    };
    let mut eos_incomplete = Vec::new();
    eos_incomplete.extend_from_slice(b"OggS");
    eos_incomplete.push(0); // version
    eos_incomplete.push(0x06); // BOS | EOS
    eos_incomplete.extend_from_slice(&0u64.to_le_bytes());
    eos_incomplete.extend_from_slice(&1u32.to_le_bytes());
    eos_incomplete.extend_from_slice(&0u32.to_le_bytes());
    eos_incomplete.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder
    eos_incomplete.push(1); // 1 segment
    eos_incomplete.push(255); // lacing 255 -> unterminated packet on EOS
    eos_incomplete.extend_from_slice(&[0u8; 255]);
    let crc = make_ogg_crc(&eos_incomplete);
    eos_incomplete[22..26].copy_from_slice(&crc.to_le_bytes());
    assert!(matches!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &eos_incomplete,
            hint: Some("ogg"),
        }),
        Err(LlmError::AudioDecode { .. })
    ));

    // 4. GGML model exceeding GGML's fixed WHISPER_MAX_NODES compute-graph layer budget (`n_text_layer = 65`)
    //    must be rejected with `LlmError::ModelLoad` before `whisper_init_state`.
    let mut over_layer_header = Vec::with_capacity(48);
    over_layer_header.extend_from_slice(&0x6767_6d6c_u32.to_le_bytes());
    for val in [51_864_i32, 16, 4, 1, 1, 16, 4, 1, 65, 80, 1] {
        over_layer_header.extend_from_slice(&val.to_le_bytes());
    }
    assert!(matches!(
        WhisperSession::load_bytes(&over_layer_header, WhisperConfig::default()),
        Err(LlmError::ModelLoad { .. })
    ));
}

#[test]
fn prepare_whisper_pcm_rejects_duplicate_or_misordered_wav_fmt_and_data_chunks() {
    fn build_raw_wav(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"WAVE");
        for (id, payload) in chunks {
            body.extend_from_slice(*id);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
            if payload.len() % 2 == 1 {
                body.push(0);
            }
        }
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    // 16 kHz, 2 ch, 16-bit PCM -> frame_bytes = 4.
    let mut fmt_stereo_16 = [0u8; 16];
    fmt_stereo_16[0..2].copy_from_slice(&1u16.to_le_bytes()); // PCM
    fmt_stereo_16[2..4].copy_from_slice(&2u16.to_le_bytes()); // 2 channels
    fmt_stereo_16[4..8].copy_from_slice(&16_000u32.to_le_bytes());
    fmt_stereo_16[8..12].copy_from_slice(&64_000u32.to_le_bytes());
    fmt_stereo_16[12..14].copy_from_slice(&4u16.to_le_bytes()); // block_align
    fmt_stereo_16[14..16].copy_from_slice(&16u16.to_le_bytes());

    // Valid control: single fmt followed by single aligned data chunk succeeds.
    let valid_wav = build_raw_wav(&[(b"fmt ", &fmt_stereo_16), (b"data", &[0u8; 8])]);
    assert!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &valid_wav,
            hint: Some("wav"),
        })
        .is_ok()
    );

    // 1. Duplicate data chunk where first data is unaligned (6 bytes) and second is aligned (8 bytes).
    let dup_data_wav = build_raw_wav(&[
        (b"fmt ", &fmt_stereo_16),
        (b"data", &[0u8; 6]),
        (b"data", &[0u8; 8]),
    ]);
    assert!(matches!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &dup_data_wav,
            hint: Some("wav"),
        }),
        Err(LlmError::AudioDecode { .. })
    ));

    // 2. Trailing duplicate fmt chunk after data.
    let trailing_fmt_wav = build_raw_wav(&[
        (b"fmt ", &fmt_stereo_16),
        (b"data", &[0u8; 8]),
        (b"fmt ", &fmt_stereo_16),
    ]);
    assert!(matches!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &trailing_fmt_wav,
            hint: Some("wav"),
        }),
        Err(LlmError::AudioDecode { .. })
    ));

    // 3. data chunk appearing before fmt chunk.
    let misordered_wav = build_raw_wav(&[(b"data", &[0u8; 8]), (b"fmt ", &fmt_stereo_16)]);
    assert!(matches!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &misordered_wav,
            hint: Some("wav"),
        }),
        Err(LlmError::AudioDecode { .. })
    ));

    // 4. Duplicate fact chunks where a second valid fact (2 frames) tries to overwrite an earlier
    //    mismatched fact (3 frames) on a 2-frame WAV must be rejected.
    let dup_fact_wav = build_raw_wav(&[
        (b"fmt ", &fmt_stereo_16),
        (b"fact", &3u32.to_le_bytes()),
        (b"fact", &2u32.to_le_bytes()),
        (b"data", &[0u8; 8]),
    ]);
    assert!(matches!(
        prepare_whisper_pcm(AudioInput::EncodedBytes {
            bytes: &dup_fact_wav,
            hint: Some("wav"),
        }),
        Err(LlmError::AudioDecode { .. })
    ));
}
