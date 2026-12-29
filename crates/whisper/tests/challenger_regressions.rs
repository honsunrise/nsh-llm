//! Challenger concurrency, audio resampling differential, and boundary probes for `nsh-whisper`.

mod ggml_builder;

use std::f64::consts::TAU;
use std::sync::{Arc, Barrier};

use ggml_builder::build_minimal_whisper_ggml;
use nsh_llm_common::{LlmError, compiled_whisper_eps};
use nsh_whisper::{
    AudioInput, TranscribeOptions, WHISPER_SAMPLE_RATE, WhisperConfig, WhisperSession, prepare_whisper_pcm,
};

/// Computes the DFT magnitude at a given frequency `freq_hz` (in 16 kHz signal) using naive f64 trig.
fn dft_magnitude_at(samples: &[f32], sample_rate: f64, freq_hz: f64) -> f64 {
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    let n = samples.len() as f64;
    for (idx, &s) in samples.iter().enumerate() {
        let phase = TAU * freq_hz * (idx as f64) / sample_rate;
        let sf = f64::from(s);
        re += sf * phase.cos();
        im -= sf * phase.sin();
    }
    (re * re + im * im).sqrt() / n
}

fn generate_sine_pcm(sample_rate: u32, frames: usize, channels: u16, freq_hz: f64, amp: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * usize::from(channels));
    for i in 0..frames {
        let t = (i as f64) / f64::from(sample_rate);
        let sample = ((TAU * freq_hz * t).sin() as f32) * amp;
        for _ in 0..channels {
            out.push(sample);
        }
    }
    out
}

#[test]
fn concurrent_whisper_transcribe_pcm_16k_on_shared_session() {
    let model = build_minimal_whisper_ggml(true);
    let session = Arc::new(WhisperSession::load_bytes(&model, WhisperConfig::default()).expect("load GGML"));

    let threads = 6;
    let barrier = Arc::new(Barrier::new(threads));

    std::thread::scope(|s| {
        for tid in 0..threads {
            let sess = Arc::clone(&session);
            let b = Arc::clone(&barrier);
            s.spawn(move || {
                b.wait();
                for iter in 0..3 {
                    let freq = 300.0 + (tid * 40 + iter * 10) as f64;
                    let pcm = generate_sine_pcm(WHISPER_SAMPLE_RATE, 16_000, 1, freq, 0.25);
                    let opts = TranscribeOptions {
                        language: Some("en".to_owned()),
                        threads: Some(1),
                        ..TranscribeOptions::default()
                    };
                    let res = sess
                        .transcribe_pcm_16k(&pcm, &opts)
                        .expect("concurrent transcribe_pcm_16k");
                    assert_eq!(res.duration_ms, 1_000);
                    assert_eq!(res.active_provider, sess.active_provider());
                    assert!(compiled_whisper_eps().contains(&res.active_provider));
                    for seg in &res.segments {
                        assert!(seg.start_ms >= 0);
                        assert!(seg.start_ms <= seg.end_ms);
                        assert!(seg.end_ms <= 1_000);
                    }
                }
            });
        }
    });
}

#[test]
fn concurrent_whisper_independent_sessions_transcribe_cleanly() {
    let model = Arc::new(build_minimal_whisper_ggml(true));
    let threads = 6;
    let barrier = Arc::new(Barrier::new(threads));

    std::thread::scope(|s| {
        for tid in 0..threads {
            let model_ref = Arc::clone(&model);
            let b = Arc::clone(&barrier);
            s.spawn(move || {
                b.wait();
                let session =
                    WhisperSession::load_bytes(&model_ref, WhisperConfig::default()).expect("load session");
                let lang = match tid % 3 {
                    0 => Some("en".to_owned()),
                    1 => Some("zh".to_owned()),
                    _ => None,
                };
                for iter in 0..2 {
                    let freq = 260.0 + (tid * 35 + iter * 15) as f64;
                    let pcm = generate_sine_pcm(WHISPER_SAMPLE_RATE, 16_000, 1, freq, 0.2);
                    let opts = TranscribeOptions {
                        language: lang.clone(),
                        threads: Some(1),
                        initial_prompt: Some(" hello world ".to_owned()),
                        ..TranscribeOptions::default()
                    };
                    let res = session
                        .transcribe_pcm_16k(&pcm, &opts)
                        .expect("independent session concurrent transcribe");
                    assert_eq!(res.duration_ms, 1_000);
                    assert_eq!(res.active_provider, session.active_provider());
                    assert!(compiled_whisper_eps().contains(&res.active_provider));
                }
            });
        }
    });
}

#[test]
fn repeated_whisper_load_transcribe_drop_loop_is_stable() {
    let model = build_minimal_whisper_ggml(false);
    let pcm = generate_sine_pcm(WHISPER_SAMPLE_RATE, 16_000, 1, 440.0, 0.2);

    for _ in 0..20 {
        let session = WhisperSession::load_bytes(&model, WhisperConfig::default()).expect("load GGML");
        let res = session
            .transcribe_pcm_16k(&pcm, &TranscribeOptions::default())
            .expect("transcribe in loop");
        assert_eq!(res.duration_ms, 1_000);
    }
}

#[test]
fn prepare_whisper_pcm_dft_frequency_and_duration_across_rates_and_5_1_channels() {
    let test_freq = 440.0_f64;
    let target_amp = 0.5_f32;

    for (rate, frames, channels) in [
        (44_100_u32, 44_100_usize, 1_u16), // 1.0s mono 44.1 kHz (non-integer ratio 160/441)
        (22_050_u32, 22_050_usize, 2_u16), // 1.0s stereo 22.05 kHz
        (48_000_u32, 48_000_usize, 6_u16), // 1.0s 5.1 surround 48 kHz
        (44_100_u32, 44_100_usize, 6_u16), // 1.0s 5.1 surround 44.1 kHz
        (44_101_u32, 44_101_usize, 1_u16), // 1.0s prime rate via sinc
    ] {
        let samples = generate_sine_pcm(rate, frames, channels, test_freq, target_amp);
        let resampled = prepare_whisper_pcm(AudioInput::PcmF32 {
            samples: &samples,
            sample_rate: rate,
            channels,
        })
        .unwrap_or_else(|e| panic!("resampling {rate} Hz {channels}ch failed: {e:?}"));

        let expected_len = ((frames as f64) * 16_000.0 / f64::from(rate)).round() as usize;
        let len_diff = resampled.len().abs_diff(expected_len);
        assert!(
            len_diff <= 2,
            "rate={rate} ch={channels}: expected ~{expected_len} samples, got {}",
            resampled.len()
        );
        assert!(resampled.iter().all(|s| s.is_finite()));

        // DFT peak check: energy at 440 Hz should dominate off-target frequencies (200 Hz, 880 Hz, 1500 Hz).
        // For a real sine wave of amplitude A, single-sided DFT bin magnitude is ~ A / 2 = 0.25.
        let mag_target = dft_magnitude_at(&resampled, 16_000.0, test_freq);
        let mag_low = dft_magnitude_at(&resampled, 16_000.0, 200.0);
        let mag_harmonic = dft_magnitude_at(&resampled, 16_000.0, 880.0);
        let mag_high = dft_magnitude_at(&resampled, 16_000.0, 1500.0);

        assert!(
            mag_target > 0.20,
            "rate={rate} ch={channels}: weak 440 Hz DFT magnitude {mag_target}"
        );
        assert!(
            mag_target > mag_low * 20.0 && mag_target > mag_harmonic * 20.0 && mag_target > mag_high * 20.0,
            "rate={rate} ch={channels}: DFT peak not clean: target={mag_target}, low={mag_low}, harm={mag_harmonic}, high={mag_high}"
        );
    }
}

#[test]
fn prepare_whisper_pcm_5_1_channel_downmix_exact_mean() {
    // 6-channel 16 kHz frame: [1.0, -0.4, 0.2, 0.0, 0.8, 0.2] -> mean = 1.8 / 6 = 0.3
    let frame = [1.0_f32, -0.4, 0.2, 0.0, 0.8, 0.2];
    let mono = prepare_whisper_pcm(AudioInput::PcmF32 {
        samples: &frame,
        sample_rate: WHISPER_SAMPLE_RATE,
        channels: 6,
    })
    .expect("6-channel 16k PCM should downmix");
    assert_eq!(mono.len(), 1);
    assert!((mono[0] - 0.3).abs() < 1e-6);
}

#[test]
fn prepare_whisper_pcm_single_sample_and_long_tail_padding_boundaries() {
    // Single sample at 16 kHz succeeds cleanly.
    let single_16k = prepare_whisper_pcm(AudioInput::PcmF32 {
        samples: &[0.25],
        sample_rate: WHISPER_SAMPLE_RATE,
        channels: 1,
    })
    .expect("single sample at 16k should succeed");
    assert_eq!(single_16k, vec![0.25]);

    // Single sample at 48 kHz, 44.1 kHz, 22.05 kHz, and 44.101 kHz (output len < 1 sample -> check behavior!).
    for rate in [48_000_u32, 44_100, 22_050, 44_101] {
        let res = prepare_whisper_pcm(AudioInput::PcmF32 {
            samples: &[0.25],
            sample_rate: rate,
            channels: 1,
        });
        match res {
            Ok(out) => {
                assert!(!out.is_empty());
                assert!(out.iter().all(|s| s.is_finite()));
            },
            Err(err) => {
                // Report if single-sample non-16k audio errors instead of returning 1 sample!
                eprintln!("NOTE: single-sample at {rate} Hz returned Err: {err:?}");
                assert!(matches!(err, LlmError::AudioDecode { .. }));
            },
        }
    }

    // Long non-chunk-aligned audio at 44,100 Hz (5 seconds + 37 samples = 220,537 samples).
    let long_frames = 44_100 * 5 + 37;
    let long_samples = generate_sine_pcm(44_100, long_frames, 1, 1_000.0, 0.4);
    let resampled_long = prepare_whisper_pcm(AudioInput::PcmF32 {
        samples: &long_samples,
        sample_rate: 44_100,
        channels: 1,
    })
    .expect("long 44.1k audio should resample cleanly");

    let expected_long = ((long_frames as f64) * 16_000.0 / 44_100.0).round() as usize;
    assert!(
        resampled_long.len().abs_diff(expected_long) <= 2,
        "long 44.1k len mismatch: got {}, expected ~{expected_long}",
        resampled_long.len()
    );
    let mag_1k = dft_magnitude_at(&resampled_long, 16_000.0, 1_000.0);
    let mag_500 = dft_magnitude_at(&resampled_long, 16_000.0, 500.0);
    assert!(mag_1k > 0.15 && mag_1k > mag_500 * 20.0);
}

#[test]
fn whisper_session_single_sample_16k_transcribe_boundary() {
    let model = build_minimal_whisper_ggml(false);
    let session = WhisperSession::load_bytes(&model, WhisperConfig::default()).expect("load GGML");

    let res = session
        .transcribe_pcm_16k(&[0.1], &TranscribeOptions::default())
        .expect("single sample 16k should pad to 1s and succeed");
    assert_eq!(res.duration_ms, 0);
    for seg in &res.segments {
        assert_eq!(seg.start_ms, 0);
        assert_eq!(seg.end_ms, 0);
    }
}

#[test]
fn vulkan_build_script_tracks_validate_env_and_clears_cmake_probe_cache() {
    let build_rs = include_str!("../build.rs");
    assert!(
        build_rs.contains(r#"println!("cargo:rerun-if-env-changed=GGML_VULKAN_VALIDATE");"#),
        "build.rs must rerun when GGML_VULKAN_VALIDATE changes"
    );
    assert!(
        build_rs.contains(r#".std("c++17")"#),
        "build.rs must pass explicit C++17 standard for macOS Apple Clang compatibility"
    );
    assert!(
        build_rs.contains(r#"println!("cargo:rerun-if-changed={}", toolchain_path.display());"#),
        "build.rs must rerun when CMAKE_TOOLCHAIN_FILE content changes in place"
    );
    assert!(
        build_rs.contains(r#"CARGO_CFG_WINDOWS"#),
        "build.rs must gate pkg-config on target OS (CARGO_CFG_WINDOWS) rather than host cfg"
    );
    let remove_pos = build_rs
        .find("remove_dir_all(&build_dir)")
        .expect("build.rs must clear CMake probe build_dir before invoking cmake");
    let cmake_pos = build_rs
        .find(r#"Command::new("cmake")"#)
        .expect("build.rs must invoke cmake");
    assert!(remove_pos < cmake_pos, "build.rs must clear build_dir before spawning cmake");

    // Run real CMake when installed to confirm stale CMakeCache.txt would otherwise retain the
    // first toolchain's Vulkan_INCLUDE_DIR while clearing `build_dir` picks up the new toolchain.
    if std::process::Command::new("cmake")
        .arg("--version")
        .output()
        .is_err()
    {
        return;
    }

    let tmp = tempfile::tempdir().expect("create tempdir");
    let probe_dir = tmp.path().join("vk_include_probe");
    let build_dir = probe_dir.join("build");
    let inc_a = tmp.path().join("sdk_a").join("include");
    let inc_b = tmp.path().join("sdk_b").join("include");
    std::fs::create_dir_all(inc_a.join("vulkan")).expect("create sdk_a include");
    std::fs::create_dir_all(inc_b.join("vulkan")).expect("create sdk_b include");
    std::fs::write(inc_a.join("vulkan").join("vulkan.h"), "/* sdk a */\n").expect("write header a");
    std::fs::write(inc_b.join("vulkan").join("vulkan.h"), "/* sdk b */\n").expect("write header b");
    std::fs::create_dir_all(&probe_dir).expect("create probe_dir");

    let cmake_lists = "\
cmake_minimum_required(VERSION 3.16)
project(nsh_vk_include_probe LANGUAGES NONE)
find_package(Vulkan QUIET)
if(Vulkan_INCLUDE_DIRS)
  message(STATUS \"NSH_VK_INC=${Vulkan_INCLUDE_DIRS}\")
elseif(Vulkan_INCLUDE_DIR)
  message(STATUS \"NSH_VK_INC=${Vulkan_INCLUDE_DIR}\")
endif()
";
    std::fs::write(probe_dir.join("CMakeLists.txt"), cmake_lists).expect("write CMakeLists.txt");

    let toolchain_a = tmp.path().join("toolchain_a.cmake");
    let toolchain_b = tmp.path().join("toolchain_b.cmake");
    let sdk_a_cmake = tmp.path().join("sdk_a").to_string_lossy().replace('\\', "/");
    let sdk_b_cmake = tmp.path().join("sdk_b").to_string_lossy().replace('\\', "/");
    let inc_a_canon = std::fs::canonicalize(&inc_a).expect("canonicalize inc_a");
    let inc_b_canon = std::fs::canonicalize(&inc_b).expect("canonicalize inc_b");
    std::fs::write(
        &toolchain_a,
        format!("set(Vulkan_ROOT \"{sdk_a_cmake}\")\nset(CMAKE_PREFIX_PATH \"{sdk_a_cmake}\")\n"),
    )
    .expect("write toolchain_a");
    std::fs::write(
        &toolchain_b,
        format!("set(Vulkan_ROOT \"{sdk_b_cmake}\")\nset(CMAKE_PREFIX_PATH \"{sdk_b_cmake}\")\n"),
    )
    .expect("write toolchain_b");
    let run_probe = |toolchain: &std::path::Path| -> std::path::PathBuf {
        let out = std::process::Command::new("cmake")
            .arg("-S")
            .arg(&probe_dir)
            .arg("-B")
            .arg(&build_dir)
            .arg(format!("-DCMAKE_TOOLCHAIN_FILE={}", toolchain.display()))
            .env_remove("VULKAN_SDK")
            .output()
            .expect("invoke cmake");
        assert!(
            out.status.success(),
            "cmake probe failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let inc = String::from_utf8_lossy(&out.stdout)
            .lines()
            .find_map(|line| line.split("NSH_VK_INC=").nth(1))
            .expect("expected NSH_VK_INC output")
            .trim()
            .to_owned();
        std::fs::canonicalize(&inc).expect("canonicalize probed Vulkan include dir")
    };

    assert_eq!(run_probe(&toolchain_a), inc_a_canon);
    // Updating the toolchain in place without clearing `build_dir` reuses stale `Vulkan_INCLUDE_DIR`
    // from `CMakeCache.txt`.
    std::fs::write(
        &toolchain_a,
        format!("set(Vulkan_ROOT \"{sdk_b_cmake}\")\nset(CMAKE_PREFIX_PATH \"{sdk_b_cmake}\")\n"),
    )
    .expect("update toolchain_a to sdk_b");
    assert_eq!(run_probe(&toolchain_a), inc_a_canon);
    // After clearing `build_dir` (as `build.rs` does), both the updated toolchain and a distinct
    // toolchain file pick up `sdk_b` cleanly without stale cache reuse.
    std::fs::remove_dir_all(&build_dir).expect("clear CMake probe build_dir");
    assert_eq!(run_probe(&toolchain_a), inc_b_canon);
    std::fs::remove_dir_all(&build_dir).expect("clear CMake probe build_dir before switching toolchain");
    assert_eq!(run_probe(&toolchain_b), inc_b_canon);
}
