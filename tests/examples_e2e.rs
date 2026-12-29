//! Headless NSH E2E tests verifying every example application under `examples/`.

#![cfg(all(feature = "onnx", feature = "whisper"))]

#[path = "../crates/whisper/tests/ggml_builder.rs"]
mod ggml_builder;
#[path = "../crates/onnx/tests/onnx_builder.rs"]
mod onnx_builder;

use std::f32::consts::TAU;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use hound::{SampleFormat, WavSpec, WavWriter};
use nsh_testing::{TestRun, TestStatus, compiler, run_file};

fn example_src_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join(name)
}

fn copy_example_sources(example_name: &str, dest_dir: &Path) {
    let src_dir = example_src_dir(example_name);
    std::fs::create_dir_all(dest_dir).expect("create staged example dir");
    for filename in ["nsh.json", "tsconfig.json", "App.tsx", "App.test.tsx"] {
        let src = src_dir.join(filename);
        let dst = dest_dir.join(filename);
        std::fs::copy(&src, &dst)
            .unwrap_or_else(|err| panic!("copy '{}' -> '{}': {err}", src.display(), dst.display()));
    }
}

fn run_staged_example(staged_dir: &Path, work_dir: PathBuf) {
    let ui_sets = vec![nsh_llm::registry()];
    let run = TestRun {
        ui_sets: ui_sets.clone(),
        compile: compiler(ui_sets),
        work_dir,
        filters: Vec::new(),
        only_tests: None,
        bail: None,
        retry: 0,
        trace: None,
        host: None,
        target: None,
        page_host: None,
    };
    let results = run_file(&run, &staged_dir.join("App.test.tsx"), &mut |_| {})
        .unwrap_or_else(|err| panic!("run example test in '{}': {err:?}", staged_dir.display()));
    assert!(!results.is_empty(), "expected at least one test in '{}'", staged_dir.display());
    let failures: Vec<_> = results
        .iter()
        .filter(|r| r.status != TestStatus::Passed || r.failure.is_some())
        .collect();
    assert!(
        failures.is_empty(),
        "example '{}' test(s) failed:\n{failures:#?}",
        staged_dir.display()
    );
}

fn build_stereo_48k_wav(duration_secs: f32) -> Vec<u8> {
    let sample_rate = 48_000_u32;
    let total_frames = (sample_rate as f32 * duration_secs).round() as usize;
    let mut buf = Vec::new();
    let spec = WavSpec {
        channels: 2,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::new(Cursor::new(&mut buf), spec).expect("create wav writer");
    for idx in 0..total_frames {
        let t = idx as f32 / sample_rate as f32;
        let sample = ((TAU * 440.0 * t).sin() * 0.25 * 32_767.0)
            .round()
            .clamp(-32_768.0, 32_767.0) as i16;
        writer.write_sample(sample).expect("write left sample");
        writer.write_sample(sample).expect("write right sample");
    }
    writer.finalize().expect("finalize wav");
    buf
}

#[test]
fn example_onnx_inference_runs_headless_end_to_end() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let app_dir = tmp.path().join("onnx-inference");
    let work_dir = tmp.path().join("work");
    copy_example_sources("onnx-inference", &app_dir);

    let models_dir = app_dir.join("models");
    std::fs::create_dir_all(&models_dir).expect("create models dir");
    std::fs::write(models_dir.join("add.onnx"), onnx_builder::build_add_f32_model()).expect("write add.onnx");

    run_staged_example(&app_dir, work_dir);
}

#[test]
fn example_local_embeddings_runs_headless_end_to_end() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let app_dir = tmp.path().join("local-embeddings");
    let work_dir = tmp.path().join("work");
    copy_example_sources("local-embeddings", &app_dir);

    let models_dir = app_dir.join("models");
    std::fs::create_dir_all(&models_dir).expect("create models dir");
    std::fs::write(
        models_dir.join("embed.onnx"),
        onnx_builder::build_gather_embedding_model(false, false),
    )
    .expect("write embed.onnx");
    std::fs::write(
        models_dir.join("tokenizer.json"),
        onnx_builder::build_wordpiece_tokenizer_json(),
    )
    .expect("write tokenizer.json");

    run_staged_example(&app_dir, work_dir);
}

#[test]
fn example_whisper_transcribe_runs_headless_end_to_end() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let app_dir = tmp.path().join("whisper-transcribe");
    let work_dir = tmp.path().join("work");
    copy_example_sources("whisper-transcribe", &app_dir);

    let models_dir = app_dir.join("models");
    let audio_dir = app_dir.join("audio");
    std::fs::create_dir_all(&models_dir).expect("create models dir");
    std::fs::create_dir_all(&audio_dir).expect("create audio dir");
    std::fs::write(models_dir.join("ggml-base.bin"), ggml_builder::build_minimal_whisper_ggml(true))
        .expect("write ggml-base.bin");
    std::fs::write(audio_dir.join("sample.wav"), build_stereo_48k_wav(1.0)).expect("write sample.wav");

    run_staged_example(&app_dir, work_dir);
}
