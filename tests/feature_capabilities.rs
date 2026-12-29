//! Feature-gated capability, declaration, and headless TSX consistency tests for `nsh-llm`.
//!
//! Runs across all Cargo feature combinations (`--no-default-features`, `--features onnx`,
//! `--features whisper`, and default `onnx,whisper`).

use nsh_core::element::declarations;
use nsh_llm::bindings::LlmRuntime;
use nsh_llm::{ExecutionProvider, RuntimeCapabilities};
use nsh_testing::{TestResult, TestRun, TestStatus, compiler, run_file};

#[test]
fn capabilities_declarations_and_tsx_exports_match_enabled_features() {
    let onnx_enabled = cfg!(feature = "onnx");
    let whisper_enabled = cfg!(feature = "whisper");

    // 1. Public Rust `RuntimeCapabilities::detect()` and JS `LlmRuntime::capabilities()` must
    //    agree and match compiled root features.
    let rust_caps = RuntimeCapabilities::detect();
    let caps = LlmRuntime::capabilities();
    assert_eq!(rust_caps.offline_only, caps.offline_only);
    assert_eq!(rust_caps.os, caps.os);
    assert_eq!(rust_caps.arch, caps.arch);
    assert_eq!(rust_caps.onnx_compiled_eps, caps.onnx_compiled_eps);
    assert_eq!(rust_caps.whisper_compiled_eps, caps.whisper_compiled_eps);
    assert!(caps.offline_only);
    if onnx_enabled {
        assert!(caps.onnx_compiled_eps.contains(&ExecutionProvider::Cpu));
        assert_eq!(
            caps.onnx_compiled_eps.contains(&ExecutionProvider::CoreMl),
            cfg!(all(feature = "coreml", target_vendor = "apple"))
        );
        assert_eq!(
            caps.onnx_compiled_eps.contains(&ExecutionProvider::Metal),
            cfg!(all(feature = "coreml", target_vendor = "apple"))
        );
        assert_eq!(
            caps.onnx_compiled_eps.contains(&ExecutionProvider::DirectMl),
            cfg!(all(feature = "directml", target_os = "windows"))
        );
        assert_eq!(
            caps.onnx_compiled_eps.contains(&ExecutionProvider::Nnapi),
            cfg!(all(feature = "nnapi", target_os = "android"))
        );
        assert!(!caps.onnx_compiled_eps.contains(&ExecutionProvider::Vulkan));
    } else {
        assert!(
            caps.onnx_compiled_eps.is_empty(),
            "onnx_compiled_eps must be empty when `onnx` feature is disabled, got {:?}",
            caps.onnx_compiled_eps
        );
    }
    if whisper_enabled {
        assert!(caps.whisper_compiled_eps.contains(&ExecutionProvider::Cpu));
        assert_eq!(
            caps.whisper_compiled_eps.contains(&ExecutionProvider::Metal),
            cfg!(all(feature = "metal", target_vendor = "apple"))
        );
        assert_eq!(
            caps.whisper_compiled_eps.contains(&ExecutionProvider::Vulkan),
            cfg!(feature = "vulkan")
        );
        assert!(!caps.whisper_compiled_eps.contains(&ExecutionProvider::CoreMl));
        assert!(!caps.whisper_compiled_eps.contains(&ExecutionProvider::DirectMl));
        assert!(!caps.whisper_compiled_eps.contains(&ExecutionProvider::Nnapi));
    } else {
        assert!(
            caps.whisper_compiled_eps.is_empty(),
            "whisper_compiled_eps must be empty when `whisper` feature is disabled, got {:?}",
            caps.whisper_compiled_eps
        );
    }

    // 2. Generated TypeScript declarations must match registered session classes.
    let reg = nsh_llm::registry();
    let dts = declarations(&reg, &[]);
    assert!(dts.contains("LlmRuntime"), "declarations must include LlmRuntime:\n{dts}");
    assert_eq!(
        dts.contains("OnnxSession"),
        onnx_enabled,
        "OnnxSession declaration mismatch (onnx={onnx_enabled}):\n{dts}"
    );
    assert_eq!(
        dts.contains("EmbeddingSession"),
        onnx_enabled,
        "EmbeddingSession declaration mismatch (onnx={onnx_enabled}):\n{dts}"
    );
    assert_eq!(
        dts.contains("WhisperSession"),
        whisper_enabled,
        "WhisperSession declaration mismatch (whisper={whisper_enabled}):\n{dts}"
    );

    // 3. Real headless NSH TSX test checking runtime capabilities & registered module exports.
    let tmp = tempfile::tempdir().expect("create tempdir");
    let app_dir = tmp.path().join("feature_app");
    let work_dir = tmp.path().join("work");
    std::fs::create_dir_all(&app_dir).expect("create app_dir");

    std::fs::write(
        app_dir.join("nsh.json"),
        r#"{
  "name": "nsh-llm-feature-caps",
  "id": "dev.nsh.llm.feature.caps"
}"#,
    )
    .expect("write nsh.json");

    std::fs::write(
        app_dir.join("tsconfig.json"),
        r#"{
  "extends": "./.nsh/tsconfig.json",
  "include": ["*.tsx"]
}"#,
    )
    .expect("write tsconfig.json");

    let test_tsx = format!(
        r###"import {{ expect, test }} from "nsh/test";
import * as llm from "nsh-llm";

test("LlmRuntime.capabilities() matches registered exports", () => {{
  const onnxEnabled = {onnx_enabled};
  const whisperEnabled = {whisper_enabled};
  const caps = llm.LlmRuntime.capabilities();

  expect(caps.offlineOnly).toBe(true);
  if (onnxEnabled) {{
    expect(caps.onnxCompiledEps).toContain("cpu");
  }} else {{
    expect(caps.onnxCompiledEps.length).toBe(0);
  }}
  if (whisperEnabled) {{
    expect(caps.whisperCompiledEps).toContain("cpu");
  }} else {{
    expect(caps.whisperCompiledEps.length).toBe(0);
  }}

  const mod = llm as Record<string, unknown>;
  expect(typeof mod.OnnxSession === "function").toBe(onnxEnabled);
  expect(typeof mod.EmbeddingSession === "function").toBe(onnxEnabled);
  expect(typeof mod.WhisperSession === "function").toBe(whisperEnabled);
}});
"###
    );
    std::fs::write(app_dir.join("FeatureCaps.test.tsx"), test_tsx).expect("write FeatureCaps.test.tsx");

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

    let mut reported: Vec<TestResult> = Vec::new();
    let results = run_file(&run, &app_dir.join("FeatureCaps.test.tsx"), &mut |result| {
        reported.push(result.clone());
    })
    .expect("FeatureCaps.test.tsx should execute cleanly");

    assert_eq!(results.len(), 1);
    let failures: Vec<_> = results
        .iter()
        .filter(|r| r.status != TestStatus::Passed || r.failure.is_some())
        .collect();
    assert!(failures.is_empty(), "FeatureCaps TSX test failed:\n{failures:#?}");
}
