//! Integration tests for `nsh-llm-common` shared contracts.

use std::path::Path;

use nsh_llm_common::accelerator::resolve_execution_providers_for;
use nsh_llm_common::{
    AcceleratorConfig, AcceleratorPolicy, ExecutionProvider, LlmError, ModelSource, ModelSourceRef,
    RuntimeCapabilities, codes, compiled_onnx_eps, compiled_whisper_eps, platform_preference_order_for,
    resolve_execution_providers, validate_local_file, validate_local_path,
};

#[test]
fn rejects_uri_schemes_and_invalid_paths() {
    let disallowed = [
        "http://example.com/model.onnx",
        "https://huggingface.co/model/resolve/main/model.onnx",
        "HTTPS://example.com/model.onnx",
        "  https://example.com/model.onnx  ",
        "ftp://files.example.com/ggml.bin",
        "s3://bucket/model.onnx",
        "ws://localhost:8080/stream",
        "wss://localhost:8443/stream",
        "file:///tmp/model.onnx",
        "asset://models/model.onnx",
        "custom+scheme.1://host/path",
        "data:application/octet-stream;base64,AAAA",
        "DATA:,hello",
        "blob:https://example.com/1234",
    ];

    for target in disallowed {
        let err = validate_local_path(target).expect_err("expected URI scheme rejection");
        assert!(
            matches!(&err, LlmError::OfflinePolicyViolation { target: t } if t == target),
            "unexpected error for {target}: {err:?}"
        );
        assert_eq!(err.domain_code(), Some(codes::ERR_LLM_OFFLINE_ONLY));
    }

    for invalid in ["", "   \t\n ", "model\0.onnx"] {
        let err = validate_local_path(invalid).expect_err("expected invalid path rejection");
        assert!(matches!(err, LlmError::InvalidInput { .. }));
        assert_eq!(err.domain_code(), Some(codes::ERR_LLM_INVALID_INPUT));
    }
}

#[test]
fn accepts_local_paths_and_windows_drive_letters() {
    for valid in [
        "model.onnx",
        "./models/embed.onnx",
        "/var/lib/models/ggml-tiny.bin",
        "C:\\models\\whisper.bin",
        "D:/models/embed.onnx",
    ] {
        let path = validate_local_path(valid).expect("expected valid local path");
        assert_eq!(path, Path::new(valid));
    }
}

#[test]
fn validate_local_file_checks_regular_files_and_rejects_directories() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let dir_err = validate_local_file(temp.path()).expect_err("directory must fail");
    assert!(
        matches!(&dir_err, LlmError::Io(io_err) if io_err.kind() == std::io::ErrorKind::IsADirectory),
        "unexpected directory error: {dir_err:?}"
    );

    let missing = temp.path().join("does-not-exist.onnx");
    let missing_err = validate_local_file(&missing).expect_err("missing file must fail");
    assert!(
        matches!(&missing_err, LlmError::Io(io_err) if io_err.kind() == std::io::ErrorKind::NotFound),
        "unexpected missing file error: {missing_err:?}"
    );

    let file_path = temp.path().join("model.onnx");
    std::fs::write(&file_path, b"onnx-bytes").expect("write temp file");
    let validated = validate_local_file(&file_path).expect("regular file must pass");
    assert_eq!(validated, file_path);

    let owned = ModelSource::File(file_path.clone());
    assert_eq!(ModelSourceRef::from(&owned), ModelSourceRef::File(&file_path));
    let owned_bytes = ModelSource::Bytes(vec![1, 2, 3]);
    assert_eq!(ModelSourceRef::from(&owned_bytes), ModelSourceRef::Bytes(&[1, 2, 3]));
}

#[test]
fn execution_provider_resolution_strict_vs_fallback() {
    let available = [ExecutionProvider::Vulkan, ExecutionProvider::Cpu];

    let strict_missing = AcceleratorConfig {
        provider: ExecutionProvider::DirectMl,
        policy: AcceleratorPolicy::Strict,
        device_id: None,
        num_threads: Some(2),
    };
    let err = resolve_execution_providers(&strict_missing, &available)
        .expect_err("strict unavailable EP must fail");
    assert!(matches!(
        err,
        LlmError::AcceleratorUnavailable {
            requested: ExecutionProvider::DirectMl,
            ..
        }
    ));
    assert_eq!(err.domain_code(), Some(codes::ERR_LLM_ACCELERATOR_UNAVAILABLE));

    let fallback_missing = AcceleratorConfig {
        provider: ExecutionProvider::DirectMl,
        policy: AcceleratorPolicy::Fallback,
        device_id: None,
        num_threads: None,
    };
    assert_eq!(
        resolve_execution_providers(&fallback_missing, &available).unwrap(),
        vec![ExecutionProvider::Cpu]
    );

    let strict_present = AcceleratorConfig {
        provider: ExecutionProvider::Vulkan,
        policy: AcceleratorPolicy::Strict,
        device_id: Some(0),
        num_threads: None,
    };
    assert_eq!(
        resolve_execution_providers(&strict_present, &available).unwrap(),
        vec![ExecutionProvider::Vulkan]
    );

    let fallback_present = AcceleratorConfig {
        provider: ExecutionProvider::Vulkan,
        policy: AcceleratorPolicy::Fallback,
        device_id: Some(0),
        num_threads: None,
    };
    assert_eq!(
        resolve_execution_providers(&fallback_present, &available).unwrap(),
        vec![ExecutionProvider::Vulkan, ExecutionProvider::Cpu]
    );

    let auto_cfg = AcceleratorConfig::default();
    let apple_order = platform_preference_order_for("macos", "apple");
    assert_eq!(
        apple_order,
        &[
            ExecutionProvider::Metal,
            ExecutionProvider::CoreMl,
            ExecutionProvider::Cpu
        ]
    );
    assert_eq!(
        platform_preference_order_for("windows", "pc"),
        &[
            ExecutionProvider::DirectMl,
            ExecutionProvider::Vulkan,
            ExecutionProvider::Cpu
        ]
    );
    assert_eq!(
        platform_preference_order_for("android", "unknown"),
        &[
            ExecutionProvider::Nnapi,
            ExecutionProvider::Vulkan,
            ExecutionProvider::Cpu
        ]
    );
    assert_eq!(
        platform_preference_order_for("linux", "unknown"),
        &[ExecutionProvider::Vulkan, ExecutionProvider::Cpu]
    );

    let apple_available = [
        ExecutionProvider::CoreMl,
        ExecutionProvider::Metal,
        ExecutionProvider::Cpu,
    ];
    assert_eq!(
        resolve_execution_providers_for(&auto_cfg, &apple_available, apple_order).unwrap(),
        vec![
            ExecutionProvider::Metal,
            ExecutionProvider::CoreMl,
            ExecutionProvider::Cpu
        ]
    );

    let invalid_threads = AcceleratorConfig {
        num_threads: Some(0),
        ..AcceleratorConfig::default()
    };
    assert!(matches!(
        resolve_execution_providers(&invalid_threads, &available),
        Err(LlmError::InvalidInput { .. })
    ));
}

#[test]
fn capabilities_report_matches_host_and_offline_invariant() {
    let caps = RuntimeCapabilities::detect();
    assert!(caps.offline_only);
    assert_eq!(caps.os, std::env::consts::OS);
    assert_eq!(caps.arch, std::env::consts::ARCH);
    assert_eq!(caps.onnx_compiled_eps, compiled_onnx_eps());
    assert_eq!(caps.whisper_compiled_eps, compiled_whisper_eps());
    if cfg!(feature = "onnx") {
        assert!(caps.onnx_compiled_eps.contains(&ExecutionProvider::Cpu));
    } else {
        assert!(caps.onnx_compiled_eps.is_empty());
    }
    if cfg!(feature = "whisper") {
        assert!(caps.whisper_compiled_eps.contains(&ExecutionProvider::Cpu));
    } else {
        assert!(caps.whisper_compiled_eps.is_empty());
    }

    if cfg!(feature = "whisper-vulkan") {
        assert!(caps.whisper_compiled_eps.contains(&ExecutionProvider::Vulkan));
    }
    if cfg!(not(target_vendor = "apple")) {
        assert!(!caps.onnx_compiled_eps.contains(&ExecutionProvider::CoreMl));
        assert!(!caps.whisper_compiled_eps.contains(&ExecutionProvider::Metal));
    }
    if cfg!(not(target_os = "windows")) {
        assert!(!caps.onnx_compiled_eps.contains(&ExecutionProvider::DirectMl));
    }
    if cfg!(not(target_os = "android")) {
        assert!(!caps.onnx_compiled_eps.contains(&ExecutionProvider::Nnapi));
    }
}

#[cfg(feature = "nsh")]
#[test]
fn nsh_prop_enum_and_js_error_conversions() {
    use nsh_core::prelude::{JsError, PropEnum};

    assert_eq!(ExecutionProvider::Auto.js_name(), "auto");
    assert_eq!(ExecutionProvider::Cpu.js_name(), "cpu");
    assert_eq!(ExecutionProvider::Metal.js_name(), "metal");
    assert_eq!(ExecutionProvider::CoreMl.js_name(), "coreml");
    assert_eq!(ExecutionProvider::DirectMl.js_name(), "directml");
    assert_eq!(ExecutionProvider::Nnapi.js_name(), "nnapi");
    assert_eq!(ExecutionProvider::Vulkan.js_name(), "vulkan");

    assert_eq!(AcceleratorPolicy::Fallback.js_name(), "fallback");
    assert_eq!(AcceleratorPolicy::Strict.js_name(), "strict");

    let cases = [
        (
            LlmError::OfflinePolicyViolation {
                target: "https://example.com".to_owned(),
            },
            codes::ERR_LLM_OFFLINE_ONLY,
        ),
        (
            LlmError::InvalidInput {
                message: "bad arg".to_owned(),
            },
            codes::ERR_LLM_INVALID_INPUT,
        ),
        (
            LlmError::ModelLoad {
                message: "bad onnx".to_owned(),
            },
            codes::ERR_LLM_MODEL_LOAD,
        ),
        (
            LlmError::AcceleratorUnavailable {
                requested: ExecutionProvider::DirectMl,
                reason: "not windows".to_owned(),
            },
            codes::ERR_LLM_ACCELERATOR_UNAVAILABLE,
        ),
        (
            LlmError::InferenceFailed {
                message: "failed".to_owned(),
            },
            codes::ERR_LLM_INFERENCE_FAILED,
        ),
        (
            LlmError::AudioDecode {
                message: "bad wav".to_owned(),
            },
            codes::ERR_LLM_AUDIO_DECODE,
        ),
        (
            LlmError::Tokenizer {
                message: "bad json".to_owned(),
            },
            codes::ERR_LLM_TOKENIZER,
        ),
        (
            LlmError::ShapeMismatch {
                name: "input_ids".to_owned(),
                expected: "[1, 4]".to_owned(),
                actual: "[1, 3]".to_owned(),
            },
            codes::ERR_LLM_SHAPE_MISMATCH,
        ),
        (
            LlmError::DTypeMismatch {
                name: "input_ids".to_owned(),
                expected: "i64".to_owned(),
                actual: "f32".to_owned(),
            },
            codes::ERR_LLM_DTYPE_MISMATCH,
        ),
    ];

    for (err, expected_code) in cases {
        let js_err = JsError::from(err);
        assert_eq!(js_err.code(), Some(expected_code));
    }

    let io_not_found = LlmError::from(std::io::Error::from(std::io::ErrorKind::NotFound));
    let js_io = JsError::from(io_not_found);
    assert_eq!(js_io.code(), Some("ENOENT"));
}
