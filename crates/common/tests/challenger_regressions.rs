//! Challenger boundary probes for `nsh-llm-common`.

use std::path::Path;

use nsh_llm_common::accelerator::resolve_execution_providers_for;
use nsh_llm_common::offline::validate_local_path_for_os;
use nsh_llm_common::{
    AcceleratorConfig, AcceleratorPolicy, ExecutionProvider, LlmError, codes, resolve_execution_providers,
    validate_local_file, validate_local_path,
};

#[test]
fn validate_local_path_boundary_cases() {
    // Windows drive-letter & UNC-like / relative paths must not be misclassified as URI schemes.
    for valid in [
        "C:\\models\\model.onnx",
        "c:/models/model.onnx",
        "relative/path/model.onnx",
        "./model.onnx",
        "../parent/model.onnx",
        "model-without-dir.onnx",
        "dir/sub://not-a-scheme/file.onnx",
        "/abs/path/with/://colon-slashes/file.onnx",
        "  ./relative/padded.onnx  ",
    ] {
        let parsed = validate_local_path(valid).unwrap_or_else(|e| panic!("failed on '{valid}': {e:?}"));
        assert_eq!(parsed, Path::new(valid));
    }

    // Whitespace-padded and mixed-case URI schemes must still be rejected as OfflinePolicyViolation.
    for uri in [
        "  http://example.com/model.onnx",
        "\thttps://example.com/model.onnx\n",
        "  file:///etc/passwd  ",
        "FILE://localhost/tmp/model.onnx",
        "  DATA:text/plain;base64,SGVsbG8= ",
        "  Blob:https://example.com/uuid ",
        "s3+custom://bucket/key",
        "a1-b.c+d://host/path",
    ] {
        let err = validate_local_path(uri).expect_err(&format!("URI '{uri}' must be rejected"));
        assert!(
            matches!(err, LlmError::OfflinePolicyViolation { .. }),
            "expected OfflinePolicyViolation for '{uri}', got {err:?}"
        );
        assert_eq!(err.domain_code(), Some(codes::ERR_LLM_OFFLINE_ONLY));
    }

    // Windows drive-letter paths with duplicate forward slashes (`C://...`) are valid local paths
    // on Windows (`RtlPathTypeDriveAbsolute`) rather than URI schemes, while multi-char schemes and
    // non-Windows 1-letter schemes remain rejected.
    for win_drive_double_slash in ["C://models/add.onnx", "d://audio/speech.wav"] {
        let parsed = validate_local_path_for_os(win_drive_double_slash, true)
            .unwrap_or_else(|e| panic!("Windows drive path '{win_drive_double_slash}' must pass: {e:?}"));
        assert_eq!(parsed, Path::new(win_drive_double_slash));
    }
    for win_uri in [
        "s3://bucket/model.onnx",
        "file://localhost/C:/models/add.onnx",
        "http://example.com/add.onnx",
    ] {
        let err = validate_local_path_for_os(win_uri, true)
            .expect_err(&format!("Windows URI '{win_uri}' must be rejected"));
        assert!(matches!(err, LlmError::OfflinePolicyViolation { .. }), "got {err:?}");
    }
    let unix_one_letter_scheme = validate_local_path_for_os("c://models/add.onnx", false)
        .expect_err("1-letter scheme on non-Windows must still be rejected");
    assert!(
        matches!(unix_one_letter_scheme, LlmError::OfflinePolicyViolation { .. }),
        "got {unix_one_letter_scheme:?}"
    );

    // Empty / whitespace / embedded NUL bytes must be rejected as InvalidInput.
    for bad in ["", " ", "\t\r\n", "\0", "a\0b", "https://example.com/\0"] {
        let err = validate_local_path(bad).expect_err(&format!("invalid '{bad:?}' must be rejected"));
        assert!(
            matches!(err, LlmError::InvalidInput { .. }),
            "expected InvalidInput for '{bad:?}', got {err:?}"
        );
    }
}

#[test]
fn validate_local_file_rejects_whitespace_padded_nonexistent_and_directory_and_fifo_or_missing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let file_path = dir.path().join("model.onnx");
    std::fs::write(&file_path, b"data").expect("write");

    // Whitespace-padded path around an existing path does NOT match the file on disk (not silently trimmed).
    // On Windows, leading space before a drive letter (` C:\...`) puts `:` inside a relative component,
    // which fails with `InvalidFilename` (`ERROR_INVALID_NAME`) rather than `NotFound`.
    let padded = format!(" {} ", file_path.display());
    let err = validate_local_file(&padded).expect_err("whitespace-padded path should not match disk file");
    assert!(
        matches!(
            err,
            LlmError::Io(ref e)
                if e.kind() == std::io::ErrorKind::NotFound
                    || (cfg!(windows) && e.kind() == std::io::ErrorKind::InvalidFilename)
        ),
        "expected NotFound (or InvalidFilename on Windows) for whitespace-padded path, got {err:?}"
    );

    // Directory path must fail with IsADirectory.
    let dir_err = validate_local_file(dir.path()).expect_err("directory must fail");
    assert!(matches!(dir_err, LlmError::Io(ref e) if e.kind() == std::io::ErrorKind::IsADirectory));
}

#[test]
fn resolve_execution_providers_empty_available_and_dedup_auto_order() {
    let auto_cfg = AcceleratorConfig::default();
    let no_eps: [ExecutionProvider; 0] = [];
    let err = resolve_execution_providers(&auto_cfg, &no_eps).expect_err("empty available EPs must fail");
    assert!(matches!(
        err,
        LlmError::AcceleratorUnavailable {
            requested: ExecutionProvider::Auto,
            ..
        }
    ));

    let fallback_cfg = AcceleratorConfig {
        provider: ExecutionProvider::Vulkan,
        policy: AcceleratorPolicy::Fallback,
        device_id: None,
        num_threads: None,
    };
    let err_fb =
        resolve_execution_providers(&fallback_cfg, &no_eps).expect_err("fallback with no CPU must fail");
    assert!(matches!(
        err_fb,
        LlmError::AcceleratorUnavailable {
            requested: ExecutionProvider::Vulkan,
            ..
        }
    ));

    // Duplicate entries in custom auto_order must be deduplicated cleanly.
    let available = [ExecutionProvider::Vulkan, ExecutionProvider::Cpu];
    let dup_order = [
        ExecutionProvider::Vulkan,
        ExecutionProvider::Vulkan,
        ExecutionProvider::Cpu,
        ExecutionProvider::Cpu,
    ];
    let resolved = resolve_execution_providers_for(&auto_cfg, &available, &dup_order).unwrap();
    assert_eq!(resolved, vec![ExecutionProvider::Vulkan, ExecutionProvider::Cpu]);
}

#[test]
fn validate_local_path_rejects_windows_unc_network_shares_and_preserves_local_extended_paths() {
    for unc in [
        r"\\server\share\model.onnx",
        r"  \\server\share\model.onnx  ",
        r"\\?\UNC\server\share\model.onnx",
        r"\\?\unc\server\share\model.onnx",
        r"\\.\UNC\server\share\model.onnx",
        "//?/UNC/server/share/model.onnx",
        "//./unc/server/share/model.onnx",
        r"\\?\GLOBALROOT\Device\Mup\server\share\model.onnx",
        r"\\?\globalroot\device\LanmanRedirector\server\share\model.onnx",
        r"\\.\GLOBALROOT\Device\WebDavRedirector\host\dav\model.onnx",
        r"\\?\GLOBALROOT\Device\RdpDr\share\model.onnx",
        r"\\?\GLOBALROOT\Device\TsClient\share\model.onnx",
        r"\\?\GLOBALROOT\??\UNC\server\share\model.onnx",
        r"\\?\GLOBALROOT\GLOBAL??\UNC\server\share\model.onnx",
        r"\\?\GLOBALROOT\DosDevices\UNC\server\share\model.onnx",
        "//./globalroot/dosdevices/unc/server/share/model.onnx",
        r"\\?\GLOBALROOT\Device\DfsClient\server\share\model.onnx",
        "//?/GLOBALROOT/Device/Mup/server/share/model.onnx",
        "//./globalroot/??/unc/server/share/model.onnx",
        r"\\?\Global\UNC\fileserver\share\model.onnx",
        r"\\.\Global\Global\UNC\fileserver\share\model.onnx",
        "//?/Global/UNC/fileserver/share/model.onnx",
        r"\\?\Global\GLOBALROOT\Device\Mup\fileserver\share\model.onnx",
        r"\\?\GLOBALROOT\??\Global\UNC\fileserver\share\model.onnx",
        r"\\?\GLOBALROOT\??\GLOBALROOT\Device\Mup\fileserver\share\model.onnx",
        r"\\?\GLOBALROOT\DosDevices\Global\GLOBALROOT\Device\LanmanRedirector\fileserver\share\model.onnx",
        r"\\.\.\UNC\attacker\share\weights.bin",
        r"\\.\..\UNC\attacker\share\weights.bin",
        r"\\.\C:\..\UNC\attacker\share\weights.bin",
        r"\\.\foo\..\UNC\attacker\share\weights.bin",
        r"\\.\GLOBAL\.\UNC\attacker\share\weights.bin",
        r"\\.\GLOBALROOT\.\Device\Mup\attacker\share\weights.bin",
        r"\\.\GLOBALROOT\foo\..\Device\Mup\attacker\share\weights.bin",
        "//?/./UNC/attacker/share/weights.bin",
        "//?/foo/../UNC/attacker/share/weights.bin",
        r"\\?/./UNC/attacker/share/weights.bin",
    ] {
        let host_err = validate_local_path(unc)
            .expect_err(&format!("UNC '{unc}' must be rejected by validate_local_path"));
        assert!(matches!(host_err, LlmError::OfflinePolicyViolation { .. }));
        for is_windows in [false, true] {
            let err = validate_local_path_for_os(unc, is_windows)
                .expect_err(&format!("UNC '{unc}' (windows={is_windows}) must be rejected"));
            assert!(
                matches!(err, LlmError::OfflinePolicyViolation { .. }),
                "expected OfflinePolicyViolation for '{unc}', got {err:?}"
            );
            assert_eq!(err.domain_code(), Some(codes::ERR_LLM_OFFLINE_ONLY));
        }
    }

    for win_slash_unc in [
        "//server/share/model.onnx",
        r"\/server\share\model.onnx",
        r"\??\UNC\server\share\model.onnx",
        r"\??\Global\UNC\fileserver\share\model.onnx",
        r"\??\Global\Global\UNC\fileserver\share\model.onnx",
        r"\??\GLOBALROOT\DosDevices\UNC\server\share\model.onnx",
        r"\??\GLOBALROOT\??\Global\UNC\fileserver\share\model.onnx",
        r"\GLOBAL??\Global\GLOBALROOT\Device\WebDavRedirector\host\dav\model.onnx",
        r"\Device\Mup\server\share\model.onnx",
        r"\DosDevices\UNC\server\share\model.onnx",
        r"\DosDevices\Global\UNC\fileserver\share\model.onnx",
        r"\GLOBAL??\UNC\server\share\model.onnx",
        "/??/UNC/server/share/model.onnx",
        "/??/Global/UNC/fileserver/share/model.onnx",
        "/Device/Mup/server/share/model.onnx",
    ] {
        let err = validate_local_path_for_os(win_slash_unc, true)
            .expect_err(&format!("Windows UNC '{win_slash_unc}' must be rejected"));
        assert!(matches!(err, LlmError::OfflinePolicyViolation { .. }));
    }

    for nt_backslash_unc in [
        r"\??\UNC\server\share\model.onnx",
        r"\??\Global\UNC\fileserver\share\model.onnx",
        r"\??\GLOBALROOT\Device\LanmanRedirector\server\share\model.onnx",
        r"\GLOBAL??\Global\GLOBALROOT\Device\WebDavRedirector\host\dav\model.onnx",
        r"\Device\DfsClient\server\share\model.onnx",
    ] {
        let win_err = validate_local_path_for_os(nt_backslash_unc, true)
            .expect_err(&format!("Windows NT UNC '{nt_backslash_unc}' must be rejected"));
        assert!(matches!(win_err, LlmError::OfflinePolicyViolation { .. }));

        // On Unix, single leading backslash is a literal filename character, not an NT namespace.
        let unix_ok = validate_local_path_for_os(nt_backslash_unc, false)
            .unwrap_or_else(|e| panic!("Unix literal filename '{nt_backslash_unc}' must pass: {e:?}"));
        assert_eq!(unix_ok, Path::new(nt_backslash_unc));
    }

    for local_allowed in [
        r"C:\models\model.onnx",
        "D:/models/embed.onnx",
        r"\\?\C:\models\model.onnx",
        r"\\?\Global\C:\models\add.onnx",
        r"\\?\GLOBALROOT\??\Global\C:\models\add.onnx",
        r"\\?\Volume{12345678-1234-1234-1234-1234567890ab}\models\model.onnx",
        r"\\?\GLOBALROOT\Device\HarddiskVolume1\models\add.onnx",
        r"\??\C:\models\model.onnx",
        r"\??\Global\C:\models\add.onnx",
        r"\??\Volume{12345678-1234-1234-1234-1234567890ab}\models\model.onnx",
        r"\??\GLOBALROOT\Device\HarddiskVolume1\models\model.onnx",
        r"\Device\HarddiskVolume1\models\model.onnx",
        r"\Global\UNC\models\add.onnx",
        r"\\.\C:\models\sub\..\add.onnx",
        r"\\.\.\C:\models\add.onnx",
        r"\\.\GLOBAL\.\C:\models\add.onnx",
        r"\\.\GLOBALROOT\Device\Mup\..\HarddiskVolume1\models\add.onnx",
        r"\\.\PhysicalDrive0",
    ] {
        for is_windows in [false, true] {
            let ok = validate_local_path_for_os(local_allowed, is_windows)
                .unwrap_or_else(|e| panic!("local path '{local_allowed}' must pass: {e:?}"));
            assert_eq!(ok, Path::new(local_allowed));
        }
    }

    #[cfg(unix)]
    {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt as _;
        let non_utf8_uri = OsStr::from_bytes(b"https://example.com/\xff/model.onnx");
        let err = validate_local_file(Path::new(non_utf8_uri))
            .expect_err("non-UTF8 URI must still be rejected by offline policy");
        assert!(
            matches!(err, LlmError::OfflinePolicyViolation { .. }),
            "expected OfflinePolicyViolation for non-UTF8 URI, got {err:?}"
        );
    }
}

#[test]
fn accelerator_config_rejects_negative_device_id_and_excessive_threads() {
    let neg_dev = AcceleratorConfig {
        device_id: Some(-1),
        ..AcceleratorConfig::default()
    };
    assert!(matches!(neg_dev.validate(), Err(LlmError::InvalidInput { .. })));

    for bad_threads in [
        0_u32,
        nsh_llm_common::MAX_INFERENCE_THREADS + 1,
        i32::MAX as u32,
        (i32::MAX as u32) + 1,
    ] {
        let invalid = AcceleratorConfig {
            num_threads: Some(bad_threads),
            ..AcceleratorConfig::default()
        };
        assert!(
            matches!(invalid.validate(), Err(LlmError::InvalidInput { .. })),
            "expected InvalidInput for num_threads={bad_threads}"
        );
    }

    let max_ok = AcceleratorConfig {
        device_id: Some(0),
        num_threads: Some(nsh_llm_common::MAX_INFERENCE_THREADS),
        ..AcceleratorConfig::default()
    };
    assert!(max_ok.validate().is_ok());
}

#[cfg(unix)]
#[test]
fn open_local_file_rejects_fifo_without_blocking() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let fifo = dir.path().join("pipe.fifo");
    let status = std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("invoke mkfifo");
    assert!(status.success(), "mkfifo failed: {status}");

    let err = nsh_llm_common::open_local_file(&fifo).expect_err("FIFO must fail promptly without blocking");
    assert!(matches!(err, LlmError::InvalidInput { .. }), "got {err:?}");
}
