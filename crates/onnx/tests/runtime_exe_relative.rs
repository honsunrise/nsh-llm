//! Isolated subprocess integration test verifying executable-relative ONNX Runtime dylib idempotency.

use std::path::PathBuf;
use std::process::Command;

use nsh_llm_common::LlmError;
use nsh_onnx::{OnnxRuntimeConfig, init_runtime};

const CHILD_ENV_KEY: &str = "NSH_ONNX_EXE_REL_CHILD";
const REAL_ORT_ENV_KEY: &str = "NSH_ONNX_REAL_ORT_PATH";
const OTHER_FILE_ENV_KEY: &str = "NSH_ONNX_OTHER_FILE_PATH";

const fn default_dylib_name() -> &'static str {
    if cfg!(target_vendor = "apple") {
        "libonnxruntime.dylib"
    } else if cfg!(target_os = "windows") {
        "onnxruntime.dll"
    } else {
        "libonnxruntime.so"
    }
}

#[test]
fn executable_relative_default_ort_init_matches_canonical_absolute_and_symlink_paths() {
    if let Some(mode) = std::env::var_os(CHILD_ENV_KEY) {
        if mode == "exe_rel" {
            run_exe_rel_child_assertions();
            return;
        }
        return;
    }

    let real_ort = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .expect("ORT_DYLIB_PATH must be set in test environment");
    let real_ort = std::fs::canonicalize(&real_ort).expect("canonicalize real ORT dylib");

    let staging = tempfile::tempdir().expect("create staging dir");
    let current_exe = std::env::current_exe().expect("locate current test executable");
    let staged_exe = staging
        .path()
        .join(current_exe.file_name().expect("test executable file name"));
    std::fs::copy(&current_exe, &staged_exe).expect("copy test executable to staging dir");

    let exe_relative_ort = staging.path().join(default_dylib_name());
    let alt_symlink_ort = staging.path().join("alt_onnxruntime.so");
    let other_file = staging.path().join("different_lib.so");
    std::fs::write(&other_file, b"not-the-same-ort").expect("write distinct file");

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&real_ort, &exe_relative_ort)
            .expect("symlink ORT dylib beside staged executable");
        std::os::unix::fs::symlink(&real_ort, &alt_symlink_ort)
            .expect("create alternate symlink to ORT dylib");
    }
    #[cfg(not(unix))]
    {
        let _ = alt_symlink_ort;
        std::fs::copy(&real_ort, &exe_relative_ort).expect("copy ORT dylib beside staged executable");
    }

    let output = Command::new(&staged_exe)
        .arg("--exact")
        .arg("executable_relative_default_ort_init_matches_canonical_absolute_and_symlink_paths")
        .arg("--nocapture")
        .env_remove("ORT_DYLIB_PATH")
        .env(CHILD_ENV_KEY, "exe_rel")
        .env(REAL_ORT_ENV_KEY, &real_ort)
        .output()
        .expect("spawn isolated child test executable");

    assert!(
        output.status.success(),
        "isolated child process failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn run_exe_rel_child_assertions() {
    assert!(
        std::env::var_os("ORT_DYLIB_PATH").is_none(),
        "child must run with ORT_DYLIB_PATH unset"
    );

    let exe_dir = std::env::current_exe()
        .expect("child current_exe")
        .parent()
        .expect("child exe parent")
        .to_path_buf();
    let exe_relative_ort = exe_dir.join(default_dylib_name());
    let alt_symlink_ort = exe_dir.join("alt_onnxruntime.so");
    let other_file = exe_dir.join("different_lib.so");
    let real_ort = PathBuf::from(std::env::var_os(REAL_ORT_ENV_KEY).expect("real ORT env"));

    // 1. Default initialization without ORT_DYLIB_PATH resolves executable-relative dylib.
    let env_default = init_runtime(&OnnxRuntimeConfig::default())
        .expect("default init without ORT_DYLIB_PATH must load executable-relative dylib");

    // 2. Re-initializing with the exact executable-relative absolute path is idempotent.
    let env_exe_abs = init_runtime(&OnnxRuntimeConfig {
        library_path: Some(exe_relative_ort),
        allow_env_override: false,
    })
    .expect("idempotent init with executable-relative absolute path must succeed");
    assert!(std::ptr::eq(env_default, env_exe_abs));

    // 3. On Unix, exe_relative_ort and alt_symlink_ort symlink to real_ort -> canonical path matches.
    #[cfg(unix)]
    {
        let env_canonical = init_runtime(&OnnxRuntimeConfig {
            library_path: Some(real_ort),
            allow_env_override: false,
        })
        .expect("idempotent init with canonical dylib path must succeed");
        assert!(std::ptr::eq(env_default, env_canonical));

        let env_alt_link = init_runtime(&OnnxRuntimeConfig {
            library_path: Some(alt_symlink_ort),
            allow_env_override: false,
        })
        .expect("idempotent init with alternate symlink to same dylib must succeed");
        assert!(std::ptr::eq(env_default, env_alt_link));
    }

    // 4. On non-Unix, exe_relative_ort is a distinct copy of real_ort -> real_ort must report conflict.
    #[cfg(not(unix))]
    {
        let _ = alt_symlink_ort;
        let copy_conflict = init_runtime(&OnnxRuntimeConfig {
            library_path: Some(real_ort),
            allow_env_override: false,
        });
        assert!(
            matches!(copy_conflict, Err(LlmError::ModelLoad { .. })),
            "distinct copy path must report ModelLoad conflict, got {copy_conflict:?}"
        );
    }

    // 5. Passing a different file still fails with ModelLoad.
    let conflict = init_runtime(&OnnxRuntimeConfig {
        library_path: Some(other_file),
        allow_env_override: false,
    });
    assert!(
        matches!(conflict, Err(LlmError::ModelLoad { .. })),
        "expected ModelLoad on distinct library path, got {conflict:?}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn loader_search_path_default_ort_init_is_idempotent_with_canonical_path() {
    if let Some(mode) = std::env::var_os(CHILD_ENV_KEY) {
        if mode == "ld_path" {
            let real_ort = PathBuf::from(std::env::var_os(REAL_ORT_ENV_KEY).expect("real ORT env"));
            let other_file = PathBuf::from(std::env::var_os(OTHER_FILE_ENV_KEY).expect("other file env"));

            let env_default = init_runtime(&OnnxRuntimeConfig::default())
                .expect("default init via LD_LIBRARY_PATH must succeed");
            let env_abs = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(real_ort),
                allow_env_override: false,
            })
            .expect("subsequent init with canonical path must be idempotent");
            assert!(std::ptr::eq(env_default, env_abs));

            let conflict = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(other_file),
                allow_env_override: false,
            });
            assert!(matches!(conflict, Err(LlmError::ModelLoad { .. })));
        }
        return;
    }

    let real_ort = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .expect("ORT_DYLIB_PATH must be set");
    let real_ort = std::fs::canonicalize(&real_ort).expect("canonicalize real ORT");
    let lib_dir = tempfile::tempdir().expect("create lib dir");
    std::os::unix::fs::symlink(&real_ort, lib_dir.path().join(default_dylib_name()))
        .expect("symlink dylib in LD_LIBRARY_PATH dir");
    let other_file = lib_dir.path().join("other.so");
    std::fs::write(&other_file, b"distinct").expect("write other file");

    let current_exe = std::env::current_exe().expect("current_exe");
    let output = Command::new(&current_exe)
        .arg("--exact")
        .arg("loader_search_path_default_ort_init_is_idempotent_with_canonical_path")
        .arg("--nocapture")
        .env_remove("ORT_DYLIB_PATH")
        .env("LD_LIBRARY_PATH", lib_dir.path())
        .env(CHILD_ENV_KEY, "ld_path")
        .env(REAL_ORT_ENV_KEY, &real_ort)
        .env(OTHER_FILE_ENV_KEY, &other_file)
        .output()
        .expect("spawn ld_path child");

    assert!(
        output.status.success(),
        "ld_path child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(target_os = "linux")]
#[test]
fn external_ort_preinit_rejects_conflicting_path_and_accepts_same_path() {
    if let Some(mode) = std::env::var_os(CHILD_ENV_KEY) {
        if mode == "external_preinit" {
            let real_ort = PathBuf::from(std::env::var_os(REAL_ORT_ENV_KEY).expect("real ORT env"));
            let other_file = PathBuf::from(std::env::var_os(OTHER_FILE_ENV_KEY).expect("other file env"));

            // Simulate another crate loading `G_ORT_LIB` via `ort::init_from` before `nsh_onnx::init_runtime`.
            let _builder = ort::init_from(&real_ort).expect("external ort::init_from");

            // Requesting a DIFFERENT path must fail with ModelLoad rather than recording `other_file`.
            let conflict = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(other_file.clone()),
                allow_env_override: false,
            });
            assert!(
                matches!(conflict, Err(LlmError::ModelLoad { .. })),
                "expected ModelLoad when ORT already loaded externally with another path, got {conflict:?}"
            );

            // Requesting the actual already-loaded library (or None) must succeed idempotently.
            let env_same = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(real_ort),
                allow_env_override: false,
            })
            .expect("matching path after external preinit must succeed");
            let env_none = init_runtime(&OnnxRuntimeConfig {
                library_path: None,
                allow_env_override: false,
            })
            .expect("None path after external preinit must succeed");
            assert!(std::ptr::eq(env_same, env_none));

            // Subsequent conflicting path continues to fail.
            assert!(matches!(
                init_runtime(&OnnxRuntimeConfig {
                    library_path: Some(other_file),
                    allow_env_override: false,
                }),
                Err(LlmError::ModelLoad { .. })
            ));
        }
        return;
    }

    let real_ort = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .expect("ORT_DYLIB_PATH must be set");
    let real_ort = std::fs::canonicalize(&real_ort).expect("canonicalize real ORT");
    let tmp = tempfile::tempdir().expect("create tempdir");
    let other_file = tmp.path().join("other_lib.so");
    std::fs::write(&other_file, b"not-ort").expect("write other file");

    let current_exe = std::env::current_exe().expect("current_exe");
    let output = Command::new(&current_exe)
        .arg("--exact")
        .arg("external_ort_preinit_rejects_conflicting_path_and_accepts_same_path")
        .arg("--nocapture")
        .env_remove("ORT_DYLIB_PATH")
        .env(CHILD_ENV_KEY, "external_preinit")
        .env(REAL_ORT_ENV_KEY, &real_ort)
        .env(OTHER_FILE_ENV_KEY, &other_file)
        .output()
        .expect("spawn external_preinit child");

    assert!(
        output.status.success(),
        "external_preinit child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn external_renamed_ort_preinit_rejects_conflicting_path_and_accepts_same_path() {
    const RENAMED_ORT_ENV_KEY: &str = "NSH_ONNX_RENAMED_ORT_PATH";

    if let Some(mode) = std::env::var_os(CHILD_ENV_KEY) {
        if mode == "external_renamed_preinit" {
            let renamed_ort = PathBuf::from(std::env::var_os(RENAMED_ORT_ENV_KEY).expect("renamed ORT env"));
            let real_ort = PathBuf::from(std::env::var_os(REAL_ORT_ENV_KEY).expect("real ORT env"));
            let other_file = PathBuf::from(std::env::var_os(OTHER_FILE_ENV_KEY).expect("other file env"));

            // Externally pre-initialize ORT using a custom-named copy (not `libonnxruntime.*`).
            let _builder = ort::init_from(&renamed_ort).expect("external ort::init_from renamed dylib");

            // Requesting an unrelated readable file must fail and must NOT cache `other_file`.
            let conflict_other = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(other_file.clone()),
                allow_env_override: false,
            });
            assert!(
                matches!(conflict_other, Err(LlmError::ModelLoad { .. })),
                "expected ModelLoad for unrelated file after renamed preinit, got {conflict_other:?}"
            );

            // Requesting the original (different inode/path) dylib must also fail.
            let conflict_orig = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(real_ort),
                allow_env_override: false,
            });
            assert!(
                matches!(conflict_orig, Err(LlmError::ModelLoad { .. })),
                "expected ModelLoad for distinct copy after renamed preinit, got {conflict_orig:?}"
            );

            // Requesting the actual renamed library path (and None) must succeed idempotently.
            let env_renamed = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(renamed_ort),
                allow_env_override: false,
            })
            .expect("matching renamed path after external preinit must succeed");
            let env_none = init_runtime(&OnnxRuntimeConfig {
                library_path: None,
                allow_env_override: false,
            })
            .expect("None path after external renamed preinit must succeed");
            assert!(std::ptr::eq(env_renamed, env_none));

            // Subsequent conflicting path still fails.
            assert!(matches!(
                init_runtime(&OnnxRuntimeConfig {
                    library_path: Some(other_file),
                    allow_env_override: false,
                }),
                Err(LlmError::ModelLoad { .. })
            ));
        }
        return;
    }

    let real_ort = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .expect("ORT_DYLIB_PATH must be set");
    let real_ort = std::fs::canonicalize(&real_ort).expect("canonicalize real ORT");
    let tmp = tempfile::tempdir().expect("create tempdir");

    let custom_name = if cfg!(target_vendor = "apple") {
        "runtime-custom.dylib"
    } else if cfg!(target_os = "windows") {
        "runtime-custom.dll"
    } else {
        "runtime-custom.so"
    };
    let renamed_ort = tmp.path().join(custom_name);
    std::fs::copy(&real_ort, &renamed_ort).expect("copy ORT dylib to custom name");
    let renamed_ort = std::fs::canonicalize(&renamed_ort).expect("canonicalize renamed ORT");

    let other_file = tmp.path().join("unrelated.bin");
    std::fs::write(&other_file, b"not-ort").expect("write unrelated file");

    let current_exe = std::env::current_exe().expect("current_exe");
    let output = Command::new(&current_exe)
        .arg("--exact")
        .arg("external_renamed_ort_preinit_rejects_conflicting_path_and_accepts_same_path")
        .arg("--nocapture")
        .env_remove("ORT_DYLIB_PATH")
        .env(CHILD_ENV_KEY, "external_renamed_preinit")
        .env(RENAMED_ORT_ENV_KEY, &renamed_ort)
        .env(REAL_ORT_ENV_KEY, &real_ort)
        .env(OTHER_FILE_ENV_KEY, &other_file)
        .output()
        .expect("spawn external_renamed_preinit child");

    assert!(
        output.status.success(),
        "external_renamed_preinit child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(target_os = "linux")]
#[test]
fn external_symlink_retargeted_after_load_rejects_new_target_and_matches_original() {
    const LINK_ENV_KEY: &str = "NSH_ONNX_SYMLINK_PATH";
    const TARGET_A_ENV_KEY: &str = "NSH_ONNX_TARGET_A_PATH";
    const TARGET_B_ENV_KEY: &str = "NSH_ONNX_TARGET_B_PATH";

    if let Some(mode) = std::env::var_os(CHILD_ENV_KEY) {
        if mode == "external_symlink_retarget" {
            let link_path = PathBuf::from(std::env::var_os(LINK_ENV_KEY).expect("link env"));
            let target_a = PathBuf::from(std::env::var_os(TARGET_A_ENV_KEY).expect("target A env"));
            let target_b = PathBuf::from(std::env::var_os(TARGET_B_ENV_KEY).expect("target B env"));

            // 1. External caller loads ORT via symlink `current.so -> A.so`.
            let _builder = ort::init_from(&link_path).expect("external ort::init_from via symlink");

            // 2. Retarget symlink `current.so -> B.so` after load.
            std::fs::remove_file(&link_path).expect("remove original symlink");
            std::os::unix::fs::symlink(&target_b, &link_path).expect("retarget symlink to B");

            // 3. Explicit request for B (or retargeted `current.so`) MUST fail because A is mapped.
            assert!(
                matches!(
                    init_runtime(&OnnxRuntimeConfig {
                        library_path: Some(target_b),
                        allow_env_override: false,
                    }),
                    Err(LlmError::ModelLoad { .. })
                ),
                "retargeted symlink target B must be rejected when A is mapped"
            );
            assert!(
                matches!(
                    init_runtime(&OnnxRuntimeConfig {
                        library_path: Some(link_path),
                        allow_env_override: false,
                    }),
                    Err(LlmError::ModelLoad { .. })
                ),
                "retargeted symlink path pointing at B must be rejected when A is mapped"
            );

            // 4. Explicit request for the actually mapped backing file A must succeed idempotently.
            let env_a = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(target_a),
                allow_env_override: false,
            })
            .expect("actual backing file A must succeed");
            let env_none = init_runtime(&OnnxRuntimeConfig {
                library_path: None,
                allow_env_override: false,
            })
            .expect("default None request must return same environment");
            assert!(std::ptr::eq(env_a, env_none));
        }
        return;
    }

    let real_ort = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .expect("ORT_DYLIB_PATH must be set");
    let real_ort = std::fs::canonicalize(&real_ort).expect("canonicalize real ORT");
    let tmp = tempfile::tempdir().expect("create tempdir");

    let target_a = tmp.path().join("ort_a.so");
    let target_b = tmp.path().join("ort_b.so");
    let link_path = tmp.path().join("current.so");
    std::fs::copy(&real_ort, &target_a).expect("copy ORT to A");
    std::fs::copy(&real_ort, &target_b).expect("copy ORT to B");
    std::os::unix::fs::symlink(&target_a, &link_path).expect("create symlink current.so -> A");

    let target_a = std::fs::canonicalize(&target_a).expect("canonicalize A");
    let target_b = std::fs::canonicalize(&target_b).expect("canonicalize B");

    let current_exe = std::env::current_exe().expect("current_exe");
    let output = Command::new(&current_exe)
        .arg("--exact")
        .arg("external_symlink_retargeted_after_load_rejects_new_target_and_matches_original")
        .arg("--nocapture")
        .env_remove("ORT_DYLIB_PATH")
        .env(CHILD_ENV_KEY, "external_symlink_retarget")
        .env(LINK_ENV_KEY, &link_path)
        .env(TARGET_A_ENV_KEY, &target_a)
        .env(TARGET_B_ENV_KEY, &target_b)
        .output()
        .expect("spawn external_symlink_retarget child");

    assert!(
        output.status.success(),
        "external_symlink_retarget child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(any(unix, windows))]
#[test]
fn cached_ort_init_rejects_atomically_replaced_same_path_file() {
    const ACTIVE_ENV_KEY: &str = "NSH_ONNX_ACTIVE_PATH";
    const REPLACEMENT_ENV_KEY: &str = "NSH_ONNX_REPLACEMENT_PATH";
    const LINK_ENV_KEY: &str = "NSH_ONNX_LINK_PATH";

    if let Some(mode) = std::env::var_os(CHILD_ENV_KEY) {
        if mode == "atomic_replace" {
            let active_path = PathBuf::from(std::env::var_os(ACTIVE_ENV_KEY).expect("active env"));
            let replacement_path =
                PathBuf::from(std::env::var_os(REPLACEMENT_ENV_KEY).expect("replacement env"));
            let link_path = std::env::var_os(LINK_ENV_KEY).map(PathBuf::from);

            // 1. Initialize ORT at `active_path` and confirm idempotent re-init via path (and symlink on Unix).
            let env_initial = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(active_path.clone()),
                allow_env_override: false,
            })
            .expect("initial load of active_path must succeed");
            let env_same = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(active_path.clone()),
                allow_env_override: false,
            })
            .expect("idempotent re-init of unchanged active_path must succeed");
            assert!(std::ptr::eq(env_initial, env_same));
            if let Some(link) = &link_path {
                let env_link = init_runtime(&OnnxRuntimeConfig {
                    library_path: Some(link.clone()),
                    allow_env_override: false,
                })
                .expect("idempotent re-init via symlink to unchanged active_path must succeed");
                assert!(std::ptr::eq(env_initial, env_link));
            }

            // 2. Replace `active_path` with a distinct file at the same canonical path.
            #[cfg(windows)]
            {
                let displaced = active_path.with_extension("dll.old");
                std::fs::rename(&active_path, &displaced).expect("rename away loaded active_path on Windows");
            }
            std::fs::rename(&replacement_path, &active_path)
                .expect("replace active_path with replacement_path");

            // 3. Re-requesting the same path or symlink MUST fail because the backing file changed.
            assert!(
                matches!(
                    init_runtime(&OnnxRuntimeConfig {
                        library_path: Some(active_path),
                        allow_env_override: false,
                    }),
                    Err(LlmError::ModelLoad { .. })
                ),
                "re-init with replaced same path must fail with ModelLoad"
            );
            if let Some(link) = link_path {
                assert!(
                    matches!(
                        init_runtime(&OnnxRuntimeConfig {
                            library_path: Some(link),
                            allow_env_override: false,
                        }),
                        Err(LlmError::ModelLoad { .. })
                    ),
                    "re-init via symlink to replaced path must fail with ModelLoad"
                );
            }

            // 4. Default `None` request still returns the already-initialized environment.
            let env_none = init_runtime(&OnnxRuntimeConfig {
                library_path: None,
                allow_env_override: false,
            })
            .expect("None path must continue returning existing runtime environment");
            assert!(std::ptr::eq(env_initial, env_none));
        }
        return;
    }

    let real_ort = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .expect("ORT_DYLIB_PATH must be set");
    let real_ort = std::fs::canonicalize(&real_ort).expect("canonicalize real ORT");
    let tmp = tempfile::tempdir().expect("create tempdir");

    let active_path = tmp.path().join("ort_active.so");
    let replacement_path = tmp.path().join("ort_replacement.so");
    std::fs::copy(&real_ort, &active_path).expect("copy ORT to active_path");
    std::fs::copy(&real_ort, &replacement_path).expect("copy ORT to replacement_path");

    let current_exe = std::env::current_exe().expect("current_exe");
    let mut cmd = Command::new(&current_exe);
    cmd.arg("--exact")
        .arg("cached_ort_init_rejects_atomically_replaced_same_path_file")
        .arg("--nocapture")
        .env_remove("ORT_DYLIB_PATH")
        .env(CHILD_ENV_KEY, "atomic_replace")
        .env(ACTIVE_ENV_KEY, &active_path)
        .env(REPLACEMENT_ENV_KEY, &replacement_path);
    #[cfg(unix)]
    {
        let link_path = tmp.path().join("ort_link.so");
        std::os::unix::fs::symlink(&active_path, &link_path).expect("symlink to active_path");
        cmd.env(LINK_ENV_KEY, &link_path);
    }
    let output = cmd.output().expect("spawn atomic_replace child");

    assert!(
        output.status.success(),
        "atomic_replace child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(target_os = "linux")]
#[test]
fn explicit_ort_init_succeeds_when_process_maps_non_utf8_path() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt as _;
    use std::os::unix::process::CommandExt as _;

    if let Some(mode) = std::env::var_os(CHILD_ENV_KEY) {
        if mode == "non_utf8_exe_dir" {
            // Confirm `/proc/self/maps` genuinely contains non-UTF-8 bytes from the child binary path.
            assert!(
                std::fs::read_to_string("/proc/self/maps").is_err(),
                "expected child /proc/self/maps to contain non-UTF-8 path bytes"
            );
            let real_ort = PathBuf::from(std::env::var_os(REAL_ORT_ENV_KEY).expect("real ORT env"));
            let other_file = PathBuf::from(std::env::var_os(OTHER_FILE_ENV_KEY).expect("other file env"));

            let env_first = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(real_ort.clone()),
                allow_env_override: false,
            })
            .expect("explicit ORT init must succeed even when /proc/self/maps contains non-UTF-8 paths");

            let env_second = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(real_ort),
                allow_env_override: false,
            })
            .expect("repeated explicit ORT init with same path must remain idempotent");
            assert!(std::ptr::eq(env_first, env_second));

            let conflict = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(other_file),
                allow_env_override: false,
            });
            assert!(
                matches!(conflict, Err(LlmError::ModelLoad { .. })),
                "distinct library path must still be rejected with ModelLoad, got {conflict:?}"
            );
        }
        return;
    }

    let real_ort = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .expect("ORT_DYLIB_PATH must be set");
    let real_ort = std::fs::canonicalize(&real_ort).expect("canonicalize real ORT");

    let tmp = tempfile::tempdir().expect("create tempdir");
    let non_utf8_name = OsString::from_vec(b"non_utf8_\xff_dir".to_vec());
    let non_utf8_dir = tmp.path().join(non_utf8_name);
    std::fs::create_dir_all(&non_utf8_dir).expect("create non-UTF-8 dir");

    let copied_exe = non_utf8_dir.join("runtime_non_utf8_probe");
    let current_exe = std::env::current_exe().expect("current_exe");
    std::fs::copy(&current_exe, &copied_exe).expect("copy test binary into non-UTF-8 directory");
    let other_file = tmp.path().join("other_ort.so");
    std::fs::write(&other_file, b"distinct-ort").expect("write other file");

    let output = Command::new(&copied_exe)
        .arg0("runtime_non_utf8_probe")
        .arg("--exact")
        .arg("explicit_ort_init_succeeds_when_process_maps_non_utf8_path")
        .arg("--nocapture")
        .env_remove("ORT_DYLIB_PATH")
        .env(CHILD_ENV_KEY, "non_utf8_exe_dir")
        .env(REAL_ORT_ENV_KEY, &real_ort)
        .env(OTHER_FILE_ENV_KEY, &other_file)
        .output()
        .expect("spawn non_utf8_maps child from non-UTF-8 directory");

    assert!(
        output.status.success(),
        "non_utf8_maps child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(target_os = "linux")]
#[test]
fn linux_ort_init_succeeds_for_library_in_newline_directory() {
    if let Some(mode) = std::env::var_os(CHILD_ENV_KEY) {
        if mode == "newline_dir" {
            let newline_ort = PathBuf::from(std::env::var_os(REAL_ORT_ENV_KEY).expect("newline ORT env"));
            let env_first = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(newline_ort.clone()),
                allow_env_override: false,
            })
            .expect("explicit ORT init must succeed when library path contains literal newline");
            let env_second = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(newline_ort),
                allow_env_override: false,
            })
            .expect("idempotent re-init must succeed when /proc/self/maps escapes newline as \\012");
            assert!(std::ptr::eq(env_first, env_second));
        }
        return;
    }

    let real_ort = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .expect("ORT_DYLIB_PATH must be set");
    let real_ort = std::fs::canonicalize(&real_ort).expect("canonicalize real ORT");
    let tmp = tempfile::tempdir().expect("create tempdir");
    let newline_dir = tmp.path().join("dir_line1\nline2");
    std::fs::create_dir_all(&newline_dir).expect("create newline directory");
    let newline_ort = newline_dir.join(default_dylib_name());
    std::fs::copy(&real_ort, &newline_ort).expect("copy ORT into newline directory");

    let current_exe = std::env::current_exe().expect("current_exe");
    let output = Command::new(&current_exe)
        .arg("--exact")
        .arg("linux_ort_init_succeeds_for_library_in_newline_directory")
        .arg("--nocapture")
        .env_remove("ORT_DYLIB_PATH")
        .env(CHILD_ENV_KEY, "newline_dir")
        .env(REAL_ORT_ENV_KEY, &newline_ort)
        .output()
        .expect("spawn newline_dir child");

    assert!(
        output.status.success(),
        "newline_dir child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(target_os = "linux")]
#[test]
fn hard_link_to_loaded_ort_library_is_idempotent_while_distinct_copy_is_rejected() {
    const HARDLINK_PATH_ENV: &str = "NSH_ONNX_HARDLINK_PATH";

    if let Some(mode) = std::env::var_os(CHILD_ENV_KEY) {
        let orig_ort = PathBuf::from(std::env::var_os(REAL_ORT_ENV_KEY).expect("orig ORT env"));
        let hardlink_ort = PathBuf::from(std::env::var_os(HARDLINK_PATH_ENV).expect("hardlink ORT env"));
        let copy_ort = PathBuf::from(std::env::var_os(OTHER_FILE_ENV_KEY).expect("copy ORT env"));

        if mode == "hardlink_native" {
            let env_orig = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(orig_ort),
                allow_env_override: false,
            })
            .expect("initial load via original path must succeed");

            let env_link = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(hardlink_ort),
                allow_env_override: false,
            })
            .expect("repeated init via hard link to same inode must be idempotent");
            assert!(std::ptr::eq(env_orig, env_link));

            let copy_err = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(copy_ort),
                allow_env_override: false,
            });
            assert!(
                matches!(copy_err, Err(LlmError::ModelLoad { .. })),
                "distinct copy of ORT library must be rejected with ModelLoad, got {copy_err:?}"
            );
        } else if mode == "hardlink_external_preinit" {
            let _builder = ort::init_from(&orig_ort).expect("external ort::init_from(orig) must succeed");

            let env_link = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(hardlink_ort),
                allow_env_override: false,
            })
            .expect("init_runtime via hard link to externally loaded inode must succeed");

            let env_orig = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(orig_ort),
                allow_env_override: false,
            })
            .expect("subsequent init_runtime via original path must remain idempotent");
            assert!(std::ptr::eq(env_link, env_orig));

            let copy_err = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(copy_ort),
                allow_env_override: false,
            });
            assert!(
                matches!(copy_err, Err(LlmError::ModelLoad { .. })),
                "distinct copy must be rejected after external pre-init, got {copy_err:?}"
            );
        }
        return;
    }

    let real_ort = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .expect("ORT_DYLIB_PATH must be set");
    let real_ort = std::fs::canonicalize(&real_ort).expect("canonicalize real ORT");

    let tmp = tempfile::tempdir().expect("create tempdir");
    let orig_ort = tmp.path().join("ort_orig.so");
    let hardlink_ort = tmp.path().join("ort_hardlink.so");
    let copy_ort = tmp.path().join("ort_distinct_copy.so");
    std::fs::copy(&real_ort, &orig_ort).expect("copy ORT to orig");
    std::fs::hard_link(&orig_ort, &hardlink_ort).expect("create hard link to orig");
    std::fs::copy(&real_ort, &copy_ort).expect("create distinct copy of ORT");

    let current_exe = std::env::current_exe().expect("current_exe");
    for mode in ["hardlink_native", "hardlink_external_preinit"] {
        let output = Command::new(&current_exe)
            .arg("--exact")
            .arg("hard_link_to_loaded_ort_library_is_idempotent_while_distinct_copy_is_rejected")
            .arg("--nocapture")
            .env_remove("ORT_DYLIB_PATH")
            .env(CHILD_ENV_KEY, mode)
            .env(REAL_ORT_ENV_KEY, &orig_ort)
            .env(HARDLINK_PATH_ENV, &hardlink_ort)
            .env(OTHER_FILE_ENV_KEY, &copy_ort)
            .output()
            .unwrap_or_else(|err| panic!("spawn {mode} child failed: {err}"));

        assert!(
            output.status.success(),
            "{mode} child failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn host_built_environment_and_literal_deleted_suffix_library_succeed() {
    if let Some(mode) = std::env::var_os(CHILD_ENV_KEY) {
        let real_ort = PathBuf::from(std::env::var_os(REAL_ORT_ENV_KEY).expect("real ORT env"));
        if mode == "host_env" {
            let host_env = ort::init_from(&real_ort)
                .expect("host ort::init_from")
                .with_name("host-app")
                .with_telemetry(false)
                .build()
                .expect("host build ort::Environment");

            // Failed registration with a wrong library path borrows `&host_env` without dropping
            // it, so the caller can immediately retry with the matching library path.
            let wrong_path = real_ort
                .parent()
                .expect("real_ort parent")
                .join("definitely_not_the_loaded_ort.so");
            assert!(
                nsh_onnx::init_runtime_with_environment(
                    &host_env,
                    &OnnxRuntimeConfig {
                        library_path: Some(wrong_path),
                        allow_env_override: false,
                    },
                )
                .is_err()
            );

            let env_ref = nsh_onnx::init_runtime_with_environment(
                &host_env,
                &OnnxRuntimeConfig {
                    library_path: Some(real_ort.clone()),
                    allow_env_override: false,
                },
            )
            .expect("init_runtime_with_environment must accept host Environment after retry");
            let env_again = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(real_ort),
                allow_env_override: false,
            })
            .expect("subsequent init_runtime must return registered host Environment");
            assert!(std::ptr::eq(env_ref, env_again));
        } else if mode == "literal_deleted_suffix" {
            let env_del = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(real_ort.clone()),
                allow_env_override: false,
            })
            .expect("existing library whose filename ends with ' (deleted)' must verify cleanly");
            let env_again = init_runtime(&OnnxRuntimeConfig {
                library_path: Some(real_ort),
                allow_env_override: false,
            })
            .expect("idempotent re-init on literal ' (deleted)' filename must succeed");
            assert!(std::ptr::eq(env_del, env_again));
        }
        return;
    }

    let real_ort = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .expect("ORT_DYLIB_PATH must be set");
    let real_ort = std::fs::canonicalize(&real_ort).expect("canonicalize real ORT");

    let tmp = tempfile::tempdir().expect("create tempdir");
    let deleted_name_ort = tmp.path().join("libonnxruntime.so (deleted)");
    std::fs::copy(&real_ort, &deleted_name_ort).expect("copy ORT to literal ' (deleted)' filename");

    let current_exe = std::env::current_exe().expect("current_exe");
    for (mode, lib) in [
        ("host_env", &real_ort),
        ("literal_deleted_suffix", &deleted_name_ort),
    ] {
        let output = Command::new(&current_exe)
            .arg("--exact")
            .arg("host_built_environment_and_literal_deleted_suffix_library_succeed")
            .arg("--nocapture")
            .env_remove("ORT_DYLIB_PATH")
            .env(CHILD_ENV_KEY, mode)
            .env(REAL_ORT_ENV_KEY, lib)
            .output()
            .unwrap_or_else(|err| panic!("spawn {mode} child failed: {err}"));
        assert!(
            output.status.success(),
            "{mode} child failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
