//! Build script compiling the C++ Vulkan device probe shim when the `vulkan` feature is active.

use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=csrc/vk_probe.cpp");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-env-changed=Vulkan_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=VULKAN_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=CMAKE_PREFIX_PATH");
    println!("cargo:rerun-if-env-changed=CMAKE_TOOLCHAIN_FILE");
    println!("cargo:rerun-if-env-changed=CMAKE_ARGS");
    println!("cargo:rerun-if-env-changed=GGML_VULKAN_VALIDATE");

    if std::env::var_os("CARGO_FEATURE_VULKAN").is_some() {
        let mut build = cc::Build::new();
        build.cpp(true).std("c++17").file("csrc/vk_probe.cpp");

        for var in ["Vulkan_INCLUDE_DIR", "VULKAN_INCLUDE_DIR"] {
            if let Some(dir) = std::env::var_os(var)
                && !dir.is_empty()
            {
                build.include(PathBuf::from(dir));
            }
        }

        if let Some(cmake_args) = std::env::var_os("CMAKE_ARGS") {
            for token in cmake_args.to_string_lossy().split_whitespace() {
                if let Some(dir) = token
                    .strip_prefix("-DVulkan_INCLUDE_DIR=")
                    .or_else(|| token.strip_prefix("-DVULKAN_INCLUDE_DIR="))
                    && !dir.is_empty()
                {
                    build.include(dir);
                }
            }
        }
        // `whisper-rs-sys 0.15.0` forwards `GGML_*` environment variables verbatim via
        // `cmake::Config::define` (not `-D...` flags inside `CMAKE_ARGS`); match CMake's `if()`
        // truthiness on `GGML_VULKAN_VALIDATE` so preflight requires the exact same extensions.
        if let Some(val) = std::env::var_os("GGML_VULKAN_VALIDATE")
            && is_cmake_truthy(&val.to_string_lossy())
        {
            build.define("GGML_VULKAN_VALIDATE", None);
        }

        if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
            add_vulkan_include_candidates(&mut build, &PathBuf::from(sdk));
        }

        if let Some(prefix_path) = std::env::var_os("CMAKE_PREFIX_PATH") {
            for prefix in std::env::split_paths(&prefix_path) {
                add_vulkan_include_candidates(&mut build, &prefix);
            }
        }

        if let Some(toolchain) = std::env::var_os("CMAKE_TOOLCHAIN_FILE")
            && !toolchain.is_empty()
        {
            let toolchain_path = PathBuf::from(toolchain);
            println!("cargo:rerun-if-changed={}", toolchain_path.display());
            for dir in probe_vulkan_include_dirs_via_cmake(&toolchain_path) {
                build.include(dir);
            }
        }

        if std::env::var_os("CARGO_CFG_WINDOWS").is_none()
            && let Ok(output) = std::process::Command::new("pkg-config")
                .args(["--cflags-only-I", "vulkan"])
                .output()
            && output.status.success()
        {
            for token in String::from_utf8_lossy(&output.stdout).split_whitespace() {
                if let Some(dir) = token.strip_prefix("-I")
                    && !dir.is_empty()
                {
                    build.include(dir);
                }
            }
        }

        build.compile("nsh_whisper_vk_probe");
    }
}

fn is_cmake_truthy(value: &str) -> bool {
    // Matches CMake's `cmValue::IsOff(value)` (`if(<variable>)`): `-NOTFOUND` suffix check is
    // case-sensitive, whereas the standalone false constants are case-insensitive.
    if value.is_empty() || value.ends_with("-NOTFOUND") {
        return false;
    }
    let upper = value.to_ascii_uppercase();
    !matches!(upper.as_str(), "0" | "OFF" | "NO" | "FALSE" | "N" | "IGNORE" | "NOTFOUND")
}

fn add_vulkan_include_candidates(build: &mut cc::Build, root: &Path) {
    for subdir in ["include", "Include"] {
        let inc = root.join(subdir);
        if inc.join("vulkan").join("vulkan.h").is_file() || inc.is_dir() {
            build.include(inc);
        }
    }
}

fn probe_vulkan_include_dirs_via_cmake(toolchain_file: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let Some(out_dir) = std::env::var_os("OUT_DIR").map(PathBuf::from) else {
        return dirs;
    };
    let probe_dir = out_dir.join("vk_include_probe");
    if std::fs::create_dir_all(&probe_dir).is_err() {
        return dirs;
    }
    let cmake_lists = probe_dir.join("CMakeLists.txt");
    let script = "\
cmake_minimum_required(VERSION 3.16)
project(nsh_vk_include_probe LANGUAGES NONE)
find_package(Vulkan QUIET)
if(Vulkan_INCLUDE_DIRS)
  message(STATUS \"NSH_VK_INC=${Vulkan_INCLUDE_DIRS}\")
elseif(Vulkan_INCLUDE_DIR)
  message(STATUS \"NSH_VK_INC=${Vulkan_INCLUDE_DIR}\")
endif()
";
    if std::fs::write(&cmake_lists, script).is_err() {
        return dirs;
    }

    let build_dir = probe_dir.join("build");
    let _ = std::fs::remove_dir_all(&build_dir);
    let mut cmd = std::process::Command::new("cmake");
    cmd.arg("-S")
        .arg(&probe_dir)
        .arg("-B")
        .arg(&build_dir)
        .arg(format!("-DCMAKE_TOOLCHAIN_FILE={}", toolchain_file.display()));
    if let Ok(output) = cmd.output() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        for line in stdout.lines() {
            if let Some(raw) = line.split("NSH_VK_INC=").nth(1) {
                for entry in raw.split(';') {
                    let trimmed = entry.trim();
                    if !trimmed.is_empty() {
                        dirs.push(PathBuf::from(trimmed));
                    }
                }
            }
        }
    }
    dirs
}
