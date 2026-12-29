//! Execution provider selection and hardware acceleration policy contracts.

use core::fmt;

use crate::error::LlmError;

/// Upper bound on inference worker thread counts enforced across ONNX and Whisper sessions
/// to prevent excessive thread-pool allocation or OS thread exhaustion.
pub const MAX_INFERENCE_THREADS: u32 = 256;

/// Target hardware execution provider for inference sessions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "nsh", derive(nsh_core::prelude::PropEnum))]
pub enum ExecutionProvider {
    /// Automatically pick the best compiled and runtime-available provider for the host OS.
    #[default]
    Auto,
    /// Pure CPU execution.
    Cpu,
    /// Apple Metal GPU execution.
    Metal,
    /// Apple CoreML execution (CPU, GPU, and Apple Neural Engine).
    #[cfg_attr(feature = "nsh", prop(rename = "coreml"))]
    CoreMl,
    /// Windows DirectML GPU/NPU execution.
    #[cfg_attr(feature = "nsh", prop(rename = "directml"))]
    DirectMl,
    /// Android Neural Networks API execution.
    Nnapi,
    /// Cross-platform Vulkan GPU execution.
    Vulkan,
}

impl ExecutionProvider {
    /// Returns the canonical lowercase identifier for this execution provider.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::CoreMl => "coreml",
            Self::DirectMl => "directml",
            Self::Nnapi => "nnapi",
            Self::Vulkan => "vulkan",
        }
    }

    /// Returns `true` when this variant names an explicit hardware accelerator.
    #[must_use]
    pub const fn is_hardware(self) -> bool {
        matches!(self, Self::Metal | Self::CoreMl | Self::DirectMl | Self::Nnapi | Self::Vulkan)
    }
}

impl fmt::Display for ExecutionProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Fallback behavior when a requested execution provider is unavailable or fails initialization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "nsh", derive(nsh_core::prelude::PropEnum))]
pub enum AcceleratorPolicy {
    /// Fall back cleanly to [`ExecutionProvider::Cpu`] if hardware acceleration is unavailable.
    #[default]
    Fallback,
    /// Fail with [`LlmError::AcceleratorUnavailable`] if the requested provider cannot be used.
    Strict,
}

/// Hardware acceleration configuration shared across inference sessions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AcceleratorConfig {
    /// Requested execution provider.
    pub provider: ExecutionProvider,
    /// Behavior when the requested provider cannot be initialized.
    pub policy: AcceleratorPolicy,
    /// Optional backend device ordinal for multi-GPU hosts.
    pub device_id: Option<i32>,
    /// Optional thread hint forwarded to CPU or backend workers.
    pub num_threads: Option<u32>,
}

impl AcceleratorConfig {
    /// Validates static invariants on the accelerator configuration.
    pub fn validate(&self) -> Result<(), LlmError> {
        if let Some(device_id) = self.device_id
            && device_id < 0
        {
            return Err(LlmError::InvalidInput {
                message: "accelerator device_id must be >= 0".to_owned(),
            });
        }
        if let Some(num_threads) = self.num_threads
            && (num_threads == 0 || num_threads > MAX_INFERENCE_THREADS)
        {
            return Err(LlmError::InvalidInput {
                message: format!(
                    "accelerator num_threads must be within 1..={MAX_INFERENCE_THREADS} when specified"
                ),
            });
        }
        Ok(())
    }
}

const APPLE_ORDER: &[ExecutionProvider] = &[
    ExecutionProvider::Metal,
    ExecutionProvider::CoreMl,
    ExecutionProvider::Cpu,
];
const WINDOWS_ORDER: &[ExecutionProvider] = &[
    ExecutionProvider::DirectMl,
    ExecutionProvider::Vulkan,
    ExecutionProvider::Cpu,
];
const ANDROID_ORDER: &[ExecutionProvider] = &[
    ExecutionProvider::Nnapi,
    ExecutionProvider::Vulkan,
    ExecutionProvider::Cpu,
];
const DEFAULT_ORDER: &[ExecutionProvider] = &[ExecutionProvider::Vulkan, ExecutionProvider::Cpu];

/// Returns the platform preference order used when resolving [`ExecutionProvider::Auto`].
#[must_use]
pub fn platform_preference_order() -> &'static [ExecutionProvider] {
    platform_preference_order_for(
        std::env::consts::OS,
        if cfg!(target_vendor = "apple") {
            "apple"
        } else {
            ""
        },
    )
}

/// Returns the [`ExecutionProvider::Auto`] preference order for an explicit OS/vendor pair.
#[must_use]
pub fn platform_preference_order_for(target_os: &str, target_vendor: &str) -> &'static [ExecutionProvider] {
    if target_vendor == "apple" || matches!(target_os, "macos" | "ios" | "tvos" | "visionos") {
        APPLE_ORDER
    } else if target_os == "windows" {
        WINDOWS_ORDER
    } else if target_os == "android" {
        ANDROID_ORDER
    } else {
        DEFAULT_ORDER
    }
}

/// Resolves ordered execution provider candidates for `config` given `available` backend EPs.
///
/// Under [`AcceleratorPolicy::Strict`], an explicit hardware provider is returned alone and never
/// falls back to [`ExecutionProvider::Cpu`]. Under [`AcceleratorPolicy::Fallback`], CPU is appended
/// as a fallback candidate whenever available.
pub fn resolve_execution_providers(
    config: &AcceleratorConfig,
    available: &[ExecutionProvider],
) -> Result<Vec<ExecutionProvider>, LlmError> {
    resolve_execution_providers_for(config, available, platform_preference_order())
}

/// Resolves execution provider candidates using an explicit `auto_order` preference list.
pub fn resolve_execution_providers_for(
    config: &AcceleratorConfig,
    available: &[ExecutionProvider],
    auto_order: &[ExecutionProvider],
) -> Result<Vec<ExecutionProvider>, LlmError> {
    config.validate()?;

    match config.provider {
        ExecutionProvider::Cpu => {
            if available.contains(&ExecutionProvider::Cpu) {
                Ok(vec![ExecutionProvider::Cpu])
            } else {
                Err(LlmError::AcceleratorUnavailable {
                    requested: ExecutionProvider::Cpu,
                    reason: "CPU execution provider is unavailable".to_owned(),
                })
            }
        },
        ExecutionProvider::Auto => {
            let mut candidates = Vec::new();
            for &ep in auto_order {
                if available.contains(&ep) && !candidates.contains(&ep) {
                    candidates.push(ep);
                }
            }
            if available.contains(&ExecutionProvider::Cpu) && !candidates.contains(&ExecutionProvider::Cpu) {
                candidates.push(ExecutionProvider::Cpu);
            }
            if candidates.is_empty() {
                return Err(LlmError::AcceleratorUnavailable {
                    requested: ExecutionProvider::Auto,
                    reason: "no execution provider is available on this host".to_owned(),
                });
            }
            Ok(candidates)
        },
        requested => {
            let is_available = available.contains(&requested);
            match config.policy {
                AcceleratorPolicy::Strict => {
                    if is_available {
                        Ok(vec![requested])
                    } else {
                        Err(LlmError::AcceleratorUnavailable {
                            requested,
                            reason: format!(
                                "execution provider '{requested}' is not compiled or unavailable on this platform"
                            ),
                        })
                    }
                },
                AcceleratorPolicy::Fallback => {
                    let mut candidates = Vec::new();
                    if is_available {
                        candidates.push(requested);
                    }
                    if available.contains(&ExecutionProvider::Cpu) {
                        candidates.push(ExecutionProvider::Cpu);
                    }
                    if candidates.is_empty() {
                        return Err(LlmError::AcceleratorUnavailable {
                            requested,
                            reason: format!(
                                "execution provider '{requested}' and CPU fallback are both unavailable"
                            ),
                        });
                    }
                    Ok(candidates)
                },
            }
        },
    }
}
