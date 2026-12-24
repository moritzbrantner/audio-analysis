//! Runtime, model and fallback choice shared by every task request.

use audio_contracts::{DetectError, Result};
use model_runtime::ModelSpec;

/// Runtime families for audio execution and postprocessing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioRuntime {
    /// ONNX Runtime-backed native inference.
    Onnx,
    /// Candle-backed native inference.
    Candle,
    /// Whisper.cpp-backed ASR.
    WhisperCpp,
    /// Demucs-backed source separation.
    Demucs,
    /// External command-backed execution.
    External,
    /// Deterministic spectral fallback.
    Spectral,
    /// Deterministic heuristic fallback.
    Heuristic,
    /// Caller-supplied predictions or outputs.
    Imported,
}

/// Fallback behavior when the selected native runtime cannot run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FallbackPolicy {
    /// Return a typed error.
    #[default]
    Error,
    /// Use a fast deterministic fallback.
    FastFallback,
    /// Use a spectral or heuristic fallback.
    HeuristicFallback,
}

/// Runtime selection supplied by API, CLI, or UI callers.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct AudioRuntimeSelection {
    /// Optional preset or compatibility model identifier.
    #[serde(default)]
    pub model_id: Option<String>,
    /// Optional generic model spec.
    #[serde(default)]
    pub model: Option<ModelSpec>,
    /// Optional preferred runtime.
    #[serde(default, rename = "runtime")]
    pub backend: Option<AudioRuntime>,
    /// Fallback policy for unsupported native paths.
    #[serde(default)]
    pub fallback_policy: FallbackPolicy,
}

/// Compatibility alias for callers migrating from model-shaped audio APIs.
#[deprecated(note = "use AudioRuntimeSelection")]
pub type AudioModelSelection = AudioRuntimeSelection;

pub(crate) fn selected_model_id(selection: &AudioRuntimeSelection, default: &str) -> String {
    selection
        .model_id
        .clone()
        .or_else(|| selection.model.as_ref().map(|model| model.name.clone()))
        .unwrap_or_else(|| default.to_string())
}

pub(crate) fn unsupported_runtime<T>(message: &str) -> Result<T> {
    Err(DetectError::InvalidArgument(format!(
        "unsupported_runtime: {message}"
    )))
}
