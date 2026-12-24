//! Synthesis result, status and diagnostics.

use serde::{Deserialize, Serialize};

use crate::request::{PcmAudio, SpeechSynthesisOptions, SpeechSynthesisProviderSelection};
use crate::text_chunking::SpeechSynthesisTextChunkingReport;

/// Status returned by synthesis operations.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum SpeechSynthesisStatus {
    Ready,
    SetupRequired,
    UnsupportedRuntime,
}

/// A single setup or runtime diagnostic.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SpeechSynthesisDiagnostic {
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub help: Option<String>,
}

impl SpeechSynthesisDiagnostic {
    pub(crate) fn new(
        code: impl Into<String>,
        message: impl Into<String>,
        help: Option<&str>,
    ) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            help: help.map(str::to_string),
        }
    }
}

/// Result of a synthesis request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SpeechSynthesisOutput {
    pub status: SpeechSynthesisStatus,
    pub provider: SpeechSynthesisProviderSelection,
    #[serde(default)]
    pub audio: Option<PcmAudio>,
    #[serde(default)]
    pub native_diagnostics: Option<SpeechSynthesisNativeDiagnostics>,
    pub diagnostics: Vec<SpeechSynthesisDiagnostic>,
}

/// Resolved native inference controls that were accepted into a provider path.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SpeechSynthesisInferenceControlsReport {
    #[serde(default)]
    pub seed: Option<u64>,
    pub steps: u32,
    pub cfg_strength: f32,
    pub speed: f32,
    pub max_duration_seconds: f32,
    pub remove_silence: bool,
}

impl SpeechSynthesisInferenceControlsReport {
    pub fn from_options(
        options: &SpeechSynthesisOptions,
        default_steps: u32,
        default_cfg_strength: f32,
        default_speed: f32,
        default_max_duration_seconds: f32,
    ) -> Self {
        Self {
            seed: options.seed,
            steps: options.steps.unwrap_or(default_steps),
            cfg_strength: options.cfg_strength.unwrap_or(default_cfg_strength),
            speed: options.speed.unwrap_or(default_speed),
            max_duration_seconds: options
                .max_duration_seconds
                .unwrap_or(default_max_duration_seconds),
            remove_silence: options.remove_silence,
        }
    }
}

/// Native provider/vocoder diagnostics returned by end-to-end synthesis.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SpeechSynthesisNativeDiagnostics {
    pub provider: String,
    pub model_id: String,
    pub vocoder: String,
    pub vocoder_model_id: String,
    pub inference: SpeechSynthesisInferenceControlsReport,
    #[serde(default)]
    pub text_chunking: SpeechSynthesisTextChunkingReport,
    pub runtime: String,
    pub device: String,
    pub bundle_source: String,
    pub provider_bundle_source: String,
    pub vocoder_bundle_source: String,
}
