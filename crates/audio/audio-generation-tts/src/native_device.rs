//! The device a native TTS diagnostic runs on, and how it is reported.

use serde::{Deserialize, Serialize};

use crate::output::SpeechSynthesisDiagnostic;
use crate::request::NativeTtsDevicePreference;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct NativeTtsDeviceReport {
    pub preference: String,
    pub selected: String,
    pub cuda_active: bool,
    pub candle_feature_enabled: bool,
    pub cuda_feature_enabled: bool,
}

pub(crate) fn resolve_device(preference: NativeTtsDevicePreference) -> NativeTtsDeviceReport {
    let selected = match preference {
        NativeTtsDevicePreference::Cpu => "cpu".to_string(),
        NativeTtsDevicePreference::Cuda if cfg!(feature = "cuda") && cuda_available() => {
            "cuda:0".to_string()
        }
        NativeTtsDevicePreference::Cuda => "unavailable".to_string(),
        NativeTtsDevicePreference::Auto if cfg!(feature = "cuda") && cuda_available() => {
            "cuda:0".to_string()
        }
        NativeTtsDevicePreference::Auto => "cpu".to_string(),
    };
    NativeTtsDeviceReport {
        preference: preference.as_str().to_string(),
        cuda_active: selected.starts_with("cuda:"),
        selected,
        candle_feature_enabled: cfg!(feature = "candle"),
        cuda_feature_enabled: cfg!(feature = "cuda"),
    }
}

#[cfg(feature = "cuda")]
fn cuda_available() -> bool {
    candle_core::Device::new_cuda(0).is_ok()
}

#[cfg(not(feature = "cuda"))]
fn cuda_available() -> bool {
    false
}

pub(crate) fn device_diagnostics(device: &NativeTtsDeviceReport) -> Vec<SpeechSynthesisDiagnostic> {
    match (device.preference.as_str(), device.selected.as_str()) {
        ("auto", "cpu") if device.cuda_feature_enabled => vec![SpeechSynthesisDiagnostic::new(
            "native_tts_cpu_fallback",
            "CUDA-preferred auto device selection fell back to CPU because CUDA was unavailable."
                .to_string(),
            Some("Use provider.device = `cuda` to require CUDA, or keep `auto` for CPU fallback."),
        )],
        ("auto", "cpu") => vec![SpeechSynthesisDiagnostic::new(
            "native_tts_cpu_fallback",
            "Auto device selection used CPU because this build does not enable CUDA.".to_string(),
            Some("Rebuild with `--features cuda` to prefer CUDA when hardware is available."),
        )],
        ("cuda", "unavailable") => vec![SpeechSynthesisDiagnostic::new(
            "native_tts_cuda_unavailable",
            "CUDA was requested but is unavailable to this native TTS build.".to_string(),
            Some("Rebuild with `--features cuda` on a CUDA-capable host, or request `cpu`/`auto`."),
        )],
        _ => Vec::new(),
    }
}
