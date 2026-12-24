//! Diarization option checks and the diagnostics a pipeline response reports.

use media_core::Result;

use crate::{DiarizationOptions, SpeakerAssignmentPolicy, SpeakerDiarizationResponse};

pub(crate) fn validate_diarization_options(options: &DiarizationOptions) -> Result<()> {
    options.speaker.validate()
}

pub(crate) fn diarization_speaker_count(response: &SpeakerDiarizationResponse) -> usize {
    response
        .segments
        .iter()
        .map(|segment| segment.speaker.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len()
}

pub(crate) fn diagnostic_usize(diagnostics: &[String], key: &str) -> Option<usize> {
    let prefix = format!("{key}=");
    diagnostics
        .iter()
        .find_map(|diagnostic| diagnostic.strip_prefix(&prefix))
        .and_then(|value| value.parse().ok())
}

pub(crate) fn diarization_progress_provider(
    provider_id: &str,
    options: &DiarizationOptions,
) -> String {
    if options
        .model_id
        .trim()
        .to_ascii_lowercase()
        .starts_with("pyannote/")
    {
        "pyannote".to_string()
    } else {
        provider_id.to_string()
    }
}

pub(crate) fn diarization_diagnostics(
    provider_id: &str,
    response: &SpeakerDiarizationResponse,
    options: &DiarizationOptions,
) -> Vec<String> {
    let speaker_count = diarization_speaker_count(response);
    let mut diagnostics = vec![
        format!("diarizationProvider={provider_id}"),
        format!("diarizationRuntime={}", diarization_runtime_value(response)),
        format!("diarizationModelId={}", response.model_id),
        format!("diarizationSegmentCount={}", response.segments.len()),
        format!("diarizationSpeakerCount={speaker_count}"),
        format!(
            "diarizationAssignmentPolicy={}",
            speaker_assignment_policy_value(options.assignment_policy)
        ),
    ];
    if let Some(min) = options.min_speakers {
        diagnostics.push(format!("diarizationMinSpeakers={min}"));
        if speaker_count < min {
            diagnostics.push(format!(
                "diarizationSpeakerCountBelowRequestedMin={speaker_count}/{min}"
            ));
            if response.segments.len() < min {
                diagnostics.push("diarizationSpeakerBoundsSaturated=true".to_string());
            }
        }
    }
    if let Some(max) = options.max_speakers {
        diagnostics.push(format!("diarizationMaxSpeakers={max}"));
        if speaker_count > max {
            diagnostics.push(format!(
                "diarizationSpeakerCountAboveRequestedMax={speaker_count}/{max}"
            ));
        }
    }
    if options.min_speakers.is_some() || options.max_speakers.is_some() {
        diagnostics.push("diarizationSpeakerBoundsApplied=true".to_string());
    }
    if diarization_runtime_is_heuristic(response) {
        diagnostics.push("diarizationBaseline=heuristic-native".to_string());
    } else if diarization_runtime_value(response) == "onnx" {
        diagnostics.push("speakerEmbeddingProvider=onnx".to_string());
        if let Some(dimension) = options.speaker_embedding_dimension {
            diagnostics.push(format!("speakerEmbeddingDimension={dimension}"));
        }
        diagnostics.push("diarizationBaseline=false".to_string());
    }
    diagnostics
}

pub(crate) fn diarization_runtime_value(response: &SpeakerDiarizationResponse) -> &'static str {
    match response.runtime {
        audio_analysis_speakers::AudioRuntime::Onnx => "onnx",
        audio_analysis_speakers::AudioRuntime::Candle => "candle",
        audio_analysis_speakers::AudioRuntime::WhisperCpp => "whisper_cpp",
        audio_analysis_speakers::AudioRuntime::Demucs => "demucs",
        audio_analysis_speakers::AudioRuntime::External => "external",
        audio_analysis_speakers::AudioRuntime::Spectral => "spectral",
        audio_analysis_speakers::AudioRuntime::Heuristic => "heuristic",
        audio_analysis_speakers::AudioRuntime::Imported => "imported",
    }
}

pub(crate) fn diarization_runtime_is_heuristic(response: &SpeakerDiarizationResponse) -> bool {
    response.runtime == audio_analysis_speakers::AudioRuntime::Heuristic
}

pub(crate) fn speaker_assignment_policy_value(policy: SpeakerAssignmentPolicy) -> &'static str {
    match policy {
        SpeakerAssignmentPolicy::Majority => "majority",
        SpeakerAssignmentPolicy::NearestStart => "nearestStart",
        SpeakerAssignmentPolicy::StrictContained => "strictContained",
    }
}
