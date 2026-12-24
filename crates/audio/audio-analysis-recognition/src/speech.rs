//! Speech recognition requests answered through the transcription contract.

#[allow(deprecated)]
use crate::transcription::{transcribe, TranscriptionInput, TranscriptionRequest};
use audio_contracts::Result;
use media_core::{TranscriptSegmentContract, TranscriptionContract};

use crate::runtime_selection::{unsupported_runtime, AudioRuntime, AudioRuntimeSelection};

/// Request for speech recognition.
#[deprecated(
    note = "use audio-analysis-transcription for real ASR or imported timed-text normalization"
)]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpeechRecognitionRequest {
    /// Optional source identifier.
    #[serde(default)]
    pub source: Option<String>,
    /// Optional language hint.
    #[serde(default)]
    pub language: Option<String>,
    /// Runtime selection.
    #[serde(default)]
    pub model: AudioRuntimeSelection,
    /// Caller-supplied transcript segments.
    #[serde(default)]
    pub imported_segments: Vec<TranscriptSegmentContract>,
}

/// Response for speech recognition.
#[deprecated(note = "use audio-analysis-transcription for real ASR")]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpeechRecognitionResponse {
    /// Accepted flag for generated package surfaces.
    pub accepted: bool,
    /// Operation name.
    pub operation: String,
    /// Selected model id.
    pub model_id: String,
    /// Runtime used.
    pub runtime: AudioRuntime,
    /// Transcript contract returned by ASR.
    pub transcript: TranscriptionContract,
}

#[allow(deprecated)]
impl SpeechRecognitionResponse {
    /// Returns the full transcript text, synthesizing it from segments when the
    /// transcript does not carry a separate aggregate text field.
    pub fn text(&self) -> String {
        self.transcript
            .text
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                self.transcript
                    .segments
                    .iter()
                    .map(|segment| segment.text.trim())
                    .filter(|text| !text.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
    }

    /// Returns transcript segments for compatibility with older callers.
    pub fn segments(&self) -> &[TranscriptSegmentContract] {
        &self.transcript.segments
    }
}

/// Handles ASR from imported transcript segments.
#[deprecated(
    note = "use audio-analysis-transcription for real ASR or imported timed-text normalization"
)]
#[allow(deprecated)]
pub fn transcribe_audio(request: SpeechRecognitionRequest) -> Result<SpeechRecognitionResponse> {
    if request.imported_segments.is_empty() {
        return unsupported_runtime(
            "native speech recognition requires text-transcripts native whisper.cpp execution or imported segments",
        );
    }

    let response = transcribe(request.into())?;
    Ok(SpeechRecognitionResponse {
        accepted: response.accepted,
        operation: response.operation,
        model_id: response.model_id,
        runtime: crate::transcription::model_backend_to_audio_runtime(&response.backend),
        transcript: response.transcript,
    })
}

/// Builds a speech recognition response from a full transcript contract.
#[allow(deprecated)]
pub fn speech_recognition_response_from_transcription(
    model: &AudioRuntimeSelection,
    transcript: TranscriptionContract,
) -> Result<SpeechRecognitionResponse> {
    let response = transcribe(TranscriptionRequest {
        source: None,
        language: None,
        input: TranscriptionInput::ImportedContract { transcript },
        runtime: model.clone().into(),
    })?;
    Ok(SpeechRecognitionResponse {
        accepted: response.accepted,
        operation: response.operation,
        model_id: response.model_id,
        runtime: crate::transcription::model_backend_to_audio_runtime(&response.backend),
        transcript: response.transcript,
    })
}

#[cfg(test)]
#[allow(deprecated)]
mod tests {
    use super::*;

    #[test]
    fn task_transcription_imports_segments() {
        let response = transcribe_audio(SpeechRecognitionRequest {
            source: Some("clip.wav".to_string()),
            language: Some("en".to_string()),
            model: AudioRuntimeSelection::default(),
            imported_segments: vec![TranscriptSegmentContract::new(0, "hello")
                .with_time_range(Some(0.0), Some(1.0))
                .unwrap()
                .with_confidence(Some(0.9))
                .unwrap()],
        })
        .unwrap();

        assert_eq!(response.runtime, AudioRuntime::Imported);
        assert_eq!(response.text(), "hello");
    }

    #[test]
    fn speech_recognition_request_delegates_to_generic_transcription() {
        let response = transcribe_audio(SpeechRecognitionRequest {
            source: Some("clip.wav".to_string()),
            language: Some("en".to_string()),
            model: AudioRuntimeSelection::default(),
            imported_segments: vec![TranscriptSegmentContract::new(0, "delegated")],
        })
        .unwrap();

        assert_eq!(response.runtime, AudioRuntime::Imported);
        assert_eq!(response.text(), "delegated");
        assert_eq!(response.transcript.source.as_deref(), Some("clip.wav"));
    }
}
