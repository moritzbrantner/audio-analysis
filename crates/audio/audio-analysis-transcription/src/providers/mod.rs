//! Provider traits, request/response DTOs and the small provider adapters.

#[cfg(feature = "audio-io")]
use std::path::Path;

#[cfg(feature = "audio-io")]
use media_core::DetectError;
use media_core::{Result, TranscriptionContract};
use serde::{Deserialize, Serialize};

#[cfg(feature = "alignment")]
use crate::ctc_alignment;
#[cfg(not(feature = "alignment"))]
use crate::unsupported_runtime;
use crate::{
    invalid_request, native_audio, AlignmentOptions, DiarizationOptions,
    NoopTranscriptionPipelineObserver, SpeakerAudio, SpeakerDiarizationResponse, SpeechSpan,
    TranscriptionPipelineObserver, TranscriptionSource, TranscriptionTask,
};

mod candle;
#[cfg(feature = "diarization")]
mod diarization;
mod diarization_report;
mod whisper_cpp;
mod whisperx;

pub use candle::*;
#[cfg(feature = "diarization")]
pub use diarization::*;
pub(crate) use diarization_report::*;
pub use whisper_cpp::*;
pub use whisperx::*;

/// Loaded audio for native providers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
    #[serde(default)]
    pub source: Option<String>,
}

impl LoadedAudio {
    pub fn mono_16khz_from_source(source: &TranscriptionSource) -> Result<Self> {
        native_audio::mono_16khz_from_source(source)
    }

    /// Predecodes a finite media path with an optional zero-based audio-stream ordinal.
    ///
    /// Stream validation is completed by the FFmpeg provider before this function
    /// returns, and typed available-stream context is preserved in [`AudioIoError`].
    #[cfg(feature = "audio-io")]
    pub fn mono_16khz_from_selected_media(
        path: impl AsRef<Path>,
        audio_stream_index: Option<usize>,
    ) -> audio_analysis_io::AudioIoResult<Self> {
        native_audio::mono_16khz_from_selected_media(path.as_ref(), audio_stream_index)
    }

    pub fn duration_seconds(&self) -> f64 {
        if self.sample_rate == 0 || self.channels == 0 {
            return 0.0;
        }
        self.samples.len() as f64 / self.channels as f64 / self.sample_rate as f64
    }

    /// Borrows these samples as validated audio for voice activity detection.
    pub fn speaker_audio(&self) -> Result<SpeakerAudio<'_>> {
        SpeakerAudio::interleaved(&self.samples, self.sample_rate, self.channels)
    }
}

/// Error returned by selected-media transcription entrypoints.
#[cfg(feature = "audio-io")]
#[derive(Debug)]
pub enum SelectedMediaTranscriptionError {
    /// Media decode or typed audio-stream validation failed.
    Decode(audio_analysis_io::AudioIoError),
    /// The transcription pipeline failed after media validation and decode.
    Pipeline(DetectError),
}

#[cfg(feature = "audio-io")]
impl std::fmt::Display for SelectedMediaTranscriptionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode(error) => error.fmt(formatter),
            Self::Pipeline(error) => error.fmt(formatter),
        }
    }
}

#[cfg(feature = "audio-io")]
impl std::error::Error for SelectedMediaTranscriptionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(error) => Some(error),
            Self::Pipeline(error) => Some(error),
        }
    }
}

#[cfg(feature = "audio-io")]
impl From<audio_analysis_io::AudioIoError> for SelectedMediaTranscriptionError {
    fn from(error: audio_analysis_io::AudioIoError) -> Self {
        Self::Decode(error)
    }
}

/// What the selected VAD provider observed about the ASR chunks of one
/// request. It describes provider support for speech, not a speech/music
/// classification: energy activity is not evidence of speech, and no detected
/// spans is not proof of silence (the pipeline still decodes the full source).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AsrSpeechEvidence {
    /// VAD was disabled or the caller did not supply an observation.
    #[default]
    Unmeasured,
    /// The VAD provider returned no spans; chunks are a full-source fallback.
    NotDetected,
    /// An energy VAD reported activity; loudness alone does not prove speech.
    EnergyActivityOnly,
    /// A speech model VAD (Silero, pyannote) reported speech candidates.
    ModelSpeechCandidate,
    /// A provider whose evidence kind is not known reported spans.
    UnclassifiedProvider,
}

impl AsrSpeechEvidence {
    /// Stable diagnostic value (`vadActivityEvidence=...`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unmeasured => "unmeasured",
            Self::NotDetected => "notDetected",
            Self::EnergyActivityOnly => "energyActivityOnly",
            Self::ModelSpeechCandidate => "modelSpeechCandidate",
            Self::UnclassifiedProvider => "unclassifiedProvider",
        }
    }

    /// True only when a speech model, not loudness or a fallback, proposed
    /// the chunks as speech.
    pub fn supports_speech(self) -> bool {
        self == Self::ModelSpeechCandidate
    }
}

/// ASR provider request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AsrRequest {
    pub audio: LoadedAudio,
    pub chunks: Vec<SpeechSpan>,
    #[serde(default)]
    pub task: TranscriptionTask,
    pub language: Option<String>,
    pub model_id: String,
    /// VAD support for `chunks`; providers may use it to gate text that the
    /// decoder itself marks as probable non-speech.
    #[serde(default)]
    pub speech_evidence: AsrSpeechEvidence,
}

/// ASR provider response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AsrResponse {
    pub model_id: String,
    pub language: Option<String>,
    pub transcript: TranscriptionContract,
    #[serde(default)]
    pub diagnostics: Vec<String>,
}

/// Forced-alignment request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlignmentRequest {
    pub audio: LoadedAudio,
    pub transcript: TranscriptionContract,
    pub language: Option<String>,
    pub model_id: String,
}

/// Forced-alignment response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlignmentResponse {
    pub model_id: String,
    pub words: Vec<AlignedWord>,
    #[serde(default)]
    pub chars: Vec<AlignedChar>,
    #[serde(default)]
    pub diagnostics: Vec<String>,
}

/// One aligned word timing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlignedWord {
    pub segment_index: u64,
    pub word_index: usize,
    pub text: String,
    pub start_seconds: f64,
    pub end_seconds: f64,
    #[serde(default)]
    pub confidence: Option<f32>,
}

/// One aligned character timing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlignedChar {
    pub segment_index: u64,
    pub char_index: usize,
    pub character: String,
    #[serde(default)]
    pub start_seconds: Option<f64>,
    #[serde(default)]
    pub end_seconds: Option<f64>,
    #[serde(default)]
    pub confidence: Option<f32>,
}

/// Alignment summary included in pipeline responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlignmentSummary {
    pub provider: String,
    pub model_id: String,
    pub word_count: usize,
}

/// Trait for audio transcription providers.
pub trait AudioTranscriptionProvider {
    fn provider_id(&self) -> &str;
    fn transcribe(&mut self, request: AsrRequest) -> Result<AsrResponse>;

    fn transcribe_with_observer(
        &mut self,
        request: AsrRequest,
        _observer: &mut dyn TranscriptionPipelineObserver,
    ) -> Result<AsrResponse> {
        self.transcribe(request)
    }
}

/// Trait for forced alignment providers.
pub trait ForcedAlignmentProvider {
    fn provider_id(&self) -> &str;
    fn align(&mut self, request: AlignmentRequest) -> Result<AlignmentResponse>;

    fn align_with_observer(
        &mut self,
        request: AlignmentRequest,
        _observer: &mut dyn TranscriptionPipelineObserver,
    ) -> Result<AlignmentResponse> {
        self.align(request)
    }
}

/// Trait for transcript diarization and speaker assignment providers.
pub trait TranscriptDiarizationProvider {
    fn provider_id(&self) -> &str;
    fn diarize(
        &mut self,
        audio: LoadedAudio,
        transcript: &TranscriptionContract,
        options: &DiarizationOptions,
    ) -> Result<SpeakerDiarizationResponse>;

    fn diarize_with_observer(
        &mut self,
        audio: LoadedAudio,
        transcript: &TranscriptionContract,
        options: &DiarizationOptions,
        _observer: &mut dyn TranscriptionPipelineObserver,
    ) -> Result<SpeakerDiarizationResponse> {
        self.diarize(audio, transcript, options)
    }
}

/// Feature-gated CTC forced aligner.
#[derive(Debug, Clone, Default)]
pub struct CtcForcedAligner {
    pub options: AlignmentOptions,
}

impl ForcedAlignmentProvider for CtcForcedAligner {
    fn provider_id(&self) -> &str {
        "ctc-forced-aligner"
    }

    fn align(&mut self, request: AlignmentRequest) -> Result<AlignmentResponse> {
        let mut observer = NoopTranscriptionPipelineObserver;
        self.align_with_observer(request, &mut observer)
    }

    fn align_with_observer(
        &mut self,
        request: AlignmentRequest,
        observer: &mut dyn TranscriptionPipelineObserver,
    ) -> Result<AlignmentResponse> {
        let _ = &observer;
        #[cfg(feature = "alignment")]
        {
            ctc_alignment::align_with_observer(&self.options, request, observer)
        }
        #[cfg(not(feature = "alignment"))]
        {
            let _ = request;
            Err(unsupported_runtime(
                "CTC alignment requested but the binary lacks the `alignment` feature",
            ))
        }
    }
}

pub(crate) fn validate_asr_request(request: &AsrRequest) -> Result<()> {
    native_audio::validate_loaded_audio(&request.audio)?;
    if request.chunks.is_empty() {
        return Err(invalid_request(
            "ASR request must contain at least one speech chunk",
        ));
    }
    let duration = request.audio.duration_seconds();
    let tolerance = 1.0 / request.audio.sample_rate as f64;
    for chunk in &request.chunks {
        chunk.validate()?;
        if chunk.end_seconds > duration + tolerance {
            return Err(invalid_request(format!(
                "speech chunk end {:.6} exceeds audio duration {:.6}",
                chunk.end_seconds, duration
            )));
        }
    }
    Ok(())
}
