//! Provider traits, request/response DTOs and the small provider adapters.

use std::path::Path;

use media_core::{DetectError, Result, TranscriptionContract};
use serde::{Deserialize, Serialize};

#[cfg(feature = "alignment")]
use crate::ctc_alignment;
use crate::{
    invalid_request, native_audio, native_bundles, AlignmentOptions, DiarizationOptions,
    NoopTranscriptionPipelineObserver, SpeakerAudio, SpeakerDiarizationResponse, SpeechSpan,
    TranscriptionPipelineObserver, TranscriptionSource, TranscriptionTask,
};
#[cfg(not(feature = "alignment"))]
use crate::{setup_error, unsupported_runtime};
use rubato::{
    audioadapter_buffers::direct::InterleavedSlice, Fft, FixedSync, Resampler, WindowFunction,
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
            validate_alignment_setup(&self.options)?;
            Err(unsupported_runtime(format!(
            "CTC alignment execution for `{}` is planned behind the alignment provider; default tests use mock alignment providers",
            request.model_id
        )))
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

pub(crate) fn normalize_samples_source(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    source: Option<String>,
) -> Result<LoadedAudio> {
    if sample_rate == 0 || channels == 0 {
        return Err(DetectError::InvalidAudioFormat {
            sample_rate,
            channels,
        });
    }
    if samples.is_empty() {
        return Err(invalid_request("empty audio"));
    }
    if !samples.len().is_multiple_of(channels as usize) {
        return Err(invalid_request(
            "sample count must contain complete interleaved frames",
        ));
    }
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(invalid_request("audio samples must be finite"));
    }
    let mono = if channels == 1 {
        samples.to_vec()
    } else {
        samples
            .chunks_exact(channels as usize)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect::<Vec<_>>()
    };
    let samples = if sample_rate == 16_000 {
        mono
    } else {
        resample_to_16khz(&mono, sample_rate)?
    };
    Ok(LoadedAudio {
        samples,
        sample_rate: 16_000,
        channels: 1,
        source,
    })
}

/// Converts mono audio to 16 kHz, filtering out content the lower rate cannot
/// hold so that it does not alias into the speech band. Adds no delay.
pub(crate) fn resample_to_16khz(samples: &[f32], from_rate: u32) -> Result<Vec<f32>> {
    // Least input frames per FFT block: flat to 7.4 kHz from 48 kHz input.
    const MIN_BLOCK_FRAMES: usize = 1024;
    // Block size grows with the rate when it shares no factor with 16 kHz.
    const MAX_RATE: u32 = 1_000_000;
    if from_rate > MAX_RATE {
        return Err(invalid_request(format!(
            "unsupported sample rate {from_rate} Hz; expected at most {MAX_RATE} Hz"
        )));
    }
    let (mut divisor, mut remainder) = (from_rate as usize, 16_000);
    while remainder != 0 {
        (divisor, remainder) = (remainder, divisor % remainder);
    }
    // Blocks hold whole periods of the rate ratio. An even count keeps half a
    // block, the filter delay that gets trimmed, a whole number of samples.
    let unit = from_rate as usize / divisor;
    let block_frames = unit * MIN_BLOCK_FRAMES.div_ceil(unit).next_multiple_of(2);
    let resample_error =
        |error: &dyn std::fmt::Display| invalid_request(format!("failed to resample: {error}"));
    let mut resampler = Fft::<f32>::new_custom(
        from_rate as usize,
        16_000,
        block_frames,
        1,
        1,
        WindowFunction::BlackmanHarris2,
        FixedSync::Both,
    )
    .map_err(|error| resample_error(&error))?;
    let input =
        InterleavedSlice::new(samples, 1, samples.len()).map_err(|error| resample_error(&error))?;
    let mut output = resampler
        .process_all(&input, samples.len(), None)
        .map_err(|error| resample_error(&error))?
        .take_data();
    let output_len = (samples.len() as f64 * 16_000.0 / f64::from(from_rate))
        .round()
        .max(1.0) as usize;
    output.resize(output_len, 0.0);
    Ok(output)
}

#[cfg(not(feature = "alignment"))]
pub(crate) fn validate_alignment_setup(options: &AlignmentOptions) -> Result<()> {
    if !cfg!(feature = "alignment") {
        return Err(unsupported_runtime(
            "CTC alignment requested but the binary lacks the `alignment` feature",
        ));
    }
    if let Some(bundle) = &options.model_bundle {
        validate_model_bundle_files(
            bundle,
            &[
                "config.json",
                "tokenizer.json",
                "preprocessor_config.json",
                "model.safetensors",
            ],
        )
    } else {
        Err(setup_error(
            "required CTC alignment model bundle is missing",
        ))
    }
}

pub(crate) fn validate_model_bundle_files(bundle: &Path, files: &[&str]) -> Result<()> {
    native_bundles::validate_required_bundle_files(bundle, files)
}
