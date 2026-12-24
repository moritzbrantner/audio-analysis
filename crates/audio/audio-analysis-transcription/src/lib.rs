#![doc = include_str!("../README.md")]

mod bounded_window;
mod ctc;
#[cfg(feature = "alignment")]
mod ctc_alignment;
mod errors;
#[cfg(feature = "candle")]
mod hugging_face;
#[cfg(all(feature = "model-bundles", feature = "candle"))]
mod model_cache;
mod native_audio;
mod native_bundles;
mod native_device;
#[cfg(feature = "alignment")]
mod native_wav2vec2;
#[cfg(feature = "alignment")]
mod native_wav2vec2_bundle;
#[cfg(feature = "alignment")]
mod native_wav2vec2_model;
#[cfg(feature = "candle")]
mod native_whisper;
#[cfg(feature = "candle")]
mod native_whisper_decode;
#[cfg(feature = "candle")]
mod native_whisper_q8_cpu;
#[cfg(feature = "candle")]
mod native_whisper_quantized;
mod options;
mod pipeline;
mod plans;
mod providers;
#[cfg(any(feature = "pyannote-vad", test))]
mod pyannote_vad;
mod resources;
mod runner;
#[cfg(any(feature = "silero-vad", test))]
mod silero_stream;
#[cfg(any(feature = "silero-vad", test))]
mod silero_vad;
pub mod surface;
#[cfg(test)]
mod tests;
mod transcript;
#[cfg(test)]
mod vad_test_support;
#[cfg(all(test, feature = "alignment"))]
mod wav2vec2_test_support;
mod whisper_cpp;
mod whisperx_import;

#[cfg(feature = "audio-io")]
pub use audio_analysis_io::{AudioIoError, SelectedMediaSource};
pub use audio_analysis_speakers::{
    AudioRuntime, EnergyVoiceActivityDetector, SpeakerAudio, SpeakerDiarizationOptions,
    SpeakerDiarizationResponse, SpeakerSegmentPrediction, SpeakerTranscriptAssignmentPolicy,
    SpeechSpan, VadOptions, VadResponse, VoiceActivityDetector,
};
pub use bounded_window::{
    BoundedPcmWindow, BoundedPcmWindowConfig, BoundedPcmWindowSession, BoundedPcmWindowStats,
};
pub use ctc::{align_ctc_emissions, CtcEmissionAlignmentRequest, CtcVocabulary};
#[cfg(feature = "candle")]
pub use native_whisper_quantized::{
    CandleQ8WhisperBatchDiagnostics, CandleQ8WhisperBatchOutput, CandleQ8WhisperDecoder,
    CandleQ8WhisperDecoderDiagnostics, CandleQ8WhisperDecoderOutput,
};
pub use options::*;
pub use pipeline::*;
pub use plans::*;
pub use providers::*;
#[cfg(feature = "pyannote-vad")]
pub use pyannote_vad::{
    inspect_pyannote_vad_bundle, PyannoteVadBundleReport, PyannoteVadOptions,
    PyannoteVadTranscriptionProvider,
};
pub use resources::{
    inspect_alignment_resources, inspect_candle_whisper_resources, CandleWhisperResourceInspection,
    NativeModelResourceInspection, NativeResourceDevice,
};
pub use runner::*;
#[cfg(feature = "silero-vad")]
pub use silero_stream::{FinalizedSpeechSpan, SileroVadStream, VadStreamUpdate};
#[cfg(feature = "silero-vad")]
pub use silero_vad::{SileroVadOptions, SileroVadTranscriptionProvider};
pub use whisper_cpp::{
    transcription_catalog as whisper_cpp_catalog, whisper_cpp_system_info,
    ModelStore as WhisperCppModelStore, WhisperCppCatalog, WhisperCppConfig, WhisperCppError,
    WhisperCppModel, WhisperCppModelStatus, WhisperCppPhase, WhisperCppProgressEvent,
    WhisperCppSegment, WhisperCppTranscriber as NativeWhisperCppTranscriber,
    WhisperCppTranscription,
};
pub use whisperx_import::*;

pub(crate) use errors::*;
pub(crate) use transcript::*;

/// Backward-compatible name for Transcript Speaker Assignment policy.
pub type SpeakerAssignmentPolicy = SpeakerTranscriptAssignmentPolicy;
