#![doc = include_str!("../README.md")]

mod analyzer;
mod embedding;
mod fingerprint;
mod reference_library;
mod runtime_selection;
mod speech;
pub mod surface;
mod tasks;
#[cfg(test)]
mod test_support;
pub mod transcription;

pub use analyzer::AudioRecognitionAnalyzer;
pub use embedding::{
    AudioEmbedding, AudioEmbeddingExtractor, SpectralAudioEmbedder, SpectralEmbeddingConfig,
};
pub use fingerprint::{
    duration_prefilter, fingerprint_similarity_with_offset, parse_fpcalc_json, parse_fpcalc_record,
    rank_fingerprint_candidates, run_default_fpcalc, run_fpcalc, shifted_similarity,
    FingerprintCandidate, FingerprintMatchedSegment, FingerprintRecord,
};
pub use media_core::{TranscriptSegmentContract, TranscriptionContract};
pub use reference_library::{
    compare_audio_samples, AudioMatchOptions, AudioRecognitionMatch, AudioReference,
    AudioReferenceLibrary, AudioReferenceLibrarySnapshot, AudioSimilarity,
};
#[allow(deprecated)]
pub use runtime_selection::AudioModelSelection;
pub use runtime_selection::{AudioRuntime, AudioRuntimeSelection, FallbackPolicy};
pub use speech::speech_recognition_response_from_transcription;
#[allow(deprecated)]
pub use speech::{transcribe_audio, SpeechRecognitionRequest, SpeechRecognitionResponse};
pub use tasks::{
    classify_audio, detect_audio_events, embed_audio, AudioClassPrediction,
    AudioClassificationRequest, AudioClassificationResponse, AudioEmbeddingRequest,
    AudioEmbeddingResponse, AudioEventDetectionRequest, AudioEventDetectionResponse,
    AudioEventPrediction, AudioFeatureFrame, AudioFeatureSummary, ImportedAudioPrediction,
};
#[allow(deprecated)]
pub use transcription::{
    transcribe, transcription_plan, AudioTranscriptionProvider, ImportedTranscriptionProvider,
    TranscriptionBackendPlan, TranscriptionInput, TranscriptionProviderKind, TranscriptionRequest,
    TranscriptionResponse, TranscriptionRuntimeSelection, WhisperCppTranscriptionPlan,
};
