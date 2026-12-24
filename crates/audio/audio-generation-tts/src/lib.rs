#![doc = include_str!("../README.md")]

mod native_bundle;
mod native_device;
mod native_f5;
mod native_vocos;
mod output;
mod provider;
mod request;
pub mod surface;
mod text_chunking;

pub use native_device::{
    NativeTtsDeviceReport as NativeF5DeviceReport, NativeTtsDeviceReport as NativeVocosDeviceReport,
};
pub use native_f5::{
    run_f5_mel_diagnostic, NativeF5BundleReport, NativeF5ConfigReport, NativeF5MelDiagnosticOutput,
    NativeF5MelDiagnosticRequest, NativeF5MelReport,
};
pub use native_vocos::{
    run_vocos_vocoder_diagnostic, NativeVocosAudioFrameReport, NativeVocosBundleReport,
    NativeVocosConfigReport, NativeVocosMelInput, NativeVocosMelReport,
    NativeVocosVocoderDiagnosticOutput, NativeVocosVocoderDiagnosticRequest,
    NativeVocosWeightsReport,
};
pub use output::{
    SpeechSynthesisDiagnostic, SpeechSynthesisInferenceControlsReport,
    SpeechSynthesisNativeDiagnostics, SpeechSynthesisOutput, SpeechSynthesisStatus,
};
pub use provider::{
    synthesize, NativeF5VocosSpeechSynthesisProvider, SpeechSynthesisProvider,
    UnsupportedSpeechSynthesisProvider,
};
pub use request::{
    NativeTtsDevicePreference, PcmAudio, ReferencePromptAsrFallback, ReferenceVoicePrompt,
    ReferenceVoicePromptAudio, SpeechSynthesisOptions, SpeechSynthesisProviderSelection,
    SpeechSynthesisRequest, SpeechSynthesisVocoderSelection, TtsModelBundleSelection,
};
pub use text_chunking::{
    speech_synthesis_text_chunking_report, SpeechSynthesisTextChunkReport,
    SpeechSynthesisTextChunkingReport,
};
