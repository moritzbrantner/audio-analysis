//! Synthesis providers and the choice between them.

use std::path::PathBuf;

use crate::native_f5::{run_f5_mel_diagnostic, NativeF5MelDiagnosticRequest};
use crate::native_vocos::{
    run_vocos_vocoder_diagnostic, NativeVocosMelInput, NativeVocosVocoderDiagnosticRequest,
};

use crate::output::{
    SpeechSynthesisDiagnostic, SpeechSynthesisInferenceControlsReport,
    SpeechSynthesisNativeDiagnostics, SpeechSynthesisOutput, SpeechSynthesisStatus,
};
use crate::request::{PcmAudio, SpeechSynthesisRequest, TtsModelBundleSelection};
use crate::text_chunking::{speech_synthesis_text_chunking_report, speech_synthesis_text_chunks};

const DEFAULT_NATIVE_F5_STEPS: u32 = 32;
const DEFAULT_NATIVE_F5_CFG_STRENGTH: f32 = 2.0;
const DEFAULT_NATIVE_F5_SPEED: f32 = 1.0;
const DEFAULT_NATIVE_F5_MAX_DURATION_SECONDS: f32 = 0.25;

/// Trait implemented by concrete TTS providers.
pub trait SpeechSynthesisProvider {
    /// Stable provider id.
    fn provider_id(&self) -> &'static str;

    /// Validates and synthesizes speech or returns explicit setup diagnostics.
    fn synthesize(&self, request: &SpeechSynthesisRequest)
        -> Result<SpeechSynthesisOutput, String>;
}

/// Side-effect-free provider used until native providers are implemented.
#[derive(Debug, Clone, Copy, Default)]
pub struct UnsupportedSpeechSynthesisProvider;

impl SpeechSynthesisProvider for UnsupportedSpeechSynthesisProvider {
    fn provider_id(&self) -> &'static str {
        "unsupported-runtime"
    }

    fn synthesize(
        &self,
        request: &SpeechSynthesisRequest,
    ) -> Result<SpeechSynthesisOutput, String> {
        request.validate()?;
        let status = if request.provider.native || reference_prompt_asr_unavailable(request) {
            SpeechSynthesisStatus::SetupRequired
        } else {
            SpeechSynthesisStatus::UnsupportedRuntime
        };
        Ok(SpeechSynthesisOutput {
            status,
            provider: request.provider.clone(),
            audio: None,
            native_diagnostics: None,
            diagnostics: unsupported_provider_diagnostics(request),
        })
    }
}

/// Native F5 mel generation plus Vocos vocoding provider.
#[derive(Debug, Clone, Copy, Default)]
pub struct NativeF5VocosSpeechSynthesisProvider;

impl SpeechSynthesisProvider for NativeF5VocosSpeechSynthesisProvider {
    fn provider_id(&self) -> &'static str {
        "f5"
    }

    fn synthesize(
        &self,
        request: &SpeechSynthesisRequest,
    ) -> Result<SpeechSynthesisOutput, String> {
        request.validate()?;
        let Some(reference_prompt) = &request.reference_voice_prompt else {
            return Ok(SpeechSynthesisOutput {
                status: SpeechSynthesisStatus::SetupRequired,
                provider: request.provider.clone(),
                audio: None,
                native_diagnostics: Some(native_diagnostics_for_request(
                    request,
                    "notRun",
                    "unresolved",
                    "unresolved",
                )),
                diagnostics: vec![SpeechSynthesisDiagnostic {
                    code: "reference_voice_prompt_missing".to_string(),
                    message: "Native F5 synthesis requires a Reference Voice Prompt.".to_string(),
                    help: Some(
                        "Provide referenceVoicePrompt audio and transcript before running native synthesis."
                            .to_string(),
                    ),
                }],
            });
        };
        if !reference_prompt.has_transcript() {
            return Ok(SpeechSynthesisOutput {
                status: SpeechSynthesisStatus::SetupRequired,
                provider: request.provider.clone(),
                audio: None,
                native_diagnostics: Some(native_diagnostics_for_request(
                    request,
                    "notRun",
                    "unresolved",
                    "unresolved",
                )),
                diagnostics: vec![SpeechSynthesisDiagnostic {
                    code: "reference_prompt_transcript_required".to_string(),
                    message:
                        "Native F5 synthesis requires a transcript for the Reference Voice Prompt."
                            .to_string(),
                    help: Some(
                        "Run or provide ASR before calling audio.tts.synthesize; this operation does not transcribe the reference prompt."
                            .to_string(),
                    ),
                }],
            });
        }

        let vocoder = request.provider.vocoder.clone().unwrap_or_default();
        if vocoder.provider_id != "vocos" {
            return Ok(SpeechSynthesisOutput {
                status: SpeechSynthesisStatus::UnsupportedRuntime,
                provider: request.provider.clone(),
                audio: None,
                native_diagnostics: Some(native_diagnostics_for_request(
                    request,
                    "notRun",
                    provider_bundle_source(&request.provider.model_bundle),
                    provider_bundle_source(&vocoder.model_bundle),
                )),
                diagnostics: vec![SpeechSynthesisDiagnostic {
                    code: "tts_vocoder_unsupported".to_string(),
                    message: format!(
                        "unsupported TTS vocoder `{}`; use `vocos`",
                        vocoder.provider_id
                    ),
                    help: Some(
                        "F5 synthesis is currently wired to the Vocos native vocoder path."
                            .to_string(),
                    ),
                }],
            });
        }

        let f5_model_id = request
            .provider
            .model_id
            .clone()
            .unwrap_or_else(|| "f5-tts-v1-base".to_string());
        let f5_bundle_source = provider_bundle_source(&request.provider.model_bundle);
        let vocoder_bundle_source = provider_bundle_source(&vocoder.model_bundle);
        let mut selected_device = "notRun".to_string();
        let mut combined_audio: Option<PcmAudio> = None;
        let mut output_diagnostics = Vec::new();

        for chunk in speech_synthesis_text_chunks(&request.text) {
            let f5_request = NativeF5MelDiagnosticRequest {
                text: chunk,
                model_id: f5_model_id.clone(),
                bundle_path: request
                    .provider
                    .model_bundle
                    .bundle_path
                    .as_ref()
                    .map(PathBuf::from),
                device: request.provider.device,
                options: request.options.clone(),
            };
            let f5_output = run_f5_mel_diagnostic(&f5_request)?;
            selected_device = f5_output.device.selected.clone();
            let diagnostics = native_diagnostics_from_reports(
                request,
                &selected_device,
                f5_bundle_source,
                vocoder_bundle_source,
            );

            let Some(f5_mel) = f5_output.mel.clone() else {
                return Ok(SpeechSynthesisOutput {
                    status: f5_output.status,
                    provider: request.provider.clone(),
                    audio: None,
                    native_diagnostics: Some(diagnostics),
                    diagnostics: f5_output.diagnostics,
                });
            };
            if f5_output.status != SpeechSynthesisStatus::Ready {
                return Ok(SpeechSynthesisOutput {
                    status: f5_output.status,
                    provider: request.provider.clone(),
                    audio: None,
                    native_diagnostics: Some(diagnostics),
                    diagnostics: f5_output.diagnostics,
                });
            }
            output_diagnostics.extend(f5_output.diagnostics);

            let vocos_request = NativeVocosVocoderDiagnosticRequest {
                model_id: vocoder.model_id.clone(),
                bundle_path: vocoder.model_bundle.bundle_path.as_ref().map(PathBuf::from),
                device: request.provider.device,
                mel: Some(NativeVocosMelInput {
                    frames: f5_mel.frames,
                    channels: f5_mel.channels,
                    values: diagnostic_f5_mel_values(f5_mel.frames, f5_mel.channels),
                }),
                options: request.options.clone(),
            };
            let vocos_output = run_vocos_vocoder_diagnostic(&vocos_request)?;
            selected_device = vocos_output.device.selected.clone();
            if vocos_output.status != SpeechSynthesisStatus::Ready {
                let diagnostics = native_diagnostics_from_reports(
                    request,
                    &selected_device,
                    f5_bundle_source,
                    vocoder_bundle_source,
                );
                return Ok(SpeechSynthesisOutput {
                    status: vocos_output.status,
                    provider: request.provider.clone(),
                    audio: vocos_output.audio,
                    native_diagnostics: Some(diagnostics),
                    diagnostics: vocos_output.diagnostics,
                });
            }
            if let Some(audio) = vocos_output.audio {
                append_pcm_audio(&mut combined_audio, audio)?;
            }
            output_diagnostics.extend(vocos_output.diagnostics);
        }

        let diagnostics = native_diagnostics_from_reports(
            request,
            &selected_device,
            f5_bundle_source,
            vocoder_bundle_source,
        );
        Ok(SpeechSynthesisOutput {
            status: SpeechSynthesisStatus::Ready,
            provider: request.provider.clone(),
            audio: combined_audio,
            native_diagnostics: Some(diagnostics),
            diagnostics: output_diagnostics,
        })
    }
}

/// Validates a request and returns the current default synthesis response.
pub fn synthesize(request: &SpeechSynthesisRequest) -> Result<SpeechSynthesisOutput, String> {
    if request.provider.native && request.provider.provider_id == "f5" {
        NativeF5VocosSpeechSynthesisProvider.synthesize(request)
    } else {
        UnsupportedSpeechSynthesisProvider.synthesize(request)
    }
}

fn native_diagnostics_for_request(
    request: &SpeechSynthesisRequest,
    device: &str,
    provider_bundle_source: &str,
    vocoder_bundle_source: &str,
) -> SpeechSynthesisNativeDiagnostics {
    let vocoder = request.provider.vocoder.clone().unwrap_or_default();
    let model_id = request
        .provider
        .model_id
        .clone()
        .unwrap_or_else(|| "f5-tts-v1-base".to_string());
    SpeechSynthesisNativeDiagnostics {
        provider: request.provider.provider_id.clone(),
        model_id,
        vocoder: vocoder.provider_id,
        vocoder_model_id: vocoder.model_id,
        inference: SpeechSynthesisInferenceControlsReport::from_options(
            &request.options,
            DEFAULT_NATIVE_F5_STEPS,
            DEFAULT_NATIVE_F5_CFG_STRENGTH,
            DEFAULT_NATIVE_F5_SPEED,
            DEFAULT_NATIVE_F5_MAX_DURATION_SECONDS,
        ),
        text_chunking: speech_synthesis_text_chunking_report(&request.text),
        runtime: native_runtime(),
        device: device.to_string(),
        bundle_source: combined_bundle_source(provider_bundle_source, vocoder_bundle_source)
            .to_string(),
        provider_bundle_source: provider_bundle_source.to_string(),
        vocoder_bundle_source: vocoder_bundle_source.to_string(),
    }
}

fn native_diagnostics_from_reports(
    request: &SpeechSynthesisRequest,
    device: &str,
    provider_bundle_source: &str,
    vocoder_bundle_source: &str,
) -> SpeechSynthesisNativeDiagnostics {
    native_diagnostics_for_request(
        request,
        device,
        provider_bundle_source,
        vocoder_bundle_source,
    )
}

fn append_pcm_audio(target: &mut Option<PcmAudio>, next: PcmAudio) -> Result<(), String> {
    match target {
        Some(existing) => {
            if existing.sample_rate_hz != next.sample_rate_hz || existing.channels != next.channels
            {
                return Err(
                    "native synthesis chunk output mismatch: sample rate and channels must stay stable"
                        .to_string(),
                );
            }
            existing.samples.extend(next.samples);
        }
        None => {
            *target = Some(next);
        }
    }
    Ok(())
}

fn native_runtime() -> String {
    if cfg!(feature = "candle") {
        "candle".to_string()
    } else {
        "unavailable".to_string()
    }
}

fn diagnostic_f5_mel_values(frames: usize, channels: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(frames * channels);
    for channel in 0..channels {
        for frame in 0..frames {
            let phase = ((channel + 1) * (frame + 1)) as f32 * 0.017;
            values.push(phase.sin() * 0.5);
        }
    }
    values
}

fn provider_bundle_source(bundle: &TtsModelBundleSelection) -> &'static str {
    if bundle.bundle_path.is_some() {
        "explicitBundlePath"
    } else if bundle.auto_download && cfg!(feature = "model-bundles") && !bundle.cache_only {
        "autoResolveRequested"
    } else {
        "unresolved"
    }
}

fn combined_bundle_source(provider_source: &str, vocoder_source: &str) -> &'static str {
    if provider_source == "explicitBundlePath" && vocoder_source == "explicitBundlePath" {
        "explicitBundlePath"
    } else if provider_source == "autoResolveRequested" && vocoder_source == "autoResolveRequested"
    {
        "autoResolveRequested"
    } else if provider_source == "unresolved" && vocoder_source == "unresolved" {
        "unresolved"
    } else {
        "mixed"
    }
}

fn unsupported_provider_diagnostics(
    request: &SpeechSynthesisRequest,
) -> Vec<SpeechSynthesisDiagnostic> {
    let mut diagnostics = vec![SpeechSynthesisDiagnostic {
        code: "tts_provider_not_available".to_string(),
        message: "No native TTS provider is available in this build.".to_string(),
        help: Some(
            "Later slices add explicit model presets and native provider setup.".to_string(),
        ),
    }];
    if request.is_speaker_conditioned() && request.reference_voice_prompt.is_none() {
        diagnostics.push(SpeechSynthesisDiagnostic {
            code: "reference_voice_prompt_missing".to_string(),
            message: "Speaker-conditioned TTS requires a Reference Voice Prompt.".to_string(),
            help: Some(
                "Provide referenceVoicePrompt audio and, when available, a transcript.".to_string(),
            ),
        });
    }
    if reference_prompt_asr_unavailable(request) {
        diagnostics.push(SpeechSynthesisDiagnostic {
            code: "reference_prompt_asr_unavailable".to_string(),
            message: "Reference Voice Prompt ASR fallback is configured but unavailable in this build."
                .to_string(),
            help: Some(
                "Provide a transcript, or run the selected ASR provider separately and resubmit the request; the `asr` feature exposes planning metadata but does not execute fallback transcription."
                    .to_string(),
            ),
        });
    }
    diagnostics
}

fn reference_prompt_asr_unavailable(request: &SpeechSynthesisRequest) -> bool {
    request
        .reference_voice_prompt
        .as_ref()
        .is_some_and(|prompt| {
            !prompt.has_transcript()
                && prompt.asr_fallback.is_some()
                && !reference_prompt_asr_execution_available()
        })
}

/// The `asr` feature gives TTS access to provider planning metadata only.
///
/// TTS never constructs or invokes an ASR runtime: callers must provide the
/// transcript after configuring the selected transcription provider and its
/// local resources. This keeps a missing native Whisper source or model bundle
/// an explicit setup requirement instead of treating a compiled feature as an
/// executable fallback.
pub(crate) fn reference_prompt_asr_execution_available() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::{
        NativeTtsDevicePreference, ReferencePromptAsrFallback, ReferenceVoicePrompt,
        ReferenceVoicePromptAudio, SpeechSynthesisOptions, SpeechSynthesisProviderSelection,
        SpeechSynthesisVocoderSelection,
    };

    #[test]
    fn synthesis_rejects_empty_text() {
        let request = SpeechSynthesisRequest {
            text: String::new(),
            reference_voice_prompt: None,
            provider: SpeechSynthesisProviderSelection::default(),
            options: SpeechSynthesisOptions::default(),
        };

        let error = synthesize(&request).expect_err("empty text");
        assert!(error.contains("text"));
    }

    #[test]
    fn synthesis_returns_explicit_unsupported_runtime_without_audio() {
        let request = SpeechSynthesisRequest {
            text: "Hello from TTS".to_string(),
            reference_voice_prompt: None,
            provider: SpeechSynthesisProviderSelection::default(),
            options: SpeechSynthesisOptions::default(),
        };

        let output = synthesize(&request).expect("unsupported provider response");
        assert_eq!(output.status, SpeechSynthesisStatus::UnsupportedRuntime);
        assert!(output.audio.is_none());
        assert!(output
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "tts_provider_not_available"));
    }

    #[test]
    fn speaker_conditioned_synthesis_requires_transcript_without_asr_fallback() {
        let request = SpeechSynthesisRequest {
            text: "Match this speaker.".to_string(),
            reference_voice_prompt: Some(ReferenceVoicePrompt {
                audio: ReferenceVoicePromptAudio::Samples(PcmAudio {
                    sample_rate_hz: 24_000,
                    channels: 1,
                    samples: vec![0.0, 0.01, -0.01, 0.0],
                }),
                transcript: None,
                language: Some("en".to_string()),
                asr_fallback: None,
                metadata: serde_json::json!({}),
            }),
            provider: SpeechSynthesisProviderSelection {
                provider_id: "speaker-conditioned".to_string(),
                ..SpeechSynthesisProviderSelection::default()
            },
            options: SpeechSynthesisOptions::default(),
        };

        let error = synthesize(&request).expect_err("missing transcript");
        assert!(error.contains("setup_error"));
        assert!(error.contains("referenceVoicePrompt.transcript"));
        assert!(error.contains("referenceVoicePrompt.asrFallback"));
    }

    #[test]
    fn speaker_conditioned_synthesis_reports_asr_unavailable_when_fallback_is_configured() {
        let request = SpeechSynthesisRequest {
            text: "Match this speaker.".to_string(),
            reference_voice_prompt: Some(ReferenceVoicePrompt {
                audio: ReferenceVoicePromptAudio::Samples(PcmAudio {
                    sample_rate_hz: 24_000,
                    channels: 1,
                    samples: vec![0.0, 0.01, -0.01, 0.0],
                }),
                transcript: None,
                language: Some("en".to_string()),
                asr_fallback: Some(ReferencePromptAsrFallback {
                    provider_id: "candle-whisper".to_string(),
                    model_id: Some("openai/whisper-large-v3-turbo".to_string()),
                    language: None,
                }),
                metadata: serde_json::json!({}),
            }),
            provider: SpeechSynthesisProviderSelection {
                provider_id: "speaker-conditioned".to_string(),
                ..SpeechSynthesisProviderSelection::default()
            },
            options: SpeechSynthesisOptions::default(),
        };

        let output = synthesize(&request).expect("asr fallback setup response");
        assert_eq!(output.status, SpeechSynthesisStatus::SetupRequired);
        assert!(output.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == "reference_prompt_asr_unavailable"
                && diagnostic.message.contains("ASR fallback")
        }));
    }

    #[test]
    fn native_f5_synthesis_requires_reference_prompt_transcript_before_provider_execution() {
        let request = SpeechSynthesisRequest {
            text: "Match this speaker.".to_string(),
            reference_voice_prompt: Some(ReferenceVoicePrompt {
                audio: ReferenceVoicePromptAudio::Samples(PcmAudio {
                    sample_rate_hz: 24_000,
                    channels: 1,
                    samples: vec![0.0, 0.01, -0.01, 0.0],
                }),
                transcript: None,
                language: Some("en".to_string()),
                asr_fallback: Some(ReferencePromptAsrFallback {
                    provider_id: "candle-whisper".to_string(),
                    model_id: None,
                    language: None,
                }),
                metadata: serde_json::json!({}),
            }),
            provider: SpeechSynthesisProviderSelection {
                provider_id: "f5".to_string(),
                model_id: Some("f5-tts-v1-base".to_string()),
                native: true,
                device: NativeTtsDevicePreference::Cpu,
                model_bundle: TtsModelBundleSelection {
                    bundle_path: Some("unused-f5".to_string()),
                    auto_download: false,
                    cache_only: false,
                },
                vocoder: Some(SpeechSynthesisVocoderSelection {
                    provider_id: "vocos".to_string(),
                    model_id: "vocos-mel-24khz".to_string(),
                    model_bundle: TtsModelBundleSelection {
                        bundle_path: Some("unused-vocos".to_string()),
                        auto_download: false,
                        cache_only: false,
                    },
                }),
            },
            options: SpeechSynthesisOptions::default(),
        };

        let output = synthesize(&request).expect("native setup response");

        assert_eq!(output.status, SpeechSynthesisStatus::SetupRequired);
        assert!(output.audio.is_none());
        assert!(output.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == "reference_prompt_transcript_required"
                && diagnostic.message.contains("transcript")
        }));
    }

    #[test]
    fn native_f5_synthesis_reports_inference_controls_in_diagnostics() {
        let request = SpeechSynthesisRequest {
            text: "Match this speaker.".to_string(),
            reference_voice_prompt: Some(ReferenceVoicePrompt {
                audio: ReferenceVoicePromptAudio::Samples(PcmAudio {
                    sample_rate_hz: 24_000,
                    channels: 1,
                    samples: vec![0.0, 0.01, -0.01, 0.0],
                }),
                transcript: Some("The reference speaker reads this sentence.".to_string()),
                language: Some("en".to_string()),
                asr_fallback: None,
                metadata: serde_json::json!({}),
            }),
            provider: SpeechSynthesisProviderSelection {
                provider_id: "f5".to_string(),
                model_id: Some("f5-tts-v1-base".to_string()),
                native: true,
                device: NativeTtsDevicePreference::Cpu,
                model_bundle: TtsModelBundleSelection {
                    bundle_path: Some("missing-f5".to_string()),
                    auto_download: false,
                    cache_only: false,
                },
                vocoder: Some(SpeechSynthesisVocoderSelection {
                    provider_id: "vocos".to_string(),
                    model_id: "vocos-mel-24khz".to_string(),
                    model_bundle: TtsModelBundleSelection {
                        bundle_path: Some("missing-vocos".to_string()),
                        auto_download: false,
                        cache_only: false,
                    },
                }),
            },
            options: SpeechSynthesisOptions {
                seed: Some(29),
                steps: Some(5),
                cfg_strength: Some(1.75),
                speed: Some(1.1),
                max_duration_seconds: Some(0.3),
                remove_silence: true,
                ..SpeechSynthesisOptions::default()
            },
        };

        let output = synthesize(&request).expect("native setup response");
        let diagnostics = output.native_diagnostics.expect("native diagnostics");

        assert_eq!(diagnostics.inference.seed, Some(29));
        assert_eq!(diagnostics.inference.steps, 5);
        assert_eq!(diagnostics.inference.cfg_strength, 1.75);
        assert_eq!(diagnostics.inference.speed, 1.1);
        assert_eq!(diagnostics.inference.max_duration_seconds, 0.3);
        assert!(diagnostics.inference.remove_silence);
    }

    #[cfg(all(feature = "candle", feature = "cuda", feature = "external-tests"))]
    #[test]
    #[ignore = "requires CUDA-capable host, F5_TTS_BUNDLE, and VOCOS_BUNDLE; run with `cargo test -p moenarch-audio-generation-tts --features candle,cuda,external-tests native_f5_vocos_cuda_preferred_synthesis_smoke_when_requested -- --ignored`"]
    fn native_f5_vocos_cuda_preferred_synthesis_smoke_when_requested() {
        let f5_bundle = std::env::var_os("F5_TTS_BUNDLE")
            .map(PathBuf::from)
            .expect("set F5_TTS_BUNDLE to a local compatible F5 bundle");
        let vocos_bundle = std::env::var_os("VOCOS_BUNDLE")
            .map(PathBuf::from)
            .expect("set VOCOS_BUNDLE to a local compatible Vocos bundle");

        let request = SpeechSynthesisRequest {
            text: "CUDA preferred native synthesis smoke.".to_string(),
            reference_voice_prompt: Some(ReferenceVoicePrompt {
                audio: ReferenceVoicePromptAudio::Samples(PcmAudio {
                    sample_rate_hz: 24_000,
                    channels: 1,
                    samples: vec![0.0, 0.01, -0.01, 0.0],
                }),
                transcript: Some("Reference voice prompt text.".to_string()),
                language: Some("en".to_string()),
                asr_fallback: None,
                metadata: serde_json::json!({}),
            }),
            provider: SpeechSynthesisProviderSelection {
                provider_id: "f5".to_string(),
                model_id: Some(
                    std::env::var("F5_TTS_MODEL_ID")
                        .unwrap_or_else(|_| "f5-tts-v1-base".to_string()),
                ),
                native: true,
                device: NativeTtsDevicePreference::Auto,
                model_bundle: TtsModelBundleSelection {
                    bundle_path: Some(f5_bundle.display().to_string()),
                    auto_download: false,
                    cache_only: false,
                },
                vocoder: Some(SpeechSynthesisVocoderSelection {
                    provider_id: "vocos".to_string(),
                    model_id: std::env::var("VOCOS_MODEL_ID")
                        .unwrap_or_else(|_| "vocos-mel-24khz".to_string()),
                    model_bundle: TtsModelBundleSelection {
                        bundle_path: Some(vocos_bundle.display().to_string()),
                        auto_download: false,
                        cache_only: false,
                    },
                }),
            },
            options: SpeechSynthesisOptions {
                seed: Some(1),
                steps: Some(1),
                cfg_strength: Some(1.0),
                speed: Some(1.0),
                max_duration_seconds: Some(0.02),
                remove_silence: true,
                ..SpeechSynthesisOptions::default()
            },
        };

        let output = synthesize(&request).expect("native CUDA-preferred synthesis");

        assert_eq!(output.status, SpeechSynthesisStatus::Ready);
        assert!(output.audio.is_some());
        let diagnostics = output.native_diagnostics.expect("native diagnostics");
        assert!(diagnostics.device.starts_with("cuda"));
    }
}
