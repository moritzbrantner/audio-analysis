//! Stage order, observation, cancellation and session reuse.

use super::*;

#[derive(Default)]
struct MockAlignmentProvider;

impl ForcedAlignmentProvider for MockAlignmentProvider {
    fn provider_id(&self) -> &str {
        "mock-aligner"
    }

    fn align(&mut self, request: AlignmentRequest) -> Result<AlignmentResponse> {
        Ok(AlignmentResponse {
            model_id: request.model_id,
            words: vec![AlignedWord {
                segment_index: 0,
                word_index: 0,
                text: "hello".to_string(),
                start_seconds: 0.05,
                end_seconds: 0.35,
                confidence: Some(0.91),
            }],
            chars: Vec::new(),
            diagnostics: vec!["mock alignment completed".to_string()],
        })
    }
}

#[derive(Default)]
struct CancelAtAlignmentObserver {
    cancelled: bool,
}

impl TranscriptionPipelineObserver for CancelAtAlignmentObserver {
    fn observe(&mut self, event: TranscriptionPipelineEvent) {
        if matches!(event, TranscriptionPipelineEvent::AlignmentStart { .. }) {
            self.cancelled = true;
        }
    }

    fn cancellation_requested(&self) -> bool {
        self.cancelled
    }
}

struct ObservingAsrProvider;

impl AudioTranscriptionProvider for ObservingAsrProvider {
    fn provider_id(&self) -> &str {
        "observing-asr"
    }

    fn transcribe(&mut self, request: AsrRequest) -> Result<AsrResponse> {
        MockAsrProvider.transcribe(request)
    }

    fn transcribe_with_observer(
        &mut self,
        request: AsrRequest,
        observer: &mut dyn TranscriptionPipelineObserver,
    ) -> Result<AsrResponse> {
        observer.observe(TranscriptionPipelineEvent::ModelLoadStart {
            stage: "asr".to_string(),
            provider: self.provider_id().to_string(),
            model_id: request.model_id.clone(),
        });
        observer.observe(TranscriptionPipelineEvent::ModelLoadEnd {
            stage: "asr".to_string(),
            provider: self.provider_id().to_string(),
            model_id: request.model_id.clone(),
            duration_seconds: 0.125,
        });
        observer.observe(TranscriptionPipelineEvent::ModelReuse {
            stage: "asr".to_string(),
            provider: self.provider_id().to_string(),
            model_id: request.model_id.clone(),
        });
        self.transcribe(request)
    }
}

struct ObservingAlignmentProvider;

impl ForcedAlignmentProvider for ObservingAlignmentProvider {
    fn provider_id(&self) -> &str {
        "observing-aligner"
    }

    fn align(&mut self, request: AlignmentRequest) -> Result<AlignmentResponse> {
        MockAlignmentProvider.align(request)
    }

    fn align_with_observer(
        &mut self,
        request: AlignmentRequest,
        observer: &mut dyn TranscriptionPipelineObserver,
    ) -> Result<AlignmentResponse> {
        observer.observe(TranscriptionPipelineEvent::ModelLoadStart {
            stage: "alignment".to_string(),
            provider: self.provider_id().to_string(),
            model_id: request.model_id.clone(),
        });
        observer.observe(TranscriptionPipelineEvent::ModelLoadEnd {
            stage: "alignment".to_string(),
            provider: self.provider_id().to_string(),
            model_id: request.model_id.clone(),
            duration_seconds: 0.25,
        });
        self.align(request)
    }
}

#[test]
fn cooperative_cancellation_stops_before_alignment_provider_work() {
    let mut request = sample_request();
    request.alignment.enabled = true;
    let mut vad = FixedVadProvider {
        segments: vec![SpeechSpan::new(0.0, 1.0, 1.0).unwrap()],
    };
    let mut asr = MockAsrProvider;
    let mut aligner = MockAlignmentProvider;
    let mut observer = CancelAtAlignmentObserver::default();

    let error = run_transcription_pipeline_with_observer(
        request,
        &mut vad,
        &mut asr,
        Some(&mut aligner),
        None,
        &mut observer,
    )
    .expect_err("cancellation should win before alignment provider work");

    assert!(error.to_string().contains("cancelled"));
}

#[test]
fn reusable_session_keeps_compatible_stack_and_replaces_incompatible_options() {
    let compatible = batch_test_request(CandleWhisperOptions {
        model_id: "openai/whisper-tiny.en".to_string(),
        ..CandleWhisperOptions::default()
    });
    let mut session = ReusableTranscriptionSession::new(
        ReusableTranscriptionSessionOptions::from_request(&compatible),
    )
    .expect("reusable session");

    session
        .prepare_for_request(&compatible)
        .expect("compatible request must retain the owned stack");
    assert_eq!(session.asr_provider.provider_id(), "candle-whisper");

    let incompatible = batch_test_request(CandleWhisperOptions {
        model_id: "openai/whisper-base.en".to_string(),
        ..CandleWhisperOptions::default()
    });
    session
        .prepare_for_request(&incompatible)
        .expect("incompatible provider configuration must replace the owned stack");
    assert_eq!(
        session.options.provider, incompatible.provider,
        "the session must retain the replacement provider configuration"
    );
}

#[test]
fn pipeline_observer_receives_model_load_and_reuse_events() {
    let mut request = sample_request();
    request.vad = TranscriptionVadOptions {
        enabled: false,
        ..TranscriptionVadOptions::default()
    };
    request.alignment = AlignmentOptions {
        enabled: true,
        model_id: "facebook/wav2vec2-base-960h".to_string(),
        ..AlignmentOptions::default()
    };
    let mut vad = FixedVadProvider {
        segments: vec![SpeechSpan::new(0.0, 0.5, 1.0).unwrap()],
    };
    let mut asr = ObservingAsrProvider;
    let mut aligner = ObservingAlignmentProvider;
    let mut observer = RecordingObserver::default();

    let response = run_transcription_pipeline_with_observer(
        request,
        &mut vad,
        &mut asr,
        Some(&mut aligner),
        None,
        &mut observer,
    )
    .expect("pipeline should run with observing providers");

    assert!(response.accepted);
    assert!(observer
        .events
        .contains(&TranscriptionPipelineEvent::ModelLoadStart {
            stage: "asr".to_string(),
            provider: "observing-asr".to_string(),
            model_id: "openai/whisper-large-v3-turbo".to_string(),
        }));
    assert!(observer
        .events
        .contains(&TranscriptionPipelineEvent::ModelLoadEnd {
            stage: "asr".to_string(),
            provider: "observing-asr".to_string(),
            model_id: "openai/whisper-large-v3-turbo".to_string(),
            duration_seconds: 0.125,
        }));
    assert!(observer
        .events
        .contains(&TranscriptionPipelineEvent::ModelReuse {
            stage: "asr".to_string(),
            provider: "observing-asr".to_string(),
            model_id: "openai/whisper-large-v3-turbo".to_string(),
        }));
    assert!(observer
        .events
        .contains(&TranscriptionPipelineEvent::ModelLoadStart {
            stage: "alignment".to_string(),
            provider: "observing-aligner".to_string(),
            model_id: "facebook/wav2vec2-base-960h".to_string(),
        }));
    assert!(observer
        .events
        .contains(&TranscriptionPipelineEvent::ModelLoadEnd {
            stage: "alignment".to_string(),
            provider: "observing-aligner".to_string(),
            model_id: "facebook/wav2vec2-base-960h".to_string(),
            duration_seconds: 0.25,
        }));
}

#[test]
fn pipeline_preserves_aligned_segment_associations_in_chronological_order() {
    struct OverlappingAsr;
    impl AudioTranscriptionProvider for OverlappingAsr {
        fn provider_id(&self) -> &str {
            "frozen-overlapping-asr"
        }
        fn transcribe(&mut self, request: AsrRequest) -> Result<AsrResponse> {
            let mut segments = Vec::new();
            for (index, text, start, end) in [
                (164, "And...", 0.0, 0.5),
                (165, "It's probably just a-", 0.26, 1.3),
            ] {
                let mut segment = TranscriptSegmentContract::new(index, text)
                    .with_time_range(Some(start), Some(end))?;
                segment.attributes.insert("timing".into(), "global".into());
                segment.speaker = Some(format!("speaker-{index}"));
                segments.push(segment);
            }
            Ok(AsrResponse {
                model_id: request.model_id,
                language: Some("en".into()),
                transcript: transcription_from_segments(
                    request.audio.source,
                    Some("en".into()),
                    segments,
                )?,
                diagnostics: Vec::new(),
            })
        }
    }
    struct OverlappingAlignment;
    impl ForcedAlignmentProvider for OverlappingAlignment {
        fn provider_id(&self) -> &str {
            "frozen-ctc"
        }
        fn align(&mut self, request: AlignmentRequest) -> Result<AlignmentResponse> {
            // Relative timings from Native WhisperX #372's minimized real CTC result.
            Ok(AlignmentResponse {
                model_id: request.model_id,
                words: vec![
                    AlignedWord {
                        segment_index: 164,
                        word_index: 0,
                        text: "And...".into(),
                        start_seconds: 0.35416666666669,
                        end_seconds: 0.47916666666669,
                        confidence: None,
                    },
                    AlignedWord {
                        segment_index: 165,
                        word_index: 0,
                        text: "It's".into(),
                        start_seconds: 0.34156862745098,
                        end_seconds: 0.45,
                        confidence: None,
                    },
                ],
                chars: vec![AlignedChar {
                    segment_index: 164,
                    char_index: 0,
                    character: "A".into(),
                    start_seconds: Some(0.35416666666669),
                    end_seconds: Some(0.4),
                    confidence: None,
                }],
                diagnostics: Vec::new(),
            })
        }
    }
    let mut request = sample_request();
    request.source = TranscriptionSource::Samples {
        samples: vec![0.1; 32_000],
        sample_rate: 16_000,
        channels: 1,
        source: Some("overlap.wav".into()),
    };
    request.alignment.enabled = true;
    let mut vad = FixedVadProvider {
        segments: vec![SpeechSpan::new(0.0, 2.0, 1.0).unwrap()],
    };
    let result = run_transcription_pipeline(
        request,
        &mut vad,
        &mut OverlappingAsr,
        Some(&mut OverlappingAlignment),
        None,
    )
    .expect("overlapping alignment must produce valid chronological segments");
    let transcript = result.transcript;
    transcript.validate_strict().unwrap();
    assert_eq!(
        transcript
            .segments
            .iter()
            .map(|segment| segment.index)
            .collect::<Vec<_>>(),
        vec![165, 164]
    );
    assert_eq!(transcript.segments[0].text, "It's probably just a-");
    assert_eq!(transcript.segments[0].words()[0].text, "It's");
    assert_eq!(
        transcript.segments[0].start_seconds(),
        Some(0.34156862745098)
    );
    assert_eq!(
        transcript.segments[0].speaker.as_deref(),
        Some("speaker-165")
    );
    assert_eq!(transcript.segments[1].text, "And...");
    assert_eq!(transcript.segments[1].words()[0].text, "And...");
    assert_eq!(transcript.segments[1].chars()[0].character, "A");
    assert_eq!(
        transcript.segments[1].start_seconds(),
        Some(0.35416666666669)
    );
    assert_eq!(
        transcript.segments[1].speaker.as_deref(),
        Some("speaker-164")
    );
    assert_eq!(
        transcript.text.as_deref(),
        Some("It's probably just a- And...")
    );
}

// native-whisperx#418: unaligned segments from overlapping chunks are ordered,
// not rejected by strict chronology validation.
#[test]
fn unaligned_pipeline_orders_overlapping_chunk_segments() {
    struct BackwardAsr;
    impl AudioTranscriptionProvider for BackwardAsr {
        fn provider_id(&self) -> &str {
            "frozen-backward-asr"
        }
        fn transcribe(&mut self, request: AsrRequest) -> Result<AsrResponse> {
            let mut segments = Vec::new();
            for (index, text, start, end) in [(0, "you", 1.0, 1.04), (1, "I'm a", 0.75, 1.5)] {
                let mut segment = TranscriptSegmentContract::new(index, text)
                    .with_time_range(Some(start), Some(end))?;
                segment.attributes.insert("timing".into(), "global".into());
                segments.push(segment);
            }
            Ok(AsrResponse {
                model_id: request.model_id,
                language: Some("en".into()),
                transcript: transcription_from_segments(
                    request.audio.source,
                    Some("en".into()),
                    segments,
                )?,
                diagnostics: Vec::new(),
            })
        }
    }
    let mut request = sample_request();
    request.source = TranscriptionSource::Samples {
        samples: vec![0.1; 32_000],
        sample_rate: 16_000,
        channels: 1,
        source: Some("backward.wav".into()),
    };
    request.alignment.enabled = false;
    let mut vad = FixedVadProvider {
        segments: vec![SpeechSpan::new(0.0, 2.0, 1.0).unwrap()],
    };
    let transcript = run_transcription_pipeline(request, &mut vad, &mut BackwardAsr, None, None)
        .expect("backward unaligned segments must not fail the file")
        .transcript;
    transcript.validate_strict().unwrap();
    assert_eq!(transcript.text.as_deref(), Some("I'm a you"));
}

#[test]
fn mock_pipeline_normalizes_offsets_alignment_and_diarization() {
    let mut request = sample_request();
    request.alignment.enabled = true;
    request.diarization.enabled = true;
    let mut vad = EnergyVoiceActivityDetector;
    let mut asr = MockAsrProvider;
    let mut aligner = MockAlignmentProvider;
    let mut diarizer = MockDiarizationProvider;
    let response = run_transcription_pipeline(
        request,
        &mut vad,
        &mut asr,
        Some(&mut aligner),
        Some(&mut diarizer),
    )
    .unwrap();
    assert!(response.accepted);
    assert_eq!(response.provider, "candle-whisper");
    assert_eq!(response.alignment.as_ref().unwrap().word_count, 1);
    assert_eq!(
        response.transcript.segments[0].words()[0]
            .speaker
            .as_deref(),
        Some("SPEAKER_00")
    );
    assert_eq!(
        response.transcript.segments[0].speaker.as_deref(),
        Some("SPEAKER_00")
    );
}

#[test]
fn native_pipeline_passes_translate_task_to_asr_provider() {
    let mut request = sample_request();
    request.provider = TranscriptionProviderSelection::CandleWhisper(CandleWhisperOptions {
        task: TranscriptionTask::Translate,
        ..CandleWhisperOptions::default()
    });
    let mut vad = EnergyVoiceActivityDetector;
    let mut asr = MockAsrProvider;

    let response = run_native_transcription_pipeline(request, &mut vad, &mut asr, None).unwrap();

    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "asrTask=translate"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "translationRuntime=whisper-task"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "translationTargetLanguage=en"));
    assert_eq!(response.transcript.language.as_deref(), Some("en"));
    assert!(response.alignment.is_none());
}
