//! Speech evidence and the ASR chunks planned from VAD spans.

use super::*;

#[test]
fn pipeline_merges_vad_speech_up_to_chunk_size_like_whisperx() {
    let mut vad = FixedVadProvider {
        segments: vec![
            SpeechSpan::new(0.0, 0.1, 0.5).unwrap(),
            SpeechSpan::new(0.15, 0.3, 0.9).unwrap(),
            SpeechSpan::new(0.35, 0.5, 0.7).unwrap(),
            SpeechSpan::new(0.55, 0.9, 0.6).unwrap(),
        ],
    };
    let mut request = sample_request();
    request.vad.detection.max_chunk_seconds = Some(0.5);
    let response =
        run_transcription_pipeline(request, &mut vad, &mut MockAsrProvider, None, None).unwrap();

    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "chunkCount=2"));
    let starts = response
        .transcript
        .segments
        .iter()
        .map(|segment| segment.start_seconds().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(starts, vec![0.0, 0.55]);
}

#[test]
fn no_vad_spans_are_recorded_as_unobserved_speech_not_proven_silence() {
    let mut vad = FixedVadProvider { segments: vec![] };
    let response =
        run_transcription_pipeline(sample_request(), &mut vad, &mut MockAsrProvider, None, None)
            .unwrap();
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "vadActivityEvidence=notDetected"));
    assert_eq!(
        response.vad_segments.len(),
        1,
        "ASR fallback remains explicit"
    );
    assert_eq!(response.vad_segments[0].score, 0.0);
    assert!(
        !response.transcript.segments.is_empty(),
        "lack of VAD evidence alone must not silently delete quiet speech"
    );
    assert!(
        response
            .diagnostics
            .iter()
            .any(|item| item == "mockAsrSpeechEvidence=notDetected"),
        "the full-source fallback must reach ASR as unsupported by VAD"
    );
}

#[test]
fn energy_activity_is_not_labeled_as_speech() {
    let mut vad = EnergyVoiceActivityDetector;
    let response =
        run_transcription_pipeline(sample_request(), &mut vad, &mut MockAsrProvider, None, None)
            .unwrap();
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "vadActivityEvidence=energyActivityOnly"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "mockAsrSpeechEvidence=energyActivityOnly"));
}

#[test]
fn only_speech_model_vad_providers_support_speech() {
    assert_eq!(
        vad_speech_evidence("silero-vad"),
        AsrSpeechEvidence::ModelSpeechCandidate
    );
    assert_eq!(
        vad_speech_evidence("pyannote-vad"),
        AsrSpeechEvidence::ModelSpeechCandidate
    );
    assert_eq!(
        vad_speech_evidence("energy-vad"),
        AsrSpeechEvidence::EnergyActivityOnly
    );
    assert_eq!(
        vad_speech_evidence("fixed-vad"),
        AsrSpeechEvidence::UnclassifiedProvider
    );
    for evidence in [
        AsrSpeechEvidence::Unmeasured,
        AsrSpeechEvidence::NotDetected,
        AsrSpeechEvidence::EnergyActivityOnly,
        AsrSpeechEvidence::UnclassifiedProvider,
    ] {
        assert!(!evidence.supports_speech(), "{evidence:?}");
        assert_eq!(
            CandleWhisperNoSpeechGate::RequireModelVadSpeech.resolve(evidence),
            CandleWhisperNoSpeechGate::RequireModelVadSpeech
        );
    }
    assert_eq!(
        CandleWhisperNoSpeechGate::RequireModelVadSpeech
            .resolve(AsrSpeechEvidence::ModelSpeechCandidate),
        CandleWhisperNoSpeechGate::LogProbabilityOverride
    );
    assert_eq!(
        CandleWhisperNoSpeechGate::default().resolve(AsrSpeechEvidence::NotDetected),
        CandleWhisperNoSpeechGate::LogProbabilityOverride,
        "the WhisperX-compatible default never tightens on its own"
    );
}

#[test]
fn only_a_vad_with_no_spans_limits_the_safety_net_to_the_first_attempt() {
    let strict = CandleWhisperNoSpeechGate::RequireModelVadSpeech;
    assert!(strict.limits_fallback_to_first_attempt(AsrSpeechEvidence::NotDetected));
    for evidence in [
        AsrSpeechEvidence::Unmeasured,
        AsrSpeechEvidence::EnergyActivityOnly,
        AsrSpeechEvidence::ModelSpeechCandidate,
        AsrSpeechEvidence::UnclassifiedProvider,
    ] {
        assert!(
            !strict.limits_fallback_to_first_attempt(evidence),
            "{evidence:?}"
        );
    }
    assert!(!CandleWhisperNoSpeechGate::LogProbabilityOverride
        .limits_fallback_to_first_attempt(AsrSpeechEvidence::NotDetected));
}

#[test]
fn asr_chunks_are_clamped_to_the_audio_duration() {
    let chunks = asr_chunks_from_speech(
        vec![
            SpeechSpan::new(0.0, 1.0, 1.0).unwrap(),
            SpeechSpan::new(9.0, 10.02, 1.0).unwrap(),
            SpeechSpan::new(10.05, 10.2, 1.0).unwrap(),
        ],
        &silent_audio(10.0),
        10.0,
        None,
    )
    .unwrap();

    let spans = chunks
        .iter()
        .map(|span| (span.start_seconds, span.end_seconds))
        .collect::<Vec<_>>();
    assert_eq!(spans, vec![(0.0, 1.0), (9.0, 10.0)]);
}

fn silent_audio(seconds: f64) -> LoadedAudio {
    LoadedAudio {
        samples: vec![0.0; (seconds * 16_000.0) as usize],
        sample_rate: 16_000,
        channels: 1,
        source: None,
    }
}

#[test]
fn leading_split_stub_takes_time_from_the_following_chunk() {
    let chunks = asr_chunks_from_speech(
        vec![
            SpeechSpan::new(0.0, 29.0, 0.9).unwrap(),
            SpeechSpan::new(30.0, 30.2, 0.9).unwrap(),
            SpeechSpan::new(30.2, 60.5, 0.9).unwrap(),
        ],
        &silent_audio(61.0),
        61.0,
        Some(30.0),
    )
    .unwrap();

    let spans = chunks
        .iter()
        .map(|span| (span.start_seconds, span.end_seconds))
        .collect::<Vec<_>>();
    // Silent audio has no quieter point, so the boundary moves the minimum.
    assert_eq!(spans, vec![(0.0, 29.0), (30.0, 31.0), (31.0, 60.5)]);
}

#[test]
fn short_speech_apart_from_its_neighbours_is_kept() {
    let chunks = asr_chunks_from_speech(
        vec![
            SpeechSpan::new(0.0, 29.5, 0.9).unwrap(),
            SpeechSpan::new(29.8, 30.2, 0.9).unwrap(),
        ],
        &silent_audio(31.0),
        31.0,
        Some(30.0),
    )
    .unwrap();

    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[1].start_seconds, 29.8);
}

#[test]
fn vad_splits_deterministic_synthetic_speech() {
    let request = sample_request();
    let audio = LoadedAudio::mono_16khz_from_source(&request.source).unwrap();
    let mut vad = EnergyVoiceActivityDetector;
    let response = vad
        .detect_speech(&audio.speaker_audio().unwrap(), &request.vad.detection)
        .unwrap();
    assert_eq!(response.segments.len(), 1);
    assert!(response.segments[0].start_seconds < 0.07);
    assert!(response.segments[0].end_seconds > 0.30);
}
