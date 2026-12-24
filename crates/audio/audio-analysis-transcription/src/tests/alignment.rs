//! Forced alignment options, providers and timing projection.

use std::collections::BTreeMap;

use super::*;

#[test]
fn offset_chunk_local_segments_skips_global_timing() -> Result<()> {
    let mut segment =
        TranscriptSegmentContract::new(0, "hello").with_time_range(Some(10.0), Some(10.5))?;
    segment
        .attributes
        .insert("timing".to_string(), "global".to_string());
    segment
        .push_word(TranscriptWordContract::new("hello").with_time_range(Some(10.0), Some(10.5))?)?;
    let mut transcript = transcription_from_segments(None, Some("en".to_string()), vec![segment])
        .map_err(|error| DetectError::InvalidArgument(error.to_string()))?;
    let chunks = vec![SpeechSpan::new(5.0, 6.0, 0.8)?];

    offset_chunk_local_segments(&mut transcript, &chunks)?;

    assert_eq!(transcript.segments[0].start_seconds(), Some(10.0));
    assert_eq!(transcript.segments[0].end_seconds(), Some(10.5));
    assert_eq!(
        transcript.segments[0].words()[0].start_seconds(),
        Some(10.0)
    );
    assert_eq!(transcript.segments[0].words()[0].end_seconds(), Some(10.5));
    Ok(())
}

#[test]
fn offset_chunk_local_segments_offsets_local_timing() -> Result<()> {
    let segment =
        TranscriptSegmentContract::new(0, "hello").with_time_range(Some(0.0), Some(0.5))?;
    let mut transcript = transcription_from_segments(None, Some("en".to_string()), vec![segment])
        .map_err(|error| DetectError::InvalidArgument(error.to_string()))?;
    let chunks = vec![SpeechSpan::new(5.0, 6.0, 0.8)?];

    offset_chunk_local_segments(&mut transcript, &chunks)?;

    assert_eq!(transcript.segments[0].start_seconds(), Some(5.0));
    assert_eq!(transcript.segments[0].end_seconds(), Some(5.5));
    assert_eq!(
        transcript.segments[0]
            .attributes
            .get("timing")
            .map(String::as_str),
        Some("global")
    );
    Ok(())
}

#[test]
fn alignment_overwrites_projected_word_timings() -> Result<()> {
    let mut segment =
        TranscriptSegmentContract::new(0, "hello").with_time_range(Some(0.0), Some(1.0))?;
    let mut word = TranscriptWordContract::new("hello").with_time_range(Some(0.0), Some(0.5))?;
    word.attributes = BTreeMap::from([(
        "timing".to_string(),
        "whisperTimestampProjection".to_string(),
    )]);
    segment.push_word(word)?;
    let mut transcript = transcription_from_segments(None, Some("en".to_string()), vec![segment])
        .map_err(|error| DetectError::InvalidArgument(error.to_string()))?;

    apply_alignment_words(
        &mut transcript,
        &[AlignedWord {
            segment_index: 0,
            word_index: 0,
            text: "hello".to_string(),
            start_seconds: 0.1,
            end_seconds: 0.4,
            confidence: Some(0.9),
        }],
    )?;

    let word = &transcript.segments[0].words()[0];
    assert_eq!(word.text, "hello");
    assert_eq!(word.start_seconds(), Some(0.1));
    assert_eq!(word.end_seconds(), Some(0.4));
    assert_eq!(word.confidence(), Some(0.9));
    assert_eq!(
        word.attributes.get("timing").map(String::as_str),
        Some("whisperTimestampProjection")
    );
    assert_eq!(transcript.segments[0].start_seconds(), Some(0.1));
    assert_eq!(transcript.segments[0].end_seconds(), Some(0.4));
    Ok(())
}

#[test]
fn alignment_options_default_device_is_cpu() {
    assert_eq!(
        AlignmentOptions::default().device,
        NativeDevicePreference::Cpu
    );
}

#[test]
fn alignment_options_deserializes_cuda_device() {
    let options: AlignmentOptions =
        serde_json::from_str(r#"{"device":"cuda"}"#).expect("alignment options should parse");

    assert_eq!(options.device, NativeDevicePreference::Cuda);
}

#[test]
#[cfg(feature = "alignment")]
fn native_pipeline_supplies_alignment_provider_when_enabled(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    write_tiny_wav2vec2_bundle(temp.path());
    let mut request = sample_request();
    request.alignment = AlignmentOptions {
        enabled: true,
        model_bundle: Some(temp.path().to_path_buf()),
        ..AlignmentOptions::default()
    };
    let mut vad = EnergyVoiceActivityDetector;
    let mut asr = MockAsrProvider;

    let response = run_native_transcription_pipeline(request, &mut vad, &mut asr, None)?;

    let alignment = response.alignment.as_ref().unwrap();
    assert_eq!(alignment.provider, "ctc-forced-aligner");
    assert_eq!(alignment.model_id, default_alignment_model());
    assert_eq!(alignment.word_count, 1);
    let word = &response.transcript.segments[0].words()[0];
    assert_eq!(word.text, "hello");
    assert!(word.start_seconds().is_some());
    assert!(word.end_seconds().is_some());
    assert!(word
        .confidence()
        .is_some_and(|confidence| confidence.is_finite()));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "alignmentModelSource=explicit-bundle"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "alignmentDevice=cpu"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "alignmentCuda=false"));
    response.transcript.validate_strict()?;
    Ok(())
}

#[test]
fn native_pipeline_leaves_alignment_absent_when_disabled() {
    let request = sample_request();
    let mut vad = EnergyVoiceActivityDetector;
    let mut asr = MockAsrProvider;

    let response = run_native_transcription_pipeline(request, &mut vad, &mut asr, None).unwrap();

    assert!(response.alignment.is_none());
    assert!(response
        .diagnostics
        .iter()
        .all(|item| !item.to_lowercase().contains("alignment")));
    response
        .transcript
        .validate_strict()
        .expect("native pipeline response should be strictly valid");
}

#[test]
fn native_translate_rejects_ctc_alignment() {
    let mut request = sample_request();
    request.provider = TranscriptionProviderSelection::CandleWhisper(CandleWhisperOptions {
        task: TranscriptionTask::Translate,
        ..CandleWhisperOptions::default()
    });
    request.alignment.enabled = true;
    let mut vad = EnergyVoiceActivityDetector;
    let mut asr = MockAsrProvider;

    let error = run_native_transcription_pipeline(request, &mut vad, &mut asr, None)
        .unwrap_err()
        .to_string();

    assert!(error.contains("invalid_request"));
    assert!(error.contains("translation output cannot be wav2vec2/CTC-aligned"));
}

#[test]
#[cfg(not(feature = "alignment"))]
fn native_pipeline_alignment_without_feature_reports_alignment_unsupported_runtime() {
    let mut request = sample_request();
    request.alignment.enabled = true;
    let mut vad = EnergyVoiceActivityDetector;
    let mut asr = MockAsrProvider;

    let error = run_native_transcription_pipeline(request, &mut vad, &mut asr, None)
        .unwrap_err()
        .to_string();

    assert!(error.contains("unsupported_runtime"));
    assert!(error.contains("CTC alignment"));
    assert!(error.contains("alignment"));
    assert!(!error.contains("no alignment provider is available"));
}

#[test]
#[cfg(all(feature = "alignment", feature = "candle"))]
fn native_pipeline_with_tiny_wav2vec2_bundle_runs_model_backed_alignment(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    write_tiny_wav2vec2_bundle(temp.path());
    let mut request = sample_request();
    request.alignment = AlignmentOptions {
        enabled: true,
        model_bundle: Some(temp.path().to_path_buf()),
        ..AlignmentOptions::default()
    };
    let mut vad = EnergyVoiceActivityDetector;
    let mut asr = MockAsrProvider;

    let response = run_native_transcription_pipeline(request, &mut vad, &mut asr, None)?;

    let alignment = response.alignment.as_ref().unwrap();
    assert_eq!(alignment.provider, "ctc-forced-aligner");
    assert_eq!(alignment.word_count, 1);
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "alignmentModelExecution=candle-wav2vec2"));
    let word = &response.transcript.segments[0].words()[0];
    assert_eq!(word.text, "hello");
    assert!(word.start_seconds().is_some());
    assert!(word.end_seconds().is_some());
    assert!(word.confidence().is_some());
    response.transcript.validate_strict()?;
    Ok(())
}
