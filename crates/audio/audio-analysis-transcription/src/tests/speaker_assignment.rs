//! Speaker assignment to transcript words and segments.

use super::*;

fn assign_speakers_from_diarization(
    transcript: &mut TranscriptionContract,
    diarization: &SpeakerDiarizationResponse,
    policy: SpeakerAssignmentPolicy,
) -> Result<()> {
    *transcript = audio_analysis_speakers::assign_speakers_to_transcript_with_policy(
        transcript,
        diarization,
        policy,
    )?;
    Ok(())
}

#[test]
fn majority_overlap_assigns_word_and_segment_speaker(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut transcript = transcript_with_words(vec![("hello", 0.1, 0.7), ("world", 0.8, 1.2)])?;
    let diarization = diarization_response_for_tests(vec![
        SpeakerSegmentPrediction {
            speaker: "speaker_0".to_string(),
            start_seconds: 0.0,
            end_seconds: 0.75,
            score: Some(0.9),
        },
        SpeakerSegmentPrediction {
            speaker: "speaker_1".to_string(),
            start_seconds: 0.75,
            end_seconds: 1.5,
            score: Some(0.8),
        },
    ]);

    assign_speakers_from_diarization(
        &mut transcript,
        &diarization,
        SpeakerAssignmentPolicy::Majority,
    )?;

    assert_eq!(
        transcript.segments[0].words()[0].speaker.as_deref(),
        Some("speaker_0")
    );
    assert_eq!(
        transcript.segments[0].words()[1].speaker.as_deref(),
        Some("speaker_1")
    );
    assert_eq!(transcript.segments[0].speaker.as_deref(), Some("speaker_0"));
    Ok(())
}

#[test]
fn nearest_start_policy_assigns_nearest_speaker(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut transcript = transcript_with_words(vec![("hello", 0.72, 0.9)])?;
    let diarization = diarization_response_for_tests(vec![
        SpeakerSegmentPrediction {
            speaker: "speaker_0".to_string(),
            start_seconds: 0.0,
            end_seconds: 0.4,
            score: Some(0.9),
        },
        SpeakerSegmentPrediction {
            speaker: "speaker_1".to_string(),
            start_seconds: 0.7,
            end_seconds: 1.0,
            score: Some(0.9),
        },
    ]);

    assign_speakers_from_diarization(
        &mut transcript,
        &diarization,
        SpeakerAssignmentPolicy::NearestStart,
    )?;

    assert_eq!(
        transcript.segments[0].words()[0].speaker.as_deref(),
        Some("speaker_1")
    );
    Ok(())
}

#[test]
fn strict_contained_policy_leaves_uncontained_words_unassigned(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut transcript = transcript_with_words(vec![("hello", 0.2, 0.8)])?;
    let diarization = diarization_response_for_tests(vec![SpeakerSegmentPrediction {
        speaker: "speaker_0".to_string(),
        start_seconds: 0.3,
        end_seconds: 0.7,
        score: Some(0.9),
    }]);

    assign_speakers_from_diarization(
        &mut transcript,
        &diarization,
        SpeakerAssignmentPolicy::StrictContained,
    )?;

    assert!(transcript.segments[0].words()[0].speaker.is_none());
    assert!(transcript.segments[0].speaker.is_none());
    Ok(())
}

#[test]
fn existing_segment_speaker_is_not_overwritten(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut transcript = transcript_with_words(vec![("hello", 0.1, 0.4)])?;
    transcript.segments[0].speaker = Some("manual".to_string());
    let diarization = diarization_response_for_tests(vec![SpeakerSegmentPrediction {
        speaker: "speaker_0".to_string(),
        start_seconds: 0.0,
        end_seconds: 1.0,
        score: Some(0.9),
    }]);

    assign_speakers_from_diarization(
        &mut transcript,
        &diarization,
        SpeakerAssignmentPolicy::Majority,
    )?;

    assert_eq!(transcript.segments[0].speaker.as_deref(), Some("manual"));
    assert_eq!(
        transcript.segments[0].words()[0].speaker.as_deref(),
        Some("speaker_0")
    );
    Ok(())
}

#[test]
fn segment_speaker_uses_majority_word_speaker_when_words_are_present(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut transcript = transcript_with_words(vec![
        ("one", 0.0, 0.3),
        ("two", 0.3, 0.6),
        ("three", 0.6, 0.9),
    ])?;
    let diarization = diarization_response_for_tests(vec![
        SpeakerSegmentPrediction {
            speaker: "speaker_0".to_string(),
            start_seconds: 0.0,
            end_seconds: 0.65,
            score: Some(0.9),
        },
        SpeakerSegmentPrediction {
            speaker: "speaker_1".to_string(),
            start_seconds: 0.65,
            end_seconds: 1.0,
            score: Some(0.9),
        },
    ]);

    assign_speakers_from_diarization(
        &mut transcript,
        &diarization,
        SpeakerAssignmentPolicy::Majority,
    )?;

    assert_eq!(transcript.segments[0].speaker.as_deref(), Some("speaker_0"));
    Ok(())
}

#[test]
fn segment_without_words_uses_policy_fallback(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let segment =
        TranscriptSegmentContract::new(0, "hello").with_time_range(Some(0.5), Some(0.8))?;
    let mut transcript = transcription_from_segments(None, Some("en".to_string()), vec![segment])?;
    let diarization = diarization_response_for_tests(vec![
        SpeakerSegmentPrediction {
            speaker: "speaker_0".to_string(),
            start_seconds: 0.0,
            end_seconds: 0.2,
            score: Some(0.9),
        },
        SpeakerSegmentPrediction {
            speaker: "speaker_1".to_string(),
            start_seconds: 0.45,
            end_seconds: 1.0,
            score: Some(0.9),
        },
    ]);

    assign_speakers_from_diarization(
        &mut transcript,
        &diarization,
        SpeakerAssignmentPolicy::StrictContained,
    )?;

    assert_eq!(transcript.segments[0].speaker.as_deref(), Some("speaker_1"));
    Ok(())
}
