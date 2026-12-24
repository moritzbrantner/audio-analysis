//! Turns clustered local speakers back into labelled segments.

use std::collections::{BTreeMap, BTreeSet};

#[cfg(feature = "pyannote-diarization")]
use audio_contracts::DetectError;
use audio_contracts::Result;

use crate::pyannote::embedding::LocalSpeakerEmbedding;
use crate::pyannote::manifest::{
    speaker_embedding_model, PyannoteDiarizationManifest, DEFAULT_LABEL_FORMAT,
};
use crate::pyannote::segmentation::SegmentationBatch;
use crate::pyannote::SAMPLE_RATE;
use crate::{SpeakerEmbedding, SpeakerSegmentPrediction};

// Pinned segmentation-3.0 receptive-field resolution. The converted model
// produces 589 frames for a 10-second chunk. Pyannote places the first frame
// at half the receptive-field duration and advances by this exact step.
const SEGMENTATION_FRAME_STEP_SECONDS: f64 = 0.016_875;
const SEGMENTATION_FRAME_OFFSET_SECONDS: f64 = 0.030_968_75;

#[derive(Debug, Clone)]
pub(super) struct AssignedLocalSpeaker {
    pub(super) chunk: usize,
    pub(super) local_speaker: usize,
    pub(super) speaker: usize,
}

#[cfg(feature = "pyannote-diarization")]
pub(super) fn seconds_to_samples(seconds: f64, sample_rate: u32) -> Result<usize> {
    if seconds <= 0.0 || !seconds.is_finite() {
        return Err(DetectError::InvalidArgument(
            "invalid_request: pyannote diarization window seconds must be finite and positive"
                .to_string(),
        ));
    }
    Ok((seconds * sample_rate as f64).round() as usize)
}

pub(super) fn reconstruct_segments(
    manifest: &PyannoteDiarizationManifest,
    segmentations: &SegmentationBatch,
    assignments: &[AssignedLocalSpeaker],
) -> Result<Vec<SpeakerSegmentPrediction>> {
    let frame_duration = SEGMENTATION_FRAME_STEP_SECONDS;
    let mut by_local = BTreeMap::new();
    for assignment in assignments {
        by_local.insert((assignment.chunk, assignment.local_speaker), assignment);
    }
    // Stitch the overlapping segmentation windows onto one global frame grid.
    // Emitting each window independently creates duplicate turns and contradicts
    // pyannote's overlap aggregation contract.
    let mut aggregate = BTreeMap::<(usize, usize), (f64, usize)>::new();
    let mut speaker_count = BTreeMap::<usize, (f64, usize)>::new();
    for (chunk, window) in segmentations.windows.iter().enumerate() {
        for frame in 0..manifest.segmentation.frames {
            let frame_center = window.start_seconds
                + SEGMENTATION_FRAME_OFFSET_SECONDS
                + frame as f64 * frame_duration;
            let global_frame = ((frame_center - SEGMENTATION_FRAME_OFFSET_SECONDS) / frame_duration)
                .round() as usize;
            let mut window_speakers = BTreeMap::<usize, f32>::new();
            let mut local_count = 0.0_f64;
            for local_speaker in 0..manifest.segmentation.local_speakers {
                let score =
                    window.scores[frame * manifest.segmentation.local_speakers + local_speaker];
                local_count += f64::from(score);
                if let Some(assignment) = by_local.get(&(chunk, local_speaker)) {
                    window_speakers
                        .entry(assignment.speaker)
                        .and_modify(|current| *current = current.max(score))
                        .or_insert(score);
                }
            }
            for (speaker, score) in window_speakers {
                aggregate
                    .entry((global_frame, speaker))
                    .and_modify(|(sum, count)| {
                        *sum += f64::from(score);
                        *count += 1;
                    })
                    .or_insert((f64::from(score), 1));
            }
            speaker_count
                .entry(global_frame)
                .and_modify(|(sum, count)| {
                    *sum += local_count;
                    *count += 1;
                })
                .or_insert((local_count, 1));
        }
    }
    let total_frames = ((segmentations.audio_duration_seconds - SEGMENTATION_FRAME_OFFSET_SECONDS)
        / frame_duration)
        .ceil()
        .max(0.0) as usize;
    let speakers = assignments
        .iter()
        .map(|assignment| assignment.speaker)
        .collect::<BTreeSet<_>>();
    let mut segments = Vec::new();
    let mut open = BTreeMap::<usize, (f64, f64, f32)>::new();
    for frame in 0..total_frames {
        let frame_start = SEGMENTATION_FRAME_OFFSET_SECONDS + frame as f64 * frame_duration;
        let frame_end = (frame_start + frame_duration).min(segmentations.audio_duration_seconds);
        let count = speaker_count
            .get(&frame)
            .map(|(sum, observations)| (*sum / *observations as f64).round() as usize)
            .unwrap_or(0)
            .min(speakers.len());
        let mut ranked = speakers
            .iter()
            .filter_map(|speaker| {
                // Pyannote reconstruction deliberately uses overlap-add sums
                // (`skip_average=true`) before ranking speakers against the
                // independently averaged instantaneous speaker count.
                aggregate
                    .get(&(frame, *speaker))
                    .map(|(sum, observations)| {
                        (*speaker, *sum as f32, (*sum / *observations as f64) as f32)
                    })
            })
            .collect::<Vec<_>>();
        ranked.sort_by(|(left_speaker, left, _), (right_speaker, right, _)| {
            right
                .partial_cmp(left)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left_speaker.cmp(right_speaker))
        });
        let active = ranked
            .into_iter()
            .take(count)
            .map(|(speaker, _, score)| (speaker, score))
            .collect::<BTreeMap<_, _>>();
        let closing = open
            .keys()
            .copied()
            .filter(|speaker| !active.contains_key(speaker))
            .collect::<Vec<_>>();
        for speaker in closing {
            if let Some((start, end, score)) = open.remove(&speaker) {
                push_segment(&mut segments, manifest, speaker, start, end, score)?;
            }
        }
        for (speaker, score) in active {
            open.entry(speaker)
                .and_modify(|entry| {
                    entry.1 = frame_end;
                    entry.2 = entry.2.max(score);
                })
                .or_insert((frame_start, frame_end, score));
        }
    }
    for (speaker, (start, end, score)) in open {
        push_segment(&mut segments, manifest, speaker, start, end, score)?;
    }
    segments.sort_by(|left, right| {
        left.start_seconds
            .partial_cmp(&right.start_seconds)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.speaker.cmp(&right.speaker))
    });
    Ok(segments)
}

fn push_segment(
    segments: &mut Vec<SpeakerSegmentPrediction>,
    manifest: &PyannoteDiarizationManifest,
    speaker: usize,
    start: f64,
    end: f64,
    score: f32,
) -> Result<()> {
    if end <= start {
        return Ok(());
    }
    let label = speaker_label(manifest, speaker);
    if let Some(last) = segments.last_mut() {
        if last.speaker == label && (last.end_seconds as f64 - start).abs() <= 0.02 {
            last.end_seconds = end as f32;
            last.score = Some(last.score.unwrap_or(score).max(score));
            return Ok(());
        }
    }
    segments.push(SpeakerSegmentPrediction {
        speaker: label,
        start_seconds: start as f32,
        end_seconds: end as f32,
        score: Some(score),
    });
    Ok(())
}

pub(super) fn speaker_embedding_map(
    manifest: &PyannoteDiarizationManifest,
    embeddings: &[LocalSpeakerEmbedding],
    assignments: &[AssignedLocalSpeaker],
) -> Result<BTreeMap<String, SpeakerEmbedding>> {
    let model = speaker_embedding_model(manifest);
    let mut grouped: BTreeMap<usize, Vec<&LocalSpeakerEmbedding>> = BTreeMap::new();
    for assignment in assignments {
        if let Some(embedding) = embeddings.iter().find(|item| {
            item.chunk == assignment.chunk && item.local_speaker == assignment.local_speaker
        }) {
            grouped
                .entry(assignment.speaker)
                .or_default()
                .push(embedding);
        }
    }
    let mut map = BTreeMap::new();
    for (speaker, items) in grouped {
        let mut values = vec![0.0_f32; manifest.embedding.dimension];
        for item in &items {
            for (index, value) in item.values.iter().enumerate().take(values.len()) {
                values[index] += *value;
            }
        }
        for value in &mut values {
            *value /= items.len() as f32;
        }
        map.insert(
            speaker_label(manifest, speaker),
            SpeakerEmbedding::new(values, model.clone(), SAMPLE_RATE)?,
        );
    }
    Ok(map)
}

fn speaker_label(manifest: &PyannoteDiarizationManifest, speaker: usize) -> String {
    if manifest.label_format == DEFAULT_LABEL_FORMAT {
        format!("SPEAKER_{speaker:02}")
    } else {
        manifest
            .label_format
            .replace("{:02}", &format!("{speaker:02}"))
            .replace("{}", &speaker.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyannote::segmentation::SegmentationWindow;
    use crate::pyannote::test_support::manifest;

    #[test]
    fn reconstruct_segments_emits_speaker_labels() {
        let manifest = manifest();
        let segmentations = SegmentationBatch {
            total_frames: 4,
            audio_duration_seconds: 1.0,
            windows: vec![SegmentationWindow {
                start_seconds: 0.0,
                #[cfg(feature = "pyannote-diarization")]
                samples: vec![0.0; SAMPLE_RATE as usize],
                scores: vec![0.9, 0.1, 0.8, 0.1, 0.1, 0.9, 0.1, 0.8],
            }],
        };
        let assignments = vec![
            AssignedLocalSpeaker {
                chunk: 0,
                local_speaker: 0,
                speaker: 0,
            },
            AssignedLocalSpeaker {
                chunk: 0,
                local_speaker: 1,
                speaker: 1,
            },
        ];

        let segments = reconstruct_segments(&manifest, &segmentations, &assignments).unwrap();

        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].speaker, "SPEAKER_00");
        assert_eq!(segments[1].speaker, "SPEAKER_01");
    }
}
