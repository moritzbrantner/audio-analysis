//! Speaker masks that select the audio of each local speaker embedding.

#[cfg(feature = "pyannote-diarization")]
use audio_contracts::DetectError;
use audio_contracts::Result;
#[cfg(feature = "pyannote-diarization")]
use runtime_onnx::OnnxF32Tensor;
use serde::{Deserialize, Serialize};

use crate::pyannote::manifest::{approved_manifest, PyannoteDiarizationManifest};
use crate::pyannote::segmentation::{validate_community_scores, SegmentationWindow};
use crate::pyannote::ACTIVE_THRESHOLD;

// ceil(400 minimum embedding samples / 160_000 window samples * 589 frames)
const EMBEDDING_MIN_CLEAN_FRAMES: usize = 2;

#[derive(Debug, Clone)]
pub(super) struct LocalSpeakerEmbedding {
    pub(super) chunk: usize,
    pub(super) local_speaker: usize,
    pub(super) clean_frames: usize,
    pub(super) values: Vec<f32>,
}

#[cfg(feature = "pyannote-diarization")]
pub(super) fn embedding_values(tensor: &OnnxF32Tensor, dimension: usize) -> Result<Vec<f32>> {
    match tensor.shape.as_slice() {
        [dim] if *dim == dimension => Ok(tensor.values.clone()),
        [1, dim] if *dim == dimension => Ok(tensor.values.clone()),
        shape => Err(DetectError::InvalidArgument(format!(
            "model_output_mismatch: pyannote embedding output shape {shape:?} does not match expected [1, {dimension}]"
        ))),
    }
}

fn speaker_mask(
    manifest: &PyannoteDiarizationManifest,
    window: &SegmentationWindow,
    local_speaker: usize,
) -> Vec<f32> {
    let mut mask = vec![0.0_f32; manifest.embedding.mask_frames];
    let copy_frames = manifest
        .segmentation
        .frames
        .min(manifest.embedding.mask_frames);
    for (frame, value) in mask.iter_mut().enumerate().take(copy_frames) {
        let score = window.scores[frame * manifest.segmentation.local_speakers + local_speaker];
        *value = if manifest.segmentation.powerset {
            score
        } else if score > ACTIVE_THRESHOLD {
            1.0
        } else {
            0.0
        };
    }
    mask
}

fn clean_speaker_mask(
    manifest: &PyannoteDiarizationManifest,
    window: &SegmentationWindow,
    local_speaker: usize,
) -> Vec<f32> {
    let mut mask = vec![0.0; manifest.embedding.mask_frames];
    for (frame, output) in mask
        .iter_mut()
        .enumerate()
        .take(manifest.segmentation.frames)
    {
        let mut active = 0_usize;
        let mut selected_active = false;
        for speaker in 0..manifest.segmentation.local_speakers {
            let score = window.scores[frame * manifest.segmentation.local_speakers + speaker];
            if score > ACTIVE_THRESHOLD {
                active += 1;
                if speaker == local_speaker {
                    selected_active = true;
                }
            }
        }
        if active == 1 && selected_active {
            *output = window.scores[frame * manifest.segmentation.local_speakers + local_speaker];
        }
    }
    mask
}

/// A model-backed local speaker's embedding input, using the native clean-mask policy.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CommunityEmbeddingRequest {
    pub local_speaker: usize,
    pub clean_frames: usize,
    pub mask: Vec<f32>,
}

/// Builds masks from one approved community-1 segmentation output (589 by 3).
/// No local speaker is invented for inactive frames or malformed model outputs.
pub fn community_embedding_requests(scores: &[f32]) -> Result<Vec<CommunityEmbeddingRequest>> {
    validate_community_scores(scores)?;
    Ok(embedding_requests(
        approved_manifest(),
        &SegmentationWindow {
            start_seconds: 0.0,
            #[cfg(feature = "pyannote-diarization")]
            samples: Vec::new(),
            scores: scores.to_vec(),
        },
    ))
}

pub(super) fn embedding_requests(
    manifest: &PyannoteDiarizationManifest,
    window: &SegmentationWindow,
) -> Vec<CommunityEmbeddingRequest> {
    let mut requests = Vec::new();
    for local_speaker in 0..manifest.segmentation.local_speakers {
        let full_mask = speaker_mask(manifest, window, local_speaker);
        if !full_mask.iter().any(|value| *value > ACTIVE_THRESHOLD) {
            continue;
        }
        let clean_mask = clean_speaker_mask(manifest, window, local_speaker);
        let clean_frames = clean_mask
            .iter()
            .filter(|value| **value > ACTIVE_THRESHOLD)
            .count();
        let mask = if clean_frames > EMBEDDING_MIN_CLEAN_FRAMES {
            clean_mask
        } else {
            full_mask
        };
        requests.push(CommunityEmbeddingRequest {
            local_speaker,
            clean_frames,
            mask,
        });
    }
    requests
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyannote::test_support::manifest;
    #[cfg(feature = "pyannote-diarization")]
    use crate::pyannote::SAMPLE_RATE;

    #[test]
    fn speaker_mask_uses_powerset_scores() {
        let manifest = manifest();
        let window = SegmentationWindow {
            start_seconds: 0.0,
            #[cfg(feature = "pyannote-diarization")]
            samples: vec![0.0; SAMPLE_RATE as usize],
            scores: vec![0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6],
        };

        assert_eq!(
            speaker_mask(&manifest, &window, 1),
            vec![0.9, 0.8, 0.7, 0.6]
        );
    }
}
