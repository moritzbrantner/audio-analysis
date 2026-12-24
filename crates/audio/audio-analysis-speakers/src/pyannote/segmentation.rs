//! Segmentation windows and the check of their scores.

use audio_contracts::{DetectError, Result};
#[cfg(feature = "pyannote-diarization")]
use runtime_onnx::OnnxF32Tensor;

use crate::pyannote::manifest::approved_manifest;
#[cfg(feature = "pyannote-diarization")]
use crate::pyannote::manifest::PyannoteSegmentationManifest;

#[derive(Debug, Clone)]
pub(super) struct SegmentationBatch {
    pub(super) windows: Vec<SegmentationWindow>,
    pub(super) total_frames: usize,
    pub(super) audio_duration_seconds: f64,
}

#[derive(Debug, Clone)]
pub(super) struct SegmentationWindow {
    pub(super) start_seconds: f64,
    #[cfg(feature = "pyannote-diarization")]
    pub(super) samples: Vec<f32>,
    pub(super) scores: Vec<f32>,
}

#[cfg(feature = "pyannote-diarization")]
pub(super) fn segmentation_scores(
    tensor: &OnnxF32Tensor,
    manifest: &PyannoteSegmentationManifest,
) -> Result<Vec<f32>> {
    let expected = manifest.frames * manifest.local_speakers;
    match tensor.shape.as_slice() {
        [1, frames, speakers] if *frames == manifest.frames && *speakers == manifest.local_speakers => {
            Ok(tensor.values.clone())
        }
        [frames, speakers] if *frames == manifest.frames && *speakers == manifest.local_speakers => {
            Ok(tensor.values.clone())
        }
        [1, values] if *values == expected => Ok(tensor.values.clone()),
        [values] if *values == expected => Ok(tensor.values.clone()),
        shape => Err(DetectError::InvalidArgument(format!(
            "model_output_mismatch: pyannote segmentation output shape {shape:?} does not match expected [1, {}, {}]",
            manifest.frames, manifest.local_speakers
        ))),
    }
}

pub(super) fn validate_community_scores(scores: &[f32]) -> Result<()> {
    let manifest = approved_manifest();
    if scores.len() != manifest.segmentation.frames * manifest.segmentation.local_speakers
        || scores
            .iter()
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
    {
        return Err(DetectError::InvalidArgument(
            "invalid community-1 segmentation scores".into(),
        ));
    }
    Ok(())
}
