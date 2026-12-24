//! Fixtures shared by the unit tests.

use std::collections::BTreeMap;

use crate::pyannote::manifest::{
    PyannoteClusteringManifest, PyannoteDiarizationManifest, PyannoteEmbeddingManifest,
    PyannoteSegmentationManifest, PyannoteSourceManifest, APPROVED_ARTIFACT_SET_SHA256,
    DEFAULT_LABEL_FORMAT, DEFAULT_MODEL_ID, PINNED_SOURCE_REVISION,
};
use crate::pyannote::SAMPLE_RATE;

pub(crate) fn manifest() -> PyannoteDiarizationManifest {
    PyannoteDiarizationManifest {
        schema_version: 1,
        kind: "pyannote-diarization".to_string(),
        source: PyannoteSourceManifest {
            model_id: DEFAULT_MODEL_ID.to_string(),
            revision: PINNED_SOURCE_REVISION.to_string(),
            license: "CC-BY-4.0".to_string(),
        },
        artifact_set_sha256: APPROVED_ARTIFACT_SET_SHA256.to_string(),
        files: BTreeMap::new(),
        model_id: DEFAULT_MODEL_ID.to_string(),
        sample_rate: SAMPLE_RATE,
        label_format: DEFAULT_LABEL_FORMAT.to_string(),
        segmentation: PyannoteSegmentationManifest {
            input_name: "waveform".to_string(),
            output_name: "segmentations".to_string(),
            duration_seconds: 1.0,
            step_ratio: 1.0,
            powerset: true,
            frames: 4,
            local_speakers: 2,
        },
        embedding: PyannoteEmbeddingManifest {
            waveform_input_name: "waveform".to_string(),
            mask_input_name: "masks".to_string(),
            output_name: "embeddings".to_string(),
            dimension: 2,
            mask_frames: 4,
        },
        clustering: PyannoteClusteringManifest {
            kind: "vbx".to_string(),
            threshold: 0.6,
            fa: 0.07,
            fb: 0.8,
            max_iters: 20,
            min_active_ratio: 0.2,
            constrained_assignment: true,
        },
    }
}
