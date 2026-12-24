//! Native pyannote community diarization support.
//!
//! The pipeline shape and defaults mirror `pyannote.audio` community diarization
//! behavior: segmentation windows, speaker masks for embedding extraction,
//! speaker-bound validation, and `SPEAKER_XX` labels. The ONNX model artifacts
//! are caller supplied and are intentionally not bundled in this crate.

pub mod embedding;
pub mod manifest;
pub mod plda;
pub mod reconstruct;
pub mod segmentation;
#[cfg(test)]
mod test_support;
pub mod vbx;

/// Empty. The path is public, so removing it needs a breaking release.
pub mod clustering {}
/// Empty. The path is public, so removing it needs a breaking release.
pub mod trace {}

use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "pyannote-diarization")]
use std::path::PathBuf;

use audio_contracts::{DetectError, Result};
#[cfg(feature = "pyannote-diarization")]
use runtime_onnx::{
    f32_output_by_name_or_index, first_f32_output, single_f32_input, OnnxRunner, OnnxSession,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::pyannote::embedding::LocalSpeakerEmbedding;
#[cfg(feature = "pyannote-diarization")]
use crate::pyannote::embedding::{embedding_requests, embedding_values};
use crate::pyannote::manifest::{
    approved_manifest, validate_clustering_matches_manifest, validate_manifest,
    PyannoteDiarizationManifest,
};
#[cfg(feature = "pyannote-diarization")]
use crate::pyannote::manifest::{
    inspect_bundle, validate_embedding_metadata, validate_segmentation_metadata,
    ResolvedPyannoteConfig,
};
#[cfg(feature = "pyannote-diarization")]
use crate::pyannote::reconstruct::seconds_to_samples;
use crate::pyannote::reconstruct::{
    reconstruct_segments, speaker_embedding_map, AssignedLocalSpeaker,
};
#[cfg(feature = "pyannote-diarization")]
use crate::pyannote::segmentation::segmentation_scores;
use crate::pyannote::segmentation::{SegmentationBatch, SegmentationWindow};
#[cfg(feature = "pyannote-diarization")]
use crate::SpeakerAudio;
use crate::{AudioRuntime, SpeakerDiarizationResponse};

pub use embedding::{community_embedding_requests, CommunityEmbeddingRequest};
#[cfg(feature = "pyannote-diarization")]
pub use manifest::{
    inspect_pyannote_community_diarization_bundle, PyannoteCommunityDiarizationBundleReport,
};

const SAMPLE_RATE: u32 = 16_000;

const ACTIVE_THRESHOLD: f32 = 0.5;

/// Native pyannote community diarizer configuration.
#[cfg(feature = "pyannote-diarization")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyannoteCommunityDiarizationConfig {
    pub bundle_path: PathBuf,
    pub manifest_file: Option<String>,
    pub segmentation_model_file: Option<String>,
    pub embedding_model_file: Option<String>,
    pub plda_transform_file: Option<String>,
    pub plda_model_file: Option<String>,
    pub clustering_config_file: Option<String>,
    pub min_speakers: Option<usize>,
    pub max_speakers: Option<usize>,
    pub return_speaker_embeddings: bool,
}

/// Native pyannote diarization output plus stable diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PyannoteCommunityDiarizationResult {
    pub response: SpeakerDiarizationResponse,
    pub diagnostics: Vec<String>,
}

/// ONNX-backed pyannote community diarizer.
#[cfg(feature = "pyannote-diarization")]
#[derive(Debug)]
pub struct PyannoteCommunityDiarizer {
    manifest: PyannoteDiarizationManifest,
    segmentation: OnnxSession,
    embedding: OnnxSession,
    plda: plda::Plda,
    clustering: vbx::VbxConfig,
    config: ResolvedPyannoteConfig,
}

#[cfg(feature = "pyannote-diarization")]
impl PyannoteCommunityDiarizer {
    /// Builds a pyannote community diarizer from a local ONNX bundle.
    pub fn from_config(config: PyannoteCommunityDiarizationConfig) -> Result<Self> {
        let inspected = inspect_bundle(config)?;
        let resolved = inspected.resolved;
        let manifest = inspected.manifest;
        let plda = inspected.plda;
        let clustering = inspected.clustering;
        let segmentation = OnnxSession::from_file_with_options(
            &resolved.segmentation_model_path,
            runtime_onnx::OnnxSessionOptions::default(),
        )
        .map_err(map_onnx_session_error)?;
        validate_segmentation_metadata(
            &segmentation.metadata().map_err(map_onnx_session_error)?,
            &manifest,
        )?;
        let embedding = OnnxSession::from_file_with_options(
            &resolved.embedding_model_path,
            runtime_onnx::OnnxSessionOptions::default(),
        )
        .map_err(map_onnx_session_error)?;
        validate_embedding_metadata(
            &embedding.metadata().map_err(map_onnx_session_error)?,
            &manifest,
        )?;
        Ok(Self {
            manifest,
            segmentation,
            embedding,
            plda,
            clustering,
            config: resolved,
        })
    }

    /// Runs diarization over 16 kHz mono audio.
    pub fn diarize(
        &mut self,
        audio: &SpeakerAudio<'_>,
    ) -> Result<PyannoteCommunityDiarizationResult> {
        if audio.sample_rate() != SAMPLE_RATE || audio.channels() != 1 {
            return Err(DetectError::InvalidArgument(format!(
                "pyannote diarization requires {SAMPLE_RATE} Hz mono audio, got sample_rate={} channels={}",
                audio.sample_rate(),
                audio.channels()
            )));
        }
        validate_speaker_bounds(self.config.min_speakers, self.config.max_speakers)?;

        let samples = audio.samples();
        let segmentations = self.run_segmentations(samples)?;
        let embeddings = self.run_embeddings(&segmentations)?;
        finish_diarization(
            &CommunityProcessingContext {
                manifest: &self.manifest,
                plda: &self.plda,
                clustering: &self.clustering,
                min_speakers: self.config.min_speakers,
                max_speakers: self.config.max_speakers,
                return_speaker_embeddings: self.config.return_speaker_embeddings,
                runtime: "onnx",
            },
            &segmentations,
            &embeddings,
        )
    }

    fn run_segmentations(&mut self, samples: &[f32]) -> Result<SegmentationBatch> {
        let window_samples =
            seconds_to_samples(self.manifest.segmentation.duration_seconds, SAMPLE_RATE)?;
        let step_samples = seconds_to_samples(
            self.manifest.segmentation.duration_seconds * self.manifest.segmentation.step_ratio,
            SAMPLE_RATE,
        )?
        .max(1);
        let mut windows = Vec::new();
        let mut start = 0_usize;
        loop {
            let mut values = vec![0.0_f32; window_samples];
            let end = (start + window_samples).min(samples.len());
            if start < samples.len() {
                values[..end - start].copy_from_slice(&samples[start..end]);
            }
            let tensor = single_f32_input(
                self.manifest.segmentation.input_name.clone(),
                vec![1, 1, window_samples],
                values.clone(),
            )
            .map_err(map_onnx_runtime_error)?;
            let outputs = self
                .segmentation
                .run(vec![tensor])
                .map_err(map_onnx_runtime_error)?;
            let output =
                f32_output_by_name_or_index(&outputs, &self.manifest.segmentation.output_name, 0)
                    .or_else(|_| first_f32_output(&outputs))
                    .map_err(map_onnx_runtime_error)?;
            let scores = segmentation_scores(output, &self.manifest.segmentation)?;
            windows.push(SegmentationWindow {
                start_seconds: start as f64 / SAMPLE_RATE as f64,
                samples: values,
                scores,
            });
            if end >= samples.len() {
                break;
            }
            start += step_samples;
        }
        Ok(SegmentationBatch {
            total_frames: windows.len() * self.manifest.segmentation.frames,
            audio_duration_seconds: samples.len() as f64 / SAMPLE_RATE as f64,
            windows,
        })
    }

    fn run_embeddings(
        &mut self,
        segmentations: &SegmentationBatch,
    ) -> Result<Vec<LocalSpeakerEmbedding>> {
        let mut embeddings = Vec::new();
        for (chunk, window) in segmentations.windows.iter().enumerate() {
            for request in embedding_requests(&self.manifest, window) {
                let local_speaker = request.local_speaker;
                let clean_frames = request.clean_frames;
                let mask = request.mask;
                let waveform = single_f32_input(
                    self.manifest.embedding.waveform_input_name.clone(),
                    vec![1, 1, window.samples.len()],
                    window.samples.clone(),
                )
                .map_err(map_onnx_runtime_error)?;
                let masks = single_f32_input(
                    self.manifest.embedding.mask_input_name.clone(),
                    vec![1, self.manifest.embedding.mask_frames],
                    mask,
                )
                .map_err(map_onnx_runtime_error)?;
                let outputs = self
                    .embedding
                    .run(vec![waveform, masks])
                    .map_err(map_onnx_runtime_error)?;
                let output =
                    f32_output_by_name_or_index(&outputs, &self.manifest.embedding.output_name, 0)
                        .or_else(|_| first_f32_output(&outputs))
                        .map_err(map_onnx_runtime_error)?;
                let values = embedding_values(output, self.manifest.embedding.dimension)?;
                if values.iter().all(|value| value.is_finite()) {
                    embeddings.push(LocalSpeakerEmbedding {
                        chunk,
                        local_speaker,
                        clean_frames,
                        values,
                    });
                }
            }
        }
        Ok(embeddings)
    }
}

#[cfg(any(test, feature = "pyannote-diarization"))]
fn validate_speaker_bounds(min_speakers: Option<usize>, max_speakers: Option<usize>) -> Result<()> {
    if min_speakers == Some(0) {
        return Err(DetectError::InvalidArgument(
            "invalid_request: pyannote diarization min_speakers must be greater than zero"
                .to_string(),
        ));
    }
    if max_speakers == Some(0) {
        return Err(DetectError::InvalidArgument(
            "invalid_request: pyannote diarization max_speakers must be greater than zero"
                .to_string(),
        ));
    }
    if let (Some(min), Some(max)) = (min_speakers, max_speakers) {
        if min > max {
            return Err(DetectError::InvalidArgument(
                "invalid_request: pyannote diarization min_speakers must be less than or equal to max_speakers"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

fn format_optional_usize(value: Option<usize>) -> String {
    value
        .map(|value| value.to_string())
        .unwrap_or_else(|| "none".to_string())
}

fn setup_error(message: impl Into<String>) -> DetectError {
    DetectError::InvalidArgument(format!("setup_error: {}", message.into()))
}

#[cfg(feature = "pyannote-diarization")]
fn map_onnx_session_error(error: runtime_onnx::OnnxRuntimeError) -> DetectError {
    match error {
        runtime_onnx::OnnxRuntimeError::InvalidArgument(_) => {
            setup_error("failed to initialize pyannote ONNX model")
        }
        runtime_onnx::OnnxRuntimeError::Io(_) => setup_error("failed to read pyannote ONNX model"),
        error @ (runtime_onnx::OnnxRuntimeError::RuntimeUnavailable { .. }
        | runtime_onnx::OnnxRuntimeError::RuntimeTooOld { .. }) => {
            DetectError::InvalidArgument(format!("unsupported_runtime: {error}"))
        }
        _ => DetectError::InvalidArgument(
            "unsupported_runtime: failed to initialize pyannote ONNX model".to_string(),
        ),
    }
}

#[cfg(feature = "pyannote-diarization")]
fn map_onnx_runtime_error(error: runtime_onnx::OnnxRuntimeError) -> DetectError {
    DetectError::InvalidArgument(format!("model_output_mismatch: {error}"))
}

struct CommunityProcessingContext<'a> {
    manifest: &'a PyannoteDiarizationManifest,
    plda: &'a plda::Plda,
    clustering: &'a vbx::VbxConfig,
    min_speakers: Option<usize>,
    max_speakers: Option<usize>,
    return_speaker_embeddings: bool,
    runtime: &'a str,
}

fn finish_diarization(
    context: &CommunityProcessingContext<'_>,
    segmentations: &SegmentationBatch,
    embeddings: &[LocalSpeakerEmbedding],
) -> Result<PyannoteCommunityDiarizationResult> {
    let vbx = vbx::cluster(
        &embeddings
            .iter()
            .map(|embedding| vbx::VbxEmbedding {
                chunk: embedding.chunk,
                local_speaker: embedding.local_speaker,
                clean_frames: embedding.clean_frames,
                values: &embedding.values,
            })
            .collect::<Vec<_>>(),
        context.manifest.segmentation.frames,
        context.min_speakers,
        context.max_speakers,
        context.plda,
        context.clustering,
    )?;
    let posterior_iterations = vbx.posterior_iterations;
    let training_embeddings = vbx.training_embeddings;
    let automatic_speakers = vbx.automatic_speakers;
    let retained_speakers = vbx.retained_speakers;
    let assignments = vbx
        .assignments
        .into_iter()
        .map(|assignment| AssignedLocalSpeaker {
            chunk: assignment.chunk,
            local_speaker: assignment.local_speaker,
            speaker: assignment.speaker,
        })
        .collect::<Vec<_>>();
    let segments = reconstruct_segments(context.manifest, segmentations, &assignments)?;
    let speaker_count = segments
        .iter()
        .map(|segment| segment.speaker.clone())
        .collect::<BTreeSet<_>>()
        .len();
    let speaker_embeddings = if context.return_speaker_embeddings {
        Some(speaker_embedding_map(
            context.manifest,
            embeddings,
            &assignments,
        )?)
    } else {
        None
    };
    let diagnostics = vec![
        "diarizationProvider=pyannote".to_string(),
        format!("diarizationRuntime={}", context.runtime),
        "pyannoteOnnxGraphOptimization=default".to_string(),
        format!("diarizationModel={}", context.manifest.model_id),
        format!(
            "pyannoteSourceRevision={}",
            context.manifest.source.revision
        ),
        format!("diarizationSpeakerCount={speaker_count}"),
        format!(
            "diarizationMinSpeakers={}",
            format_optional_usize(context.min_speakers)
        ),
        format!(
            "diarizationMaxSpeakers={}",
            format_optional_usize(context.max_speakers)
        ),
        format!(
            "pyannoteSegmentationWindows={}",
            segmentations.windows.len()
        ),
        format!("pyannoteSegmentationFrames={}", segmentations.total_frames),
        format!("pyannoteEmbeddingCount={}", embeddings.len()),
        format!(
            "pyannoteEmbeddingDimension={}",
            context.manifest.embedding.dimension
        ),
        "pyannoteClustering=vbx".to_string(),
        format!("pyannoteVbxFa={}", context.clustering.fa),
        format!("pyannoteVbxFb={}", context.clustering.fb),
        format!("pyannoteVbxPosteriorIterations={}", posterior_iterations),
        format!("pyannoteVbxTrainingEmbeddings={training_embeddings}"),
        format!("pyannoteVbxAutomaticSpeakers={automatic_speakers}"),
        format!("pyannoteVbxRetainedSpeakers={retained_speakers}"),
        format!(
            "pyannoteArtifactSetSha256={}",
            context.manifest.artifact_set_sha256
        ),
        "pyannotePldaTransform=applied".to_string(),
        "pyannotePldaModel=applied".to_string(),
        "pyannoteConstrainedAssignment=applied".to_string(),
        "speakerEmbeddingProvider=pyannote-onnx".to_string(),
    ];
    Ok(PyannoteCommunityDiarizationResult {
        response: SpeakerDiarizationResponse {
            accepted: true,
            operation: "audio.speakers.diarize".to_string(),
            model_id: context.manifest.model_id.clone(),
            runtime: AudioRuntime::Onnx,
            segments,
            speaker_embeddings,
            diagnostics: diagnostics.clone(),
        },
        diagnostics,
    })
}

/// Portable community-1 postprocessor. Inference remains caller-owned; this owns
/// the same masking, PLDA/VBx and turn reconstruction as the native provider.
#[derive(Debug)]
pub struct CommunityDiarizationProcessor {
    plda: plda::Plda,
    clustering: vbx::VbxConfig,
    sample_count: usize,
    expected_windows: usize,
    windows: Vec<SegmentationWindow>,
    requested_embeddings: BTreeMap<(usize, usize), usize>,
    embeddings: BTreeMap<(usize, usize), LocalSpeakerEmbedding>,
}

impl CommunityDiarizationProcessor {
    /// Accepts only the approved checkpoint's checksummed companion artifacts.
    /// The browser limit is one hour of finite 16 kHz mono audio.
    pub fn from_resources(
        transform: &[u8],
        model: &[u8],
        clustering: &[u8],
        sample_count: usize,
    ) -> Result<Self> {
        if sample_count == 0 || sample_count > 16_000 * 3600 {
            return Err(DetectError::InvalidArgument(
                "community browser input must contain at most one hour of 16 kHz mono audio".into(),
            ));
        }
        let manifest = approved_manifest();
        validate_manifest(manifest)?;
        for (name, bytes) in [
            ("plda_transform.json", transform),
            ("plda_model.json", model),
            ("clustering.json", clustering),
        ] {
            if bytes.len() > 1024 * 1024
                || manifest.files.get(name) != Some(&hex::encode(Sha256::digest(bytes)))
            {
                return Err(setup_error(format!("checksum mismatch for `{name}`")));
            }
        }
        let plda = plda::Plda::from_json(transform, model)?;
        let clustering = serde_json::from_slice(clustering)
            .map_err(|error| setup_error(format!("invalid clustering configuration: {error}")))?;
        validate_clustering_matches_manifest(&clustering, &manifest.clustering)?;
        let window_samples =
            (manifest.segmentation.duration_seconds * f64::from(SAMPLE_RATE)) as usize;
        let step_samples = (window_samples as f64 * manifest.segmentation.step_ratio) as usize;
        let expected_windows = 1 + sample_count
            .saturating_sub(window_samples)
            .div_ceil(step_samples);
        Ok(Self {
            plda,
            clustering,
            sample_count,
            expected_windows,
            windows: Vec::new(),
            requested_embeddings: BTreeMap::new(),
            embeddings: BTreeMap::new(),
        })
    }

    /// Appends the next 10-second, zero-padded segmentation output on the 1-second grid.
    pub fn push_segmentation(
        &mut self,
        scores: Vec<f32>,
    ) -> Result<Vec<CommunityEmbeddingRequest>> {
        if self.windows.len() >= self.expected_windows {
            return Err(DetectError::InvalidArgument(
                "too many community segmentation windows".into(),
            ));
        }
        let requests = community_embedding_requests(&scores)?;
        let chunk = self.windows.len();
        for request in &requests {
            self.requested_embeddings
                .insert((chunk, request.local_speaker), request.clean_frames);
        }
        self.windows.push(SegmentationWindow {
            start_seconds: chunk as f64
                * approved_manifest().segmentation.duration_seconds
                * approved_manifest().segmentation.step_ratio,
            #[cfg(feature = "pyannote-diarization")]
            samples: Vec::new(),
            scores,
        });
        Ok(requests)
    }

    /// Records an actual ONNX embedding for a previously requested local speaker.
    pub fn push_embedding(
        &mut self,
        chunk: usize,
        local_speaker: usize,
        values: Vec<f32>,
    ) -> Result<()> {
        let key = (chunk, local_speaker);
        let clean_frames = self
            .requested_embeddings
            .get(&key)
            .copied()
            .ok_or_else(|| {
                DetectError::InvalidArgument(
                    "embedding was not requested by model-backed segmentation".into(),
                )
            })?;
        if self.embeddings.contains_key(&key)
            || values.len() != approved_manifest().embedding.dimension
            || values.iter().any(|value| !value.is_finite())
        {
            return Err(DetectError::InvalidArgument(
                "duplicate or malformed community embedding".into(),
            ));
        }
        self.embeddings.insert(
            key,
            LocalSpeakerEmbedding {
                chunk,
                local_speaker,
                clean_frames,
                values,
            },
        );
        Ok(())
    }

    /// Consumes complete inference observations and emits anonymous source-timed turns.
    pub fn finish(self) -> Result<PyannoteCommunityDiarizationResult> {
        if self.windows.len() != self.expected_windows
            || self.embeddings.len() != self.requested_embeddings.len()
        {
            return Err(DetectError::InvalidArgument(
                "community inference is incomplete".into(),
            ));
        }
        let batch = SegmentationBatch {
            total_frames: self.windows.len() * approved_manifest().segmentation.frames,
            audio_duration_seconds: self.sample_count as f64 / f64::from(SAMPLE_RATE),
            windows: self.windows,
        };
        let embeddings = self.embeddings.into_values().collect::<Vec<_>>();
        finish_diarization(
            &CommunityProcessingContext {
                manifest: approved_manifest(),
                plda: &self.plda,
                clustering: &self.clustering,
                min_speakers: None,
                max_speakers: None,
                return_speaker_embeddings: false,
                runtime: "onnxruntime-web",
            },
            &batch,
            &embeddings,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speaker_bounds_reject_zero_and_inverted_range() {
        assert!(validate_speaker_bounds(Some(0), None)
            .unwrap_err()
            .to_string()
            .contains("min_speakers"));
        assert!(validate_speaker_bounds(Some(3), Some(2))
            .unwrap_err()
            .to_string()
            .contains("less than or equal"));
    }
}
