//! The community-1 bundle: manifest, checksums and ONNX tensor contract.

use std::collections::BTreeMap;
#[cfg(feature = "pyannote-diarization")]
use std::fs;
#[cfg(feature = "pyannote-diarization")]
use std::path::{Path, PathBuf};

use audio_contracts::{DetectError, Result};
#[cfg(feature = "pyannote-diarization")]
use runtime_onnx::{OnnxDimension, OnnxIoInfo, OnnxSessionMetadata, OnnxTensorElementType};
use serde::{Deserialize, Serialize};
#[cfg(feature = "pyannote-diarization")]
use sha2::{Digest, Sha256};

#[cfg(feature = "pyannote-diarization")]
use crate::pyannote::reconstruct::seconds_to_samples;
#[cfg(feature = "pyannote-diarization")]
use crate::pyannote::{
    map_onnx_session_error, plda, validate_speaker_bounds, PyannoteCommunityDiarizationConfig,
};
use crate::pyannote::{setup_error, vbx, SAMPLE_RATE};
use crate::{SpeakerEmbeddingModel, SpeakerEmbeddingModelFamily};

#[cfg(feature = "pyannote-diarization")]
const DEFAULT_MANIFEST_FILE: &str = "pyannote_diarization_manifest.json";
#[cfg(feature = "pyannote-diarization")]
const DEFAULT_SEGMENTATION_MODEL_FILE: &str = "segmentation.onnx";
#[cfg(feature = "pyannote-diarization")]
const DEFAULT_EMBEDDING_MODEL_FILE: &str = "embedding.onnx";
#[cfg(feature = "pyannote-diarization")]
const DEFAULT_PLDA_TRANSFORM_FILE: &str = "plda_transform.json";
#[cfg(feature = "pyannote-diarization")]
const DEFAULT_PLDA_MODEL_FILE: &str = "plda_model.json";
#[cfg(feature = "pyannote-diarization")]
const DEFAULT_CLUSTERING_CONFIG_FILE: &str = "clustering.json";
pub(super) const DEFAULT_MODEL_ID: &str = "pyannote/speaker-diarization-community-1";
pub(super) const PINNED_SOURCE_REVISION: &str = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee";
pub(super) const APPROVED_ARTIFACT_SET_SHA256: &str =
    "0a12189874dace9b590af9b09ef4637552006130716db57c35d72f984b36c577";
pub(super) const DEFAULT_LABEL_FORMAT: &str = "SPEAKER_{:02}";

/// Offline inspection result for a pyannote community diarization bundle.
///
/// Inspection verifies the provider-owned provenance, manifest, checksums,
/// companion files, and ONNX tensor contracts without constructing an ONNX
/// inference session or loading model weights.
#[cfg(feature = "pyannote-diarization")]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PyannoteCommunityDiarizationBundleReport {
    pub bundle_path: PathBuf,
    pub manifest_path: PathBuf,
    pub model_id: String,
    pub source_revision: String,
    pub artifact_set_sha256: String,
    pub required_files: Vec<PathBuf>,
    /// The same canonical descriptor attached to embeddings emitted by this bundle.
    pub embedding_model: SpeakerEmbeddingModel,
}

#[cfg(feature = "pyannote-diarization")]
#[derive(Debug, Clone)]
pub(super) struct ResolvedPyannoteConfig {
    pub(super) bundle_path: PathBuf,
    pub(super) manifest_path: PathBuf,
    pub(super) segmentation_model_path: PathBuf,
    pub(super) embedding_model_path: PathBuf,
    pub(super) plda_transform_path: PathBuf,
    pub(super) plda_model_path: PathBuf,
    pub(super) clustering_config_path: PathBuf,
    pub(super) min_speakers: Option<usize>,
    pub(super) max_speakers: Option<usize>,
    pub(super) return_speaker_embeddings: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct PyannoteDiarizationManifest {
    pub(super) schema_version: u32,
    pub(super) kind: String,
    pub(super) source: PyannoteSourceManifest,
    pub(super) artifact_set_sha256: String,
    pub(super) files: BTreeMap<String, String>,
    #[serde(default = "default_model_id")]
    pub(super) model_id: String,
    #[serde(default = "default_sample_rate")]
    pub(super) sample_rate: u32,
    #[serde(default = "default_label_format")]
    pub(super) label_format: String,
    pub(super) segmentation: PyannoteSegmentationManifest,
    pub(super) embedding: PyannoteEmbeddingManifest,
    pub(super) clustering: PyannoteClusteringManifest,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct PyannoteSourceManifest {
    pub(super) model_id: String,
    pub(super) revision: String,
    pub(super) license: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct PyannoteSegmentationManifest {
    #[serde(default = "default_segmentation_input_name")]
    pub(super) input_name: String,
    #[serde(default = "default_segmentation_output_name")]
    pub(super) output_name: String,
    pub(super) duration_seconds: f64,
    #[serde(default = "default_step_ratio")]
    pub(super) step_ratio: f64,
    #[serde(default = "default_true")]
    pub(super) powerset: bool,
    pub(super) frames: usize,
    pub(super) local_speakers: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct PyannoteEmbeddingManifest {
    #[serde(default = "default_embedding_waveform_input_name")]
    pub(super) waveform_input_name: String,
    #[serde(default = "default_embedding_mask_input_name")]
    pub(super) mask_input_name: String,
    #[serde(default = "default_embedding_output_name")]
    pub(super) output_name: String,
    pub(super) dimension: usize,
    pub(super) mask_frames: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct PyannoteClusteringManifest {
    #[serde(default = "default_clustering_kind")]
    pub(super) kind: String,
    #[serde(default = "default_clustering_threshold")]
    pub(super) threshold: f64,
    #[serde(default = "default_fa")]
    pub(super) fa: f64,
    #[serde(default = "default_fb")]
    pub(super) fb: f64,
    #[serde(default = "default_vbx_iters")]
    pub(super) max_iters: usize,
    #[serde(default = "default_min_active_ratio")]
    pub(super) min_active_ratio: f64,
    #[serde(default = "default_true")]
    pub(super) constrained_assignment: bool,
}

#[cfg(feature = "pyannote-diarization")]
pub(super) struct InspectedPyannoteCommunityBundle {
    pub(super) resolved: ResolvedPyannoteConfig,
    pub(super) manifest: PyannoteDiarizationManifest,
    pub(super) plda: plda::Plda,
    pub(super) clustering: vbx::VbxConfig,
}

/// Validates a local pyannote community diarization bundle without inference.
///
/// The provider owns this contract: supported model and revision, required
/// bundle files, provenance, checksums, and static ONNX tensor names/shapes.
/// The function performs no network access and does not load ONNX weights.
#[cfg(feature = "pyannote-diarization")]
pub fn inspect_pyannote_community_diarization_bundle(
    config: PyannoteCommunityDiarizationConfig,
) -> Result<PyannoteCommunityDiarizationBundleReport> {
    let inspected = inspect_bundle(config)?;
    let embedding_model = speaker_embedding_model(&inspected.manifest);
    Ok(PyannoteCommunityDiarizationBundleReport {
        embedding_model,
        bundle_path: inspected.resolved.bundle_path.clone(),
        manifest_path: inspected.resolved.manifest_path.clone(),
        model_id: inspected.manifest.model_id,
        source_revision: inspected.manifest.source.revision,
        artifact_set_sha256: inspected.manifest.artifact_set_sha256,
        required_files: required_bundle_paths(&inspected.resolved),
    })
}

#[cfg(feature = "pyannote-diarization")]
pub(super) fn inspect_bundle(
    config: PyannoteCommunityDiarizationConfig,
) -> Result<InspectedPyannoteCommunityBundle> {
    let resolved = resolve_config(config)?;
    let manifest = load_manifest(&resolved.manifest_path)?;
    validate_manifest(&manifest)?;
    validate_bundle_files(&resolved, &manifest)?;
    let plda = plda::Plda::load(&resolved.plda_transform_path, &resolved.plda_model_path)?;
    if plda.input_dimension() != manifest.embedding.dimension {
        return Err(setup_error(
            "PLDA input dimension does not match embedding dimension",
        ));
    }
    let clustering = load_clustering(&resolved.clustering_config_path)?;
    vbx::validate_config(&clustering)?;
    validate_clustering_matches_manifest(&clustering, &manifest.clustering)?;
    let segmentation_metadata =
        runtime_onnx::inspect_model_metadata(&resolved.segmentation_model_path)
            .map_err(map_onnx_session_error)?;
    validate_segmentation_metadata(&segmentation_metadata, &manifest)?;
    let embedding_metadata = runtime_onnx::inspect_model_metadata(&resolved.embedding_model_path)
        .map_err(map_onnx_session_error)?;
    validate_embedding_metadata(&embedding_metadata, &manifest)?;
    Ok(InspectedPyannoteCommunityBundle {
        resolved,
        manifest,
        plda,
        clustering,
    })
}

#[cfg(feature = "pyannote-diarization")]
fn required_bundle_paths(resolved: &ResolvedPyannoteConfig) -> Vec<PathBuf> {
    vec![
        resolved.manifest_path.clone(),
        resolved.segmentation_model_path.clone(),
        resolved.embedding_model_path.clone(),
        resolved.plda_transform_path.clone(),
        resolved.plda_model_path.clone(),
        resolved.clustering_config_path.clone(),
        resolved.bundle_path.join("MODEL_PROVENANCE.md"),
        resolved.bundle_path.join("LICENSE.md"),
    ]
}

#[cfg(feature = "pyannote-diarization")]
fn resolve_config(config: PyannoteCommunityDiarizationConfig) -> Result<ResolvedPyannoteConfig> {
    validate_speaker_bounds(config.min_speakers, config.max_speakers)?;
    let bundle_path = config.bundle_path;
    if !bundle_path.is_dir() {
        return Err(setup_error(
            "pyannote diarization bundle does not exist or is not a directory",
        ));
    }
    let manifest_file = config
        .manifest_file
        .as_deref()
        .unwrap_or(DEFAULT_MANIFEST_FILE);
    let segmentation_model_file = config
        .segmentation_model_file
        .as_deref()
        .unwrap_or(DEFAULT_SEGMENTATION_MODEL_FILE);
    let embedding_model_file = config
        .embedding_model_file
        .as_deref()
        .unwrap_or(DEFAULT_EMBEDDING_MODEL_FILE);
    let plda_transform_file = config
        .plda_transform_file
        .as_deref()
        .unwrap_or(DEFAULT_PLDA_TRANSFORM_FILE);
    let plda_model_file = config
        .plda_model_file
        .as_deref()
        .unwrap_or(DEFAULT_PLDA_MODEL_FILE);
    let clustering_config_file = config
        .clustering_config_file
        .as_deref()
        .unwrap_or(DEFAULT_CLUSTERING_CONFIG_FILE);
    let manifest_path = require_file(&bundle_path.join(manifest_file), "manifest")?;
    let segmentation_model_path = require_file(
        &bundle_path.join(segmentation_model_file),
        "segmentation model",
    )?;
    let embedding_model_path =
        require_file(&bundle_path.join(embedding_model_file), "embedding model")?;
    let plda_transform_path =
        require_file(&bundle_path.join(plda_transform_file), "PLDA transform")?;
    let plda_model_path = require_file(&bundle_path.join(plda_model_file), "PLDA model")?;
    let clustering_config_path = require_file(
        &bundle_path.join(clustering_config_file),
        "clustering config",
    )?;
    Ok(ResolvedPyannoteConfig {
        bundle_path,
        manifest_path,
        segmentation_model_path,
        embedding_model_path,
        plda_transform_path,
        plda_model_path,
        clustering_config_path,
        min_speakers: config.min_speakers,
        max_speakers: config.max_speakers,
        return_speaker_embeddings: config.return_speaker_embeddings,
    })
}

#[cfg(feature = "pyannote-diarization")]
fn require_file(path: &Path, role: &str) -> Result<PathBuf> {
    if path.is_file() {
        Ok(path.to_path_buf())
    } else {
        Err(setup_error(format!(
            "pyannote diarization {role} does not exist or is not a file"
        )))
    }
}

#[cfg(feature = "pyannote-diarization")]
fn load_manifest(path: &Path) -> Result<PyannoteDiarizationManifest> {
    let text = fs::read_to_string(path).map_err(|error| {
        setup_error(format!(
            "failed to read pyannote diarization manifest: {error}"
        ))
    })?;
    serde_json::from_str(&text).map_err(|error| {
        DetectError::InvalidArgument(format!(
            "invalid_request: failed to parse pyannote diarization manifest: {error}"
        ))
    })
}

pub(super) fn validate_manifest(manifest: &PyannoteDiarizationManifest) -> Result<()> {
    if manifest.schema_version != 1
        || manifest.kind != "pyannote-diarization"
        || manifest.model_id != DEFAULT_MODEL_ID
        || manifest.source.model_id != DEFAULT_MODEL_ID
        || manifest.source.revision != PINNED_SOURCE_REVISION
        || manifest.source.license != "CC-BY-4.0"
        || manifest.artifact_set_sha256 != APPROVED_ARTIFACT_SET_SHA256
    {
        return Err(setup_error(
            "pyannote diarization manifest provenance does not match the approved community bundle",
        ));
    }
    if manifest.sample_rate != SAMPLE_RATE {
        return Err(DetectError::InvalidArgument(format!(
            "invalid_request: pyannote diarization manifest sampleRate must be {SAMPLE_RATE}, got {}",
            manifest.sample_rate
        )));
    }
    if manifest.model_id.trim().is_empty() {
        return Err(DetectError::InvalidArgument(
            "invalid_request: pyannote diarization manifest modelId must not be empty".to_string(),
        ));
    }
    if manifest.segmentation.duration_seconds <= 0.0
        || !manifest.segmentation.duration_seconds.is_finite()
        || manifest.segmentation.step_ratio <= 0.0
        || !manifest.segmentation.step_ratio.is_finite()
        || manifest.segmentation.frames == 0
        || manifest.segmentation.local_speakers == 0
    {
        return Err(DetectError::InvalidArgument(
            "invalid_request: pyannote diarization segmentation manifest values are invalid"
                .to_string(),
        ));
    }
    if manifest.embedding.dimension == 0 || manifest.embedding.mask_frames == 0 {
        return Err(DetectError::InvalidArgument(
            "invalid_request: pyannote diarization embedding manifest values are invalid"
                .to_string(),
        ));
    }
    Ok(())
}

#[cfg(feature = "pyannote-diarization")]
fn validate_bundle_files(
    resolved: &ResolvedPyannoteConfig,
    manifest: &PyannoteDiarizationManifest,
) -> Result<()> {
    let provenance = resolved.bundle_path.join("MODEL_PROVENANCE.md");
    let license = resolved.bundle_path.join("LICENSE.md");
    let required = [
        (
            "segmentation.onnx",
            resolved.segmentation_model_path.as_path(),
        ),
        ("embedding.onnx", resolved.embedding_model_path.as_path()),
        (
            "plda_transform.json",
            resolved.plda_transform_path.as_path(),
        ),
        ("plda_model.json", resolved.plda_model_path.as_path()),
        ("clustering.json", resolved.clustering_config_path.as_path()),
        ("MODEL_PROVENANCE.md", provenance.as_path()),
        ("LICENSE.md", license.as_path()),
    ];
    for (name, path) in required {
        let expected = manifest.files.get(name).ok_or_else(|| {
            setup_error(format!("manifest does not checksum required file `{name}`"))
        })?;
        if !is_sha256(expected) {
            return Err(setup_error(format!(
                "manifest checksum for `{name}` is not SHA-256"
            )));
        }
        let bytes = fs::read(path)
            .map_err(|error| setup_error(format!("failed to read `{name}`: {error}")))?;
        let actual = hex::encode(Sha256::digest(bytes));
        if actual != *expected {
            return Err(setup_error(format!("checksum mismatch for `{name}`")));
        }
    }
    let digest = hex::encode(Sha256::digest(
        serde_json::to_vec(&manifest.files)
            .map_err(|error| setup_error(format!("failed to hash manifest files: {error}")))?,
    ));
    if digest != manifest.artifact_set_sha256 {
        return Err(setup_error(
            "artifactSetSha256 does not match the checksummed artifact set",
        ));
    }
    if resolved
        .bundle_path
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| {
            name.starts_with("sha256-")
                && name != format!("sha256-{}", manifest.artifact_set_sha256)
        })
    {
        return Err(setup_error(
            "checksum-addressed snapshot name does not match artifactSetSha256",
        ));
    }
    Ok(())
}

#[cfg(feature = "pyannote-diarization")]
fn is_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

#[cfg(feature = "pyannote-diarization")]
fn load_clustering(path: &Path) -> Result<vbx::VbxConfig> {
    serde_json::from_slice(
        &fs::read(path)
            .map_err(|error| setup_error(format!("failed to read clustering config: {error}")))?,
    )
    .map_err(|error| setup_error(format!("failed to parse clustering config: {error}")))
}

pub(super) fn validate_clustering_matches_manifest(
    clustering: &vbx::VbxConfig,
    manifest: &PyannoteClusteringManifest,
) -> Result<()> {
    let matches = clustering.kind == manifest.kind
        && clustering.threshold == manifest.threshold
        && clustering.fa == manifest.fa
        && clustering.fb == manifest.fb
        && clustering.max_iters == manifest.max_iters
        && clustering.min_active_ratio == manifest.min_active_ratio
        && clustering.constrained_assignment == manifest.constrained_assignment;
    if !matches {
        return Err(setup_error(
            "clustering.json differs from the manifest VBx configuration",
        ));
    }
    Ok(())
}

#[cfg(feature = "pyannote-diarization")]
pub(super) fn validate_segmentation_metadata(
    metadata: &OnnxSessionMetadata,
    manifest: &PyannoteDiarizationManifest,
) -> Result<()> {
    validate_onnx_io(
        &metadata.inputs,
        &manifest.segmentation.input_name,
        &[
            1,
            1,
            seconds_to_samples(manifest.segmentation.duration_seconds, SAMPLE_RATE)?,
        ],
        "segmentation input",
    )?;
    validate_onnx_io(
        &metadata.outputs,
        &manifest.segmentation.output_name,
        &[
            1,
            manifest.segmentation.frames,
            manifest.segmentation.local_speakers,
        ],
        "segmentation output",
    )
}

#[cfg(feature = "pyannote-diarization")]
pub(super) fn validate_embedding_metadata(
    metadata: &OnnxSessionMetadata,
    manifest: &PyannoteDiarizationManifest,
) -> Result<()> {
    let window_samples = seconds_to_samples(manifest.segmentation.duration_seconds, SAMPLE_RATE)?;
    validate_onnx_io(
        &metadata.inputs,
        &manifest.embedding.waveform_input_name,
        &[1, 1, window_samples],
        "embedding waveform input",
    )?;
    validate_onnx_io(
        &metadata.inputs,
        &manifest.embedding.mask_input_name,
        &[1, manifest.embedding.mask_frames],
        "embedding mask input",
    )?;
    validate_onnx_io(
        &metadata.outputs,
        &manifest.embedding.output_name,
        &[1, manifest.embedding.dimension],
        "embedding output",
    )
}

#[cfg(feature = "pyannote-diarization")]
fn validate_onnx_io(
    values: &[OnnxIoInfo],
    expected_name: &str,
    expected_shape: &[usize],
    role: &str,
) -> Result<()> {
    let value = values
        .iter()
        .find(|value| value.name == expected_name)
        .ok_or_else(|| {
            setup_error(format!(
                "{role} `{expected_name}` is missing; available names: {}",
                values
                    .iter()
                    .map(|value| value.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        })?;
    if value.element_type != Some(OnnxTensorElementType::F32) {
        return Err(setup_error(format!(
            "{role} `{expected_name}` must use F32"
        )));
    }
    let actual = value
        .dimensions
        .iter()
        .map(|dimension| match dimension {
            OnnxDimension::Fixed(value) => Some(*value),
            OnnxDimension::Symbolic(_) | OnnxDimension::Unknown => None,
        })
        .collect::<Vec<_>>();
    if actual.len() != expected_shape.len()
        || actual
            .iter()
            .zip(expected_shape)
            .any(|(actual, expected)| actual.is_some_and(|actual| actual != *expected))
    {
        return Err(setup_error(format!(
            "{role} `{expected_name}` shape {actual:?} does not match {expected_shape:?}"
        )));
    }
    Ok(())
}

pub(super) fn speaker_embedding_model(
    manifest: &PyannoteDiarizationManifest,
) -> SpeakerEmbeddingModel {
    SpeakerEmbeddingModel {
        family: SpeakerEmbeddingModelFamily::Pyannote,
        name: manifest.model_id.clone(),
        version: "community-1".to_string(),
        dimensions: manifest.embedding.dimension,
    }
}

fn default_model_id() -> String {
    DEFAULT_MODEL_ID.to_string()
}

fn default_sample_rate() -> u32 {
    SAMPLE_RATE
}

fn default_label_format() -> String {
    DEFAULT_LABEL_FORMAT.to_string()
}

fn default_segmentation_input_name() -> String {
    "waveform".to_string()
}

fn default_segmentation_output_name() -> String {
    "segmentations".to_string()
}

fn default_step_ratio() -> f64 {
    0.1
}

fn default_true() -> bool {
    true
}

fn default_embedding_waveform_input_name() -> String {
    "waveform".to_string()
}

fn default_embedding_mask_input_name() -> String {
    "masks".to_string()
}

fn default_embedding_output_name() -> String {
    "embeddings".to_string()
}

fn default_clustering_kind() -> String {
    "vbx".to_string()
}

fn default_clustering_threshold() -> f64 {
    0.6
}

fn default_fa() -> f64 {
    0.07
}

fn default_fb() -> f64 {
    0.8
}

fn default_vbx_iters() -> usize {
    20
}

fn default_min_active_ratio() -> f64 {
    0.2
}

pub(super) fn approved_manifest() -> &'static PyannoteDiarizationManifest {
    static MANIFEST: std::sync::OnceLock<PyannoteDiarizationManifest> = std::sync::OnceLock::new();
    MANIFEST.get_or_init(|| {
        serde_json::from_str(include_str!(
            "community-1/pyannote_diarization_manifest.json"
        ))
        .expect("checked-in approved community manifest must be valid")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyannote::test_support::manifest;

    #[test]
    fn manifest_validation_rejects_wrong_sample_rate() {
        let mut manifest = manifest();
        manifest.sample_rate = 8_000;

        let error = validate_manifest(&manifest).expect_err("invalid sample rate");

        assert!(error.to_string().contains("sampleRate"));
    }

    #[test]
    fn manifest_validation_rejects_revision_and_artifact_digest_mismatches() {
        let mut wrong_revision = manifest();
        wrong_revision.source.revision = "unapproved-revision".to_string();
        assert!(validate_manifest(&wrong_revision)
            .expect_err("wrong source revision must fail before inference")
            .to_string()
            .contains("provenance"));

        let mut wrong_digest = manifest();
        wrong_digest.artifact_set_sha256 = "0".repeat(64);
        assert!(validate_manifest(&wrong_digest)
            .expect_err("wrong artifact digest must fail before inference")
            .to_string()
            .contains("provenance"));
    }

    #[cfg(feature = "pyannote-diarization")]
    fn io(name: &str, dimensions: &[usize]) -> OnnxIoInfo {
        OnnxIoInfo {
            name: name.to_string(),
            element_type: Some(OnnxTensorElementType::F32),
            dimensions: dimensions
                .iter()
                .copied()
                .map(OnnxDimension::Fixed)
                .collect(),
        }
    }

    #[cfg(feature = "pyannote-diarization")]
    #[test]
    fn segmentation_metadata_requires_three_dimensional_waveform() {
        let manifest = manifest();
        let valid = OnnxSessionMetadata {
            inputs: vec![io("waveform", &[1, 1, 16_000])],
            outputs: vec![io("segmentations", &[1, 4, 2])],
        };
        validate_segmentation_metadata(&valid, &manifest).unwrap();

        let mut rank_two = valid;
        rank_two.inputs[0] = io("waveform", &[1, 16_000]);
        let error = validate_segmentation_metadata(&rank_two, &manifest).unwrap_err();
        assert!(error.to_string().contains("shape"), "{error}");
    }

    #[cfg(feature = "pyannote-diarization")]
    #[test]
    fn embedding_metadata_requires_waveform_mask_and_embedding_contract() {
        let manifest = manifest();
        let valid = OnnxSessionMetadata {
            inputs: vec![io("waveform", &[1, 1, 16_000]), io("masks", &[1, 4])],
            outputs: vec![io("embeddings", &[1, 2])],
        };
        validate_embedding_metadata(&valid, &manifest).unwrap();

        let mut wrong_mask = valid.clone();
        wrong_mask.inputs[1] = io("masks", &[1, 3]);
        assert!(validate_embedding_metadata(&wrong_mask, &manifest).is_err());

        let mut wrong_type = valid;
        wrong_type.outputs[0].element_type = Some(OnnxTensorElementType::I64);
        assert!(validate_embedding_metadata(&wrong_type, &manifest).is_err());
    }
}
