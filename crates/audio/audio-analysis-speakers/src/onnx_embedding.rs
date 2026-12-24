//! ONNX speaker embedding extractor: bundle lookup, tensor contract and inference.

use std::path::{Path, PathBuf};

use audio_analysis_recognition::AudioRuntime;
#[cfg(feature = "onnx")]
use audio_contracts::DetectError;
use audio_contracts::Result;

use crate::audio::SpeakerAudio;
use crate::embedding::{
    SpeakerEmbedding, SpeakerEmbeddingExtractor, SpeakerEmbeddingModel,
    SpeakerEmbeddingModelFamily, SpeakerEmbeddingProvider, SpeakerEmbeddingRequest,
    SpeakerEmbeddingResponse,
};
#[cfg(feature = "onnx")]
use crate::errors::model_output_mismatch;
use crate::errors::{invalid_request, setup_error, unsupported_runtime};
#[cfg(feature = "onnx")]
use crate::log_mel::{
    speaker_logmel_features, SPEAKER_FEATURE_FFT_SIZE, SPEAKER_FEATURE_FRAME_LENGTH,
    SPEAKER_FEATURE_HOP, SPEAKER_FEATURE_SAMPLE_RATE,
};

#[derive(Debug, Clone, PartialEq, Eq)]
/// Configuration for ONNX-backed speaker embeddings.
pub struct OnnxSpeakerEmbeddingConfig {
    /// Path to a direct `.onnx` file, a directory containing the ONNX file, or a
    /// model-runtime bundle when `model-bundles` is enabled.
    pub bundle_path: PathBuf,
    /// Model filename or bundle remote/local suffix. Defaults to `model.onnx`.
    pub model_file: Option<String>,
    /// Optional ONNX input name. Defaults to the sole model input.
    pub input_name: Option<String>,
    /// Optional ONNX output name. Defaults to the sole model output.
    pub output_name: Option<String>,
    /// Expected embedding dimensionality.
    pub embedding_dimension: usize,
    /// Required request sample rate. Defaults to 16 kHz when zero in
    /// `Default`, but explicit zero is rejected during validation.
    pub sample_rate: u32,
}

impl OnnxSpeakerEmbeddingConfig {
    /// Returns the model filename, defaulting to `model.onnx`.
    pub fn model_file_name(&self) -> &str {
        self.model_file.as_deref().unwrap_or("model.onnx")
    }

    /// Returns the configured sample rate.
    pub fn effective_sample_rate(&self) -> u32 {
        if self.sample_rate == 0 {
            16_000
        } else {
            self.sample_rate
        }
    }

    fn validate(&self) -> Result<()> {
        if self.bundle_path.as_os_str().is_empty() {
            return Err(setup_error(
                "ONNX speaker embedding bundle path is required",
            ));
        }
        if let Some(model_file) = &self.model_file {
            if model_file.trim().is_empty() {
                return Err(invalid_request(
                    "ONNX speaker embedding model_file must not be empty",
                ));
            }
        }
        if let Some(input_name) = &self.input_name {
            if input_name.trim().is_empty() {
                return Err(invalid_request(
                    "ONNX speaker embedding input_name must not be empty",
                ));
            }
        }
        if let Some(output_name) = &self.output_name {
            if output_name.trim().is_empty() {
                return Err(invalid_request(
                    "ONNX speaker embedding output_name must not be empty",
                ));
            }
        }
        if self.embedding_dimension == 0 {
            return Err(invalid_request(
                "ONNX speaker embedding dimension must be greater than zero",
            ));
        }
        if self.sample_rate == 0 {
            return Err(invalid_request(
                "ONNX speaker embedding sample_rate must be greater than zero",
            ));
        }
        Ok(())
    }
}

impl Default for OnnxSpeakerEmbeddingConfig {
    fn default() -> Self {
        Self {
            bundle_path: PathBuf::new(),
            model_file: None,
            input_name: None,
            output_name: None,
            embedding_dimension: 0,
            sample_rate: 16_000,
        }
    }
}

/// ONNX-backed speaker embedding provider.
pub struct OnnxSpeakerEmbedder {
    config: OnnxSpeakerEmbeddingConfig,
    model_path: PathBuf,
    model: SpeakerEmbeddingModel,
    #[cfg(feature = "onnx")]
    runner: Option<Box<dyn runtime_onnx::OnnxRunner + Send>>,
}

impl std::fmt::Debug for OnnxSpeakerEmbedder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OnnxSpeakerEmbedder")
            .field("config", &self.config)
            .field("model_path", &self.model_path)
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

impl OnnxSpeakerEmbedder {
    /// Creates a new model descriptor.
    pub fn new(model_path: impl AsRef<Path>, model: SpeakerEmbeddingModel) -> Result<Self> {
        model.validate()?;
        Ok(Self {
            config: OnnxSpeakerEmbeddingConfig {
                bundle_path: model_path.as_ref().to_path_buf(),
                embedding_dimension: model.dimensions,
                sample_rate: 16_000,
                ..OnnxSpeakerEmbeddingConfig::default()
            },
            model_path: model_path.as_ref().to_path_buf(),
            model,
            #[cfg(feature = "onnx")]
            runner: None,
        })
    }

    /// Creates an executable ONNX speaker embedder from config.
    pub fn from_config(config: OnnxSpeakerEmbeddingConfig) -> Result<Self> {
        let model_path = resolve_onnx_speaker_model_path(&config)?;
        let model = SpeakerEmbeddingModel::new(
            SpeakerEmbeddingModelFamily::Custom("onnx-speaker-embedding".to_string()),
            model_path
                .file_stem()
                .and_then(|value| value.to_str())
                .unwrap_or("onnx-speaker-embedding"),
            "1",
            config.embedding_dimension,
        )?;
        Self::from_resolved_model(config, model_path, model)
    }

    #[cfg(feature = "onnx")]
    fn from_resolved_model(
        config: OnnxSpeakerEmbeddingConfig,
        model_path: PathBuf,
        model: SpeakerEmbeddingModel,
    ) -> Result<Self> {
        let runner = runtime_onnx::from_file_cpu_single_threaded(&model_path)
            .map_err(map_onnx_session_error)?;
        Ok(Self {
            config,
            model_path,
            model,
            runner: Some(Box::new(runner)),
        })
    }

    #[cfg(not(feature = "onnx"))]
    fn from_resolved_model(
        config: OnnxSpeakerEmbeddingConfig,
        model_path: PathBuf,
        model: SpeakerEmbeddingModel,
    ) -> Result<Self> {
        let _ = (config, model_path, model);
        Err(unsupported_runtime(
            "ONNX speaker embedding requires the `onnx` feature",
        ))
    }

    /// Creates an ONNX speaker embedder from a test or custom runner.
    #[cfg(feature = "onnx")]
    pub fn from_runner(
        config: OnnxSpeakerEmbeddingConfig,
        runner: impl runtime_onnx::OnnxRunner + Send + 'static,
    ) -> Result<Self> {
        let model_path = resolve_onnx_speaker_model_path(&config)?;
        let model = SpeakerEmbeddingModel::new(
            SpeakerEmbeddingModelFamily::Custom("onnx-speaker-embedding".to_string()),
            model_path
                .file_stem()
                .and_then(|value| value.to_str())
                .unwrap_or("onnx-speaker-embedding"),
            "1",
            config.embedding_dimension,
        )?;
        Ok(Self {
            config,
            model_path,
            model,
            runner: Some(Box::new(runner)),
        })
    }

    /// Returns model path.
    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    /// Returns config.
    pub fn config(&self) -> &OnnxSpeakerEmbeddingConfig {
        &self.config
    }
}

impl SpeakerEmbeddingExtractor for OnnxSpeakerEmbedder {
    fn model_info(&self) -> SpeakerEmbeddingModel {
        self.model.clone()
    }

    fn embed_speaker(&mut self, audio: &SpeakerAudio<'_>) -> Result<SpeakerEmbedding> {
        Ok(self
            .embed(SpeakerEmbeddingRequest {
                audio: audio.clone(),
            })?
            .embedding)
    }
}

impl SpeakerEmbeddingProvider for OnnxSpeakerEmbedder {
    fn provider_id(&self) -> &str {
        "onnx-speaker-embedding"
    }

    fn embed(&mut self, request: SpeakerEmbeddingRequest<'_>) -> Result<SpeakerEmbeddingResponse> {
        self.config.validate()?;
        if request.audio.sample_rate() != self.config.sample_rate {
            return Err(invalid_request(format!(
                "ONNX speaker embedding requires {} Hz audio, got {} Hz",
                self.config.sample_rate,
                request.audio.sample_rate()
            )));
        }
        let mono = request.audio.to_mono()?;
        #[cfg(feature = "onnx")]
        let metadata_diagnostics = self.onnx_runtime_metadata_diagnostics()?;
        #[cfg(not(feature = "onnx"))]
        let metadata_diagnostics = Vec::new();
        let (embedding, input_diagnostics) =
            self.embed_mono_with_onnx(&mono, request.audio.sample_rate())?;
        let mut diagnostics = vec![
            "speakerEmbeddingProvider=onnx".to_string(),
            "speakerEmbeddingRuntime=onnx".to_string(),
            format!("speakerEmbeddingModelPath={}", self.model_path.display()),
            format!(
                "speakerEmbeddingDimension={}",
                self.config.embedding_dimension
            ),
            format!(
                "speakerEmbeddingInputName={}",
                self.config.input_name.as_deref().unwrap_or("<auto>")
            ),
            format!(
                "speakerEmbeddingOutputName={}",
                self.config.output_name.as_deref().unwrap_or("<auto>")
            ),
        ];
        diagnostics.extend(metadata_diagnostics);
        diagnostics.extend(input_diagnostics);
        Ok(SpeakerEmbeddingResponse {
            model_id: self.model.name.clone(),
            runtime: AudioRuntime::Onnx,
            embedding,
            diagnostics,
        })
    }
}

impl OnnxSpeakerEmbedder {
    #[cfg(feature = "onnx")]
    pub(crate) fn onnx_runtime_metadata_diagnostics(&mut self) -> Result<Vec<String>> {
        let runner = self.runner.as_mut().ok_or_else(|| {
            unsupported_runtime("ONNX speaker embedding runner is not initialized")
        })?;
        let metadata = runner.metadata().map_err(map_onnx_runtime_error)?;
        let input = select_onnx_speaker_input(&metadata, self.config.input_name.as_deref())?;
        let output = select_onnx_speaker_output(&metadata, self.config.output_name.as_deref())?;
        Ok(vec![
            format!("speakerEmbeddingSelectedInputName={}", input.name),
            format!(
                "speakerEmbeddingSelectedInputRank={}",
                input.dimensions.len()
            ),
            format!(
                "speakerEmbeddingSelectedInputDimensions={}",
                format_onnx_dimensions(&input.dimensions)
            ),
            format!("speakerEmbeddingSelectedOutputName={}", output.name),
            format!(
                "speakerEmbeddingSelectedOutputRank={}",
                output.dimensions.len()
            ),
            format!(
                "speakerEmbeddingSelectedOutputDimensions={}",
                format_onnx_dimensions(&output.dimensions)
            ),
            format!(
                "speakerEmbeddingExpectedDimension={}",
                self.config.embedding_dimension
            ),
        ])
    }

    #[cfg(feature = "onnx")]
    fn embed_mono_with_onnx(
        &mut self,
        mono: &[f32],
        sample_rate: u32,
    ) -> Result<(SpeakerEmbedding, Vec<String>)> {
        let runner = self.runner.as_mut().ok_or_else(|| {
            unsupported_runtime("ONNX speaker embedding runner is not initialized")
        })?;
        let metadata = runner.metadata().map_err(map_onnx_runtime_error)?;
        let input = select_onnx_speaker_input(&metadata, self.config.input_name.as_deref())?;
        let output = select_onnx_speaker_output(&metadata, self.config.output_name.as_deref())?;
        let (shape, values, input_diagnostics) =
            onnx_speaker_input_tensor(&input, mono, sample_rate)?;
        let outputs = runner
            .run(vec![runtime_onnx::single_f32_input(
                input.name.clone(),
                shape,
                values,
            )
            .map_err(map_onnx_runtime_error)?])
            .map_err(map_onnx_runtime_error)?;
        let tensor =
            runtime_onnx::f32_output_by_name_or_index(&outputs, &output.name, output.index)
                .map_err(map_onnx_runtime_error)?;
        let values = onnx_speaker_embedding_values(tensor, self.config.embedding_dimension)?;
        Ok((
            SpeakerEmbedding::new(values, self.model_info(), sample_rate)?,
            input_diagnostics,
        ))
    }

    #[cfg(not(feature = "onnx"))]
    fn embed_mono_with_onnx(
        &mut self,
        _mono: &[f32],
        _sample_rate: u32,
    ) -> Result<(SpeakerEmbedding, Vec<String>)> {
        Err(unsupported_runtime(
            "ONNX speaker embedding requires the `onnx` feature",
        ))
    }
}

pub(crate) fn resolve_onnx_speaker_model_path(
    config: &OnnxSpeakerEmbeddingConfig,
) -> Result<PathBuf> {
    config.validate()?;
    let bundle_path = &config.bundle_path;
    let model_file = config.model_file_name();
    if bundle_path.is_file() {
        if bundle_path.extension().and_then(|value| value.to_str()) == Some("onnx") {
            return Ok(bundle_path.clone());
        }
        return Err(setup_error(format!(
            "ONNX speaker embedding path `{}` is not an .onnx file",
            bundle_path.display()
        )));
    }
    if !bundle_path.exists() {
        return Err(setup_error(format!(
            "ONNX speaker embedding bundle `{}` does not exist",
            bundle_path.display()
        )));
    }
    if !bundle_path.is_dir() {
        return Err(setup_error(format!(
            "ONNX speaker embedding bundle `{}` is not a file or directory",
            bundle_path.display()
        )));
    }

    #[cfg(feature = "model-bundles")]
    {
        let manifest_path = bundle_path.join("manifest.json");
        if manifest_path.is_file() {
            let bundle = model_runtime::ModelBundle::load(&manifest_path).map_err(|error| {
                invalid_request(format!(
                    "failed to parse ONNX speaker embedding bundle manifest `{}`: {error}",
                    manifest_path.display()
                ))
            })?;
            for file in bundle.manifest.files.values() {
                if file.remote_path == model_file
                    || file.remote_path.ends_with(model_file)
                    || file.local_path.ends_with(model_file)
                {
                    if let Some(path) = bundle.file_path(&file.remote_path) {
                        if path.is_file() {
                            return Ok(path);
                        }
                        return Err(setup_error(format!(
                            "ONNX speaker embedding model file `{}` from bundle manifest does not exist",
                            path.display()
                        )));
                    }
                }
            }
            return Err(setup_error(format!(
                "ONNX speaker embedding bundle `{}` is missing model file `{model_file}`",
                bundle_path.display()
            )));
        }
    }

    let model_path = bundle_path.join(model_file);
    if model_path.is_file() {
        Ok(model_path)
    } else {
        Err(setup_error(format!(
            "ONNX speaker embedding model file `{}` does not exist",
            model_path.display()
        )))
    }
}

#[cfg(feature = "onnx")]
#[derive(Debug, Clone)]
pub(crate) struct SelectedOnnxIo {
    pub(crate) name: String,
    pub(crate) index: usize,
    pub(crate) dimensions: Vec<runtime_onnx::OnnxDimension>,
}

#[cfg(feature = "onnx")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OnnxSpeakerInputKind {
    Waveform,
    Feature {
        mel_bins: usize,
        fixed_frames: Option<usize>,
    },
}

#[cfg(feature = "onnx")]
pub(crate) fn select_onnx_speaker_input(
    metadata: &runtime_onnx::OnnxSessionMetadata,
    requested_name: Option<&str>,
) -> Result<SelectedOnnxIo> {
    let (index, input) = select_onnx_io(&metadata.inputs, requested_name, "input")?;
    if input.element_type != Some(runtime_onnx::OnnxTensorElementType::F32) {
        return Err(unsupported_runtime(format!(
            "ONNX speaker embedding input `{}` must be f32",
            input.name
        )));
    }
    if !matches!(input.dimensions.len(), 2 | 3) {
        return Err(unsupported_runtime(format!(
            "ONNX speaker embedding input `{}` must have rank 2 or 3, got rank {}",
            input.name,
            input.dimensions.len()
        )));
    }
    validate_fixed_dimension(&input.dimensions[0], 1, "batch")?;
    let selected = SelectedOnnxIo {
        name: input.name.clone(),
        index,
        dimensions: input.dimensions.clone(),
    };
    let kind = onnx_speaker_input_kind(&selected)?;
    if matches!(kind, OnnxSpeakerInputKind::Waveform) && input.dimensions.len() == 3 {
        validate_fixed_dimension(&input.dimensions[1], 1, "channel")?;
    }
    Ok(SelectedOnnxIo {
        name: input.name.clone(),
        index,
        dimensions: input.dimensions.clone(),
    })
}

#[cfg(feature = "onnx")]
pub(crate) fn select_onnx_speaker_output(
    metadata: &runtime_onnx::OnnxSessionMetadata,
    requested_name: Option<&str>,
) -> Result<SelectedOnnxIo> {
    let (index, output) = select_onnx_io(&metadata.outputs, requested_name, "output")?;
    if output.element_type != Some(runtime_onnx::OnnxTensorElementType::F32) {
        return Err(model_output_mismatch(format!(
            "ONNX speaker embedding output `{}` must be f32",
            output.name
        )));
    }
    if !matches!(output.dimensions.len(), 1 | 2) {
        return Err(model_output_mismatch(format!(
            "ONNX speaker embedding output `{}` must have rank 1 or 2, got rank {}",
            output.name,
            output.dimensions.len()
        )));
    }
    if output.dimensions.len() == 2 {
        validate_output_fixed_dimension(&output.dimensions[0], 1, "batch")?;
    }
    Ok(SelectedOnnxIo {
        name: output.name.clone(),
        index,
        dimensions: output.dimensions.clone(),
    })
}

#[cfg(feature = "onnx")]
fn select_onnx_io<'a>(
    values: &'a [runtime_onnx::OnnxIoInfo],
    requested_name: Option<&str>,
    role: &str,
) -> Result<(usize, &'a runtime_onnx::OnnxIoInfo)> {
    if let Some(name) = requested_name {
        return values
            .iter()
            .enumerate()
            .find(|(_, value)| value.name == name)
            .ok_or_else(|| {
                unsupported_runtime(format!("ONNX speaker embedding {role} `{name}` is missing"))
            });
    }
    if values.len() != 1 {
        return Err(unsupported_runtime(format!(
            "ONNX speaker embedding requires exactly one {role} when no {role}_name is configured, got {}",
            values.len()
        )));
    }
    Ok((0, &values[0]))
}

#[cfg(feature = "onnx")]
fn validate_fixed_dimension(
    dimension: &runtime_onnx::OnnxDimension,
    expected: usize,
    role: &str,
) -> Result<()> {
    if matches!(dimension, runtime_onnx::OnnxDimension::Fixed(value) if *value != expected) {
        return Err(unsupported_runtime(format!(
            "ONNX speaker embedding fixed {role} dimension must be {expected}"
        )));
    }
    Ok(())
}

#[cfg(feature = "onnx")]
fn validate_output_fixed_dimension(
    dimension: &runtime_onnx::OnnxDimension,
    expected: usize,
    role: &str,
) -> Result<()> {
    if matches!(dimension, runtime_onnx::OnnxDimension::Fixed(value) if *value != expected) {
        return Err(model_output_mismatch(format!(
            "ONNX speaker embedding fixed output {role} dimension must be {expected}"
        )));
    }
    Ok(())
}

#[cfg(feature = "onnx")]
pub(crate) fn format_onnx_dimensions(dimensions: &[runtime_onnx::OnnxDimension]) -> String {
    let values = dimensions
        .iter()
        .map(|dimension| match dimension {
            runtime_onnx::OnnxDimension::Fixed(value) => value.to_string(),
            runtime_onnx::OnnxDimension::Symbolic(value) => value.clone(),
            runtime_onnx::OnnxDimension::Unknown => "unknown".to_string(),
        })
        .collect::<Vec<_>>()
        .join(",");
    format!("[{values}]")
}

#[cfg(feature = "onnx")]
pub(crate) fn onnx_speaker_input_kind(input: &SelectedOnnxIo) -> Result<OnnxSpeakerInputKind> {
    match input.dimensions.as_slice() {
        [_, _] => Ok(OnnxSpeakerInputKind::Waveform),
        [_, runtime_onnx::OnnxDimension::Fixed(1), _] => {
            Ok(OnnxSpeakerInputKind::Waveform)
        }
        [_, frames, bins] => match bins {
            runtime_onnx::OnnxDimension::Fixed(mel_bins) if *mel_bins > 1 && *mel_bins <= 512 => {
                let fixed_frames = match frames {
                    runtime_onnx::OnnxDimension::Fixed(value) => {
                        if *value == 0 {
                            return Err(unsupported_runtime(
                                "ONNX speaker embedding fixed feature frame dimension must be positive",
                            ));
                        }
                        Some(*value)
                    }
                    runtime_onnx::OnnxDimension::Symbolic(_)
                    | runtime_onnx::OnnxDimension::Unknown => None,
                };
                Ok(OnnxSpeakerInputKind::Feature {
                    mel_bins: *mel_bins,
                    fixed_frames,
                })
            }
            _ => Err(unsupported_runtime(format!(
                "ONNX speaker embedding input `{}` rank 3 dimensions {} must be waveform [batch,1,samples] or feature [batch,frames,mel_bins]",
                input.name,
                format_onnx_dimensions(&input.dimensions)
            ))),
        },
        _ => Err(unsupported_runtime(format!(
            "ONNX speaker embedding input `{}` must have rank 2 or 3",
            input.name
        ))),
    }
}

#[cfg(feature = "onnx")]
fn onnx_speaker_input_tensor(
    input: &SelectedOnnxIo,
    mono: &[f32],
    sample_rate: u32,
) -> Result<(Vec<usize>, Vec<f32>, Vec<String>)> {
    match onnx_speaker_input_kind(input)? {
        OnnxSpeakerInputKind::Waveform => onnx_speaker_waveform_input_tensor(input, mono),
        OnnxSpeakerInputKind::Feature {
            mel_bins,
            fixed_frames,
        } => onnx_speaker_feature_input_tensor(mono, sample_rate, mel_bins, fixed_frames),
    }
}

#[cfg(feature = "onnx")]
fn onnx_speaker_waveform_input_tensor(
    input: &SelectedOnnxIo,
    mono: &[f32],
) -> Result<(Vec<usize>, Vec<f32>, Vec<String>)> {
    let sample_dimension = input.dimensions.last().ok_or_else(|| {
        unsupported_runtime("ONNX speaker embedding input is missing sample dimension")
    })?;
    let samples = match sample_dimension {
        runtime_onnx::OnnxDimension::Fixed(value) => *value,
        runtime_onnx::OnnxDimension::Symbolic(_) | runtime_onnx::OnnxDimension::Unknown => {
            mono.len()
        }
    };
    let mut values = vec![0.0; samples];
    let copy_len = mono.len().min(samples);
    values[..copy_len].copy_from_slice(&mono[..copy_len]);
    let shape = if input.dimensions.len() == 2 {
        vec![1, samples]
    } else {
        vec![1, 1, samples]
    };
    Ok((
        shape,
        values,
        vec!["speakerEmbeddingInputKind=waveform".to_string()],
    ))
}

#[cfg(feature = "onnx")]
fn onnx_speaker_feature_input_tensor(
    mono: &[f32],
    sample_rate: u32,
    mel_bins: usize,
    fixed_frames: Option<usize>,
) -> Result<(Vec<usize>, Vec<f32>, Vec<String>)> {
    let (frame_count, values) = speaker_logmel_features(mono, sample_rate, mel_bins, fixed_frames)?;
    Ok((
        vec![1, frame_count, mel_bins],
        values,
        vec![
            "speakerEmbeddingInputKind=feature".to_string(),
            "speakerFeatureExtractor=fbank-logmel-cpu".to_string(),
            format!("speakerFeatureSampleRate={SPEAKER_FEATURE_SAMPLE_RATE}"),
            format!("speakerFeatureFrameLengthSamples={SPEAKER_FEATURE_FRAME_LENGTH}"),
            format!("speakerFeatureHopSamples={SPEAKER_FEATURE_HOP}"),
            format!("speakerFeatureFftSize={SPEAKER_FEATURE_FFT_SIZE}"),
            format!("speakerFeatureBins={mel_bins}"),
            format!("speakerFeatureFrameCount={frame_count}"),
            "speakerFeatureCmvn=mean".to_string(),
        ],
    ))
}

#[cfg(feature = "onnx")]
fn onnx_speaker_embedding_values(
    tensor: &runtime_onnx::OnnxF32Tensor,
    embedding_dimension: usize,
) -> Result<Vec<f32>> {
    match tensor.shape.as_slice() {
        [dim] if *dim == embedding_dimension => Ok(tensor.values.clone()),
        [1, dim] if *dim == embedding_dimension => Ok(tensor.values.clone()),
        shape => Err(model_output_mismatch(format!(
            "ONNX speaker embedding output shape {shape:?} does not match expected embedding dimension {embedding_dimension}"
        ))),
    }
}

#[cfg(feature = "onnx")]
pub(crate) fn map_onnx_session_error(error: runtime_onnx::OnnxRuntimeError) -> DetectError {
    match error {
        runtime_onnx::OnnxRuntimeError::Unavailable => {
            unsupported_runtime("ONNX speaker embedding runtime is unavailable")
        }
        runtime_onnx::OnnxRuntimeError::InvalidArgument(message)
            if message.contains("does not exist") =>
        {
            setup_error(message)
        }
        runtime_onnx::OnnxRuntimeError::InvalidArgument(message) => invalid_request(message),
        runtime_onnx::OnnxRuntimeError::Io(error) => setup_error(error.to_string()),
        other => unsupported_runtime(other.to_string()),
    }
}

#[cfg(feature = "onnx")]
pub(crate) fn map_onnx_runtime_error(error: runtime_onnx::OnnxRuntimeError) -> DetectError {
    match error {
        runtime_onnx::OnnxRuntimeError::Unavailable => {
            unsupported_runtime("ONNX speaker embedding runtime is unavailable")
        }
        runtime_onnx::OnnxRuntimeError::InvalidArgument(message) => invalid_request(message),
        runtime_onnx::OnnxRuntimeError::InvalidTensorShape(message)
        | runtime_onnx::OnnxRuntimeError::UnsupportedTensorType(message)
        | runtime_onnx::OnnxRuntimeError::Source(message) => model_output_mismatch(message),
        runtime_onnx::OnnxRuntimeError::Io(error) => setup_error(error.to_string()),
        error @ (runtime_onnx::OnnxRuntimeError::RuntimeUnavailable { .. }
        | runtime_onnx::OnnxRuntimeError::RuntimeTooOld { .. }) => {
            unsupported_runtime(error.to_string())
        }
    }
}
