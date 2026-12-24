//! Speaker embeddings, the extractor traits and the spectral extractor.

use audio_analysis_recognition::{
    AudioEmbeddingExtractor, AudioRuntime, SpectralAudioEmbedder, SpectralEmbeddingConfig,
};
use audio_contracts::{DetectError, Result};

use crate::audio::SpeakerAudio;
use crate::library::validate_model_compatible;

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
/// Speaker embedding model metadata.
pub struct SpeakerEmbeddingModel {
    /// Model family or implementation class.
    pub family: SpeakerEmbeddingModelFamily,
    /// Stable model name.
    pub name: String,
    /// Stable model version.
    pub version: String,
    /// Embedding dimensionality.
    pub dimensions: usize,
}

impl SpeakerEmbeddingModel {
    /// Creates a new value.
    pub fn new(
        family: SpeakerEmbeddingModelFamily,
        name: impl Into<String>,
        version: impl Into<String>,
        dimensions: usize,
    ) -> Result<Self> {
        let model = Self {
            family,
            name: name.into(),
            version: version.into(),
            dimensions,
        };
        model.validate()?;
        Ok(model)
    }

    /// Returns a model descriptor for the deterministic spectral baseline.
    pub fn spectral_baseline(dimensions: usize) -> Result<Self> {
        Self::new(
            SpeakerEmbeddingModelFamily::SpectralBaseline,
            "spectral-speaker-baseline",
            "1",
            dimensions,
        )
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(DetectError::InvalidArgument(
                "speaker embedding model name must not be empty".to_string(),
            ));
        }
        if self.version.trim().is_empty() {
            return Err(DetectError::InvalidArgument(
                "speaker embedding model version must not be empty".to_string(),
            ));
        }
        if self.dimensions == 0 {
            return Err(DetectError::InvalidArgument(
                "speaker embedding model dimensions must be greater than zero".to_string(),
            ));
        }
        if let SpeakerEmbeddingModelFamily::Custom(value) = &self.family {
            if value.trim().is_empty() {
                return Err(DetectError::InvalidArgument(
                    "custom speaker embedding model family must not be empty".to_string(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
/// Known speaker embedding model families.
pub enum SpeakerEmbeddingModelFamily {
    /// Deterministic spectral baseline for tests and prototypes.
    SpectralBaseline,
    /// ECAPA-TDNN speaker embeddings.
    EcapaTdnn,
    /// x-vector speaker embeddings.
    XVector,
    /// pyannote-style speaker embeddings.
    Pyannote,
    /// SpeechBrain-compatible speaker verification embeddings.
    SpeechBrain,
    /// User-provided model family.
    Custom(String),
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
/// Speaker embedding values with model identity and source sample rate.
pub struct SpeakerEmbedding {
    pub(crate) values: Vec<f32>,
    model: SpeakerEmbeddingModel,
    pub(crate) sample_rate: u32,
}

impl SpeakerEmbedding {
    /// Creates a new value.
    pub fn new(
        values: impl Into<Vec<f32>>,
        model: SpeakerEmbeddingModel,
        sample_rate: u32,
    ) -> Result<Self> {
        model.validate()?;
        let mut values = values.into();
        normalize_values(&mut values)?;
        let embedding = Self {
            values,
            model,
            sample_rate,
        };
        embedding.validate_stored()?;
        Ok(embedding)
    }

    /// Returns values.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Returns model metadata.
    pub fn model(&self) -> &SpeakerEmbeddingModel {
        &self.model
    }

    /// Returns source sample rate.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Returns dimensions.
    pub fn dimensions(&self) -> usize {
        self.values.len()
    }

    /// Returns cosine similarity.
    pub fn cosine_similarity(&self, other: &Self) -> Result<f32> {
        self.validate_stored()?;
        other.validate_stored()?;
        validate_model_compatible(&self.model, &other.model)?;
        if self.dimensions() != other.dimensions() {
            return Err(DetectError::InvalidArgument(format!(
                "speaker embedding dimensions differ: {} != {}",
                self.dimensions(),
                other.dimensions()
            )));
        }
        Ok(self
            .values
            .iter()
            .zip(other.values.iter())
            .map(|(left, right)| left * right)
            .sum())
    }

    pub(crate) fn validate_stored(&self) -> Result<()> {
        self.model.validate()?;
        if self.values.len() != self.model.dimensions {
            return Err(DetectError::InvalidArgument(format!(
                "speaker embedding dimensions differ from model: {} != {}",
                self.values.len(),
                self.model.dimensions
            )));
        }
        if self.sample_rate == 0 {
            return Err(DetectError::InvalidAudioFormat {
                sample_rate: self.sample_rate,
                channels: 1,
            });
        }
        if self.values.is_empty() {
            return Err(DetectError::InvalidArgument(
                "speaker embedding must not be empty".to_string(),
            ));
        }
        if self.values.iter().any(|value| !value.is_finite()) {
            return Err(DetectError::InvalidArgument(
                "speaker embedding values must be finite".to_string(),
            ));
        }
        let norm = self
            .values
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        if norm <= f32::EPSILON || !norm.is_finite() {
            return Err(DetectError::InvalidArgument(
                "speaker embedding norm must be finite and non-zero".to_string(),
            ));
        }
        if (norm - 1.0).abs() > 1.0e-3 {
            return Err(DetectError::InvalidArgument(
                "stored speaker embedding values must be normalized".to_string(),
            ));
        }
        Ok(())
    }
}

/// Trait for speaker embedding extractor implementations.
pub trait SpeakerEmbeddingExtractor {
    /// Returns model metadata.
    fn model_info(&self) -> SpeakerEmbeddingModel;

    /// Embeds speaker audio.
    fn embed_speaker(&mut self, audio: &SpeakerAudio<'_>) -> Result<SpeakerEmbedding>;
}

/// Request for a model-backed speaker embedding provider.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerEmbeddingRequest<'a> {
    /// Borrowed audio to embed.
    pub audio: SpeakerAudio<'a>,
}

/// Response from a model-backed speaker embedding provider.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerEmbeddingResponse {
    /// Stable provider model identifier.
    pub model_id: String,
    /// Runtime used to produce the embedding.
    pub runtime: AudioRuntime,
    /// Normalized speaker embedding.
    pub embedding: SpeakerEmbedding,
    /// Provider diagnostics.
    pub diagnostics: Vec<String>,
}

/// Trait for speaker embedding providers that can expose runtime diagnostics.
pub trait SpeakerEmbeddingProvider {
    /// Returns provider identifier.
    fn provider_id(&self) -> &str;

    /// Embeds speaker audio and returns runtime metadata.
    fn embed(&mut self, request: SpeakerEmbeddingRequest<'_>) -> Result<SpeakerEmbeddingResponse>;
}

#[derive(Debug, Clone, PartialEq)]
/// Deterministic spectral speaker embedder.
///
/// This is a deterministic baseline useful for tests and prototypes. It is not
/// production-grade speaker verification.
pub struct SpectralSpeakerEmbedder {
    inner: SpectralAudioEmbedder,
    model: SpeakerEmbeddingModel,
}

impl SpectralSpeakerEmbedder {
    /// Creates a new value.
    pub fn new(config: SpectralEmbeddingConfig) -> Result<Self> {
        let inner = SpectralAudioEmbedder::new(config.clone())?;
        let model = SpeakerEmbeddingModel::spectral_baseline(8 + config.bands)?;
        Ok(Self { inner, model })
    }

    /// Returns the inner generic spectral embedder.
    pub fn inner(&self) -> &SpectralAudioEmbedder {
        &self.inner
    }
}

impl Default for SpectralSpeakerEmbedder {
    fn default() -> Self {
        Self::new(SpectralEmbeddingConfig::default()).expect("valid default spectral config")
    }
}

impl SpeakerEmbeddingExtractor for SpectralSpeakerEmbedder {
    fn model_info(&self) -> SpeakerEmbeddingModel {
        self.model.clone()
    }

    fn embed_speaker(&mut self, audio: &SpeakerAudio<'_>) -> Result<SpeakerEmbedding> {
        let samples = audio.to_mono()?;
        let embedding = self.inner.embed_samples(&samples, audio.sample_rate())?;
        SpeakerEmbedding::new(
            embedding.values().to_vec(),
            self.model_info(),
            audio.sample_rate(),
        )
    }
}

fn normalize_values(values: &mut [f32]) -> Result<()> {
    if values.is_empty() {
        return Err(DetectError::InvalidArgument(
            "speaker embedding must not be empty".to_string(),
        ));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(DetectError::InvalidArgument(
            "speaker embedding values must be finite".to_string(),
        ));
    }
    let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm <= f32::EPSILON || !norm.is_finite() {
        return Err(DetectError::InvalidArgument(
            "speaker embedding norm must be finite and non-zero".to_string(),
        ));
    }
    for value in values {
        *value /= norm;
    }
    Ok(())
}
