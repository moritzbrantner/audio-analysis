//! Spectral audio embeddings.

use std::borrow::Cow;

use audio_analysis_core::spectral::{visit_spectrogram, FourierTransform, Spectrum, StftConfig};
use audio_analysis_core::{
    interleaved_to_mono, peak, rms, zero_pad_to, ChannelMix, FrameSpec, StreamingFrameConfig,
    WindowFunction,
};
use audio_contracts::{AudioFrame, DetectError, Result};

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
/// Data type for audio embedding.
pub struct AudioEmbedding {
    values: Vec<f32>,
}

impl AudioEmbedding {
    /// Creates a new value.
    pub fn new(values: impl Into<Vec<f32>>) -> Result<Self> {
        let mut values = values.into();
        normalize_values(&mut values)?;
        Ok(Self { values })
    }

    /// Returns values.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Returns dimensions.
    pub fn dimensions(&self) -> usize {
        self.values.len()
    }

    /// Returns cosine similarity.
    pub fn cosine_similarity(&self, other: &Self) -> Result<f32> {
        if self.dimensions() != other.dimensions() {
            return Err(DetectError::InvalidArgument(format!(
                "audio embedding dimensions differ: {} != {}",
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
}

/// Trait for audio embedding extractor implementations.
pub trait AudioEmbeddingExtractor {
    /// Returns embed samples.
    fn embed_samples(&self, samples: &[f32], sample_rate: u32) -> Result<AudioEmbedding>;

    /// Returns embed frame.
    fn embed_frame(&self, frame: &AudioFrame<'_>) -> Result<AudioEmbedding> {
        let samples = interleaved_to_mono(frame.data, frame.channels, ChannelMix::Average)?;
        self.embed_samples(&samples, frame.sample_rate)
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for spectral embedding config.
pub struct SpectralEmbeddingConfig {
    /// The FFT size value.
    pub fft_size: usize,
    /// The hop size value.
    pub hop_size: usize,
    /// The bands value.
    pub bands: usize,
    /// The window value.
    pub window: WindowFunction,
}

impl SpectralEmbeddingConfig {
    /// Creates a new value.
    pub fn new(fft_size: usize, hop_size: usize, bands: usize) -> Result<Self> {
        FourierTransform::new(fft_size)?;
        FrameSpec::new(fft_size, hop_size)?;
        if bands == 0 {
            return Err(DetectError::InvalidArgument(
                "audio embedding bands must be greater than zero".to_string(),
            ));
        }
        Ok(Self {
            fft_size,
            hop_size,
            bands,
            window: WindowFunction::Hann,
        })
    }

    /// Returns window.
    pub fn window(mut self, window: WindowFunction) -> Self {
        self.window = window;
        self
    }
}

impl Default for SpectralEmbeddingConfig {
    fn default() -> Self {
        Self {
            fft_size: 1024,
            hop_size: 512,
            bands: 12,
            window: WindowFunction::Hann,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
/// Data type for spectral audio embedder.
pub struct SpectralAudioEmbedder {
    /// The config value.
    pub config: SpectralEmbeddingConfig,
}

impl SpectralAudioEmbedder {
    /// Creates a new value.
    pub fn new(config: SpectralEmbeddingConfig) -> Result<Self> {
        SpectralEmbeddingConfig::new(config.fft_size, config.hop_size, config.bands)?;
        Ok(Self { config })
    }

    /// Returns streaming config.
    pub fn streaming_config(&self, channel_mix: ChannelMix) -> Result<StreamingFrameConfig> {
        Ok(
            StreamingFrameConfig::new(self.config.fft_size, self.config.hop_size)?
                .channel_mix(channel_mix)
                .max_buffered_samples(self.config.fft_size + self.config.hop_size),
        )
    }
}

impl AudioEmbeddingExtractor for SpectralAudioEmbedder {
    fn embed_samples(&self, samples: &[f32], sample_rate: u32) -> Result<AudioEmbedding> {
        if sample_rate == 0 {
            return Err(DetectError::InvalidAudioFormat {
                sample_rate,
                channels: 1,
            });
        }
        if samples.is_empty() {
            return Err(DetectError::InvalidArgument(
                "audio samples must not be empty".to_string(),
            ));
        }
        if samples.iter().any(|sample| !sample.is_finite()) {
            return Err(DetectError::InvalidArgument(
                "audio samples must be finite".to_string(),
            ));
        }

        let fft_size = self.config.fft_size;
        let stft = StftConfig::new(fft_size, self.config.hop_size)?.window(self.config.window);
        let samples = if samples.len() < fft_size {
            Cow::Owned(zero_pad_to(samples.to_vec(), fft_size))
        } else {
            Cow::Borrowed(samples)
        };
        let mut accumulator = EmbeddingAccumulator::new(self.config.bands);
        visit_spectrogram(&samples, sample_rate, &stft, |frame| {
            let window = &samples[frame.start_sample..frame.start_sample + fft_size];
            accumulator.add_frame(window, sample_rate, &frame.spectrum);
        })?;
        AudioEmbedding::new(accumulator.finish())
    }
}

#[derive(Debug, Clone)]
struct EmbeddingAccumulator {
    bands: usize,
    count: usize,
    sum_rms: f32,
    sum_peak: f32,
    sum_zcr: f32,
    sum_centroid: f32,
    sum_bandwidth: f32,
    sum_rolloff: f32,
    sum_flatness: f32,
    sum_dominant: f32,
    band_energy: Vec<f32>,
}

impl EmbeddingAccumulator {
    fn new(bands: usize) -> Self {
        Self {
            bands,
            count: 0,
            sum_rms: 0.0,
            sum_peak: 0.0,
            sum_zcr: 0.0,
            sum_centroid: 0.0,
            sum_bandwidth: 0.0,
            sum_rolloff: 0.0,
            sum_flatness: 0.0,
            sum_dominant: 0.0,
            band_energy: vec![0.0; bands],
        }
    }

    fn add_frame(&mut self, samples: &[f32], sample_rate: u32, spectrum: &Spectrum) {
        let nyquist = sample_rate as f32 * 0.5;
        let features = spectrum.features();
        self.count += 1;
        self.sum_rms += rms(samples);
        self.sum_peak += peak(samples);
        self.sum_zcr += zero_crossing_rate(samples);
        self.sum_centroid += normalize_frequency(features.centroid_hz, nyquist);
        self.sum_bandwidth += normalize_frequency(features.bandwidth_hz, nyquist);
        self.sum_rolloff += normalize_frequency(features.rolloff_hz, nyquist);
        self.sum_flatness += features.flatness.clamp(0.0, 1.0);
        self.sum_dominant += features
            .dominant_frequency_hz
            .map(|frequency| normalize_frequency(frequency, nyquist))
            .unwrap_or(0.0);
        for (band, energy) in band_energies(spectrum, self.bands).into_iter().enumerate() {
            self.band_energy[band] += energy;
        }
    }

    fn finish(mut self) -> Vec<f32> {
        let count = self.count.max(1) as f32;
        for energy in &mut self.band_energy {
            *energy = (*energy / count).ln_1p();
        }
        let mut values = vec![
            self.sum_rms / count,
            self.sum_peak / count,
            self.sum_zcr / count,
            self.sum_centroid / count,
            self.sum_bandwidth / count,
            self.sum_rolloff / count,
            self.sum_flatness / count,
            self.sum_dominant / count,
        ];
        values.extend(self.band_energy);
        values
    }
}

pub(crate) fn normalize_values(values: &mut [f32]) -> Result<()> {
    if values.is_empty() {
        return Err(DetectError::InvalidArgument(
            "audio embedding must not be empty".to_string(),
        ));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(DetectError::InvalidArgument(
            "audio embedding values must be finite".to_string(),
        ));
    }
    let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm <= f32::EPSILON || !norm.is_finite() {
        return Err(DetectError::InvalidArgument(
            "audio embedding norm must be finite and non-zero".to_string(),
        ));
    }
    for value in values {
        *value /= norm;
    }
    Ok(())
}

fn zero_crossing_rate(samples: &[f32]) -> f32 {
    if samples.len() < 2 {
        return 0.0;
    }
    let crossings = samples
        .windows(2)
        .filter(|pair| (pair[0] >= 0.0 && pair[1] < 0.0) || (pair[0] < 0.0 && pair[1] >= 0.0))
        .count();
    crossings as f32 / (samples.len() - 1) as f32
}

fn normalize_frequency(frequency_hz: f32, nyquist: f32) -> f32 {
    if nyquist <= f32::EPSILON {
        0.0
    } else {
        (frequency_hz / nyquist).clamp(0.0, 1.0)
    }
}

fn band_energies(spectrum: &Spectrum, bands: usize) -> Vec<f32> {
    let mut energies = vec![0.0_f32; bands];
    if spectrum.bins.len() <= 1 {
        return energies;
    }
    let max_index = spectrum.bins.len() - 1;
    for bin in spectrum.bins.iter().skip(1) {
        let band = ((bin.index - 1) * bands / max_index).min(bands - 1);
        energies[band] += bin.power;
    }
    energies
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{embedder, sine};

    fn assert_approx_eq(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {actual} to be within {tolerance} of {expected}"
        );
    }

    #[test]
    fn spectral_embedding_config_validates_dimensions() {
        assert!(SpectralEmbeddingConfig::new(0, 256, 8).is_err());
        assert!(SpectralEmbeddingConfig::new(500, 256, 8).is_err());
        assert!(SpectralEmbeddingConfig::new(512, 0, 8).is_err());
        assert!(SpectralEmbeddingConfig::new(512, 256, 0).is_err());
    }

    #[test]
    fn embeds_samples_with_stable_dimensions() {
        let embedding = embedder()
            .embed_samples(&sine(440.0, 8_000, 0.5), 8_000)
            .unwrap();

        assert_eq!(embedding.dimensions(), 16);
        let norm = embedding
            .values()
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        assert_approx_eq(norm, 1.0, 1.0e-5);
        assert!(embedding.values().iter().all(|value| value.is_finite()));
        assert!(embedder().embed_samples(&[], 8_000).is_err());
        assert!(embedder().embed_samples(&[f32::INFINITY], 8_000).is_err());
        assert!(embedder().embed_samples(&[0.0; 512], 0).is_err());
    }
}
