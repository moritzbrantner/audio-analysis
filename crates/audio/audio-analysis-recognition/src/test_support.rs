//! Fixtures shared by the unit tests.

use crate::embedding::{SpectralAudioEmbedder, SpectralEmbeddingConfig};

pub(crate) fn sine(freq_hz: f32, sample_rate: u32, seconds: f32) -> Vec<f32> {
    let samples = (sample_rate as f32 * seconds) as usize;
    (0..samples)
        .map(|index| {
            let t = index as f32 / sample_rate as f32;
            (2.0 * std::f32::consts::PI * freq_hz * t).sin()
        })
        .collect()
}

pub(crate) fn embedder() -> SpectralAudioEmbedder {
    SpectralAudioEmbedder::new(SpectralEmbeddingConfig::new(512, 256, 8).unwrap()).unwrap()
}
