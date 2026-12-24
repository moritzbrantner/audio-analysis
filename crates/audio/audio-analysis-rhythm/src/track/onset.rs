//! Onset evidence and per-frame descriptors from the spectrum.

use audio_analysis_core::spectral::{complex_spectral_difference, visit_spectrogram, StftConfig};
use audio_contracts::Result;

use crate::track::{StructuralDescriptor, TrackRhythmConfig};

#[derive(Debug, Clone)]
pub(super) struct OnsetFeatures {
    pub(super) novelty: Vec<f32>,
    pub(super) low_novelty: Vec<f32>,
    pub(super) low_energy: Vec<f32>,
    pub(super) timestamps: Vec<f64>,
    pub(super) structural_descriptors: Vec<StructuralDescriptor>,
}

pub(super) fn spectral_onset_features(
    samples: &[f32],
    sample_rate: u32,
    config: TrackRhythmConfig,
) -> Result<OnsetFeatures> {
    let stft = StftConfig::new(config.fft_size, config.hop_size)?.pad_final_frame(true);
    let frame_count = stft.frame_starts(samples.len())?.len();
    let mut flux_novelty = Vec::with_capacity(frame_count);
    let mut low_energy = Vec::with_capacity(frame_count);
    let mut mid_energy = Vec::with_capacity(frame_count);
    let mut high_energy = Vec::with_capacity(frame_count);
    let mut chroma = Vec::with_capacity(frame_count);
    let mut timestamps = Vec::with_capacity(frame_count);
    let mut previous_log = vec![0.0_f32; config.fft_size / 2 + 1];

    visit_spectrogram(samples, sample_rate, &stft, |frame| {
        let mut flux = 0.0_f32;
        let mut low = 0.0_f32;
        let mut mid = 0.0_f32;
        let mut high = 0.0_f32;
        let mut frame_chroma = [0.0_f32; 12];
        for bin in &frame.spectrum.bins {
            if bin.index != 0 {
                let current = (1.0 + 64.0 * bin.magnitude).ln();
                if !flux_novelty.is_empty() {
                    flux += (current - previous_log[bin.index]).max(0.0)
                        * frequency_weight(bin.frequency_hz);
                }
                previous_log[bin.index] = current;
            }
            if (30.0..=220.0).contains(&bin.frequency_hz) {
                low += bin.power;
            } else if (220.0..=2_500.0).contains(&bin.frequency_hz) {
                mid += bin.power;
            } else if (2_500.0..=8_000.0).contains(&bin.frequency_hz) {
                high += bin.power;
            }
            if (55.0..=3_500.0).contains(&bin.frequency_hz) && bin.magnitude > 0.0 {
                let midi = 69.0 + 12.0 * (bin.frequency_hz / 440.0).log2();
                let class = (midi.round() as i32).rem_euclid(12) as usize;
                frame_chroma[class] += bin.magnitude.sqrt();
            }
        }
        normalize_chroma(&mut frame_chroma);
        low_energy.push(low.sqrt());
        mid_energy.push(mid.sqrt());
        high_energy.push(high.sqrt());
        chroma.push(frame_chroma);
        timestamps.push(frame.start_seconds + config.fft_size as f64 / (2.0 * sample_rate as f64));
        flux_novelty.push(flux);
    })?;

    let mut complex_novelty =
        complex_spectral_difference(samples, sample_rate, config.fft_size, config.hop_size)?;
    complex_novelty.resize(timestamps.len(), 0.0);

    let mut low_rise = vec![0.0_f32; low_energy.len()];
    for index in 1..low_energy.len() {
        low_rise[index] = (low_energy[index] - low_energy[index - 1]).max(0.0);
    }

    adaptive_whiten(&mut flux_novelty, 16);
    adaptive_whiten(&mut complex_novelty, 16);
    adaptive_whiten(&mut low_rise, 16);
    normalize_nonnegative(&mut flux_novelty);
    normalize_nonnegative(&mut complex_novelty);
    normalize_nonnegative(&mut low_rise);

    let mut novelty = flux_novelty
        .iter()
        .zip(complex_novelty.iter())
        .zip(low_rise.iter())
        .map(|((flux, complex), low)| 0.45 * flux + 0.40 * complex + 0.15 * low)
        .collect::<Vec<_>>();
    adaptive_whiten(&mut novelty, 12);
    normalize_nonnegative(&mut novelty);
    normalize_nonnegative(&mut low_energy);
    normalize_nonnegative(&mut mid_energy);
    normalize_nonnegative(&mut high_energy);

    let structural_descriptors = timestamps
        .iter()
        .enumerate()
        .map(|(index, timestamp)| StructuralDescriptor {
            timestamp_seconds: *timestamp,
            onset_novelty: novelty[index],
            low_energy: low_energy[index],
            mid_energy: mid_energy[index],
            high_energy: high_energy[index],
            chroma: chroma[index],
        })
        .collect();

    Ok(OnsetFeatures {
        novelty,
        low_novelty: low_rise,
        low_energy,
        timestamps,
        structural_descriptors,
    })
}

fn frequency_weight(frequency_hz: f32) -> f32 {
    if frequency_hz <= 220.0 {
        1.5
    } else if frequency_hz <= 2_000.0 {
        1.0
    } else {
        0.55
    }
}

fn normalize_chroma(chroma: &mut [f32; 12]) {
    let sum = chroma.iter().sum::<f32>();
    if sum > f32::EPSILON {
        for value in chroma {
            *value = (*value / sum).max(0.0);
        }
    }
}

fn adaptive_whiten(values: &mut [f32], radius: usize) {
    if values.is_empty() {
        return;
    }
    let original = values.to_vec();
    for (index, value) in values.iter_mut().enumerate() {
        let start = index.saturating_sub(radius);
        let end = (index + radius + 1).min(original.len());
        let mean = original[start..end].iter().sum::<f32>() / (end - start) as f32;
        *value = (original[index] - mean).max(0.0);
    }
}

fn normalize_nonnegative(values: &mut [f32]) {
    let max = values.iter().copied().fold(0.0_f32, f32::max);
    if max > f32::EPSILON {
        for value in values {
            *value = (*value / max).clamp(0.0, 1.0);
        }
    }
}

pub(super) fn mean_at_frames(values: &[f32], frames: &[usize]) -> f32 {
    if frames.is_empty() {
        return 0.0;
    }
    let present = frames
        .iter()
        .filter_map(|frame| values.get(*frame).copied())
        .collect::<Vec<_>>();
    if present.is_empty() {
        0.0
    } else {
        present.iter().sum::<f32>() / present.len() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_difference_responds_to_phase_discontinuity() {
        let sample_rate = 8_000;
        let frequency = 440.0_f32;
        let mut samples = (0..sample_rate)
            .map(|index| {
                (std::f32::consts::TAU * frequency * index as f32 / sample_rate as f32).sin()
            })
            .collect::<Vec<_>>();
        for (index, sample) in samples
            .iter_mut()
            .enumerate()
            .skip(sample_rate as usize / 2)
        {
            *sample = (std::f32::consts::TAU * frequency * index as f32 / sample_rate as f32
                + std::f32::consts::FRAC_PI_2)
                .sin();
        }
        let novelty = complex_spectral_difference(&samples, sample_rate, 512, 128)
            .expect("complex spectral difference");
        assert!(novelty.iter().copied().fold(0.0_f32, f32::max) > 0.1);
    }
}
