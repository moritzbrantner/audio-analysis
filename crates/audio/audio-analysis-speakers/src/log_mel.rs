//! Log-mel features for ONNX speaker models with feature input.

use audio_contracts::Result;
use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;

use crate::errors::{invalid_request, unsupported_runtime};

pub(crate) const SPEAKER_FEATURE_SAMPLE_RATE: u32 = 16_000;
pub(crate) const SPEAKER_FEATURE_FRAME_LENGTH: usize = 400;
pub(crate) const SPEAKER_FEATURE_HOP: usize = 160;
pub(crate) const SPEAKER_FEATURE_FFT_SIZE: usize = 512;
const SPEAKER_FEATURE_PREEMPHASIS: f32 = 0.97;
const SPEAKER_FEATURE_LOWER_HZ: f32 = 20.0;
const SPEAKER_FEATURE_LOG_FLOOR: f32 = 1.0e-10;

pub(crate) fn speaker_logmel_features(
    mono: &[f32],
    sample_rate: u32,
    mel_bins: usize,
    fixed_frames: Option<usize>,
) -> Result<(usize, Vec<f32>)> {
    if sample_rate != SPEAKER_FEATURE_SAMPLE_RATE {
        return Err(invalid_request(format!(
            "ONNX feature speaker embedding requires {SPEAKER_FEATURE_SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
        )));
    }
    if mel_bins == 0 {
        return Err(unsupported_runtime(
            "ONNX feature speaker embedding mel bin count must be positive",
        ));
    }
    let mut frames = logmel_frames(mono, mel_bins)?;
    let target_frames = fixed_frames.unwrap_or(frames.len()).max(1);
    if frames.len() > target_frames {
        frames.truncate(target_frames);
    }
    mean_normalize_frames(&mut frames, mel_bins);
    while frames.len() < target_frames {
        frames.push(vec![0.0; mel_bins]);
    }
    let values = frames.into_iter().flatten().collect::<Vec<_>>();
    Ok((target_frames, values))
}

fn logmel_frames(mono: &[f32], mel_bins: usize) -> Result<Vec<Vec<f32>>> {
    let filters = mel_filterbank(
        mel_bins,
        SPEAKER_FEATURE_FFT_SIZE,
        SPEAKER_FEATURE_SAMPLE_RATE,
        SPEAKER_FEATURE_LOWER_HZ,
        SPEAKER_FEATURE_SAMPLE_RATE as f32 / 2.0,
    );
    let window = hamming_window(SPEAKER_FEATURE_FRAME_LENGTH);
    let frame_starts = if mono.len() <= SPEAKER_FEATURE_FRAME_LENGTH {
        vec![0]
    } else {
        (0..=(mono.len() - SPEAKER_FEATURE_FRAME_LENGTH))
            .step_by(SPEAKER_FEATURE_HOP)
            .collect::<Vec<_>>()
    };
    let fft = FftPlanner::<f32>::new().plan_fft_forward(SPEAKER_FEATURE_FFT_SIZE);
    let mut spectrum = vec![Complex32::default(); SPEAKER_FEATURE_FFT_SIZE];
    let mut frames = Vec::with_capacity(frame_starts.len().max(1));
    for start in frame_starts {
        spectrum.fill(Complex32::default());
        for index in 0..SPEAKER_FEATURE_FRAME_LENGTH {
            let sample_index = start + index;
            let current = mono.get(sample_index).copied().unwrap_or(0.0);
            let previous = if sample_index == 0 {
                0.0
            } else {
                mono.get(sample_index - 1).copied().unwrap_or(0.0)
            };
            spectrum[index].re = (current - SPEAKER_FEATURE_PREEMPHASIS * previous) * window[index];
        }
        fft.process(&mut spectrum);
        let mut mel = Vec::with_capacity(mel_bins);
        for filter in &filters {
            let energy = filter
                .iter()
                .zip(&spectrum)
                .map(|(weight, bin)| bin.norm_sqr() * weight)
                .sum::<f32>()
                .max(SPEAKER_FEATURE_LOG_FLOOR);
            mel.push(energy.ln());
        }
        frames.push(mel);
    }
    if frames.is_empty() {
        frames.push(vec![SPEAKER_FEATURE_LOG_FLOOR.ln(); mel_bins]);
    }
    Ok(frames)
}

fn hamming_window(length: usize) -> Vec<f32> {
    if length <= 1 {
        return vec![1.0; length];
    }
    (0..length)
        .map(|index| {
            0.54 - 0.46 * ((2.0 * std::f32::consts::PI * index as f32) / (length - 1) as f32).cos()
        })
        .collect()
}

fn mel_filterbank(
    mel_bins: usize,
    fft_size: usize,
    sample_rate: u32,
    lower_hz: f32,
    upper_hz: f32,
) -> Vec<Vec<f32>> {
    let lower_mel = hz_to_mel(lower_hz);
    let upper_mel = hz_to_mel(upper_hz);
    let mel_points = (0..(mel_bins + 2))
        .map(|index| lower_mel + (upper_mel - lower_mel) * index as f32 / (mel_bins + 1) as f32)
        .map(mel_to_hz)
        .collect::<Vec<_>>();
    let fft_bins = mel_points
        .iter()
        .map(|hz| {
            (((fft_size + 1) as f32 * hz / sample_rate as f32).floor() as usize).min(fft_size / 2)
        })
        .collect::<Vec<_>>();
    let mut filters = vec![vec![0.0_f32; fft_size / 2 + 1]; mel_bins];
    for mel in 0..mel_bins {
        let left = fft_bins[mel];
        let center = fft_bins[mel + 1].max(left + 1);
        let right = fft_bins[mel + 2].max(center + 1);
        for bin in left..center.min(filters[mel].len()) {
            filters[mel][bin] = (bin - left) as f32 / (center - left) as f32;
        }
        for bin in center..right.min(filters[mel].len()) {
            filters[mel][bin] = (right - bin) as f32 / (right - center) as f32;
        }
    }
    filters
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
}

fn mean_normalize_frames(frames: &mut [Vec<f32>], mel_bins: usize) {
    if frames.is_empty() {
        return;
    }
    let mut means = vec![0.0_f32; mel_bins];
    for frame in frames.iter() {
        for (index, value) in frame.iter().enumerate().take(mel_bins) {
            means[index] += *value;
        }
    }
    for mean in &mut means {
        *mean /= frames.len() as f32;
    }
    for frame in frames {
        for (index, value) in frame.iter_mut().enumerate().take(mel_bins) {
            *value -= means[index];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logmel_frames_match_a_double_precision_dft() {
        let mono = (0..720)
            .map(|index| {
                let phase = index as f32;
                0.3 * (phase * 0.1).sin() + 0.02 * (phase * 1.7).sin() + 0.001 * (phase * 2.9).cos()
            })
            .collect::<Vec<_>>();
        let window = hamming_window(SPEAKER_FEATURE_FRAME_LENGTH);
        let filters = mel_filterbank(80, SPEAKER_FEATURE_FFT_SIZE, 16_000, 20.0, 8_000.0);
        let frames = logmel_frames(&mono, 80).unwrap();
        assert_eq!(frames.len(), 3);

        for (frame_index, frame) in frames.iter().enumerate() {
            let start = frame_index * SPEAKER_FEATURE_HOP;
            let power = (0..=SPEAKER_FEATURE_FFT_SIZE / 2)
                .map(|bin| {
                    let (mut real, mut imag) = (0.0_f64, 0.0_f64);
                    for (index, weight) in window.iter().enumerate() {
                        let position = start + index;
                        let previous = position.checked_sub(1).map_or(0.0, |index| mono[index]);
                        let sample = (mono[position] - 0.97 * previous) * weight;
                        let angle = -std::f64::consts::TAU * (bin * index) as f64
                            / SPEAKER_FEATURE_FFT_SIZE as f64;
                        real += f64::from(sample) * angle.cos();
                        imag += f64::from(sample) * angle.sin();
                    }
                    real * real + imag * imag
                })
                .collect::<Vec<_>>();
            for (mel, filter) in filters.iter().enumerate() {
                let energy = filter
                    .iter()
                    .zip(&power)
                    .map(|(weight, power)| f64::from(*weight) * power)
                    .sum::<f64>();
                let expected = energy.max(f64::from(SPEAKER_FEATURE_LOG_FLOOR)).ln();
                let error = (f64::from(frame[mel]) - expected).abs();
                assert!(error < 1.0e-4, "frame {frame_index}, mel {mel}: {error}");
            }
        }
    }
}
