//! Conversion of interleaved buffers to normalized and mono samples.

use audio_contracts::{AudioBuffer, AudioFrame, DetectError, Result, Timestamp};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Variants describing channel mix.
pub enum ChannelMix {
    /// The average variant.
    Average,
    /// The first variant.
    First,
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for mono samples.
pub struct MonoSamples {
    /// Timestamp associated with this value.
    pub timestamp: Timestamp,
    /// Sample rate in hertz.
    pub sample_rate: u32,
    /// The samples value.
    pub samples: Vec<f32>,
}

impl MonoSamples {
    /// Returns duration seconds.
    pub fn duration_seconds(&self) -> f64 {
        if self.sample_rate == 0 {
            return 0.0;
        }
        self.samples.len() as f64 / self.sample_rate as f64
    }
}

/// Returns mono samples.
pub fn mono_samples(frame: &AudioFrame<'_>) -> Result<MonoSamples> {
    mono_samples_with_mix(frame, ChannelMix::Average)
}

/// Returns mono samples with mix.
pub fn mono_samples_with_mix(frame: &AudioFrame<'_>, mix: ChannelMix) -> Result<MonoSamples> {
    let samples = interleaved_to_mono(frame.data, frame.channels, mix)?;
    Ok(MonoSamples {
        timestamp: frame.timestamp,
        sample_rate: frame.sample_rate,
        samples,
    })
}

/// Returns interleaved to mono.
pub fn interleaved_to_mono(
    buffer: &AudioBuffer,
    channels: u16,
    mix: ChannelMix,
) -> Result<Vec<f32>> {
    if channels == 0 {
        return Err(DetectError::InvalidAudioFormat {
            sample_rate: 1,
            channels,
        });
    }
    let channels = channels as usize;
    if !buffer.len().is_multiple_of(channels) {
        return Err(DetectError::InvalidArgument(format!(
            "audio buffer length {} is not divisible by channel count {channels}",
            buffer.len()
        )));
    }
    let normalized = normalized_samples(buffer);
    Ok(match mix {
        ChannelMix::First => normalized
            .chunks_exact(channels)
            .map(|frame| frame[0])
            .collect(),
        ChannelMix::Average => normalized
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect(),
    })
}

/// Returns normalized samples.
pub fn normalized_samples(buffer: &AudioBuffer) -> Vec<f32> {
    match buffer {
        AudioBuffer::U8(values) => values
            .iter()
            .map(|value| (*value as f32 - 128.0) / 128.0)
            .collect(),
        AudioBuffer::I16(values) => values
            .iter()
            .map(|value| *value as f32 / i16::MAX as f32)
            .collect(),
        AudioBuffer::I32(values) => values
            .iter()
            .map(|value| *value as f32 / i32::MAX as f32)
            .collect(),
        AudioBuffer::F32(values) => values.clone(),
    }
}

/// Returns zero pad to.
pub fn zero_pad_to(mut samples: Vec<f32>, target_len: usize) -> Vec<f32> {
    samples.resize(target_len, 0.0);
    samples
}

pub(crate) fn validate_samples(samples: &[f32]) -> Result<()> {
    for sample in samples {
        if !sample.is_finite() {
            return Err(DetectError::InvalidArgument(
                "audio samples must contain only finite values".to_string(),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    use crate::test_support::ts;

    fn assert_approx_slice(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len(), "slice lengths differ");
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (*actual - *expected).abs() <= tolerance,
                "index {index}: expected {actual} to be within {tolerance} of {expected}"
            );
        }
    }

    #[test]
    fn mixes_interleaved_stereo_to_mono() {
        let buffer = AudioBuffer::F32(vec![1.0, -1.0, 0.5, 0.25]);
        let mono = interleaved_to_mono(&buffer, 2, ChannelMix::Average).unwrap();
        assert_eq!(mono, vec![0.0, 0.375]);
    }

    #[test]
    fn normalizes_all_supported_sample_formats() {
        assert_approx_slice(
            &normalized_samples(&AudioBuffer::U8(vec![0, 128, 255])),
            &[-1.0, 0.0, 127.0 / 128.0],
            1.0e-6,
        );
        assert_approx_slice(
            &normalized_samples(&AudioBuffer::I16(vec![i16::MIN, 0, i16::MAX])),
            &[i16::MIN as f32 / i16::MAX as f32, 0.0, 1.0],
            1.0e-6,
        );
        assert_approx_slice(
            &normalized_samples(&AudioBuffer::I32(vec![i32::MIN, 0, i32::MAX])),
            &[i32::MIN as f32 / i32::MAX as f32, 0.0, 1.0],
            1.0e-6,
        );
        assert_eq!(
            normalized_samples(&AudioBuffer::F32(vec![-0.25, 0.0, 0.5])),
            vec![-0.25, 0.0, 0.5]
        );
    }

    #[test]
    fn first_channel_mix_uses_first_interleaved_sample() {
        let buffer = AudioBuffer::F32(vec![1.0, -1.0, 0.5, 0.25]);
        let mono = interleaved_to_mono(&buffer, 2, ChannelMix::First).unwrap();
        assert_eq!(mono, vec![1.0, 0.5]);
    }

    #[test]
    fn mono_mix_rejects_invalid_channel_layouts() {
        assert!(interleaved_to_mono(&AudioBuffer::F32(vec![1.0]), 0, ChannelMix::Average).is_err());
        assert!(interleaved_to_mono(
            &AudioBuffer::F32(vec![1.0, 2.0, 3.0]),
            2,
            ChannelMix::Average
        )
        .is_err());
    }

    #[test]
    fn audio_frame_to_mono_preserves_timing() {
        let buffer = AudioBuffer::I16(vec![0, i16::MAX]);
        let frame = AudioFrame::new(ts(), 48_000, 1, &buffer).unwrap();
        let mono = mono_samples(&frame).unwrap();
        assert_eq!(mono.timestamp, ts());
        assert_eq!(mono.sample_rate, 48_000);
        assert_eq!(mono.samples, vec![0.0, 1.0]);
    }

    proptest! {
        #[test]
        fn generated_interleaved_mono_length_matches_samples_per_channel(
            channels in 1_u16..=8,
            frames in 0_usize..64,
            samples in proptest::collection::vec(-1.0_f32..1.0, 0..512),
        ) {
            let channels = channels as usize;
            let len = frames * channels;
            let mut values = samples;
            values.resize(len, 0.0);
            let mono = interleaved_to_mono(&AudioBuffer::F32(values), channels as u16, ChannelMix::Average).unwrap();
            prop_assert_eq!(mono.len(), frames);
        }
    }
}
