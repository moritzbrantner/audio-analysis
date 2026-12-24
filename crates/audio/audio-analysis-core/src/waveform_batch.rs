//! Channel-major waveform batches for model input.

use audio_contracts::{DetectError, Result};
use tensor_data::{F32Tensor, F32TensorView};

use crate::format::AudioFormatSpec;
use crate::samples::normalized_samples;

#[derive(Debug, Clone, PartialEq)]
/// Data type for audio waveform batch view.
pub struct AudioWaveformBatchView<'a> {
    /// Sample rate in hertz.
    pub sample_rate: u32,
    tensor: F32TensorView<'a>,
}

impl<'a> AudioWaveformBatchView<'a> {
    /// Creates a new value.
    pub fn new(sample_rate: u32, tensor: F32TensorView<'a>) -> Result<Self> {
        let batch = Self {
            sample_rate,
            tensor,
        };
        batch.validate()?;
        Ok(batch)
    }

    /// Builds this value from dims.
    pub fn from_dims(
        sample_rate: u32,
        dims: impl Into<Vec<usize>>,
        values: &'a [f32],
    ) -> Result<Self> {
        Self::new(sample_rate, F32TensorView::from_dims(dims, values)?)
    }

    /// Returns tensor.
    pub fn tensor(&self) -> &F32TensorView<'a> {
        &self.tensor
    }

    /// Returns batch size.
    pub fn batch_size(&self) -> usize {
        self.tensor.shape().dimensions()[0]
    }

    /// Returns channel count.
    pub fn channel_count(&self) -> usize {
        self.tensor.shape().dimensions()[1]
    }

    /// Returns time steps.
    pub fn time_steps(&self) -> usize {
        self.tensor.shape().dimensions()[2]
    }

    /// Returns duration seconds.
    pub fn duration_seconds(&self) -> f64 {
        self.time_steps() as f64 / self.sample_rate as f64
    }

    /// Returns waveform.
    pub fn waveform(&self, batch_index: usize, channel_index: usize) -> Result<&'a [f32]> {
        if batch_index >= self.batch_size() || channel_index >= self.channel_count() {
            return Err(DetectError::InvalidArgument(format!(
                "waveform index [{batch_index}, {channel_index}] is out of bounds for [{}, {}]",
                self.batch_size(),
                self.channel_count()
            )));
        }
        let time_steps = self.time_steps();
        let start = batch_index * self.channel_count() * time_steps + channel_index * time_steps;
        Ok(&self.tensor.values()[start..start + time_steps])
    }

    fn validate(&self) -> Result<()> {
        AudioFormatSpec::new(self.sample_rate, 1)?;
        self.tensor.validate()?;
        if self.tensor.shape().rank() != 3 {
            return Err(DetectError::InvalidArgument(
                "audio waveform batches must use rank 3 [B,C,T] tensors".to_string(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for owned audio waveform batch.
pub struct OwnedAudioWaveformBatch {
    /// Sample rate in hertz.
    pub sample_rate: u32,
    tensor: F32Tensor,
}

impl OwnedAudioWaveformBatch {
    /// Creates a new value.
    pub fn new(sample_rate: u32, tensor: F32Tensor) -> Result<Self> {
        let batch = Self {
            sample_rate,
            tensor,
        };
        batch.as_view()?;
        Ok(batch)
    }

    /// Builds this value from audio frames.
    pub fn from_audio_frames(frames: &[audio_contracts::OwnedAudioFrame]) -> Result<Self> {
        if frames.is_empty() {
            return Err(DetectError::InvalidArgument(
                "audio waveform batches must contain at least one frame".to_string(),
            ));
        }
        let first = &frames[0];
        let sample_rate = first.sample_rate;
        let channels = first.channels as usize;
        let time_steps = first.samples_per_channel();
        let mut values = Vec::with_capacity(frames.len() * channels * time_steps);

        for frame in frames {
            if frame.sample_rate != sample_rate
                || frame.channels as usize != channels
                || frame.samples_per_channel() != time_steps
            {
                return Err(DetectError::InvalidArgument(
                    "all audio frames in a batch must share sample rate, channel count, and samples per channel"
                        .to_string(),
                ));
            }
            let normalized = normalized_samples(&frame.data);
            for channel in 0..channels {
                for time_index in 0..time_steps {
                    values.push(normalized[time_index * channels + channel]);
                }
            }
        }

        Self::new(
            sample_rate,
            F32Tensor::from_dims([frames.len(), channels, time_steps], values)?,
        )
    }

    /// Returns tensor.
    pub fn tensor(&self) -> &F32Tensor {
        &self.tensor
    }

    /// Borrows this value as a view.
    pub fn as_view(&self) -> Result<AudioWaveformBatchView<'_>> {
        AudioWaveformBatchView::new(self.sample_rate, self.tensor.as_view())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use audio_contracts::AudioBuffer;

    use crate::test_support::ts;

    #[test]
    fn batches_existing_audio_frames_into_channel_major_waveforms() {
        let first = audio_contracts::OwnedAudioFrame::new(
            ts(),
            48_000,
            1,
            AudioBuffer::F32(vec![0.1, 0.2]),
        )
        .unwrap();
        let second = audio_contracts::OwnedAudioFrame::new(
            ts(),
            48_000,
            1,
            AudioBuffer::F32(vec![0.3, 0.4]),
        )
        .unwrap();

        let batch = OwnedAudioWaveformBatch::from_audio_frames(&[first, second]).unwrap();
        let view = batch.as_view().unwrap();
        assert_eq!(view.batch_size(), 2);
        assert_eq!(view.waveform(1, 0).unwrap(), &[0.3, 0.4]);
    }
}
