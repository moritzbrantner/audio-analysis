//! The frame transform trait and the chain that runs transforms in order.

use audio_analysis_core::{normalized_samples, ChannelMix};
use audio_contracts::{AudioBuffer, AudioFrame, DetectError, OwnedAudioFrame, Result};

use crate::filters::{
    BiquadFilter, BiquadSpec, DcBlock, Gain, HardClip, Mono, NoiseGate, NoiseGateSpec,
};

/// Trait for audio transform implementations.
pub trait AudioTransform {
    /// Returns name.
    fn name(&self) -> &str;
    /// Returns reset.
    fn reset(&mut self);
    /// Returns process frame.
    fn process_frame(&mut self, frame: &AudioFrame<'_>) -> Result<Option<OwnedAudioFrame>>;

    /// Returns finish.
    fn finish(&mut self) -> Result<Vec<OwnedAudioFrame>> {
        Ok(Vec::new())
    }
}

#[derive(Default)]
/// Data type for audio processor.
pub struct AudioProcessor {
    transforms: Vec<Box<dyn AudioTransform>>,
    output_channels: Option<u16>,
}

impl AudioProcessor {
    /// Creates a new value.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns transform.
    pub fn transform<T: AudioTransform + 'static>(mut self, transform: T) -> Self {
        self.transforms.push(Box::new(transform));
        self
    }

    /// Returns gain.
    pub fn gain(self, linear: f32) -> Self {
        self.transform(Gain { linear })
    }

    /// Returns gain db.
    pub fn gain_db(self, db: f32) -> Self {
        self.gain(10.0_f32.powf(db / 20.0))
    }

    /// Returns hard clip.
    pub fn hard_clip(self, min: f32, max: f32) -> Self {
        self.transform(HardClip { min, max })
    }

    /// Returns mono.
    pub fn mono(mut self, mix: ChannelMix) -> Self {
        self.output_channels = Some(1);
        self.transform(Mono { mix })
    }

    /// Returns dc block.
    pub fn dc_block(self, coefficient: f32) -> Self {
        self.transform(DcBlock::new(coefficient))
    }

    /// Returns biquad.
    pub fn biquad(self, spec: BiquadSpec) -> Self {
        self.transform(BiquadFilter::new(spec))
    }

    /// Returns noise gate.
    pub fn noise_gate(self, spec: NoiseGateSpec) -> Self {
        self.transform(NoiseGate { spec })
    }

    /// Returns process frame.
    pub fn process_frame(&mut self, frame: OwnedAudioFrame) -> Result<Option<OwnedAudioFrame>> {
        let mut current = Some(frame);
        for transform in &mut self.transforms {
            let Some(frame) = current else {
                return Ok(None);
            };
            let frame_ref = frame.as_frame()?;
            current = transform.process_frame(&frame_ref)?;
        }
        Ok(current)
    }

    /// Returns finish.
    pub fn finish(&mut self) -> Result<Vec<OwnedAudioFrame>> {
        let mut output = Vec::new();
        for transform in &mut self.transforms {
            output.extend(transform.finish()?);
        }
        Ok(output)
    }

    /// Returns reset.
    pub fn reset(&mut self) {
        for transform in &mut self.transforms {
            transform.reset();
        }
    }

    /// Returns output channels.
    pub fn output_channels(&self) -> Option<u16> {
        self.output_channels
    }
}

pub(crate) fn map_samples(
    frame: &AudioFrame<'_>,
    mut map: impl FnMut(f32) -> f32,
) -> Result<OwnedAudioFrame> {
    let samples = normalized_interleaved(frame)?
        .into_iter()
        .map(&mut map)
        .collect();
    owned_like(frame, samples)
}

pub(crate) fn normalized_interleaved(frame: &AudioFrame<'_>) -> Result<Vec<f32>> {
    if frame.channels == 0 {
        return Err(DetectError::InvalidAudioFormat {
            sample_rate: frame.sample_rate,
            channels: frame.channels,
        });
    }
    if !frame.data.len().is_multiple_of(frame.channels as usize) {
        return Err(DetectError::InvalidArgument(format!(
            "audio buffer length {} is not divisible by channel count {}",
            frame.data.len(),
            frame.channels
        )));
    }
    Ok(normalized_samples(frame.data))
}

pub(crate) fn owned_like(frame: &AudioFrame<'_>, samples: Vec<f32>) -> Result<OwnedAudioFrame> {
    OwnedAudioFrame::new(
        frame.timestamp,
        frame.sample_rate,
        frame.channels,
        AudioBuffer::F32(samples),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{frame, samples};

    #[test]
    fn processor_chain_order_is_deterministic() {
        let mut processor = AudioProcessor::new().gain(2.0).hard_clip(-0.75, 0.75);
        let output = processor
            .process_frame(frame(vec![0.5, -0.5], 1))
            .unwrap()
            .unwrap();
        assert_eq!(samples(&output), &[0.75, -0.75]);
    }
}
