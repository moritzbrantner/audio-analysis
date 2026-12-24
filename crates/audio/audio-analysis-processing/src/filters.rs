//! Basic frame transforms: gain, clipping, mono, DC block, biquad filters and noise gate.

use audio_analysis_core::{interleaved_to_mono, ChannelMix};
use audio_contracts::{AudioBuffer, AudioFrame, DetectError, OwnedAudioFrame, Result};
use math_signal_core::{
    BiquadCoefficients as DesignedBiquadCoefficients, BiquadDesign as BiquadKind, SampleRate,
};

use crate::transform::{map_samples, normalized_interleaved, owned_like, AudioTransform};

#[derive(Debug, Clone, Copy, PartialEq)]
/// Data type for gain.
pub struct Gain {
    /// The linear value.
    pub linear: f32,
}

impl AudioTransform for Gain {
    fn name(&self) -> &str {
        "audio_gain"
    }

    fn reset(&mut self) {}

    fn process_frame(&mut self, frame: &AudioFrame<'_>) -> Result<Option<OwnedAudioFrame>> {
        if !self.linear.is_finite() {
            return Err(DetectError::InvalidArgument(
                "gain must be finite".to_string(),
            ));
        }
        map_samples(frame, |sample| sample * self.linear).map(Some)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Data type for hard clip.
pub struct HardClip {
    /// The min value.
    pub min: f32,
    /// The max value.
    pub max: f32,
}

impl AudioTransform for HardClip {
    fn name(&self) -> &str {
        "audio_hard_clip"
    }

    fn reset(&mut self) {}

    fn process_frame(&mut self, frame: &AudioFrame<'_>) -> Result<Option<OwnedAudioFrame>> {
        if !self.min.is_finite() || !self.max.is_finite() || self.min > self.max {
            return Err(DetectError::InvalidArgument(
                "clip bounds must be finite and min must be less than or equal to max".to_string(),
            ));
        }
        map_samples(frame, |sample| sample.clamp(self.min, self.max)).map(Some)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Data type for mono.
pub struct Mono {
    /// The mix value.
    pub mix: ChannelMix,
}

impl AudioTransform for Mono {
    fn name(&self) -> &str {
        "audio_mono"
    }

    fn reset(&mut self) {}

    fn process_frame(&mut self, frame: &AudioFrame<'_>) -> Result<Option<OwnedAudioFrame>> {
        let samples = interleaved_to_mono(frame.data, frame.channels, self.mix)?;
        OwnedAudioFrame::new(
            frame.timestamp,
            frame.sample_rate,
            1,
            AudioBuffer::F32(samples),
        )
        .map(Some)
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for dc block.
pub struct DcBlock {
    /// The coefficient value.
    pub coefficient: f32,
    states: Vec<DcBlockState>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct DcBlockState {
    previous_input: f32,
    previous_output: f32,
}

impl DcBlock {
    /// Creates a new value.
    pub fn new(coefficient: f32) -> Self {
        Self {
            coefficient,
            states: Vec::new(),
        }
    }
}

impl AudioTransform for DcBlock {
    fn name(&self) -> &str {
        "audio_dc_block"
    }

    fn reset(&mut self) {
        self.states.clear();
    }

    fn process_frame(&mut self, frame: &AudioFrame<'_>) -> Result<Option<OwnedAudioFrame>> {
        if !self.coefficient.is_finite() || !(0.0..1.0).contains(&self.coefficient) {
            return Err(DetectError::InvalidArgument(
                "dc block coefficient must be finite and in the range [0, 1)".to_string(),
            ));
        }
        let samples = normalized_interleaved(frame)?;
        let channels = frame.channels as usize;
        self.states.resize(channels, DcBlockState::default());
        let mut output = Vec::with_capacity(samples.len());
        for frame_samples in samples.chunks_exact(channels) {
            for (channel, sample) in frame_samples.iter().enumerate() {
                let state = &mut self.states[channel];
                let filtered =
                    *sample - state.previous_input + self.coefficient * state.previous_output;
                state.previous_input = *sample;
                state.previous_output = filtered;
                output.push(filtered);
            }
        }
        owned_like(frame, output).map(Some)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Data type for biquad spec.
pub struct BiquadSpec {
    /// The kind value.
    pub kind: BiquadKind,
    /// The cutoff hz value.
    pub cutoff_hz: f32,
    /// The q value.
    pub q: f32,
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for biquad filter.
pub struct BiquadFilter {
    /// The spec value.
    pub spec: BiquadSpec,
    states: Vec<BiquadState>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct BiquadState {
    z1: f32,
    z2: f32,
}

impl BiquadFilter {
    /// Creates a new value.
    pub fn new(spec: BiquadSpec) -> Self {
        Self {
            spec,
            states: Vec::new(),
        }
    }
}

impl AudioTransform for BiquadFilter {
    fn name(&self) -> &str {
        "audio_biquad"
    }

    fn reset(&mut self) {
        self.states.clear();
    }

    fn process_frame(&mut self, frame: &AudioFrame<'_>) -> Result<Option<OwnedAudioFrame>> {
        let coefficients = coefficients(self.spec, frame.sample_rate)?;
        let samples = normalized_interleaved(frame)?;
        let channels = frame.channels as usize;
        self.states.resize(channels, BiquadState::default());
        let mut output = Vec::with_capacity(samples.len());
        for frame_samples in samples.chunks_exact(channels) {
            for (channel, sample) in frame_samples.iter().enumerate() {
                let state = &mut self.states[channel];
                let filtered = coefficients.b0 * *sample + state.z1;
                state.z1 = coefficients.b1 * *sample - coefficients.a1 * filtered + state.z2;
                state.z2 = coefficients.b2 * *sample - coefficients.a2 * filtered;
                output.push(filtered);
            }
        }
        owned_like(frame, output).map(Some)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Data type for noise gate spec.
pub struct NoiseGateSpec {
    /// The threshold value.
    pub threshold: f32,
    /// The attenuation value.
    pub attenuation: f32,
}

impl Default for NoiseGateSpec {
    fn default() -> Self {
        Self {
            threshold: 0.01,
            attenuation: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Data type for noise gate.
pub struct NoiseGate {
    /// The spec value.
    pub spec: NoiseGateSpec,
}

impl AudioTransform for NoiseGate {
    fn name(&self) -> &str {
        "audio_noise_gate"
    }

    fn reset(&mut self) {}

    fn process_frame(&mut self, frame: &AudioFrame<'_>) -> Result<Option<OwnedAudioFrame>> {
        if !self.spec.threshold.is_finite()
            || self.spec.threshold < 0.0
            || !self.spec.attenuation.is_finite()
            || !(0.0..=1.0).contains(&self.spec.attenuation)
        {
            return Err(DetectError::InvalidArgument(
                "noise gate threshold must be finite and non-negative, and attenuation must be in [0, 1]"
                    .to_string(),
            ));
        }
        map_samples(frame, |sample| {
            if sample.abs() < self.spec.threshold {
                sample * self.spec.attenuation
            } else {
                sample
            }
        })
        .map(Some)
    }
}

fn coefficients(spec: BiquadSpec, sample_rate: u32) -> Result<DesignedBiquadCoefficients> {
    spec.kind
        .design(SampleRate::new(sample_rate)?, spec.cutoff_hz, spec.q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use audio_contracts::{Timebase, Timestamp};
    use math_signal_core::BiquadDesign as BiquadKind;
    use proptest::prelude::*;

    use crate::test_support::{frame, samples, sine};
    use crate::transform::AudioProcessor;

    fn assert_approx_eq(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {actual} to be within {tolerance} of {expected}"
        );
    }

    fn mean_abs(samples: &[f32]) -> f32 {
        samples.iter().map(|sample| sample.abs()).sum::<f32>() / samples.len() as f32
    }

    #[test]
    fn gain_changes_samples_and_preserves_timing() {
        let input = frame(vec![0.25, -0.5], 1);
        let timestamp = input.timestamp;
        let mut processor = AudioProcessor::new().gain(2.0);

        let output = processor.process_frame(input).unwrap().unwrap();

        assert_eq!(output.timestamp, timestamp);
        assert_eq!(samples(&output), &[0.5, -1.0]);
    }

    #[test]
    fn gain_db_matches_linear_gain() {
        let input = frame(vec![0.25, -0.5], 1);
        let mut processor = AudioProcessor::new().gain_db(6.020_600_3);
        let output = processor.process_frame(input).unwrap().unwrap();
        assert_approx_eq(samples(&output)[0], 0.5, 1.0e-5);
        assert_approx_eq(samples(&output)[1], -1.0, 1.0e-5);
    }

    #[test]
    fn clipping_clamps_samples() {
        let mut processor = AudioProcessor::new().hard_clip(-0.5, 0.5);
        let output = processor
            .process_frame(frame(vec![-1.0, -0.25, 0.75], 1))
            .unwrap()
            .unwrap();

        assert_eq!(samples(&output), &[-0.5, -0.25, 0.5]);
    }

    #[test]
    fn invalid_clip_and_noise_gate_configs_error() {
        let mut clip = AudioProcessor::new().hard_clip(1.0, -1.0);
        assert!(clip.process_frame(frame(vec![0.0], 1)).is_err());

        let mut gate = AudioProcessor::new().noise_gate(NoiseGateSpec {
            threshold: -0.1,
            attenuation: 0.0,
        });
        assert!(gate.process_frame(frame(vec![0.0], 1)).is_err());

        let mut gate = AudioProcessor::new().noise_gate(NoiseGateSpec {
            threshold: 0.1,
            attenuation: 1.1,
        });
        assert!(gate.process_frame(frame(vec![0.0], 1)).is_err());
    }

    #[test]
    fn mono_conversion_changes_channel_count() {
        let mut processor = AudioProcessor::new().mono(ChannelMix::Average);
        let timestamp = Timestamp::new(24, Timebase::new(1, 48_000));
        let input = OwnedAudioFrame::new(
            timestamp,
            48_000,
            2,
            AudioBuffer::F32(vec![1.0, -1.0, 0.5, 0.25]),
        )
        .unwrap();
        let output = processor.process_frame(input).unwrap().unwrap();

        assert_eq!(output.channels, 1);
        assert_eq!(output.sample_rate, 48_000);
        assert_eq!(output.timestamp, timestamp);
        assert_eq!(samples(&output), &[0.0, 0.375]);
    }

    #[test]
    fn dc_block_reduces_constant_offset_across_frames() {
        let mut processor = AudioProcessor::new().dc_block(0.95);
        let first = processor
            .process_frame(frame(vec![1.0; 64], 1))
            .unwrap()
            .unwrap();
        let second = processor
            .process_frame(frame(vec![1.0; 64], 1))
            .unwrap()
            .unwrap();

        assert!(mean_abs(samples(&second)) < mean_abs(samples(&first)));
        processor.reset();
        let reset = processor
            .process_frame(frame(vec![1.0; 64], 1))
            .unwrap()
            .unwrap();
        assert_approx_eq(samples(&reset)[0], samples(&first)[0], 1.0e-6);
    }

    #[test]
    fn biquad_config_validation_rejects_invalid_values() {
        for spec in [
            BiquadSpec {
                kind: BiquadKind::LowPass,
                cutoff_hz: 0.0,
                q: 0.707,
            },
            BiquadSpec {
                kind: BiquadKind::LowPass,
                cutoff_hz: 24_000.0,
                q: 0.707,
            },
            BiquadSpec {
                kind: BiquadKind::LowPass,
                cutoff_hz: 1_000.0,
                q: 0.0,
            },
        ] {
            let mut processor = AudioProcessor::new().biquad(spec);
            assert!(processor.process_frame(frame(vec![0.0; 16], 1)).is_err());
        }
    }

    #[test]
    fn low_pass_attenuates_high_frequency_more_than_low_frequency() {
        let spec = BiquadSpec {
            kind: BiquadKind::LowPass,
            cutoff_hz: 1_000.0,
            q: 0.707,
        };
        let mut low_filter = AudioProcessor::new().biquad(spec);
        let mut high_filter = AudioProcessor::new().biquad(spec);
        let low = low_filter
            .process_frame(frame(sine(200.0, 48_000, 4096), 1))
            .unwrap()
            .unwrap();
        let high = high_filter
            .process_frame(frame(sine(8_000.0, 48_000, 4096), 1))
            .unwrap()
            .unwrap();

        assert!(mean_abs(samples(&low)) > mean_abs(samples(&high)) * 4.0);
    }

    #[test]
    fn high_pass_attenuates_low_frequency_content() {
        let spec = BiquadSpec {
            kind: BiquadKind::HighPass,
            cutoff_hz: 1_000.0,
            q: 0.707,
        };
        let mut low_filter = AudioProcessor::new().biquad(spec);
        let mut high_filter = AudioProcessor::new().biquad(spec);
        let low = low_filter
            .process_frame(frame(sine(80.0, 48_000, 4096), 1))
            .unwrap()
            .unwrap();
        let high = high_filter
            .process_frame(frame(sine(8_000.0, 48_000, 4096), 1))
            .unwrap()
            .unwrap();

        assert!(mean_abs(samples(&high)) > mean_abs(samples(&low)) * 4.0);
    }

    #[test]
    fn band_pass_and_notch_filters_shape_center_frequency() {
        let band_pass = BiquadSpec {
            kind: BiquadKind::BandPass,
            cutoff_hz: 1_000.0,
            q: 2.0,
        };
        let mut centered_filter = AudioProcessor::new().biquad(band_pass);
        let mut distant_filter = AudioProcessor::new().biquad(band_pass);
        let centered = centered_filter
            .process_frame(frame(sine(1_000.0, 48_000, 4096), 1))
            .unwrap()
            .unwrap();
        let distant = distant_filter
            .process_frame(frame(sine(8_000.0, 48_000, 4096), 1))
            .unwrap()
            .unwrap();
        assert!(mean_abs(samples(&centered)) > mean_abs(samples(&distant)) * 2.0);

        let notch = BiquadSpec {
            kind: BiquadKind::Notch,
            cutoff_hz: 1_000.0,
            q: 4.0,
        };
        let mut notched_filter = AudioProcessor::new().biquad(notch);
        let mut distant_filter = AudioProcessor::new().biquad(notch);
        let notched = notched_filter
            .process_frame(frame(sine(1_000.0, 48_000, 4096), 1))
            .unwrap()
            .unwrap();
        let distant = distant_filter
            .process_frame(frame(sine(8_000.0, 48_000, 4096), 1))
            .unwrap()
            .unwrap();
        assert!(mean_abs(samples(&distant)) > mean_abs(samples(&notched)) * 2.0);
    }

    #[test]
    fn stateful_filters_preserve_state_across_chunks() {
        let mut processor = AudioProcessor::new().dc_block(0.95);
        let first = processor
            .process_frame(frame(vec![1.0; 4], 1))
            .unwrap()
            .unwrap();
        let second = processor
            .process_frame(frame(vec![1.0; 4], 1))
            .unwrap()
            .unwrap();

        assert!(samples(&second)[0].abs() < samples(&first)[0].abs());
    }

    proptest! {
        #[test]
        fn gain_then_clip_stays_within_bounds(input_samples in proptest::collection::vec(-2.0_f32..2.0, 1..128)) {
            let mut processor = AudioProcessor::new().gain(1.5).hard_clip(-0.75, 0.75);
            let output = processor.process_frame(frame(input_samples, 1)).unwrap().unwrap();
            prop_assert!(samples(&output).iter().all(|sample| (-0.75..=0.75).contains(sample)));
        }

        #[test]
        fn processor_output_frame_shape_remains_valid(
            channels in 1_u16..=4,
            frames in 1_usize..32,
            values in proptest::collection::vec(-1.0_f32..1.0, 1..256),
        ) {
            let len = frames * channels as usize;
            let mut input = values;
            input.resize(len, 0.0);
            let mut processor = AudioProcessor::new().gain(0.5);
            let output = processor.process_frame(frame(input, channels)).unwrap().unwrap();
            prop_assert_eq!(output.channels, channels);
            prop_assert_eq!(output.data.len() % channels as usize, 0);
            prop_assert_eq!(output.sample_rate, 48_000);
        }
    }
}
