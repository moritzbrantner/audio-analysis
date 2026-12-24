//! Sample rate and channel layout of an audio stream.

use audio_contracts::{DetectError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Data type for audio format spec.
pub struct AudioFormatSpec {
    /// Sample rate in hertz.
    pub sample_rate: u32,
    /// Number of audio channels.
    pub channels: u16,
    /// The frame samples value.
    pub frame_samples: Option<usize>,
}

impl AudioFormatSpec {
    /// Creates a new value.
    pub fn new(sample_rate: u32, channels: u16) -> Result<Self> {
        let spec = Self {
            sample_rate,
            channels,
            frame_samples: None,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Returns frame samples.
    pub fn frame_samples(mut self, frame_samples: usize) -> Result<Self> {
        self.frame_samples = Some(frame_samples);
        self.validate()?;
        Ok(self)
    }

    /// Validates this value.
    pub fn validate(&self) -> Result<()> {
        if self.sample_rate == 0 || self.channels == 0 {
            return Err(DetectError::InvalidAudioFormat {
                sample_rate: self.sample_rate,
                channels: self.channels,
            });
        }
        if self.frame_samples == Some(0) {
            return Err(DetectError::InvalidArgument(
                "frame_samples must be greater than zero".to_string(),
            ));
        }
        Ok(())
    }

    /// Returns duration seconds.
    pub fn duration_seconds(&self, samples_per_channel: usize) -> Result<f64> {
        self.validate()?;
        Ok(samples_per_channel as f64 / self.sample_rate as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_format_spec_validates_and_reports_duration() {
        let spec = AudioFormatSpec::new(48_000, 2)
            .unwrap()
            .frame_samples(2_048)
            .unwrap();
        assert_eq!(spec.duration_seconds(4_800).unwrap(), 0.1);
        assert!(AudioFormatSpec::new(0, 2).is_err());
        assert!(AudioFormatSpec::new(48_000, 0).is_err());
        assert!(AudioFormatSpec::new(48_000, 2)
            .unwrap()
            .frame_samples(0)
            .is_err());
    }
}
