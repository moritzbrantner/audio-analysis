//! Validated audio handed to speaker models.

use audio_analysis_core::{interleaved_to_mono, ChannelMix};
use audio_contracts::{AudioBuffer, AudioFrame, DetectError, Result};

use crate::SpeechSpan;

#[derive(Debug, Clone, PartialEq)]
/// Borrowed speaker audio with validation suitable for speaker embedding.
pub struct SpeakerAudio<'a> {
    samples: &'a [f32],
    sample_rate: u32,
    channels: u16,
    speech_spans: Vec<SpeechSpan>,
    min_duration_seconds: Option<f64>,
    max_duration_seconds: Option<f64>,
}

impl<'a> SpeakerAudio<'a> {
    /// Creates mono speaker audio.
    pub fn mono(samples: &'a [f32], sample_rate: u32) -> Result<Self> {
        Self::interleaved(samples, sample_rate, 1)
    }

    /// Creates speaker audio from interleaved samples with a known channel count.
    pub fn interleaved(samples: &'a [f32], sample_rate: u32, channels: u16) -> Result<Self> {
        let audio = Self {
            samples,
            sample_rate,
            channels,
            speech_spans: Vec::new(),
            min_duration_seconds: None,
            max_duration_seconds: None,
        };
        audio.validate()?;
        Ok(audio)
    }

    /// Returns this value with allowed duration bounds.
    pub fn duration_bounds(
        mut self,
        min_duration_seconds: Option<f64>,
        max_duration_seconds: Option<f64>,
    ) -> Result<Self> {
        self.min_duration_seconds = min_duration_seconds;
        self.max_duration_seconds = max_duration_seconds;
        self.validate()?;
        Ok(self)
    }

    /// Returns this value with known speech activity spans.
    pub fn with_speech_spans(mut self, speech_spans: Vec<SpeechSpan>) -> Result<Self> {
        for span in &speech_spans {
            span.validate()?;
            if span.end_seconds > self.duration_seconds() {
                return Err(DetectError::InvalidArgument(
                    "speech span exceeds audio duration".to_string(),
                ));
            }
        }
        self.speech_spans = speech_spans;
        Ok(self)
    }

    /// Builds owned mono samples from an audio frame.
    pub fn mono_samples_from_frame(frame: &AudioFrame<'_>) -> Result<Vec<f32>> {
        interleaved_to_mono(frame.data, frame.channels, ChannelMix::Average)
    }

    /// Returns sample values.
    pub fn samples(&self) -> &'a [f32] {
        self.samples
    }

    /// Returns sample rate.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Returns channel count.
    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// Returns speech spans.
    pub fn speech_spans(&self) -> &[SpeechSpan] {
        &self.speech_spans
    }

    /// Returns samples per channel.
    pub fn samples_per_channel(&self) -> usize {
        self.samples.len() / self.channels as usize
    }

    /// Returns duration in seconds.
    pub fn duration_seconds(&self) -> f64 {
        self.samples_per_channel() as f64 / self.sample_rate as f64
    }

    /// Returns mono samples.
    pub fn to_mono(&self) -> Result<Vec<f32>> {
        if self.channels == 1 {
            return Ok(self.samples.to_vec());
        }
        interleaved_to_mono(
            &AudioBuffer::F32(self.samples.to_vec()),
            self.channels,
            ChannelMix::Average,
        )
    }

    fn validate(&self) -> Result<()> {
        if self.sample_rate == 0 || self.channels == 0 {
            return Err(DetectError::InvalidAudioFormat {
                sample_rate: self.sample_rate,
                channels: self.channels,
            });
        }
        if self.samples.is_empty() {
            return Err(DetectError::InvalidArgument(
                "speaker audio samples must not be empty".to_string(),
            ));
        }
        if !self.samples.len().is_multiple_of(self.channels as usize) {
            return Err(DetectError::InvalidArgument(
                "speaker audio samples must contain complete interleaved frames".to_string(),
            ));
        }
        if self.samples.iter().any(|sample| !sample.is_finite()) {
            return Err(DetectError::InvalidArgument(
                "speaker audio samples must be finite".to_string(),
            ));
        }
        let duration = self.duration_seconds();
        if let Some(minimum) = self.min_duration_seconds {
            if !minimum.is_finite() || minimum < 0.0 {
                return Err(DetectError::InvalidArgument(
                    "minimum speaker audio duration must be finite and non-negative".to_string(),
                ));
            }
            if duration < minimum {
                return Err(DetectError::InvalidArgument(format!(
                    "speaker audio duration {duration:.3}s is below minimum {minimum:.3}s"
                )));
            }
        }
        if let Some(maximum) = self.max_duration_seconds {
            if !maximum.is_finite() || maximum <= 0.0 {
                return Err(DetectError::InvalidArgument(
                    "maximum speaker audio duration must be finite and positive".to_string(),
                ));
            }
            if duration > maximum {
                return Err(DetectError::InvalidArgument(format!(
                    "speaker audio duration {duration:.3}s exceeds maximum {maximum:.3}s"
                )));
            }
        }
        Ok(())
    }
}
