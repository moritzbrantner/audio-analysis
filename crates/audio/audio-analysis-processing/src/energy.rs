//! Silence, active and loud events from frame energy.

use audio_contracts::{AnalysisEvent, AudioAnalyzer, AudioBuffer, AudioFrame, DetectError, Result};

#[derive(Debug, Clone, PartialEq)]
/// Data type for audio energy analyzer.
pub struct AudioEnergyAnalyzer {
    silence_threshold: f32,
    loud_threshold: f32,
    current_label: Option<String>,
}

impl AudioEnergyAnalyzer {
    /// Creates a new value.
    pub fn new(silence_threshold: f32, loud_threshold: f32) -> Result<Self> {
        if !silence_threshold.is_finite()
            || !loud_threshold.is_finite()
            || silence_threshold < 0.0
            || loud_threshold <= silence_threshold
        {
            return Err(DetectError::InvalidArgument(
                "audio energy thresholds must be finite and ordered".to_string(),
            ));
        }
        Ok(Self {
            silence_threshold,
            loud_threshold,
            current_label: None,
        })
    }

    /// Returns rms.
    pub fn rms(buffer: &AudioBuffer) -> f32 {
        audio_buffer_rms(buffer)
    }
}

impl Default for AudioEnergyAnalyzer {
    fn default() -> Self {
        Self {
            silence_threshold: 0.01,
            loud_threshold: 0.2,
            current_label: None,
        }
    }
}

impl AudioAnalyzer for AudioEnergyAnalyzer {
    fn name(&self) -> &str {
        "audio_energy"
    }

    fn process_frame(&mut self, frame: &AudioFrame<'_>) -> Result<Vec<AnalysisEvent>> {
        let rms = audio_buffer_rms(frame.data);
        let label = if rms < self.silence_threshold {
            "audio:silence"
        } else if rms > self.loud_threshold {
            "audio:loud"
        } else {
            "audio:active"
        };
        if self.current_label.as_deref() == Some(label) {
            return Ok(Vec::new());
        }
        self.current_label = Some(label.to_string());
        Ok(vec![AnalysisEvent::new(self.name(), label)
            .at_timestamp(frame.timestamp)
            .score(rms)])
    }
}

/// Returns audio buffer rms.
pub fn audio_buffer_rms(buffer: &AudioBuffer) -> f32 {
    let square_sum: f64 = match buffer {
        AudioBuffer::U8(values) => values
            .iter()
            .map(|value| square((*value as f32 - 128.0) / 128.0))
            .sum(),
        AudioBuffer::I16(values) => values
            .iter()
            .map(|value| square(*value as f32 / i16::MAX as f32))
            .sum(),
        AudioBuffer::I32(values) => values
            .iter()
            .map(|value| square(*value as f32 / i32::MAX as f32))
            .sum(),
        AudioBuffer::F32(values) => values.iter().copied().map(square).sum(),
    };
    if buffer.is_empty() {
        0.0
    } else {
        (square_sum / buffer.len() as f64).sqrt() as f32
    }
}

/// Squares in f64: a running f32 sum stops registering samples after a few
/// minutes of audio.
pub(crate) fn square(sample: f32) -> f64 {
    f64::from(sample) * f64::from(sample)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::frame;

    #[test]
    fn audio_energy_analyzer_emits_only_label_changes() {
        let mut analyzer = AudioEnergyAnalyzer::default();
        let silence = frame(vec![0.0; 16], 1);
        let active = frame(vec![0.05; 16], 1);
        let loud = frame(vec![0.5; 16], 1);

        let first = analyzer
            .process_frame(&silence.as_frame().unwrap())
            .unwrap();
        let repeated = analyzer
            .process_frame(&silence.as_frame().unwrap())
            .unwrap();
        let active = analyzer.process_frame(&active.as_frame().unwrap()).unwrap();
        let loud = analyzer.process_frame(&loud.as_frame().unwrap()).unwrap();

        assert_eq!(first[0].label, "audio:silence");
        assert!(repeated.is_empty());
        assert_eq!(active[0].label, "audio:active");
        assert_eq!(loud[0].label, "audio:loud");
    }
}
