//! Conversion between seconds, timestamps and sample positions.

use audio_contracts::{DetectError, Result, Timebase, Timestamp};

use crate::format::AudioFormatSpec;

/// Returns seconds to samples.
pub fn seconds_to_samples(seconds: f64, sample_rate: u32) -> Result<u64> {
    AudioFormatSpec::new(sample_rate, 1)?;
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(DetectError::InvalidArgument(
            "audio duration must be a finite non-negative value".to_string(),
        ));
    }
    let samples = seconds * sample_rate as f64;
    if !samples.is_finite() || samples < 0.0 {
        return Err(DetectError::InvalidArgument(
            "audio timestamp must resolve to a finite non-negative sample index".to_string(),
        ));
    }
    Ok(samples.round() as u64)
}

/// Returns samples to seconds.
pub fn samples_to_seconds(samples: u64, sample_rate: u32) -> Result<f64> {
    AudioFormatSpec::new(sample_rate, 1)?;
    Ok(samples as f64 / sample_rate as f64)
}

/// Returns timestamp to sample.
pub fn timestamp_to_sample(timestamp: Timestamp, sample_rate: u32) -> Result<u64> {
    if timestamp.timebase.den == 0 {
        return Err(DetectError::InvalidAudioFormat {
            sample_rate,
            channels: 1,
        });
    }
    seconds_to_samples(timestamp.seconds(), sample_rate)
}

/// Samples a timestamp can be off by because its timebase tick (such as one
/// millisecond) is longer than one sample. Zero for sample-accurate timebases.
pub(crate) fn timestamp_tolerance_samples(timestamp: Timestamp, sample_rate: u32) -> u64 {
    let tick = Timestamp::new(1, timestamp.timebase).seconds() * f64::from(sample_rate);
    if tick > 1.0 {
        tick.ceil() as u64
    } else {
        0
    }
}

/// Returns sample to timestamp.
pub fn sample_to_timestamp(sample: u64, sample_rate: u32) -> Timestamp {
    Timestamp::new(sample as i64, Timebase::new(1, sample_rate as i32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_and_timestamp_helpers_round_trip() {
        let timestamp = Timestamp::new(2_205, Timebase::new(1, 44_100));
        let sample = timestamp_to_sample(timestamp, 44_100).unwrap();
        assert_eq!(sample, 2_205);
        assert_eq!(sample_to_timestamp(sample, 44_100), timestamp);
        assert_eq!(seconds_to_samples(0.5, 16_000).unwrap(), 8_000);
        assert_eq!(samples_to_seconds(8_000, 16_000).unwrap(), 0.5);
        assert!(seconds_to_samples(-1.0, 16_000).is_err());
    }
}
