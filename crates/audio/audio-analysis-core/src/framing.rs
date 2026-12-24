//! Fixed-size analysis windows over finite and streaming samples.

use audio_contracts::{AudioFrame, DetectError, Result, Timestamp};
use math_signal_core::FrameStride;

use crate::samples::{interleaved_to_mono, ChannelMix};
use crate::timing::{sample_to_timestamp, timestamp_to_sample, timestamp_tolerance_samples};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Data type for frame spec.
pub struct FrameSpec {
    /// The frame size value.
    pub frame_size: usize,
    /// The hop size value.
    pub hop_size: usize,
}

impl FrameSpec {
    /// Creates a new value.
    pub fn new(frame_size: usize, hop_size: usize) -> Result<Self> {
        FrameStride::new(frame_size, hop_size)?;
        Ok(Self {
            frame_size,
            hop_size,
        })
    }

    /// Returns frames.
    pub fn frames<'a>(&self, samples: &'a [f32]) -> AudioFrames<'a> {
        AudioFrames {
            samples,
            spec: *self,
            offset: 0,
        }
    }

    /// Returns frame count.
    pub fn frame_count(&self, samples_len: usize) -> usize {
        FrameStride::from(*self).frame_count(samples_len)
    }
}

impl From<FrameSpec> for FrameStride {
    fn from(value: FrameSpec) -> Self {
        Self {
            frame_size: value.frame_size,
            hop_size: value.hop_size,
        }
    }
}

impl TryFrom<FrameStride> for FrameSpec {
    type Error = DetectError;

    fn try_from(value: FrameStride) -> Result<Self> {
        Self::new(value.frame_size, value.hop_size)
    }
}

#[derive(Debug, Clone)]
/// Data type for audio frames.
pub struct AudioFrames<'a> {
    samples: &'a [f32],
    spec: FrameSpec,
    offset: usize,
}

impl<'a> Iterator for AudioFrames<'a> {
    type Item = (usize, &'a [f32]);

    fn next(&mut self) -> Option<Self::Item> {
        let end = self.offset.checked_add(self.spec.frame_size)?;
        if end > self.samples.len() {
            return None;
        }
        let offset = self.offset;
        self.offset += self.spec.hop_size;
        Some((offset, &self.samples[offset..end]))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Data type for streaming frame config.
pub struct StreamingFrameConfig {
    /// The frame size value.
    pub frame_size: usize,
    /// The hop size value.
    pub hop_size: usize,
    /// The channel mix value.
    pub channel_mix: ChannelMix,
    /// The max buffered samples value.
    pub max_buffered_samples: usize,
}

impl StreamingFrameConfig {
    /// Creates a new value.
    pub fn new(frame_size: usize, hop_size: usize) -> Result<Self> {
        FrameSpec::new(frame_size, hop_size)?;
        Ok(Self {
            frame_size,
            hop_size,
            channel_mix: ChannelMix::Average,
            max_buffered_samples: frame_size.saturating_add(hop_size).max(frame_size),
        })
    }

    /// Returns channel mix.
    pub fn channel_mix(mut self, mix: ChannelMix) -> Self {
        self.channel_mix = mix;
        self
    }

    /// Returns max buffered samples.
    pub fn max_buffered_samples(mut self, samples: usize) -> Self {
        self.max_buffered_samples = samples.max(self.frame_size);
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for audio window.
pub struct AudioWindow {
    /// Timestamp associated with this value.
    pub timestamp: Timestamp,
    /// Sample rate in hertz.
    pub sample_rate: u32,
    /// The start sample value.
    pub start_sample: u64,
    /// The samples value.
    pub samples: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for streaming frame buffer.
pub struct StreamingFrameBuffer {
    config: StreamingFrameConfig,
    sample_rate: Option<u32>,
    channels: Option<u16>,
    buffer: Vec<f32>,
    buffered_start_sample: u64,
    next_window_start_sample: Option<u64>,
}

impl StreamingFrameBuffer {
    /// Creates a new value.
    pub fn new(config: StreamingFrameConfig) -> Result<Self> {
        FrameSpec::new(config.frame_size, config.hop_size)?;
        if config.max_buffered_samples < config.frame_size {
            return Err(DetectError::InvalidArgument(
                "max_buffered_samples must be at least frame_size".to_string(),
            ));
        }
        Ok(Self {
            config,
            sample_rate: None,
            channels: None,
            buffer: Vec::new(),
            buffered_start_sample: 0,
            next_window_start_sample: None,
        })
    }

    /// Adds push frame to this value.
    pub fn push_frame(&mut self, frame: &AudioFrame<'_>) -> Result<Vec<AudioWindow>> {
        self.validate_stream_format(frame)?;
        let frame_start_sample = timestamp_to_sample(frame.timestamp, frame.sample_rate)?;
        if self.next_window_start_sample.is_none() {
            self.buffered_start_sample = frame_start_sample;
            self.next_window_start_sample = Some(frame_start_sample);
        }

        let buffered_end_sample = self.buffered_start_sample + self.buffer.len() as u64;
        let contiguous = frame_start_sample.abs_diff(buffered_end_sample)
            <= timestamp_tolerance_samples(frame.timestamp, frame.sample_rate);
        if !contiguous {
            if frame_start_sample < buffered_end_sample {
                return Err(DetectError::InvalidArgument(
                    "streaming audio frames must not overlap".to_string(),
                ));
            }
            self.buffer.clear();
            self.buffered_start_sample = frame_start_sample;
            self.next_window_start_sample = Some(frame_start_sample);
        }

        self.buffer.extend(interleaved_to_mono(
            frame.data,
            frame.channels,
            self.config.channel_mix,
        )?);

        let mut windows = Vec::new();
        let mut next_start = self
            .next_window_start_sample
            .expect("next window start is initialized above");
        let buffered_end_sample = self.buffered_start_sample + self.buffer.len() as u64;
        while next_start + self.config.frame_size as u64 <= buffered_end_sample {
            let offset = (next_start - self.buffered_start_sample) as usize;
            let end = offset + self.config.frame_size;
            windows.push(AudioWindow {
                timestamp: sample_to_timestamp(next_start, frame.sample_rate),
                sample_rate: frame.sample_rate,
                start_sample: next_start,
                samples: self.buffer[offset..end].to_vec(),
            });
            next_start += self.config.hop_size as u64;
        }
        self.next_window_start_sample = Some(next_start);
        self.trim_consumed();
        self.enforce_buffer_bound()?;
        Ok(windows)
    }

    /// Returns reset.
    pub fn reset(&mut self) {
        self.sample_rate = None;
        self.channels = None;
        self.buffer.clear();
        self.buffered_start_sample = 0;
        self.next_window_start_sample = None;
    }

    /// Returns buffered samples.
    pub fn buffered_samples(&self) -> usize {
        self.buffer.len()
    }

    fn validate_stream_format(&mut self, frame: &AudioFrame<'_>) -> Result<()> {
        match (self.sample_rate, self.channels) {
            (None, None) => {
                self.sample_rate = Some(frame.sample_rate);
                self.channels = Some(frame.channels);
                Ok(())
            }
            (Some(sample_rate), Some(channels))
                if sample_rate == frame.sample_rate && channels == frame.channels =>
            {
                Ok(())
            }
            _ => Err(DetectError::InvalidArgument(
                "streaming audio sample_rate and channels must remain stable".to_string(),
            )),
        }
    }

    fn trim_consumed(&mut self) {
        let Some(next_start) = self.next_window_start_sample else {
            return;
        };
        if next_start <= self.buffered_start_sample {
            return;
        }
        let drop = (next_start - self.buffered_start_sample).min(self.buffer.len() as u64) as usize;
        if drop > 0 {
            self.buffer.drain(0..drop);
            self.buffered_start_sample += drop as u64;
        }
    }

    fn enforce_buffer_bound(&mut self) -> Result<()> {
        if self.buffer.len() <= self.config.max_buffered_samples {
            return Ok(());
        }
        Err(DetectError::InvalidArgument(format!(
            "streaming audio buffer exceeded max_buffered_samples ({})",
            self.config.max_buffered_samples
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use audio_contracts::{AudioBuffer, Timebase};
    use math_signal_core::WindowFunction;
    use proptest::prelude::*;

    use crate::test_support::ts;

    #[test]
    fn frame_spec_validates_sizes_and_counts_frames() {
        assert!(FrameSpec::new(0, 1).is_err());
        assert!(FrameSpec::new(4, 0).is_err());
        let spec = FrameSpec::new(4, 2).unwrap();
        assert_eq!(spec.frame_count(3), 0);
        assert_eq!(spec.frame_count(4), 1);
        assert_eq!(spec.frame_count(6), 2);
        assert_eq!(spec.frame_count(7), 2);
    }

    #[test]
    fn frame_spec_iterates_over_hops() {
        let spec = FrameSpec::new(4, 2).unwrap();
        let samples = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let frames = spec.frames(&samples).collect::<Vec<_>>();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0], (0, &[0.0, 1.0, 2.0, 3.0][..]));
        assert_eq!(frames[1], (2, &[2.0, 3.0, 4.0, 5.0][..]));
    }

    #[test]
    fn streaming_buffer_emits_windows_inside_one_chunk() {
        let config = StreamingFrameConfig::new(4, 2).unwrap();
        let mut buffer = StreamingFrameBuffer::new(config).unwrap();
        let samples = AudioBuffer::F32(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let frame = AudioFrame::new(ts(), 48_000, 1, &samples).unwrap();

        let windows = buffer.push_frame(&frame).unwrap();

        assert_eq!(windows.len(), 2);
        assert_eq!(windows[0].start_sample, 0);
        assert_eq!(windows[0].samples, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(windows[1].start_sample, 2);
        assert_eq!(windows[1].samples, vec![2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn streaming_buffer_emits_windows_across_chunks() {
        let config = StreamingFrameConfig::new(4, 2).unwrap();
        let mut buffer = StreamingFrameBuffer::new(config).unwrap();
        let first = AudioBuffer::F32(vec![0.0, 1.0, 2.0]);
        let second = AudioBuffer::F32(vec![3.0, 4.0, 5.0]);
        let first_frame = AudioFrame::new(ts(), 48_000, 1, &first).unwrap();
        let second_frame = AudioFrame::new(
            Timestamp::new(3, Timebase::new(1, 48_000)),
            48_000,
            1,
            &second,
        )
        .unwrap();

        assert!(buffer.push_frame(&first_frame).unwrap().is_empty());
        let windows = buffer.push_frame(&second_frame).unwrap();

        assert_eq!(windows.len(), 2);
        assert_eq!(windows[0].samples, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(windows[1].samples, vec![2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn streaming_buffer_preserves_window_timestamps() {
        let config = StreamingFrameConfig::new(4, 2).unwrap();
        let mut buffer = StreamingFrameBuffer::new(config).unwrap();
        let samples = AudioBuffer::F32(vec![0.0; 6]);
        let frame = AudioFrame::new(
            Timestamp::new(10, Timebase::new(1, 48_000)),
            48_000,
            1,
            &samples,
        )
        .unwrap();

        let windows = buffer.push_frame(&frame).unwrap();

        assert_eq!(
            windows
                .iter()
                .map(|window| window.timestamp)
                .collect::<Vec<_>>(),
            vec![
                Timestamp::new(10, Timebase::new(1, 48_000)),
                Timestamp::new(12, Timebase::new(1, 48_000)),
            ]
        );
    }

    #[test]
    fn streaming_buffer_requires_stable_format() {
        let config = StreamingFrameConfig::new(4, 2).unwrap();
        let mut buffer = StreamingFrameBuffer::new(config).unwrap();
        let first = AudioBuffer::F32(vec![0.0; 4]);
        let second = AudioBuffer::F32(vec![0.0; 4]);
        let first_frame = AudioFrame::new(ts(), 48_000, 1, &first).unwrap();
        let second_frame = AudioFrame::new(
            Timestamp::new(4, Timebase::new(1, 44_100)),
            44_100,
            1,
            &second,
        )
        .unwrap();

        buffer.push_frame(&first_frame).unwrap();

        assert!(buffer.push_frame(&second_frame).is_err());
    }

    #[test]
    fn streaming_buffer_keeps_retained_samples_bounded() {
        let config = StreamingFrameConfig::new(8, 8)
            .unwrap()
            .max_buffered_samples(8);
        let mut buffer = StreamingFrameBuffer::new(config).unwrap();
        let samples = AudioBuffer::F32(vec![0.0; 32]);
        let frame = AudioFrame::new(ts(), 48_000, 1, &samples).unwrap();

        assert!(buffer.push_frame(&frame).is_ok());
        assert!(buffer.buffered_samples() <= 8);
    }

    #[test]
    fn streaming_buffer_reset_allows_new_format() {
        let config = StreamingFrameConfig::new(4, 2).unwrap();
        let mut buffer = StreamingFrameBuffer::new(config).unwrap();
        let first = AudioBuffer::F32(vec![0.0; 4]);
        let second = AudioBuffer::F32(vec![0.0; 4]);
        buffer
            .push_frame(&AudioFrame::new(ts(), 48_000, 1, &first).unwrap())
            .unwrap();
        buffer.reset();
        assert!(buffer
            .push_frame(
                &AudioFrame::new(
                    Timestamp::new(0, Timebase::new(1, 44_100)),
                    44_100,
                    1,
                    &second
                )
                .unwrap()
            )
            .is_ok());
    }

    #[test]
    fn streaming_buffer_joins_contiguous_frames_with_millisecond_timestamps() {
        let mut buffer =
            StreamingFrameBuffer::new(StreamingFrameConfig::new(1_024, 1_024).unwrap()).unwrap();
        let samples = (0..102_400).map(|index| index as f32).collect::<Vec<_>>();
        let mut windows = Vec::new();
        for (index, chunk) in samples.chunks(1_024).enumerate() {
            let milliseconds = (index * 1_024 * 1_000) as f64 / 44_100.0;
            let timestamp = Timestamp::new(milliseconds.round() as i64, Timebase::new(1, 1_000));
            let data = AudioBuffer::F32(chunk.to_vec());
            let frame = AudioFrame::new(timestamp, 44_100, 1, &data).unwrap();
            windows.extend(buffer.push_frame(&frame).unwrap());
        }
        let received = windows
            .iter()
            .flat_map(|window| window.samples.iter().copied())
            .collect::<Vec<_>>();
        assert_eq!(received, samples);

        // A real gap still restarts the stream.
        let data = AudioBuffer::F32(vec![0.0; 1_024]);
        let late = Timestamp::new(5_000, Timebase::new(1, 1_000));
        let windows = buffer
            .push_frame(&AudioFrame::new(late, 44_100, 1, &data).unwrap())
            .unwrap();
        assert_eq!(windows[0].start_sample, 220_500);
    }

    #[test]
    fn streaming_buffer_detects_overlapping_chunks() {
        let config = StreamingFrameConfig::new(4, 2).unwrap();
        let mut buffer = StreamingFrameBuffer::new(config).unwrap();
        let first = AudioBuffer::F32(vec![0.0, 1.0, 2.0, 3.0]);
        let second = AudioBuffer::F32(vec![2.0, 3.0, 4.0, 5.0]);
        let first_frame = AudioFrame::new(ts(), 48_000, 1, &first).unwrap();
        let overlapping = AudioFrame::new(
            Timestamp::new(2, Timebase::new(1, 48_000)),
            48_000,
            1,
            &second,
        )
        .unwrap();
        buffer.push_frame(&first_frame).unwrap();
        assert!(buffer.push_frame(&overlapping).is_err());
    }

    #[test]
    fn hann_window_tapers_edges() {
        let windowed = WindowFunction::Hann.apply(&[1.0, 1.0, 1.0, 1.0]);
        assert!(windowed[0].abs() < 0.000_001);
        assert!(windowed[1] > 0.7);
        assert!(windowed[2] > 0.7);
        assert!(windowed[3].abs() < 0.000_001);
    }

    fn frame_at(sample: u64, samples: Vec<f32>) -> AudioBuffer {
        let _ = sample;
        AudioBuffer::F32(samples)
    }

    proptest! {
        #[test]
        fn streaming_windows_do_not_depend_on_chunk_partition(
            len in 16_usize..96,
            chunk_size in 1_usize..24,
        ) {
            let samples = (0..len).map(|value| value as f32).collect::<Vec<_>>();
            let config = StreamingFrameConfig::new(8, 4).unwrap();

            let all_buffer = AudioBuffer::F32(samples.clone());
            let all_frame = AudioFrame::new(ts(), 48_000, 1, &all_buffer).unwrap();
            let mut all = StreamingFrameBuffer::new(config).unwrap();
            let expected = all.push_frame(&all_frame).unwrap();

            let mut chunked = StreamingFrameBuffer::new(config).unwrap();
            let mut actual = Vec::new();
            let mut start = 0;
            while start < samples.len() {
                let end = (start + chunk_size).min(samples.len());
                let buffer = frame_at(start as u64, samples[start..end].to_vec());
                let frame = AudioFrame::new(
                    Timestamp::new(start as i64, Timebase::new(1, 48_000)),
                    48_000,
                    1,
                    &buffer,
                )
                .unwrap();
                actual.extend(chunked.push_frame(&frame).unwrap());
                start = end;
            }

            prop_assert_eq!(actual, expected);
        }
    }
}
