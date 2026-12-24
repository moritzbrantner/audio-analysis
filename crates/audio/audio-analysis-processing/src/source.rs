//! Audio sources whose frames pass through a transform chain.

use std::collections::VecDeque;

use audio_analysis_io::{AudioFrameSource, MediaSourceInfo};
use audio_contracts::{OwnedAudioFrame, Result};

use crate::transform::AudioProcessor;

/// Data type for processed audio source.
pub struct ProcessedAudioSource<S> {
    source: S,
    processor: AudioProcessor,
    source_info: MediaSourceInfo,
    pending: VecDeque<OwnedAudioFrame>,
    finished: bool,
}

impl<S: AudioFrameSource> ProcessedAudioSource<S> {
    /// Creates a new value.
    pub fn new(source: S, processor: AudioProcessor) -> Self {
        let mut source_info = source.source_info().clone();
        if let Some(channels) = processor.output_channels() {
            for audio in &mut source_info.audio {
                audio.channels = channels;
            }
        }
        Self {
            source,
            processor,
            source_info,
            pending: VecDeque::new(),
            finished: false,
        }
    }

    /// Returns inner.
    pub fn inner(&self) -> &S {
        &self.source
    }

    /// Returns inner mut.
    pub fn inner_mut(&mut self) -> &mut S {
        &mut self.source
    }

    /// Returns processor.
    pub fn processor(&self) -> &AudioProcessor {
        &self.processor
    }

    /// Returns processor mut.
    pub fn processor_mut(&mut self) -> &mut AudioProcessor {
        &mut self.processor
    }
}

impl<S: AudioFrameSource> AudioFrameSource for ProcessedAudioSource<S> {
    fn source_info(&self) -> &MediaSourceInfo {
        &self.source_info
    }

    fn next_audio_frame(&mut self) -> Result<Option<OwnedAudioFrame>> {
        loop {
            if let Some(frame) = self.pending.pop_front() {
                return Ok(Some(frame));
            }
            if self.finished {
                return Ok(None);
            }
            match self.source.next_audio_frame()? {
                Some(frame) => {
                    if let Some(processed) = self.processor.process_frame(frame)? {
                        return Ok(Some(processed));
                    }
                }
                None => {
                    self.pending.extend(self.processor.finish()?);
                    self.finished = true;
                }
            }
        }
    }
}

/// Returns collect audio frames.
pub fn collect_audio_frames<S: AudioFrameSource>(source: &mut S) -> Result<Vec<OwnedAudioFrame>> {
    let mut frames = Vec::new();
    while let Some(frame) = source.next_audio_frame()? {
        frames.push(frame);
    }
    Ok(frames)
}

/// Returns process audio source.
pub fn process_audio_source<S: AudioFrameSource>(
    source: &mut S,
    processor: &mut AudioProcessor,
) -> Result<Vec<OwnedAudioFrame>> {
    let mut frames = Vec::new();
    while let Some(frame) = source.next_audio_frame()? {
        if let Some(processed) = processor.process_frame(frame)? {
            frames.push(processed);
        }
    }
    frames.extend(processor.finish()?);
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;
    use audio_analysis_io::{analyze_audio_source, AudioStreamInfo, SourceMode};
    use audio_contracts::{AnalysisEvent, AudioAnalyzer, AudioFrame, AudioPipeline};

    use crate::test_support::{frame, samples};

    #[derive(Default)]
    struct CountingAnalyzer;

    impl AudioAnalyzer for CountingAnalyzer {
        fn name(&self) -> &str {
            "counting"
        }

        fn process_frame(&mut self, frame: &AudioFrame<'_>) -> Result<Vec<AnalysisEvent>> {
            Ok(vec![
                AnalysisEvent::new(self.name(), "frame").at_timestamp(frame.timestamp)
            ])
        }
    }

    struct VecAudioSource {
        source_info: MediaSourceInfo,
        frames: VecDeque<OwnedAudioFrame>,
    }

    impl VecAudioSource {
        fn new(frames: Vec<OwnedAudioFrame>) -> Self {
            Self {
                source_info: MediaSourceInfo::recorded("memory").with_audio(AudioStreamInfo {
                    sample_rate: 48_000,
                    channels: 1,
                    sample_format: audio_contracts::AudioSampleFormat::F32,
                }),
                frames: frames.into(),
            }
        }
    }

    impl AudioFrameSource for VecAudioSource {
        fn source_info(&self) -> &MediaSourceInfo {
            &self.source_info
        }

        fn next_audio_frame(&mut self) -> Result<Option<OwnedAudioFrame>> {
            Ok(self.frames.pop_front())
        }
    }

    #[test]
    fn processed_audio_source_can_feed_audio_pipeline() {
        let source = VecAudioSource::new(vec![frame(vec![0.25], 1), frame(vec![0.5], 1)]);
        let processor = AudioProcessor::new().gain(2.0);
        let mut source = ProcessedAudioSource::new(source, processor);
        let mut pipeline = AudioPipeline::builder()
            .analyzer(CountingAnalyzer)
            .build()
            .unwrap();

        let result = analyze_audio_source(&mut source, &mut pipeline, |_| Ok(())).unwrap();

        assert_eq!(result.frames_processed, 2);
        assert_eq!(result.events.len(), 2);
        assert_eq!(source.source_info().mode, SourceMode::Recorded);
        assert_eq!(source.source_info().audio[0].channels, 1);
    }

    #[test]
    fn process_audio_source_preserves_frame_count_and_data_shape() {
        let mut source = VecAudioSource::new(vec![frame(vec![0.25], 1), frame(vec![0.5], 1)]);
        let mut processor = AudioProcessor::new().gain(2.0);
        let frames = process_audio_source(&mut source, &mut processor).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(samples(&frames[0]), &[0.5]);
        assert_eq!(samples(&frames[1]), &[1.0]);
    }
}
