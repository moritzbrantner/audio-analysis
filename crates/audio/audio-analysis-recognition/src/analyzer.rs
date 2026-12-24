//! Streaming recognition of references in an audio stream.

use audio_analysis_core::{peak, ChannelMix, StreamingFrameBuffer, StreamingFrameConfig};
use audio_contracts::{AnalysisEvent, AudioAnalyzer, AudioFrame, Result, Timestamp};

use crate::embedding::{AudioEmbeddingExtractor, SpectralAudioEmbedder};
use crate::reference_library::{AudioMatchOptions, AudioRecognitionMatch, AudioReferenceLibrary};

/// Data type for audio recognition analyzer.
pub struct AudioRecognitionAnalyzer<E> {
    name: String,
    extractor: E,
    library: AudioReferenceLibrary,
    match_options: AudioMatchOptions,
    windows: StreamingFrameBuffer,
}

impl<E: AudioEmbeddingExtractor> AudioRecognitionAnalyzer<E> {
    /// Creates a new value.
    pub fn new(
        name: impl Into<String>,
        extractor: E,
        library: AudioReferenceLibrary,
        streaming_config: StreamingFrameConfig,
    ) -> Result<Self> {
        Ok(Self {
            name: name.into(),
            extractor,
            library,
            match_options: AudioMatchOptions::default(),
            windows: StreamingFrameBuffer::new(streaming_config)?,
        })
    }

    /// Returns match options.
    pub fn match_options(mut self, options: AudioMatchOptions) -> Self {
        self.match_options = options;
        self
    }

    /// Returns library.
    pub fn library(&self) -> &AudioReferenceLibrary {
        &self.library
    }

    /// Returns extractor.
    pub fn extractor(&self) -> &E {
        &self.extractor
    }

    /// Returns reset.
    pub fn reset(&mut self) {
        self.windows.reset();
    }
}

impl AudioRecognitionAnalyzer<SpectralAudioEmbedder> {
    /// Returns spectral.
    pub fn spectral(name: impl Into<String>, library: AudioReferenceLibrary) -> Result<Self> {
        let extractor = SpectralAudioEmbedder::default();
        let streaming_config = extractor.streaming_config(ChannelMix::Average)?;
        Self::new(name, extractor, library, streaming_config)
    }
}

impl<E: AudioEmbeddingExtractor> AudioAnalyzer for AudioRecognitionAnalyzer<E> {
    fn name(&self) -> &str {
        &self.name
    }

    fn process_frame(&mut self, frame: &AudioFrame<'_>) -> Result<Vec<AnalysisEvent>> {
        let windows = self.windows.push_frame(frame)?;
        let mut events = Vec::new();
        for window in windows {
            // Silence has no spectral direction to embed or match.
            if peak(&window.samples) <= f32::EPSILON {
                continue;
            }
            let embedding = self
                .extractor
                .embed_samples(&window.samples, window.sample_rate)?;
            for recognition_match in self.library.search(&embedding, &self.match_options)? {
                events.push(event_for_match(
                    self.name(),
                    window.timestamp,
                    recognition_match,
                ));
            }
        }
        Ok(events)
    }
}

fn event_for_match(
    analyzer: &str,
    timestamp: Timestamp,
    recognition_match: AudioRecognitionMatch,
) -> AnalysisEvent {
    AnalysisEvent::new(
        analyzer,
        format!(
            "audio:recognized:{}:{}",
            recognition_match.reference_id, recognition_match.label
        ),
    )
    .at_timestamp(timestamp)
    .score(recognition_match.score)
}

#[cfg(test)]
mod tests {
    use super::*;
    use audio_contracts::{AudioBuffer, OwnedAudioFrame, Timebase};

    use crate::reference_library::AudioReference;
    use crate::test_support::{embedder, sine};

    #[test]
    fn analyzer_emits_recognition_events_from_streaming_windows() {
        let extractor = embedder();
        let mut library = AudioReferenceLibrary::new();
        let reference = AudioReference::new("a4", "A4")
            .attribute("source", "synthetic")
            .with_samples(&sine(440.0, 8_000, 0.5), 8_000, &extractor)
            .unwrap();
        library.add_reference(reference).unwrap();
        let config = StreamingFrameConfig::new(512, 512).unwrap();
        let mut analyzer =
            AudioRecognitionAnalyzer::new("audio_identity", extractor, library, config).unwrap();
        let samples = AudioBuffer::F32(sine(440.0, 8_000, 0.5));
        let frame = OwnedAudioFrame::new(
            Timestamp::new(0, Timebase::new(1, 8_000)),
            8_000,
            1,
            samples,
        )
        .unwrap();

        let events = analyzer.process_frame(&frame.as_frame().unwrap()).unwrap();

        assert!(!events.is_empty());
        assert_eq!(events[0].analyzer, "audio_identity");
        assert_eq!(
            events[0].timestamp,
            Some(Timestamp::new(0, Timebase::new(1, 8_000)))
        );
        assert!(events[0].score.unwrap() >= 0.85);
        assert!(events[0].label.starts_with("audio:recognized:a4:A4"));
        assert_eq!(
            analyzer
                .library()
                .reference("a4")
                .unwrap()
                .attributes()
                .get("source"),
            Some(&"synthetic".to_string())
        );
    }

    #[test]
    fn analyzer_skips_silent_windows_and_recognizes_the_following_audio() {
        let extractor = embedder();
        let mut library = AudioReferenceLibrary::new();
        library
            .add_reference_samples("a4", "A4", &sine(440.0, 8_000, 0.5), 8_000, &extractor)
            .unwrap();
        let config = StreamingFrameConfig::new(512, 512).unwrap();
        let mut analyzer =
            AudioRecognitionAnalyzer::new("audio_identity", extractor, library, config).unwrap();
        let samples = [vec![0.0; 1_024], sine(440.0, 8_000, 0.5)].concat();
        let frame = OwnedAudioFrame::new(
            Timestamp::new(0, Timebase::new(1, 8_000)),
            8_000,
            1,
            AudioBuffer::F32(samples),
        )
        .unwrap();

        let events = analyzer.process_frame(&frame.as_frame().unwrap()).unwrap();

        assert_eq!(events[0].timestamp.unwrap().seconds(), 0.128);
    }

    #[test]
    fn analyzer_reset_clears_streaming_window_state() {
        let extractor = embedder();
        let mut library = AudioReferenceLibrary::new();
        library
            .add_reference_samples("a4", "A4", &sine(440.0, 8_000, 0.5), 8_000, &extractor)
            .unwrap();
        let config = StreamingFrameConfig::new(512, 512).unwrap();
        let mut analyzer =
            AudioRecognitionAnalyzer::new("audio_identity", extractor, library, config).unwrap();
        let frame = OwnedAudioFrame::new(
            Timestamp::new(0, Timebase::new(1, 8_000)),
            8_000,
            1,
            AudioBuffer::F32(sine(440.0, 8_000, 0.5)),
        )
        .unwrap();

        assert!(!analyzer
            .process_frame(&frame.as_frame().unwrap())
            .unwrap()
            .is_empty());
        analyzer.reset();
        assert!(!analyzer
            .process_frame(&frame.as_frame().unwrap())
            .unwrap()
            .is_empty());
    }
}
