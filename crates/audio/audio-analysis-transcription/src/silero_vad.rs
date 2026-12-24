//! Silero voice activity detection over a finite recording.

use std::path::PathBuf;

use media_core::{DetectError, Result};
#[cfg(feature = "silero-vad")]
use runtime_onnx::OnnxRunner;

use crate::silero_stream::SileroWindowFeed;
#[cfg(test)]
use crate::SpeechSpan;
use crate::{SpeakerAudio, VadOptions, VadResponse, VoiceActivityDetector};

pub(crate) const SILERO_SAMPLE_RATE: u32 = 16_000;
pub(crate) const SILERO_WINDOW_SAMPLES: usize = 512;

#[cfg_attr(not(feature = "silero-vad"), allow(dead_code))]
const SILERO_CONTEXT_SAMPLES: usize = 64;
#[cfg_attr(not(feature = "silero-vad"), allow(dead_code))]
const SILERO_STATE_VALUES: usize = 2 * 128;

#[derive(Debug, Clone)]
#[cfg_attr(not(feature = "silero-vad"), allow(dead_code))]
pub struct SileroVadOptions {
    pub model_path: PathBuf,
    pub input_name: Option<String>,
    pub output_name: Option<String>,
    pub threshold: f32,
    pub max_speech_duration_seconds: f64,
    pub min_speech_duration_ms: usize,
    pub min_silence_duration_ms: usize,
    pub speech_pad_ms: usize,
}

impl SileroVadOptions {
    #[cfg_attr(not(feature = "silero-vad"), allow(dead_code))]
    pub(crate) fn detector(&self) -> SileroTimestampDetector {
        SileroTimestampDetector {
            threshold: self.threshold,
            max_speech_duration_seconds: self.max_speech_duration_seconds,
            min_speech_duration_ms: self.min_speech_duration_ms,
            min_silence_duration_ms: self.min_silence_duration_ms,
            speech_pad_ms: self.speech_pad_ms,
        }
    }
}

/// The Silero model, one 512-sample window at a time, carrying its recurrent state and context.
pub(crate) trait SileroProbabilityRunner {
    /// Clears the recurrent state and context for a new input.
    fn reset(&mut self);
    /// Speech probability of the next window of exactly `SILERO_WINDOW_SAMPLES` 16 kHz samples.
    fn window_probability(&mut self, window: &[f32]) -> Result<f32>;
}

pub struct SileroVadTranscriptionProvider {
    detector: SileroTimestampDetector,
    runner: Box<dyn SileroProbabilityRunner + Send>,
    diagnostics: Vec<String>,
}

impl SileroVadTranscriptionProvider {
    pub(crate) fn new_for_runner(
        detector: SileroTimestampDetector,
        runner: Box<dyn SileroProbabilityRunner + Send>,
        diagnostics: Vec<String>,
    ) -> Self {
        Self {
            detector,
            runner,
            diagnostics,
        }
    }

    #[cfg(feature = "silero-vad")]
    pub fn from_options(options: SileroVadOptions, diagnostics: Vec<String>) -> Result<Self> {
        let detector = options.detector();
        let runner = OnnxSileroRunner::from_options(options)?;
        Ok(Self::new_for_runner(
            detector,
            Box::new(runner),
            diagnostics,
        ))
    }
}

impl VoiceActivityDetector for SileroVadTranscriptionProvider {
    fn provider_id(&self) -> &str {
        "silero-vad"
    }

    fn detect_speech(
        &mut self,
        audio: &SpeakerAudio<'_>,
        _options: &VadOptions,
    ) -> Result<VadResponse> {
        if audio.sample_rate() != SILERO_SAMPLE_RATE || audio.channels() != 1 {
            return Err(DetectError::InvalidArgument(format!(
                "silero VAD requires 16000 Hz mono audio, got sample_rate={} channels={}",
                audio.sample_rate(),
                audio.channels()
            )));
        }
        // The same window feed and segmenter as `SileroVadStream`, fed the whole buffer at once.
        self.runner.reset();
        let mut feed = SileroWindowFeed::new(&self.detector);
        let mut finalized = Vec::new();
        feed.push(self.runner.as_mut(), audio.samples(), &mut finalized)?;
        feed.finish(self.runner.as_mut(), &mut finalized)?;
        let segments = finalized.into_iter().map(|span| span.span).collect();
        let mut diagnostics = vec![
            format!("sileroVadProbabilityWindows={}", feed.windows()),
            "native Silero VAD completed".to_string(),
        ];
        diagnostics.extend(self.diagnostics.clone());
        Ok(VadResponse {
            segments,
            diagnostics,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SileroTimestampDetector {
    pub(crate) threshold: f32,
    pub(crate) max_speech_duration_seconds: f64,
    pub(crate) min_speech_duration_ms: usize,
    pub(crate) min_silence_duration_ms: usize,
    pub(crate) speech_pad_ms: usize,
}

#[cfg(test)]
impl SileroTimestampDetector {
    /// Speech spans of a finished probability sequence (one per window) over `audio_len_samples`.
    fn detect_from_probabilities(
        &self,
        probabilities: &[f32],
        audio_len_samples: usize,
    ) -> Result<Vec<SpeechSpan>> {
        let mut segmenter = crate::silero_stream::SileroSegmenter::new(self);
        let mut finalized = Vec::new();
        for probability in probabilities {
            segmenter.push_probability(*probability, &mut finalized)?;
        }
        segmenter.finish(audio_len_samples, &mut finalized)?;
        Ok(finalized.into_iter().map(|span| span.span).collect())
    }
}

#[cfg(feature = "silero-vad")]
pub(crate) struct OnnxSileroRunner {
    session: runtime_onnx::OnnxSession,
    input_name: String,
    output_name: Option<String>,
    context: Vec<f32>,
    state: Vec<f32>,
}

#[cfg(feature = "silero-vad")]
impl OnnxSileroRunner {
    pub(crate) fn from_options(options: SileroVadOptions) -> Result<Self> {
        let session = runtime_onnx::from_file_cpu_single_threaded(&options.model_path)
            .map_err(silero_onnx_source)?;
        let metadata = session.metadata().map_err(silero_onnx_source)?;
        validate_onnx_metadata(
            &metadata,
            options.input_name.as_deref().unwrap_or("input"),
            options.output_name.as_deref(),
        )?;
        Ok(Self {
            session,
            input_name: options.input_name.unwrap_or_else(|| "input".to_string()),
            output_name: options.output_name,
            context: vec![0.0_f32; SILERO_CONTEXT_SAMPLES],
            state: vec![0.0_f32; SILERO_STATE_VALUES],
        })
    }
}

#[cfg(feature = "silero-vad")]
impl SileroProbabilityRunner for OnnxSileroRunner {
    fn reset(&mut self) {
        self.context.fill(0.0);
        self.state.fill(0.0);
    }

    fn window_probability(&mut self, window: &[f32]) -> Result<f32> {
        if window.len() != SILERO_WINDOW_SAMPLES {
            return Err(DetectError::InvalidArgument(format!(
                "silero VAD window must contain {SILERO_WINDOW_SAMPLES} samples, got {}",
                window.len()
            )));
        }
        let mut input = Vec::with_capacity(SILERO_CONTEXT_SAMPLES + SILERO_WINDOW_SAMPLES);
        input.extend_from_slice(&self.context);
        input.extend_from_slice(window);

        let outputs = self
            .session
            .run(vec![
                runtime_onnx::single_f32_input(
                    self.input_name.clone(),
                    vec![1, SILERO_CONTEXT_SAMPLES + SILERO_WINDOW_SAMPLES],
                    input.clone(),
                )
                .map_err(silero_onnx_invalid)?,
                runtime_onnx::single_f32_input("state", vec![2, 1, 128], self.state.clone())
                    .map_err(silero_onnx_invalid)?,
                runtime_onnx::single_i64_input("sr", vec![1], vec![SILERO_SAMPLE_RATE as i64])
                    .map_err(silero_onnx_invalid)?,
            ])
            .map_err(silero_onnx_source)?;

        let probability = if let Some(output_name) = self.output_name.as_deref() {
            runtime_onnx::f32_output_by_name_or_index(&outputs, output_name, 0)
                .map_err(silero_onnx_invalid)?
        } else {
            runtime_onnx::first_f32_output(&outputs).map_err(silero_onnx_invalid)?
        };
        let probability = probability.values.first().copied().ok_or_else(|| {
            DetectError::InvalidArgument("silero ONNX probability output was empty".to_string())
        })?;

        let next_state = runtime_onnx::f32_output_by_name_or_index(&outputs, "", 1)
            .map_err(silero_onnx_invalid)?;
        if next_state.values.len() != SILERO_STATE_VALUES {
            return Err(DetectError::InvalidArgument(format!(
                "silero ONNX state output must contain {SILERO_STATE_VALUES} f32 values, got {}",
                next_state.values.len()
            )));
        }
        self.state.copy_from_slice(&next_state.values);
        self.context
            .copy_from_slice(&input[input.len() - SILERO_CONTEXT_SAMPLES..]);
        Ok(probability)
    }
}

#[cfg(feature = "silero-vad")]
fn validate_onnx_metadata(
    metadata: &runtime_onnx::OnnxSessionMetadata,
    input_name: &str,
    output_name: Option<&str>,
) -> Result<()> {
    let input = metadata
        .inputs
        .iter()
        .find(|input| input.name == input_name)
        .ok_or_else(|| {
            DetectError::InvalidArgument(format!(
                "silero ONNX input `{input_name}` was not found; available inputs: {}",
                metadata
                    .inputs
                    .iter()
                    .map(|input| input.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        })?;
    if input.element_type != Some(runtime_onnx::OnnxTensorElementType::F32) {
        return Err(DetectError::InvalidArgument(format!(
            "silero ONNX input `{input_name}` must be f32"
        )));
    }
    for required in ["state", "sr"] {
        if !metadata.inputs.iter().any(|input| input.name == required) {
            return Err(DetectError::InvalidArgument(format!(
                "silero ONNX model is missing required `{required}` input"
            )));
        }
    }
    if let Some(output_name) = output_name {
        let output = metadata
            .outputs
            .iter()
            .find(|output| output.name == output_name)
            .ok_or_else(|| {
                DetectError::InvalidArgument(format!(
                    "silero ONNX output `{output_name}` was not found; available outputs: {}",
                    metadata
                        .outputs
                        .iter()
                        .map(|output| output.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            })?;
        if output.element_type != Some(runtime_onnx::OnnxTensorElementType::F32) {
            return Err(DetectError::InvalidArgument(format!(
                "silero ONNX output `{output_name}` must be f32"
            )));
        }
    } else if !metadata
        .outputs
        .iter()
        .any(|output| output.element_type == Some(runtime_onnx::OnnxTensorElementType::F32))
    {
        return Err(DetectError::InvalidArgument(
            "silero ONNX model must expose at least one f32 output".to_string(),
        ));
    }
    Ok(())
}

#[cfg(feature = "silero-vad")]
fn silero_onnx_source(error: runtime_onnx::OnnxRuntimeError) -> DetectError {
    DetectError::Source(format!("silero ONNX runtime error: {error}"))
}

#[cfg(feature = "silero-vad")]
fn silero_onnx_invalid(error: runtime_onnx::OnnxRuntimeError) -> DetectError {
    DetectError::InvalidArgument(format!("silero ONNX tensor error: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vad_test_support::{vad_request, DetectRequest};

    #[derive(Debug)]
    struct MockSileroRunner {
        probabilities: Vec<f32>,
        calls: usize,
    }

    /// Replays `probabilities` one per window from the last reset, then reports silence.
    impl SileroProbabilityRunner for MockSileroRunner {
        fn reset(&mut self) {
            self.calls = 0;
        }

        fn window_probability(&mut self, _window: &[f32]) -> Result<f32> {
            let probability = self.probabilities.get(self.calls).copied().unwrap_or(0.0);
            self.calls += 1;
            Ok(probability)
        }
    }

    #[test]
    fn silero_timestamps_detect_speech_with_hysteresis() {
        let detector = detector();
        let probabilities = vec![
            0.1, 0.1, 0.6, 0.65, 0.7, 0.72, 0.74, 0.73, 0.7, 0.65, 0.4, 0.4, 0.3, 0.2, 0.1, 0.1,
            0.1, 0.1,
        ];
        let segments = detector
            .detect_from_probabilities(&probabilities, probabilities.len() * SILERO_WINDOW_SAMPLES)
            .expect("timestamps");

        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].start_seconds, 0.034);
        assert_eq!(segments[0].end_seconds, 0.414);
        assert_eq!(segments[0].score, 0.74);
    }

    #[test]
    fn silero_timestamps_reject_non_finite_probabilities() {
        let error = detector()
            .detect_from_probabilities(&[0.1, f32::NAN, 0.7], 3 * SILERO_WINDOW_SAMPLES)
            .expect_err("non-finite probability should fail");

        assert!(error.to_string().contains("probabilities must be finite"));
    }

    #[test]
    fn silero_timestamps_filters_short_speech() {
        let detector = detector();
        let probabilities = vec![0.1, 0.6, 0.7, 0.1, 0.1, 0.1, 0.1];
        let segments = detector
            .detect_from_probabilities(&probabilities, probabilities.len() * SILERO_WINDOW_SAMPLES)
            .expect("timestamps");

        assert!(segments.is_empty());
    }

    #[test]
    fn silero_timestamps_splits_at_max_speech() {
        let detector = SileroTimestampDetector {
            max_speech_duration_seconds: 0.45,
            ..detector()
        };
        let probabilities = vec![0.7; 40];
        let segments = detector
            .detect_from_probabilities(&probabilities, probabilities.len() * SILERO_WINDOW_SAMPLES)
            .expect("timestamps");

        assert!(segments.len() > 1, "expected split spans, got {segments:?}");
        assert!(segments.iter().all(|segment| segment.score == 0.7));
    }

    #[test]
    fn silero_provider_uses_onnx_probabilities() {
        let probabilities = vec![
            0.1, 0.1, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1,
        ];
        let mut provider = SileroVadTranscriptionProvider::new_for_runner(
            detector(),
            Box::new(MockSileroRunner {
                probabilities,
                calls: 0,
            }),
            vec!["sileroVadThreshold=0.5".to_string()],
        );
        let response = provider.detect_request(vad_request(1.0)).expect("detect");

        assert_eq!(provider.provider_id(), "silero-vad");
        assert_eq!(response.segments.len(), 1);
        assert_eq!(response.segments[0].score, 0.7);
        assert!(response
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic == "sileroVadProbabilityWindows=32"));
        assert!(response
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic == "native Silero VAD completed"));
        assert!(response
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic == "sileroVadThreshold=0.5"));
    }

    #[test]
    fn silero_provider_resets_state_per_detection() {
        let probabilities = vec![
            0.1, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.1, 0.1, 0.1, 0.1,
        ];
        let mut provider = SileroVadTranscriptionProvider::new_for_runner(
            detector(),
            Box::new(MockSileroRunner {
                probabilities,
                calls: 0,
            }),
            Vec::new(),
        );
        let first = provider.detect_request(vad_request(1.0)).expect("first");
        let second = provider.detect_request(vad_request(1.0)).expect("second");

        assert_eq!(first.segments, second.segments);
    }

    #[test]
    fn silero_provider_rejects_invalid_audio_shape() {
        let mut request = vad_request(1.0);
        request.audio.sample_rate = 8_000;
        let mut provider = SileroVadTranscriptionProvider::new_for_runner(
            detector(),
            Box::new(MockSileroRunner {
                probabilities: vec![0.1],
                calls: 0,
            }),
            Vec::new(),
        );
        let error = provider.detect_request(request).expect_err("should reject");

        assert!(error.to_string().contains("16000 Hz mono audio"));

        let mut request = vad_request(1.0);
        request.audio.channels = 2;
        let error = provider.detect_request(request).expect_err("should reject");

        assert!(error.to_string().contains("channels=2"));
    }

    #[cfg(feature = "silero-vad")]
    #[test]
    #[ignore]
    fn silero_real_onnx_smoke_from_env() {
        let Some(path) = std::env::var_os("NATIVE_WHISPERX_SILERO_ONNX") else {
            return;
        };
        let options = SileroVadOptions {
            model_path: PathBuf::from(path),
            input_name: None,
            output_name: None,
            threshold: 0.5,
            max_speech_duration_seconds: 30.0,
            min_speech_duration_ms: 250,
            min_silence_duration_ms: 100,
            speech_pad_ms: 30,
        };
        let mut provider =
            SileroVadTranscriptionProvider::from_options(options, Vec::new()).expect("provider");
        let mut request = vad_request(2.0);
        for sample in &mut request.audio.samples[8_000..24_000] {
            *sample = 0.2;
        }
        let response = provider.detect_request(request).expect("detect");

        assert!(!response.segments.is_empty());
    }

    fn detector() -> SileroTimestampDetector {
        SileroTimestampDetector {
            threshold: 0.5,
            max_speech_duration_seconds: 30.0,
            min_speech_duration_ms: 250,
            min_silence_duration_ms: 100,
            speech_pad_ms: 30,
        }
    }
}
