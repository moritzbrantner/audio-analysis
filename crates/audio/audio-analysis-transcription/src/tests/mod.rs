//! Crate tests, one module per pipeline concern. Fixtures used by several of them live here.

mod alignment;
mod audio_input;
mod batching;
mod candle_options;
mod diarization;
mod native_whisper_smoke;
mod pipeline;
mod speaker_assignment;
mod vad_chunks;
mod whisperx;

use std::fs;
use std::path::{Path, PathBuf};

use media_core::{
    DetectError, Result, TranscriptSegmentContract, TranscriptWordContract, TranscriptionContract,
};

use super::*;

#[derive(Default)]
struct MockAsrProvider;

impl AudioTranscriptionProvider for MockAsrProvider {
    fn provider_id(&self) -> &str {
        "mock-asr"
    }

    fn transcribe(&mut self, request: AsrRequest) -> Result<AsrResponse> {
        let received_evidence =
            format!("mockAsrSpeechEvidence={}", request.speech_evidence.as_str());
        let segments = request
            .chunks
            .iter()
            .enumerate()
            .map(|(index, chunk)| {
                TranscriptSegmentContract::new(index as u64, " hello ")
                    .with_time_range(Some(0.0), Some(chunk.end_seconds - chunk.start_seconds))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(AsrResponse {
            model_id: request.model_id,
            language: request
                .task
                .output_language_hint()
                .map(str::to_string)
                .or(request.language),
            transcript: transcription_from_segments(
                request.audio.source,
                Some("en".to_string()),
                segments,
            )
            .map_err(|error| DetectError::InvalidArgument(error.to_string()))?,
            diagnostics: vec!["mock ASR completed".to_string(), received_evidence],
        })
    }
}

#[derive(Clone)]
struct FixedVadProvider {
    segments: Vec<SpeechSpan>,
}

impl VoiceActivityDetector for FixedVadProvider {
    fn provider_id(&self) -> &str {
        "fixed-vad"
    }

    fn detect_speech(
        &mut self,
        _audio: &SpeakerAudio<'_>,
        _options: &VadOptions,
    ) -> Result<VadResponse> {
        Ok(VadResponse {
            segments: self.segments.clone(),
            diagnostics: vec!["fixed VAD completed".to_string()],
        })
    }
}

#[derive(Default)]
struct RecordingObserver {
    events: Vec<TranscriptionPipelineEvent>,
    progress: Vec<(String, f64)>,
}

impl TranscriptionPipelineObserver for RecordingObserver {
    fn observe(&mut self, event: TranscriptionPipelineEvent) {
        self.events.push(event);
    }

    fn stage_progress(&mut self, stage: &str, fraction: f64) {
        self.progress.push((stage.to_string(), fraction));
    }
}

struct MockDiarizationProvider;

impl TranscriptDiarizationProvider for MockDiarizationProvider {
    fn provider_id(&self) -> &str {
        "mock-diarization"
    }

    fn diarize(
        &mut self,
        _audio: LoadedAudio,
        _transcript: &TranscriptionContract,
        options: &DiarizationOptions,
    ) -> Result<SpeakerDiarizationResponse> {
        Ok(SpeakerDiarizationResponse {
            accepted: true,
            operation: "audio.speakers.diarize".to_string(),
            model_id: options.model_id.clone(),
            runtime: audio_analysis_speakers::AudioRuntime::Imported,
            segments: vec![SpeakerSegmentPrediction {
                speaker: "SPEAKER_00".to_string(),
                start_seconds: 0.0,
                end_seconds: 1.0,
                score: Some(0.9),
            }],
            speaker_embeddings: None,
            diagnostics: Vec::new(),
        })
    }
}

fn sample_request() -> TranscriptionPipelineRequest {
    let mut samples = vec![0.0; 16_000];
    for sample in &mut samples[1_000..5_000] {
        *sample = 0.1;
    }
    TranscriptionPipelineRequest {
        source: TranscriptionSource::Samples {
            samples,
            sample_rate: 16_000,
            channels: 1,
            source: Some("synthetic".to_string()),
        },
        provider: TranscriptionProviderSelection::CandleWhisper(CandleWhisperOptions::default()),
        vad: TranscriptionVadOptions {
            detection: VadOptions {
                min_speech_seconds: 0.01,
                ..VadOptions::default()
            },
            ..TranscriptionVadOptions::default()
        },
        alignment: AlignmentOptions::default(),
        diarization: DiarizationOptions::default(),
        output: TranscriptionOutputOptions::default(),
    }
}

fn batch_test_request(options: CandleWhisperOptions) -> TranscriptionPipelineRequest {
    // A 0.2 s chunk size keeps the three 0.2 s test chunks apart.
    let mut request = TranscriptionPipelineRequest {
        provider: TranscriptionProviderSelection::CandleWhisper(options),
        ..sample_request()
    };
    request.vad.detection.max_chunk_seconds = Some(0.2);
    request
}

fn diarization_response_for_tests(
    segments: Vec<SpeakerSegmentPrediction>,
) -> SpeakerDiarizationResponse {
    SpeakerDiarizationResponse {
        accepted: true,
        operation: "audio.speakers.diarize".to_string(),
        model_id: "test-speakers".to_string(),
        runtime: audio_analysis_speakers::AudioRuntime::Imported,
        segments,
        speaker_embeddings: None,
        diagnostics: Vec::new(),
    }
}

fn transcript_with_words(
    words: Vec<(&str, f64, f64)>,
) -> std::result::Result<TranscriptionContract, Box<dyn std::error::Error>> {
    let segment_end = words
        .iter()
        .map(|(_, _, end_seconds)| *end_seconds)
        .fold(2.0_f64, f64::max);
    let mut segment = TranscriptSegmentContract::new(
        0,
        words
            .iter()
            .map(|(word, _, _)| *word)
            .collect::<Vec<_>>()
            .join(" "),
    )
    .with_time_range(Some(0.0), Some(segment_end))?;
    for (text, start_seconds, end_seconds) in words {
        segment.push_word(
            TranscriptWordContract::new(text)
                .with_time_range(Some(start_seconds), Some(end_seconds))?,
        )?;
    }
    Ok(transcription_from_segments(
        None,
        Some("en".to_string()),
        vec![segment],
    )?)
}

#[cfg(all(feature = "alignment", feature = "candle"))]
fn write_tiny_wav2vec2_bundle(root: &Path) {
    use candle_core::{Device, Tensor};
    use std::collections::HashMap;

    fs::write(
        root.join("config.json"),
        serde_json::json!({
            "model_type": "wav2vec2",
            "architectures": ["Wav2Vec2ForCTC"],
            "vocab_size": 10,
            "word_delimiter_token": "|",
            "hidden_size": 1,
            "num_hidden_layers": 0,
            "num_attention_heads": 1,
            "intermediate_size": 1,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-5,
            "feat_extract_activation": "gelu",
            "conv_dim": [1],
            "conv_stride": [1],
            "conv_kernel": [1],
            "conv_bias": false,
            "num_conv_pos_embeddings": 0,
            "num_conv_pos_embedding_groups": 1
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        root.join("tokenizer.json"),
        serde_json::json!({
            "version": "1.0",
            "word_delimiter_token": "|",
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "[PAD]": 0,
                    "H": 1,
                    "E": 2,
                    "L": 3,
                    "O": 4,
                    "|": 5,
                    "W": 6,
                    "R": 7,
                    "D": 8,
                    "<unk>": 9
                },
                "unk_token": "<unk>"
            }
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        root.join("preprocessor_config.json"),
        serde_json::json!({
            "sampling_rate": 16000,
            "do_normalize": false,
            "return_attention_mask": false
        })
        .to_string(),
    )
    .unwrap();

    let device = Device::Cpu;
    let mut tensors = HashMap::new();
    tensors.insert(
        "wav2vec2.feature_extractor.conv_layers.0.conv.weight".to_string(),
        Tensor::new(&[1.0f32], &device)
            .unwrap()
            .reshape((1, 1, 1))
            .unwrap(),
    );
    tensors.insert(
        "wav2vec2.feature_projection.layer_norm.weight".to_string(),
        Tensor::new(&[1.0f32], &device).unwrap(),
    );
    tensors.insert(
        "wav2vec2.feature_projection.layer_norm.bias".to_string(),
        Tensor::new(&[0.0f32], &device).unwrap(),
    );
    tensors.insert(
        "wav2vec2.feature_projection.projection.weight".to_string(),
        Tensor::new(&[1.0f32], &device)
            .unwrap()
            .reshape((1, 1))
            .unwrap(),
    );
    tensors.insert(
        "wav2vec2.feature_projection.projection.bias".to_string(),
        Tensor::new(&[0.0f32], &device).unwrap(),
    );
    tensors.insert(
        "lm_head.weight".to_string(),
        Tensor::new(&[0.0f32; 10], &device)
            .unwrap()
            .reshape((10, 1))
            .unwrap(),
    );
    tensors.insert(
        "lm_head.bias".to_string(),
        Tensor::new(&[0.0f32; 10], &device).unwrap(),
    );
    candle_core::safetensors::save(&tensors, root.join("model.safetensors")).unwrap();
}
