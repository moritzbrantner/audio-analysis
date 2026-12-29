//! Speaker diarization options and providers.

use super::*;

struct PanickingDiarizationProvider {
    called: bool,
}

#[cfg(feature = "diarization")]
struct MockOnnxDiarizationProvider;

#[cfg(feature = "diarization")]
impl TranscriptDiarizationProvider for MockOnnxDiarizationProvider {
    fn provider_id(&self) -> &str {
        "mock-onnx-diarization"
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
            runtime: audio_analysis_speakers::AudioRuntime::Onnx,
            segments: vec![audio_analysis_speakers::SpeakerSegmentPrediction {
                speaker: "SPEAKER_ONNX".to_string(),
                start_seconds: 0.0,
                end_seconds: 1.0,
                score: Some(0.9),
            }],
            speaker_embeddings: None,
            diagnostics: Vec::new(),
        })
    }
}

impl TranscriptDiarizationProvider for PanickingDiarizationProvider {
    fn provider_id(&self) -> &str {
        "panicking-diarization"
    }

    fn diarize(
        &mut self,
        _audio: LoadedAudio,
        _transcript: &TranscriptionContract,
        _options: &DiarizationOptions,
    ) -> Result<SpeakerDiarizationResponse> {
        self.called = true;
        panic!("diarization provider should not be called for invalid options");
    }
}

#[cfg(feature = "diarization")]
fn sine_into(samples: &mut [f32], sample_rate: u32, start_seconds: f32, freq_hz: f32) {
    for (offset, sample) in samples.iter_mut().enumerate() {
        let t = start_seconds + offset as f32 / sample_rate as f32;
        *sample = (2.0 * std::f32::consts::PI * freq_hz * t).sin() * 0.5;
    }
}

#[cfg(feature = "diarization")]
fn two_profile_loaded_audio() -> LoadedAudio {
    let sample_rate = 16_000;
    let mut samples = vec![0.0_f32; sample_rate as usize * 2];
    let first_start = (0.20 * sample_rate as f32) as usize;
    let first_end = (0.50 * sample_rate as f32) as usize;
    let second_start = (1.00 * sample_rate as f32) as usize;
    let second_end = (1.40 * sample_rate as f32) as usize;
    sine_into(
        &mut samples[first_start..first_end],
        sample_rate,
        0.20,
        220.0,
    );
    sine_into(
        &mut samples[second_start..second_end],
        sample_rate,
        1.00,
        1_200.0,
    );
    LoadedAudio {
        samples,
        sample_rate,
        channels: 1,
        source: Some("synthetic-two-speaker".to_string()),
    }
}

#[cfg(all(feature = "diarization", feature = "onnx"))]
fn local_16khz_wav_samples(
    path: &Path,
) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.sample_rate != 16_000 {
        return Err(format!(
            "DIARIZATION_AUDIO_PATH must be 16 kHz WAV, got {} Hz",
            spec.sample_rate
        )
        .into());
    }
    if spec.channels == 0 {
        return Err("DIARIZATION_AUDIO_PATH WAV channel count must be non-zero".into());
    }
    let interleaved = match spec.sample_format {
        hound::SampleFormat::Float => {
            if spec.bits_per_sample != 32 {
                return Err("float DIARIZATION_AUDIO_PATH WAV must be 32-bit".into());
            }
            reader
                .samples::<f32>()
                .collect::<std::result::Result<Vec<_>, _>>()?
        }
        hound::SampleFormat::Int if spec.bits_per_sample <= 16 => reader
            .samples::<i16>()
            .map(|sample| sample.map(|value| value as f32 / 32_768.0))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 2_f32.powi(spec.bits_per_sample as i32 - 1);
            reader
                .samples::<i32>()
                .map(|sample| sample.map(|value| value as f32 / scale))
                .collect::<std::result::Result<Vec<_>, _>>()?
        }
    };
    let channels = spec.channels as usize;
    let samples = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(channels)
            .map(|frame| frame.iter().copied().sum::<f32>() / channels as f32)
            .collect()
    };
    if samples.is_empty() {
        return Err("DIARIZATION_AUDIO_PATH WAV must contain samples".into());
    }
    if !samples.iter().all(|sample| sample.is_finite()) {
        return Err("DIARIZATION_AUDIO_PATH WAV samples must be finite".into());
    }
    Ok(samples)
}

#[test]
fn diarization_options_reject_invalid_speaker_bounds() {
    let mut options = DiarizationOptions {
        speaker: SpeakerDiarizationOptions {
            min_speakers: Some(0),
            ..SpeakerDiarizationOptions::default()
        },
        ..DiarizationOptions::default()
    };
    assert!(validate_diarization_options(&options)
        .unwrap_err()
        .to_string()
        .contains("invalid_request"));

    options = DiarizationOptions {
        speaker: SpeakerDiarizationOptions {
            max_speakers: Some(0),
            ..SpeakerDiarizationOptions::default()
        },
        ..DiarizationOptions::default()
    };
    assert!(validate_diarization_options(&options)
        .unwrap_err()
        .to_string()
        .contains("invalid_request"));

    options = DiarizationOptions {
        speaker: SpeakerDiarizationOptions {
            min_speakers: Some(3),
            max_speakers: Some(2),
            ..SpeakerDiarizationOptions::default()
        },
        ..DiarizationOptions::default()
    };
    assert!(validate_diarization_options(&options)
        .unwrap_err()
        .to_string()
        .contains("invalid_request"));

    options = DiarizationOptions {
        speaker: SpeakerDiarizationOptions {
            min_speakers: Some(1),
            max_speakers: Some(2),
            ..SpeakerDiarizationOptions::default()
        },
        ..DiarizationOptions::default()
    };
    validate_diarization_options(&options).unwrap();
}

#[test]
fn diarization_options_keep_flat_json_shape_with_speaker_owned_contract() {
    let options: DiarizationOptions = serde_json::from_value(serde_json::json!({
        "enabled": true,
        "modelId": "native-speakers",
        "speakerEmbeddingModelBundle": "/models/speaker",
        "speakerEmbeddingModelFile": "speaker.onnx",
        "speakerEmbeddingInputName": "waveform",
        "speakerEmbeddingOutputName": "embedding",
        "speakerEmbeddingDimension": 192,
        "speakerEmbeddingSampleRate": 16000,
        "returnSpeakerEmbeddings": true,
        "minSpeakers": 1,
        "maxSpeakers": 2,
        "assignmentPolicy": "strictContained"
    }))
    .unwrap();

    assert!(options.enabled);
    assert_eq!(options.model_id, "native-speakers");
    assert_eq!(
        options.speaker_embedding_model_bundle.as_deref(),
        Some(Path::new("/models/speaker"))
    );
    assert_eq!(
        options.speaker_embedding_model_file.as_deref(),
        Some("speaker.onnx")
    );
    assert_eq!(
        options.speaker_embedding_input_name.as_deref(),
        Some("waveform")
    );
    assert_eq!(
        options.speaker_embedding_output_name.as_deref(),
        Some("embedding")
    );
    assert_eq!(options.speaker_embedding_dimension, Some(192));
    assert_eq!(options.speaker_embedding_sample_rate, Some(16_000));
    assert!(options.return_speaker_embeddings);
    assert_eq!(options.min_speakers, Some(1));
    assert_eq!(options.max_speakers, Some(2));
    assert_eq!(
        options.assignment_policy,
        SpeakerAssignmentPolicy::StrictContained
    );

    let value = serde_json::to_value(&options).unwrap();
    assert_eq!(value["enabled"], true);
    assert_eq!(value["modelId"], "native-speakers");
    assert_eq!(value["assignmentPolicy"], "strictContained");
    assert!(value.get("speaker").is_none());
}

#[test]
fn default_build_exposes_speakers_owned_diarization_response_types() {
    fn accepts_speakers_response(_: audio_analysis_speakers::SpeakerDiarizationResponse) {}

    let response = SpeakerDiarizationResponse {
        accepted: true,
        operation: "audio.speakers.diarize".to_string(),
        model_id: "fixture".to_string(),
        runtime: audio_analysis_speakers::AudioRuntime::Imported,
        segments: vec![SpeakerSegmentPrediction {
            speaker: "speaker_0".to_string(),
            start_seconds: 0.0,
            end_seconds: 1.0,
            score: None,
        }],
        speaker_embeddings: None,
        diagnostics: Vec::new(),
    };

    accepts_speakers_response(response);
}

#[test]
#[cfg(feature = "diarization")]
fn speech_spans_from_transcript_prefers_aligned_words(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let transcript = transcript_with_words(vec![("hello", 0.2, 0.5), ("world", 1.0, 1.4)])?;

    let spans = speech_spans_from_transcript(&transcript, 2.0)?;

    assert_eq!(spans.len(), 2);
    assert_eq!(spans[0].start_seconds, 0.2);
    assert_eq!(spans[0].end_seconds, 0.5);
    assert_eq!(spans[1].start_seconds, 1.0);
    assert_eq!(spans[1].end_seconds, 1.4);
    assert!(spans[0].start_seconds < spans[1].start_seconds);
    assert!(spans
        .iter()
        .all(|span| span.score.is_finite() && span.score > 0.0));
    Ok(())
}

#[test]
#[cfg(feature = "diarization")]
fn speech_spans_from_transcript_falls_back_to_segments(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let first = TranscriptSegmentContract::new(0, "hello").with_time_range(Some(0.2), Some(0.5))?;
    let second =
        TranscriptSegmentContract::new(1, "world").with_time_range(Some(1.0), Some(1.4))?;
    let transcript =
        transcription_from_segments(None, Some("en".to_string()), vec![second, first])?;

    let spans = speech_spans_from_transcript(&transcript, 2.0)?;

    assert_eq!(spans.len(), 2);
    assert_eq!(spans[0].start_seconds, 0.2);
    assert_eq!(spans[0].end_seconds, 0.5);
    assert_eq!(spans[1].start_seconds, 1.0);
    assert_eq!(spans[1].end_seconds, 1.4);
    Ok(())
}

#[test]
#[cfg(feature = "diarization")]
fn speech_spans_from_transcript_rejects_out_of_range_timing(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let transcript = transcript_with_words(vec![("hello", 0.2, 2.000_01)])?;

    let error = speech_spans_from_transcript(&transcript, 2.0)
        .unwrap_err()
        .to_string();

    assert!(error.contains("invalid_request"));
    Ok(())
}

#[cfg(feature = "alignment")]
struct AlignmentAwareDiarizationProvider {
    saw_aligned_words: bool,
}

#[cfg(feature = "alignment")]
impl TranscriptDiarizationProvider for AlignmentAwareDiarizationProvider {
    fn provider_id(&self) -> &str {
        "alignment-aware-diarization"
    }

    fn diarize(
        &mut self,
        _audio: LoadedAudio,
        transcript: &TranscriptionContract,
        options: &DiarizationOptions,
    ) -> Result<SpeakerDiarizationResponse> {
        self.saw_aligned_words = transcript.segments.iter().any(|segment| {
            segment.words().iter().any(|word| {
                word.start_seconds().is_some()
                    && word.end_seconds().is_some()
                    && word.confidence().is_some()
            })
        });
        assert!(
            self.saw_aligned_words,
            "diarization should receive transcript word timings from alignment"
        );
        let mut response = diarization_response_for_tests(vec![SpeakerSegmentPrediction {
            speaker: "SPEAKER_ALIGNED".to_string(),
            start_seconds: 0.0,
            end_seconds: 1.0,
            score: Some(0.95),
        }]);
        response.model_id = options.model_id.clone();
        Ok(response)
    }
}

#[test]
fn native_pipeline_reports_diarization_diagnostics() {
    let mut request = sample_request();
    request.diarization = DiarizationOptions {
        enabled: true,
        speaker: SpeakerDiarizationOptions {
            min_speakers: Some(2),
            max_speakers: Some(3),
            ..SpeakerDiarizationOptions::default()
        },
    };
    let mut vad = EnergyVoiceActivityDetector;
    let mut asr = MockAsrProvider;
    let mut diarizer = MockDiarizationProvider;

    let response =
        run_transcription_pipeline(request, &mut vad, &mut asr, None, Some(&mut diarizer)).unwrap();

    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "diarizationProvider=mock-diarization"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "diarizationSegmentCount=1"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "diarizationSpeakerCount=1"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "diarizationMinSpeakers=2"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "diarizationSpeakerBoundsApplied=true"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "diarizationSpeakerCountBelowRequestedMin=1/2"));
}

#[test]
fn native_pipeline_reports_cpu_devices_for_vad_and_diarization() {
    let mut request = sample_request();
    request.vad.enabled = true;
    request.diarization.enabled = true;
    let mut vad = EnergyVoiceActivityDetector;
    let mut diarizer = MockDiarizationProvider;

    let response = run_transcription_pipeline(
        request.clone(),
        &mut vad,
        &mut MockAsrProvider,
        None,
        Some(&mut diarizer),
    )
    .unwrap();
    let count = |key: &str| {
        response
            .diagnostics
            .iter()
            .filter(|item| item.as_str() == key)
            .count()
    };
    assert_eq!(count("vadDevice=cpu"), 1);
    assert_eq!(count("diarizationDevice=cpu"), 1);

    request.vad.enabled = false;
    request.diarization.enabled = false;
    let response =
        run_transcription_pipeline(request, &mut vad, &mut MockAsrProvider, None, None).unwrap();
    assert!(!response
        .diagnostics
        .iter()
        .any(|item| item.starts_with("vadDevice=") || item.starts_with("diarizationDevice=")));
}

#[cfg(feature = "diarization")]
#[test]
fn native_pipeline_reports_onnx_diarization_diagnostics() {
    let mut request = sample_request();
    request.diarization = DiarizationOptions {
        enabled: true,
        speaker: SpeakerDiarizationOptions {
            speaker_embedding_model_bundle: Some(PathBuf::from("speaker-model")),
            speaker_embedding_dimension: Some(2),
            ..SpeakerDiarizationOptions::default()
        },
        ..DiarizationOptions::default()
    };
    let mut vad = EnergyVoiceActivityDetector;
    let mut asr = MockAsrProvider;
    let mut diarizer = MockOnnxDiarizationProvider;

    let response =
        run_transcription_pipeline(request, &mut vad, &mut asr, None, Some(&mut diarizer)).unwrap();

    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "diarizationRuntime=onnx"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "speakerEmbeddingProvider=onnx"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "speakerEmbeddingDimension=2"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "diarizationBaseline=false"));
    assert!(!response
        .diagnostics
        .iter()
        .any(|item| item == "diarizationBaseline=heuristic-native"));
    assert_eq!(
        response.transcript.segments[0].speaker.as_deref(),
        Some("SPEAKER_ONNX")
    );
}

#[cfg(feature = "diarization")]
#[test]
fn native_onnx_diarization_missing_bundle_returns_setup_error() {
    let mut request = sample_request();
    request.diarization = DiarizationOptions {
        enabled: true,
        speaker: SpeakerDiarizationOptions {
            speaker_embedding_model_bundle: Some(PathBuf::from(
                "/definitely/missing/onnx-speaker-model",
            )),
            speaker_embedding_dimension: Some(2),
            ..SpeakerDiarizationOptions::default()
        },
        ..DiarizationOptions::default()
    };
    let mut vad = EnergyVoiceActivityDetector;
    let mut asr = MockAsrProvider;
    let mut diarizer = NativeSpeakerDiarizationProvider;

    let error = run_native_transcription_pipeline(request, &mut vad, &mut asr, Some(&mut diarizer))
        .unwrap_err()
        .to_string();

    assert!(error.contains("setup_error"));
    assert!(error.contains("ONNX speaker embedding"));
}

#[cfg(all(feature = "diarization", feature = "onnx"))]
#[test]
#[ignore = "requires RUN_NATIVE_SPEAKER_MODEL_TESTS=1 and caller-owned local ONNX speaker model/audio"]
fn native_onnx_diarization_smoke_when_requested(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    if std::env::var("RUN_NATIVE_SPEAKER_MODEL_TESTS").as_deref() != Ok("1") {
        eprintln!("skipping native ONNX diarization smoke; set RUN_NATIVE_SPEAKER_MODEL_TESTS=1");
        return Ok(());
    }

    let bundle_path = std::env::var_os("SPEAKER_EMBEDDING_MODEL_BUNDLE")
        .map(PathBuf::from)
        .ok_or("SPEAKER_EMBEDDING_MODEL_BUNDLE is required")?;
    let audio_path = std::env::var_os("DIARIZATION_AUDIO_PATH")
        .map(PathBuf::from)
        .ok_or("DIARIZATION_AUDIO_PATH is required")?;
    let embedding_dimension = std::env::var("SPEAKER_EMBEDDING_DIMENSION")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(192);
    let model_file = optional_smoke_env_value(std::env::var("SPEAKER_EMBEDDING_MODEL_FILE").ok());
    let input_name = optional_smoke_env_value(std::env::var("SPEAKER_EMBEDDING_INPUT_NAME").ok());
    let output_name = optional_smoke_env_value(std::env::var("SPEAKER_EMBEDDING_OUTPUT_NAME").ok());
    let model_path = resolve_onnx_smoke_model_path(&bundle_path, model_file.as_deref())?;
    eprintln!("speakerEmbeddingResolvedModelPath={}", model_path.display());
    eprintln!("speakerEmbeddingExpectedDimension={embedding_dimension}");
    eprintln!(
        "speakerEmbeddingConfiguredInputName={}",
        input_name.as_deref().unwrap_or("<auto>")
    );
    eprintln!(
        "speakerEmbeddingConfiguredOutputName={}",
        output_name.as_deref().unwrap_or("<auto>")
    );
    let static_metadata = runtime_onnx::inspect_model_metadata(&model_path)?;
    eprintln!("onnxStaticMetadata=ok");
    for diagnostic in runtime_onnx::inspect_model_graph_diagnostics(&model_path)? {
        eprintln!("{diagnostic}");
    }
    eprintln!(
        "onnxLoadMode={}",
        std::env::var("ONNX_RUNTIME_LOAD_MODE").unwrap_or_else(|_| "file".to_string())
    );
    eprintln!(
        "onnxRuntimeDylib={}",
        if std::env::var_os("ORT_DYLIB_PATH").is_some() {
            "set"
        } else {
            "unset"
        }
    );
    if let Some(input) = static_metadata.inputs.first() {
        eprintln!("speakerEmbeddingStaticInputName={}", input.name);
        eprintln!(
            "speakerEmbeddingStaticInputDimensions={}",
            format_onnx_smoke_dimensions(&input.dimensions)
        );
    }
    if let Some(output) = static_metadata.outputs.first() {
        eprintln!("speakerEmbeddingStaticOutputName={}", output.name);
        eprintln!(
            "speakerEmbeddingStaticOutputDimensions={}",
            format_onnx_smoke_dimensions(&output.dimensions)
        );
    }
    eprintln!(
        "onnxSessionOptions=cpu-single-threaded,no-memory-pattern,graph-optimization-disabled"
    );
    let samples = local_16khz_wav_samples(&audio_path)?;
    let duration_seconds = samples.len() as f64 / 16_000.0;
    let midpoint = (duration_seconds / 2.0).clamp(1.0 / 16_000.0, duration_seconds);
    let first_end = midpoint.min(duration_seconds);
    let second_start = first_end;
    let second_end = duration_seconds;

    let mut request = TranscriptionPipelineRequest {
        source: TranscriptionSource::Samples {
            samples,
            sample_rate: 16_000,
            channels: 1,
            source: Some(audio_path.to_string_lossy().into_owned()),
        },
        provider: TranscriptionProviderSelection::CandleWhisper(CandleWhisperOptions::default()),
        vad: TranscriptionVadOptions::default(),
        alignment: AlignmentOptions::default(),
        diarization: DiarizationOptions {
            enabled: true,
            speaker: SpeakerDiarizationOptions {
                speaker_embedding_model_bundle: Some(bundle_path),
                speaker_embedding_model_file: model_file,
                speaker_embedding_input_name: input_name,
                speaker_embedding_output_name: output_name,
                speaker_embedding_dimension: Some(embedding_dimension),
                speaker_embedding_sample_rate: Some(16_000),
                assignment_policy: SpeakerAssignmentPolicy::StrictContained,
                ..SpeakerDiarizationOptions::default()
            },
            ..DiarizationOptions::default()
        },
        output: TranscriptionOutputOptions::default(),
    };
    if second_end > second_start {
        request.vad.enabled = true;
    }

    let segments = if second_end > second_start {
        vec![
            SpeechSpan::new(0.0, first_end, 1.0)?,
            SpeechSpan::new(second_start, second_end, 1.0)?,
        ]
    } else {
        vec![SpeechSpan::new(0.0, first_end, 1.0)?]
    };
    let mut vad = FixedVadProvider { segments };
    let mut asr = MockAsrProvider;
    let mut diarizer = NativeSpeakerDiarizationProvider;

    let response =
        run_native_transcription_pipeline(request, &mut vad, &mut asr, Some(&mut diarizer))?;
    eprintln!("{}", response.diagnostics.join("\n"));

    assert!(response.accepted);
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "diarizationRuntime=onnx"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "speakerEmbeddingProvider=onnx"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == &format!("speakerEmbeddingDimension={embedding_dimension}")));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "diarizationBaseline=false"));
    assert!(response.transcript.segments.iter().all(|segment| segment
        .speaker
        .as_deref()
        .is_some_and(|speaker| { !speaker.trim().is_empty() })));
    normalize_transcription_contract(response.transcript.clone())
        .map_err(|error| format!("transcript speaker assignment must validate: {error}"))?;
    Ok(())
}

#[cfg(all(feature = "diarization", feature = "onnx"))]
fn optional_smoke_env_value(value: Option<String>) -> Option<String> {
    value.filter(|value| !value.trim().is_empty())
}

#[cfg(all(feature = "diarization", feature = "onnx"))]
fn resolve_onnx_smoke_model_path(
    bundle_path: &Path,
    model_file: Option<&str>,
) -> std::result::Result<PathBuf, Box<dyn std::error::Error>> {
    let model_file = model_file.unwrap_or("model.onnx");
    if bundle_path.is_file() {
        return Ok(bundle_path.to_path_buf());
    }
    #[cfg(feature = "model-bundles")]
    {
        let manifest_path = bundle_path.join("manifest.json");
        if manifest_path.is_file() {
            let bundle = model_runtime::ModelBundle::load(&manifest_path)?;
            for file in bundle.manifest.files.values() {
                if file.remote_path == model_file
                    || file.remote_path.ends_with(model_file)
                    || file.local_path.ends_with(model_file)
                {
                    if let Some(path) = bundle.file_path(&file.remote_path) {
                        return Ok(path);
                    }
                }
            }
        }
    }
    Ok(bundle_path.join(model_file))
}

#[cfg(all(feature = "diarization", feature = "onnx"))]
fn format_onnx_smoke_dimensions(dimensions: &[runtime_onnx::OnnxDimension]) -> String {
    let values = dimensions
        .iter()
        .map(|dimension| match dimension {
            runtime_onnx::OnnxDimension::Fixed(value) => value.to_string(),
            runtime_onnx::OnnxDimension::Symbolic(value) => value.clone(),
            runtime_onnx::OnnxDimension::Unknown => "unknown".to_string(),
        })
        .collect::<Vec<_>>()
        .join(",");
    format!("[{values}]")
}

#[test]
fn native_pipeline_diarization_invalid_bounds_errors_before_provider() {
    let mut request = sample_request();
    request.diarization = DiarizationOptions {
        enabled: true,
        speaker: SpeakerDiarizationOptions {
            min_speakers: Some(3),
            max_speakers: Some(2),
            ..SpeakerDiarizationOptions::default()
        },
    };
    let mut vad = EnergyVoiceActivityDetector;
    let mut asr = MockAsrProvider;
    let mut diarizer = PanickingDiarizationProvider { called: false };

    let error = run_transcription_pipeline(request, &mut vad, &mut asr, None, Some(&mut diarizer))
        .unwrap_err()
        .to_string();

    assert!(error.contains("invalid_request"));
    assert!(!diarizer.called);
}

#[test]
#[cfg(not(feature = "diarization"))]
fn native_diarization_without_feature_still_reports_no_provider() {
    let mut request = sample_request();
    request.diarization.enabled = true;
    let mut vad = EnergyVoiceActivityDetector;
    let mut asr = MockAsrProvider;

    let error = run_transcription_pipeline(request, &mut vad, &mut asr, None, None)
        .unwrap_err()
        .to_string();

    assert!(error.contains("setup_error"));
    assert!(error.contains("no diarization provider is available"));
}

#[test]
#[cfg(feature = "diarization")]
fn native_speaker_diarization_provider_uses_transcript_spans_when_available(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let samples = (0..32_000)
        .map(|index| if index % 80 < 40 { 0.2 } else { -0.2 })
        .collect::<Vec<_>>();
    let audio = LoadedAudio {
        samples,
        sample_rate: 16_000,
        channels: 1,
        source: Some("synthetic".to_string()),
    };
    let transcript = transcript_with_words(vec![("hello", 0.20, 0.50), ("world", 1.00, 1.40)])?;
    let options = DiarizationOptions {
        enabled: true,
        speaker: SpeakerDiarizationOptions {
            model_id: "requested-native-speakers".to_string(),
            ..SpeakerDiarizationOptions::default()
        },
        ..DiarizationOptions::default()
    };
    let mut provider = NativeSpeakerDiarizationProvider;

    let response = provider.diarize(audio, &transcript, &options)?;

    assert_eq!(response.model_id, "requested-native-speakers");
    assert_eq!(
        response.runtime,
        audio_analysis_speakers::AudioRuntime::Heuristic
    );
    assert_eq!(response.segments.len(), 2);
    assert!((response.segments[0].start_seconds - 0.20).abs() < 0.001);
    assert!((response.segments[0].end_seconds - 0.50).abs() < 0.001);
    assert!((response.segments[1].start_seconds - 1.00).abs() < 0.001);
    assert!((response.segments[1].end_seconds - 1.40).abs() < 0.001);
    assert!(response
        .segments
        .iter()
        .all(|segment| segment.speaker.starts_with("speaker_")));
    Ok(())
}

#[test]
#[cfg(feature = "diarization")]
fn native_speaker_diarization_provider_applies_exact_speaker_bounds(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let audio = two_profile_loaded_audio();
    let transcript = transcript_with_words(vec![("hello", 0.20, 0.50), ("world", 1.00, 1.40)])?;
    let options = DiarizationOptions {
        enabled: true,
        speaker: SpeakerDiarizationOptions {
            min_speakers: Some(2),
            max_speakers: Some(2),
            ..SpeakerDiarizationOptions::default()
        },
        ..DiarizationOptions::default()
    };
    let mut provider = NativeSpeakerDiarizationProvider;

    let response = provider.diarize(audio, &transcript, &options)?;
    let speakers = response
        .segments
        .iter()
        .map(|segment| segment.speaker.clone())
        .collect::<std::collections::BTreeSet<_>>();

    assert_eq!(speakers.len(), 2, "{:?}", response.segments);
    assert!(speakers.contains("speaker_0"));
    assert!(speakers.contains("speaker_1"));
    Ok(())
}

#[test]
#[cfg(feature = "diarization")]
fn native_speaker_diarization_provider_applies_max_one_bound(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let audio = two_profile_loaded_audio();
    let transcript = transcript_with_words(vec![("hello", 0.20, 0.50), ("world", 1.00, 1.40)])?;
    let options = DiarizationOptions {
        enabled: true,
        speaker: SpeakerDiarizationOptions {
            max_speakers: Some(1),
            ..SpeakerDiarizationOptions::default()
        },
        ..DiarizationOptions::default()
    };
    let mut provider = NativeSpeakerDiarizationProvider;

    let response = provider.diarize(audio, &transcript, &options)?;
    let speakers = response
        .segments
        .iter()
        .map(|segment| segment.speaker.clone())
        .collect::<std::collections::BTreeSet<_>>();

    assert_eq!(speakers.len(), 1, "{:?}", response.segments);
    assert!(speakers.contains("speaker_0"));
    Ok(())
}

#[test]
#[cfg(feature = "diarization")]
fn native_speaker_diarization_provider_falls_back_without_transcript_timing(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let samples = (0..16_000)
        .map(|index| {
            if (1_000..8_000).contains(&index) {
                0.2
            } else {
                0.0
            }
        })
        .collect::<Vec<_>>();
    let audio = LoadedAudio {
        samples,
        sample_rate: 16_000,
        channels: 1,
        source: Some("synthetic".to_string()),
    };
    let segment = TranscriptSegmentContract::new(0, "hello without timing");
    let transcript = transcription_from_segments(None, Some("en".to_string()), vec![segment])?;
    let options = DiarizationOptions {
        enabled: true,
        speaker: SpeakerDiarizationOptions {
            model_id: "fallback-native-speakers".to_string(),
            ..SpeakerDiarizationOptions::default()
        },
        ..DiarizationOptions::default()
    };
    let mut provider = NativeSpeakerDiarizationProvider;

    let response = provider.diarize(audio, &transcript, &options)?;

    assert_eq!(response.model_id, "fallback-native-speakers");
    assert_eq!(response.operation, "audio.speakers.diarize");
    assert_eq!(
        response.runtime,
        audio_analysis_speakers::AudioRuntime::Heuristic
    );
    assert!(!response.segments.is_empty());
    Ok(())
}

#[test]
fn native_translate_allows_diarization_with_segment_timings() {
    let mut request = sample_request();
    request.provider = TranscriptionProviderSelection::CandleWhisper(CandleWhisperOptions {
        task: TranscriptionTask::Translate,
        ..CandleWhisperOptions::default()
    });
    request.diarization.enabled = true;
    let mut vad = EnergyVoiceActivityDetector;
    let mut asr = MockAsrProvider;
    let mut diarizer = MockDiarizationProvider;

    let response =
        run_native_transcription_pipeline(request, &mut vad, &mut asr, Some(&mut diarizer))
            .unwrap();

    assert!(response.diarization.is_some());
    assert_eq!(
        response.transcript.segments[0].speaker.as_deref(),
        Some("SPEAKER_00")
    );
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "asrTask=translate"));
}

#[test]
#[cfg(feature = "alignment")]
fn native_pipeline_runs_alignment_before_diarization() {
    let temp = tempfile::tempdir().expect("tempdir");
    write_tiny_wav2vec2_bundle(temp.path());
    let mut request = sample_request();
    request.alignment = AlignmentOptions {
        enabled: true,
        model_bundle: Some(temp.path().to_path_buf()),
        ..AlignmentOptions::default()
    };
    request.diarization.enabled = true;
    let mut vad = EnergyVoiceActivityDetector;
    let mut asr = MockAsrProvider;
    let mut diarizer = AlignmentAwareDiarizationProvider {
        saw_aligned_words: false,
    };

    let response =
        run_native_transcription_pipeline(request, &mut vad, &mut asr, Some(&mut diarizer))
            .unwrap();

    assert!(diarizer.saw_aligned_words);
    assert!(response.diarization.is_some());
    let word = &response.transcript.segments[0].words()[0];
    assert!(word.start_seconds().is_some());
    assert!(word.end_seconds().is_some());
    assert_eq!(word.speaker.as_deref(), Some("SPEAKER_ALIGNED"));
    assert_eq!(
        response.transcript.segments[0].speaker.as_deref(),
        Some("SPEAKER_ALIGNED")
    );
}

#[cfg(feature = "diarization")]
#[test]
fn spectral_diarization_reports_its_share_of_the_speech() {
    let audio = LoadedAudio {
        samples: (0..64_000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect(),
        sample_rate: 16_000,
        channels: 1,
        source: None,
    };
    let segment = |index, start, end| {
        TranscriptSegmentContract::new(index, "words")
            .with_time_range(Some(start), Some(end))
            .unwrap()
    };
    let transcript = crate::transcription_from_segments(
        None,
        None,
        vec![segment(0, 0.0, 1.0), segment(1, 1.5, 3.5)],
    )
    .unwrap();
    let options = DiarizationOptions::default();
    let mut observer = RecordingObserver::default();

    let observed = NativeSpeakerDiarizationProvider
        .diarize_with_observer(audio.clone(), &transcript, &options, &mut observer)
        .unwrap();

    let fractions = observer
        .progress
        .iter()
        .map(|(stage, fraction)| {
            assert_eq!(stage, "diarization");
            *fraction
        })
        .collect::<Vec<_>>();
    assert!(fractions.len() >= 2 && fractions.windows(2).all(|pair| pair[0] <= pair[1]));
    assert!((fractions.last().unwrap() - 1.0).abs() < 1e-3);
    let plain = NativeSpeakerDiarizationProvider
        .diarize(audio, &transcript, &options)
        .unwrap();
    assert_eq!(observed, plain);
}
