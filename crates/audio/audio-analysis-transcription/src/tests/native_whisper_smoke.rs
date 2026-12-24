//! Opt-in Whisper runs with caller-owned models.

#[cfg(feature = "candle")]
use super::*;

#[cfg(feature = "candle")]
#[test]
fn real_tiny_whisper_bundle_runs_greedy_sampling_and_beam_paths_when_requested() {
    if std::env::var("RUN_CANDLE_WHISPER_DECODE_TESTS").as_deref() != Ok("1") {
        eprintln!("skipping native Whisper decode smoke; set RUN_CANDLE_WHISPER_DECODE_TESTS=1");
        return;
    }
    let bundle = std::env::var_os("CANDLE_WHISPER_TINY_BUNDLE")
        .map(PathBuf::from)
        .expect("CANDLE_WHISPER_TINY_BUNDLE is required for the decode smoke");
    let mut provider = ReusableCandleWhisperTranscriber::new(CandleWhisperOptions {
        model_id: "openai/whisper-tiny.en".to_string(),
        language: Some("en".to_string()),
        device: NativeDevicePreference::Cpu,
        compute_type: CandleWhisperComputeType::Fp32,
        model_bundle: Some(bundle),
        model_cache_only: true,
        batch_chunks: false,
        max_batch_size: Some(1),
        ..CandleWhisperOptions::default()
    });
    let request = || AsrRequest {
        audio: LoadedAudio {
            samples: vec![0.0; 16_000],
            sample_rate: 16_000,
            channels: 1,
            source: Some("decode-smoke".to_string()),
        },
        chunks: vec![SpeechSpan::new(0.0, 1.0, 1.0).unwrap()],
        task: TranscriptionTask::Transcribe,
        language: Some("en".to_string()),
        model_id: "openai/whisper-tiny.en".to_string(),
        speech_evidence: Default::default(),
    };
    let paths = [
        (
            CandleWhisperDecodeConfig::default(),
            "decodeStrategy=greedy",
        ),
        (
            CandleWhisperDecodeConfig {
                temperature_schedule: vec![0.2],
                best_of: 2,
                seed: 7,
                ..CandleWhisperDecodeConfig::default()
            },
            "decodeStrategy=temperatureSampling",
        ),
        (
            CandleWhisperDecodeConfig {
                beam_size: 2,
                patience: 1.0,
                length_penalty: 1.0,
                ..CandleWhisperDecodeConfig::default()
            },
            "decodeStrategy=beamSearch",
        ),
    ];

    for (decode, expected_diagnostic) in paths {
        let response = provider
            .transcribe_with_decode_config(request(), decode)
            .expect("configured native Whisper execution path should run");
        assert!(response
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic == expected_diagnostic));
    }
}

#[cfg(feature = "candle")]
#[test]
#[ignore = "requires caller-owned CANDLE_WHISPER_Q8_BUNDLE and CANDLE_WHISPER_Q8_WAV resources"]
fn real_q8_whisper_bundle_transcribes_short_fixture_with_valid_contract() {
    let bundle = std::env::var_os("CANDLE_WHISPER_Q8_BUNDLE")
        .map(PathBuf::from)
        .expect("CANDLE_WHISPER_Q8_BUNDLE is required for the Q8 smoke");
    let audio_path = std::env::var_os("CANDLE_WHISPER_Q8_WAV")
        .map(PathBuf::from)
        .expect("CANDLE_WHISPER_Q8_WAV is required for the Q8 smoke");
    let audio =
        LoadedAudio::mono_16khz_from_source(&TranscriptionSource::Path { path: audio_path })
            .expect("Q8 smoke fixture must be readable mono-compatible WAV audio");
    let duration = audio.duration_seconds().min(10.0);
    let mut provider = ReusableCandleWhisperTranscriber::new(CandleWhisperOptions {
        model_id: "openai/whisper-tiny.en".to_string(),
        language: Some("en".to_string()),
        device: NativeDevicePreference::Cpu,
        compute_type: CandleWhisperComputeType::Int8,
        model_bundle: Some(bundle),
        model_cache_only: true,
        batch_chunks: true,
        max_batch_size: Some(2),
        decode_runtime: CandleWhisperDecodeRuntime::ActiveRowTensorBatch,
        ..CandleWhisperOptions::default()
    });
    let response = provider
        .transcribe(AsrRequest {
            audio,
            chunks: vec![SpeechSpan::new(0.0, duration, 1.0).unwrap()],
            task: TranscriptionTask::Transcribe,
            language: Some("en".to_string()),
            model_id: "openai/whisper-tiny.en".to_string(),
            speech_evidence: Default::default(),
        })
        .expect("Q8 Whisper smoke transcription should run");

    response
        .transcript
        .validate_strict()
        .expect("Q8 Whisper smoke must return a valid transcript contract");
    for expected in ["computeType=int8", "modelFormat=gguf-q8_0"] {
        assert!(response
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic == expected));
    }
    assert!(response
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.starts_with("cacheReuse=")));
    assert!(response
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.starts_with("phaseTiming.asrSeconds=")));
}

#[cfg(all(feature = "alignment", feature = "candle", feature = "model-bundles"))]
fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from)
}

#[cfg(all(feature = "alignment", feature = "candle", feature = "model-bundles"))]
fn write_default_alignment_smoke_wav(path: &Path) -> std::result::Result<(), hound::Error> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for index in 0..16_000 {
        let sample = if (1_000..8_000).contains(&index) {
            16_384i16
        } else {
            0i16
        };
        writer.write_sample(sample)?;
    }
    writer.finalize()
}

#[cfg(all(feature = "alignment", feature = "candle", feature = "model-bundles"))]
fn default_alignment_smoke_audio_path(
    temp: &Path,
) -> std::result::Result<PathBuf, Box<dyn std::error::Error>> {
    if let Some(path) =
        env_path("ALIGNMENT_AUDIO_PATH").or_else(|| env_path("TRANSCRIPTION_AUDIO_PATH"))
    {
        return Ok(path);
    }

    let repo_sample = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../vendor/whisper.cpp/samples/jfk.wav");
    if repo_sample.exists() {
        return Ok(repo_sample);
    }

    let generated = temp.join("default-alignment-smoke.wav");
    write_default_alignment_smoke_wav(&generated)?;
    Ok(generated)
}

#[cfg(all(feature = "alignment", feature = "candle", feature = "model-bundles"))]
fn resolve_alignment_smoke_bundle_candidate(path: &Path) -> Option<PathBuf> {
    let candidates = [
        path.to_path_buf(),
        path.join("main"),
        path.join("wav2vec2-base-960h"),
        path.join("wav2vec2-base-960h/main"),
        path.join("facebook--wav2vec2-base-960h"),
        path.join("facebook--wav2vec2-base-960h/main"),
        path.join("models--facebook--wav2vec2-base-960h"),
    ];
    candidates
        .into_iter()
        .find(|candidate| native_wav2vec2_bundle::resolve_wav2vec2_bundle_paths(candidate).is_ok())
}

#[cfg(all(feature = "alignment", feature = "candle", feature = "model-bundles"))]
fn default_alignment_smoke_bundle(
    temp: &Path,
) -> std::result::Result<(PathBuf, &'static str), Box<dyn std::error::Error>> {
    if let Some(bundle) = env_path("ALIGNMENT_MODEL_BUNDLE") {
        return Ok((bundle, "ALIGNMENT_MODEL_BUNDLE"));
    }

    if let Some(model_dir) = env_path("ALIGNMENT_MODEL_DIR") {
        if let Some(bundle) = resolve_alignment_smoke_bundle_candidate(&model_dir) {
            return Ok((bundle, "ALIGNMENT_MODEL_DIR"));
        }
        return Err(format!(
            "ALIGNMENT_MODEL_DIR did not contain a supported wav2vec2 bundle: {}",
            model_dir.display()
        )
        .into());
    }

    if let Some(xdg_data_home) = env_path("XDG_DATA_HOME") {
        let smoke_models = xdg_data_home.join("video-analysis-smoke/models");
        if let Some(bundle) = resolve_alignment_smoke_bundle_candidate(&smoke_models) {
            return Ok((bundle, "default-xdg-data-home"));
        }
    }

    if let Some(home) = env_path("HOME") {
        let smoke_models = home.join(".local/share/video-analysis-smoke/models");
        if let Some(bundle) = resolve_alignment_smoke_bundle_candidate(&smoke_models) {
            return Ok((bundle, "default-home-local-share"));
        }
    }

    let generated = temp.join("default-wav2vec2-bundle");
    fs::create_dir_all(&generated)?;
    write_tiny_wav2vec2_bundle(&generated);
    Ok((generated, "generated-tiny-bundle"))
}

#[test]
#[ignore]
fn native_whisper_hf_cache_smoke() {
    if std::env::var("RUN_NATIVE_WHISPER_MODEL_CACHE_TESTS").as_deref() != Ok("1") {
        eprintln!(
            "skipping native Whisper HF cache smoke; set RUN_NATIVE_WHISPER_MODEL_CACHE_TESTS=1"
        );
        return;
    }
    #[cfg(not(all(feature = "candle", feature = "model-bundles")))]
    panic!("native Whisper HF cache smoke requires candle,model-bundles features");

    #[cfg(all(feature = "candle", feature = "model-bundles"))]
    {
        let audio_path = std::env::var_os("TRANSCRIPTION_AUDIO_PATH")
            .map(PathBuf::from)
            .expect("TRANSCRIPTION_AUDIO_PATH is required");
        let model_dir = std::env::var_os("TRANSCRIPTION_MODEL_DIR")
            .map(PathBuf::from)
            .expect("TRANSCRIPTION_MODEL_DIR is required");
        let model_id =
            std::env::var("TRANSCRIPTION_MODEL_ID").unwrap_or_else(|_| "tiny.en".to_string());
        let response = transcribe(TranscriptionPipelineRequest {
            source: TranscriptionSource::Path { path: audio_path },
            provider: TranscriptionProviderSelection::CandleWhisper(CandleWhisperOptions {
                model_id,
                device: NativeDevicePreference::Cpu,
                language: Some("en".to_string()),
                model_dir: Some(model_dir),
                model_cache_only: true,
                ..CandleWhisperOptions::default()
            }),
            vad: TranscriptionVadOptions::default(),
            alignment: AlignmentOptions {
                enabled: false,
                ..AlignmentOptions::default()
            },
            diarization: DiarizationOptions::default(),
            output: TranscriptionOutputOptions::default(),
        })
        .expect("native Candle Whisper HF cache transcription should run");
        eprintln!("{}", response.diagnostics.join("\n"));
        assert!(response.accepted);
        assert!(response
            .diagnostics
            .iter()
            .any(|item| item == "asrModelSource=hugging-face-cache"));
        assert!(response
            .diagnostics
            .iter()
            .any(|item| item.starts_with("asrModelResolved=")));
    }
}

#[test]
#[ignore]
fn candle_whisper_cuda_smoke_when_requested() {
    if std::env::var("RUN_NATIVE_TRANSCRIPTION_TESTS").as_deref() != Ok("1") {
        eprintln!("skipping native transcription smoke; set RUN_NATIVE_TRANSCRIPTION_TESTS=1");
        return;
    }
    #[cfg(not(all(feature = "candle", feature = "cuda", feature = "model-bundles")))]
    panic!("native transcription smoke requires candle,cuda,model-bundles features");

    #[cfg(all(feature = "candle", feature = "cuda", feature = "model-bundles"))]
    {
        let bundle = std::env::var_os("TRANSCRIPTION_MODEL_BUNDLE")
            .map(PathBuf::from)
            .expect("TRANSCRIPTION_MODEL_BUNDLE is required");
        let audio_path = std::env::var_os("TRANSCRIPTION_AUDIO_PATH")
            .map(PathBuf::from)
            .expect("TRANSCRIPTION_AUDIO_PATH is required");
        let response = transcribe(TranscriptionPipelineRequest {
            source: TranscriptionSource::Path { path: audio_path },
            provider: TranscriptionProviderSelection::CandleWhisper(CandleWhisperOptions {
                model_id: "openai/whisper-tiny".to_string(),
                device: NativeDevicePreference::Cuda,
                language: Some("en".to_string()),
                model_bundle: Some(bundle),
                ..CandleWhisperOptions::default()
            }),
            vad: TranscriptionVadOptions::default(),
            alignment: AlignmentOptions::default(),
            diarization: DiarizationOptions::default(),
            output: TranscriptionOutputOptions::default(),
        })
        .expect("native Candle Whisper CUDA transcription should run");
        eprintln!("{}", response.diagnostics.join("\n"));
        assert!(response.accepted);
        assert!(response
            .diagnostics
            .iter()
            .any(|item| item == "provider=candle-whisper"));
        assert!(response
            .diagnostics
            .iter()
            .any(|item| item == "device=cuda:0"));
        assert!(response
            .diagnostics
            .iter()
            .any(|item| item.starts_with("modelId=")));
        assert!(response
            .diagnostics
            .iter()
            .any(|item| item.starts_with("bundle=")));
        assert!(response
            .diagnostics
            .iter()
            .any(|item| item.starts_with("chunkCount=")));
        assert!(response.diagnostics.iter().any(|item| item == "cuda=true"));
        assert!(
            response
                .transcript
                .text
                .as_deref()
                .is_some_and(|text| !text.trim().is_empty())
                || !response.transcript.segments.is_empty()
        );
    }
}

#[test]
#[ignore]
fn candle_whisper_cuda_translate_smoke_when_requested() {
    if std::env::var("RUN_NATIVE_TRANSLATION_TESTS").as_deref() != Ok("1") {
        eprintln!("skipping native translation smoke; set RUN_NATIVE_TRANSLATION_TESTS=1");
        return;
    }
    #[cfg(not(all(feature = "candle", feature = "cuda", feature = "model-bundles")))]
    panic!("native translation smoke requires candle,cuda,model-bundles features");

    #[cfg(all(feature = "candle", feature = "cuda", feature = "model-bundles"))]
    {
        let bundle = std::env::var_os("TRANSCRIPTION_MODEL_BUNDLE")
            .map(PathBuf::from)
            .expect("TRANSCRIPTION_MODEL_BUNDLE is required");
        let audio_path = std::env::var_os("TRANSCRIPTION_AUDIO_PATH")
            .map(PathBuf::from)
            .expect("TRANSCRIPTION_AUDIO_PATH is required");
        let response = transcribe(TranscriptionPipelineRequest {
            source: TranscriptionSource::Path { path: audio_path },
            provider: TranscriptionProviderSelection::CandleWhisper(CandleWhisperOptions {
                model_id: "openai/whisper-tiny".to_string(),
                task: TranscriptionTask::Translate,
                device: NativeDevicePreference::Cuda,
                model_bundle: Some(bundle),
                ..CandleWhisperOptions::default()
            }),
            vad: TranscriptionVadOptions::default(),
            alignment: AlignmentOptions {
                enabled: false,
                ..AlignmentOptions::default()
            },
            diarization: DiarizationOptions::default(),
            output: TranscriptionOutputOptions::default(),
        })
        .expect("native Candle Whisper CUDA translation should run");
        eprintln!("{}", response.diagnostics.join("\n"));
        assert!(response.accepted);
        assert!(response
            .diagnostics
            .iter()
            .any(|item| item == "provider=candle-whisper"));
        assert!(response
            .diagnostics
            .iter()
            .any(|item| item == "device=cuda:0"));
        assert!(response
            .diagnostics
            .iter()
            .any(|item| item == "asrTask=translate"));
        assert!(response
            .diagnostics
            .iter()
            .any(|item| item == "translationRuntime=whisper-task"));
        assert_eq!(response.transcript.language.as_deref(), Some("en"));
        assert!(
            response
                .transcript
                .text
                .as_deref()
                .is_some_and(|text| !text.trim().is_empty())
                || !response.transcript.segments.is_empty()
        );
    }
}

#[test]
#[ignore]
fn ctc_alignment_wav2vec2_smoke_when_requested() {
    if matches!(
        std::env::var("RUN_NATIVE_ALIGNMENT_TESTS").as_deref(),
        Ok("0" | "false" | "FALSE")
    ) {
        eprintln!("skipping native alignment smoke; RUN_NATIVE_ALIGNMENT_TESTS disables it");
        return;
    }
    #[cfg(not(all(feature = "candle", feature = "alignment", feature = "model-bundles")))]
    panic!("native alignment smoke requires candle,alignment,model-bundles features");

    #[cfg(all(feature = "candle", feature = "alignment", feature = "model-bundles"))]
    {
        let temp = tempfile::tempdir().expect("alignment smoke tempdir should be created");
        let (bundle, bundle_source) = default_alignment_smoke_bundle(temp.path())
            .expect("alignment smoke should resolve a default wav2vec2 bundle");
        let audio_path = default_alignment_smoke_audio_path(temp.path())
            .expect("alignment smoke should resolve a default WAV path");
        let layout = native_wav2vec2_bundle::inspect_wav2vec2_bundle_layout(&bundle)
            .expect("alignment smoke should inspect wav2vec2 bundle layout");
        eprintln!(
            "alignment smoke defaults: bundleSource={bundle_source} bundle={} audio={}",
            bundle.display(),
            audio_path.display()
        );
        eprintln!("wav2vec2 layout report: {layout:#?}");
        let transcript_text = std::env::var("ALIGNMENT_TRANSCRIPT_TEXT")
            .unwrap_or_else(|_| "hello world".to_string());
        let audio =
            LoadedAudio::mono_16khz_from_source(&TranscriptionSource::Path { path: audio_path })
                .expect("alignment smoke requires readable WAV audio");
        let segment = TranscriptSegmentContract::new(0, transcript_text.clone())
            .with_time_range(
                Some(0.0),
                Some(audio.duration_seconds().clamp(1.0 / 16_000.0, 1.0)),
            )
            .expect("alignment smoke transcript timing should validate");
        let transcript = transcription_from_segments(None, Some("en".to_string()), vec![segment])
            .expect("alignment smoke transcript should validate");
        let request = AlignmentRequest {
            audio,
            transcript,
            language: Some("en".to_string()),
            model_id: default_alignment_model(),
        };
        let mut aligner = CtcForcedAligner {
            options: AlignmentOptions {
                enabled: true,
                model_bundle: Some(bundle),
                return_char_alignments: true,
                ..AlignmentOptions::default()
            },
        };
        let response = aligner
            .align(request)
            .expect("native wav2vec2/CTC alignment should run");
        eprintln!("{}", response.diagnostics.join("\n"));
        assert!(!response.words.is_empty());
        assert!(response
            .words
            .iter()
            .all(|word| word.end_seconds >= word.start_seconds));
        assert!(response.words.iter().all(|word| word.confidence.is_some()));
        assert!(!response.chars.is_empty());
        assert!(response
            .diagnostics
            .iter()
            .any(|item| item == "alignmentProvider=ctc-forced-aligner"));
        assert!(response
            .diagnostics
            .iter()
            .any(|item| item == "alignmentModelExecution=candle-wav2vec2"));
        assert!(response
            .diagnostics
            .iter()
            .any(|item| item == "alignmentModelSource=explicit-bundle"));
        assert!(response
            .diagnostics
            .iter()
            .any(|item| item == "alignmentInterpolateMethod=nearest"));
        assert!(response
            .diagnostics
            .iter()
            .any(|item| item == "returnCharAlignments=true"));
    }
}
