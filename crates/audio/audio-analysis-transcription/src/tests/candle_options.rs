//! Candle Whisper request options, compute types and decode controls.

use super::*;

#[test]
fn candle_whisper_options_default_to_automatic_compute_type() {
    let options = CandleWhisperOptions::default();
    assert_eq!(options.compute_type, CandleWhisperComputeType::Automatic);
    assert_eq!(options.device, NativeDevicePreference::Auto);
    assert_eq!(CandleWhisperRuntimeControls::default().cuda_device_index, 0);
    assert_eq!(
        CandleWhisperRuntimeControls::default().decoder_threads,
        None
    );
}

#[test]
fn candle_whisper_decode_validation_rejects_invalid_search_combinations() {
    let invalid = [
        CandleWhisperDecodeConfig {
            temperature_schedule: vec![f64::NAN],
            ..CandleWhisperDecodeConfig::default()
        },
        CandleWhisperDecodeConfig {
            best_of: 0,
            ..CandleWhisperDecodeConfig::default()
        },
        CandleWhisperDecodeConfig {
            beam_size: 0,
            ..CandleWhisperDecodeConfig::default()
        },
        CandleWhisperDecodeConfig {
            patience: 2.0,
            ..CandleWhisperDecodeConfig::default()
        },
        CandleWhisperDecodeConfig {
            length_penalty: -1.0,
            ..CandleWhisperDecodeConfig::default()
        },
    ];

    for config in invalid {
        assert!(matches!(
            config.validate(),
            Err(DetectError::InvalidArgument(_))
        ));
    }
}

#[test]
fn candle_whisper_beam_search_and_sampling_share_one_fallback_schedule() {
    // faster-whisper: beam_size applies at temperature 0, best_of at the
    // positive fallback temperatures.
    let config = CandleWhisperDecodeConfig {
        beam_size: 5,
        ..CandleWhisperDecodeConfig::default()
    };
    assert!(config.validate().is_ok());
    assert!(!config.starts_with_greedy());
    assert!(CandleWhisperDecodeConfig {
        temperature_schedule: vec![0.0],
        ..CandleWhisperDecodeConfig::default()
    }
    .validate()
    .is_ok());
}

#[test]
fn candle_whisper_default_decode_config_starts_with_batched_greedy() {
    assert!(CandleWhisperDecodeConfig::default().starts_with_greedy());
    assert!(!CandleWhisperDecodeConfig {
        temperature_schedule: vec![0.2],
        ..CandleWhisperDecodeConfig::default()
    }
    .starts_with_greedy());
    assert!(!CandleWhisperDecodeConfig {
        beam_size: 2,
        ..CandleWhisperDecodeConfig::default()
    }
    .starts_with_greedy());
}

#[test]
fn candle_whisper_decode_request_thresholds_fail_closed() {
    for config in [
        CandleWhisperDecodeRequestConfig {
            min_average_log_probability: Some(f64::NAN),
            ..CandleWhisperDecodeRequestConfig::default()
        },
        CandleWhisperDecodeRequestConfig {
            max_no_speech_probability: Some(1.1),
            ..CandleWhisperDecodeRequestConfig::default()
        },
        CandleWhisperDecodeRequestConfig {
            max_compression_ratio: Some(0.0),
            ..CandleWhisperDecodeRequestConfig::default()
        },
    ] {
        assert!(matches!(
            config.validate(),
            Err(DetectError::InvalidArgument(_))
        ));
    }
}

#[test]
fn previous_text_conditioning_rejects_independent_active_row_batches() {
    let config = CandleWhisperDecodeRequestConfig {
        condition_on_previous_text: true,
        ..CandleWhisperDecodeRequestConfig::default()
    };
    let options = CandleWhisperOptions {
        decode_runtime: CandleWhisperDecodeRuntime::ActiveRowTensorBatch,
        batch_chunks: true,
        max_batch_size: Some(2),
        ..CandleWhisperOptions::default()
    };

    assert!(matches!(
        config.validate_runtime(&options),
        Err(DetectError::InvalidArgument(_))
    ));
}

#[test]
fn candle_whisper_controlled_observer_entrypoints_are_public_and_validate_before_runtime() {
    let request = || AsrRequest {
        audio: LoadedAudio {
            samples: vec![0.0; 16],
            sample_rate: 16_000,
            channels: 1,
            source: Some("controlled-observer".to_string()),
        },
        chunks: vec![SpeechSpan::new(0.0, 0.001, 1.0).unwrap()],
        task: TranscriptionTask::Transcribe,
        language: Some("en".to_string()),
        model_id: "openai/whisper-tiny.en".to_string(),
        speech_evidence: Default::default(),
    };
    let controls = CandleWhisperRuntimeControls {
        decoder_threads: Some(0),
        ..CandleWhisperRuntimeControls::default()
    };
    let decode = CandleWhisperDecodeRequestConfig::default();
    let mut observer = RecordingObserver::default();
    let mut single = CandleWhisperTranscriber::new(CandleWhisperOptions::default());
    let mut reusable = ReusableCandleWhisperTranscriber::new(CandleWhisperOptions::default());

    let single_error = single
        .transcribe_with_runtime_controls_and_decode_request_config_and_observer(
            request(),
            controls,
            decode.clone(),
            &mut observer,
        )
        .unwrap_err();
    let reusable_error = reusable
        .transcribe_with_runtime_controls_and_decode_request_config_and_observer(
            request(),
            controls,
            decode,
            &mut observer,
        )
        .unwrap_err();

    assert!(single_error
        .to_string()
        .contains("decoder_threads must be greater than zero"));
    assert!(reusable_error
        .to_string()
        .contains("decoder_threads must be greater than zero"));
}

#[test]
fn candle_whisper_runtime_controls_serialize_as_public_request_fields() {
    let controls = CandleWhisperRuntimeControls {
        cuda_device_index: 2,
        decoder_threads: Some(3),
    };

    let encoded = serde_json::to_value(controls).unwrap();

    assert_eq!(encoded["cudaDeviceIndex"], 2);
    assert_eq!(encoded["decoderThreads"], 3);
}

#[test]
fn candle_whisper_rejects_negative_cuda_device_indices_during_request_decode() {
    let error = serde_json::from_value::<CandleWhisperRuntimeControls>(serde_json::json!({
        "cudaDeviceIndex": -1
    }))
    .unwrap_err();

    assert!(error.to_string().contains("invalid value"));
}

#[test]
fn candle_whisper_rejects_zero_decoder_threads() {
    let error = validate_candle_runtime_controls(
        &CandleWhisperOptions::default(),
        &CandleWhisperRuntimeControls {
            decoder_threads: Some(0),
            ..CandleWhisperRuntimeControls::default()
        },
    )
    .unwrap_err();

    assert!(matches!(error, DetectError::InvalidArgument(_)));
    assert!(error
        .to_string()
        .contains("decoder_threads must be greater than zero"));
}

#[test]
fn candle_whisper_cpu_rejects_nonzero_cuda_device_index() {
    let error = validate_candle_runtime_controls(
        &CandleWhisperOptions {
            device: NativeDevicePreference::Cpu,
            ..CandleWhisperOptions::default()
        },
        &CandleWhisperRuntimeControls {
            cuda_device_index: 1,
            ..CandleWhisperRuntimeControls::default()
        },
    )
    .unwrap_err();

    assert!(matches!(error, DetectError::InvalidArgument(_)));
    assert!(error
        .to_string()
        .contains("cuda_device_index 1 cannot be used with device=cpu"));
}

#[test]
fn candle_whisper_compute_type_serializes_public_values_and_aliases() {
    let options = CandleWhisperOptions {
        compute_type: CandleWhisperComputeType::Fp16,
        ..CandleWhisperOptions::default()
    };
    let encoded = serde_json::to_value(&options).unwrap();
    assert_eq!(encoded["computeType"], "fp16");

    let decoded: CandleWhisperOptions =
        serde_json::from_value(serde_json::json!({"computeType": "float32"})).unwrap();
    assert_eq!(decoded.compute_type, CandleWhisperComputeType::Fp32);

    let decoded: CandleWhisperOptions =
        serde_json::from_value(serde_json::json!({"computeType": "auto"})).unwrap();
    assert_eq!(decoded.compute_type, CandleWhisperComputeType::Automatic);

    let decoded: CandleWhisperOptions =
        serde_json::from_value(serde_json::json!({"computeType": "int8"})).unwrap();
    assert_eq!(decoded.compute_type, CandleWhisperComputeType::Int8);
    assert_eq!(
        serde_json::to_value(decoded).unwrap()["computeType"],
        "int8"
    );
}

#[test]
fn candle_whisper_compute_type_resolves_by_device() {
    assert_eq!(
        CandleWhisperComputeType::Automatic
            .resolve_for_device(true)
            .unwrap(),
        CandleWhisperComputeType::Fp16
    );
    assert_eq!(
        CandleWhisperComputeType::Fp16
            .resolve_for_device(true)
            .unwrap(),
        CandleWhisperComputeType::Fp16
    );
    assert_eq!(
        CandleWhisperComputeType::Fp32
            .resolve_for_device(true)
            .unwrap(),
        CandleWhisperComputeType::Fp32
    );
    assert_eq!(
        CandleWhisperComputeType::Automatic
            .resolve_for_device(false)
            .unwrap(),
        CandleWhisperComputeType::Fp32
    );
    assert_eq!(
        CandleWhisperComputeType::Fp32
            .resolve_for_device(false)
            .unwrap(),
        CandleWhisperComputeType::Fp32
    );
    assert_eq!(
        CandleWhisperComputeType::Int8
            .resolve_for_device(false)
            .unwrap(),
        CandleWhisperComputeType::Int8
    );
    assert!(CandleWhisperComputeType::Int8
        .resolve_for_device(true)
        .is_err());
}

#[test]
fn int8_exposes_the_exact_required_q8_bundle_files() {
    assert_eq!(
        CandleWhisperComputeType::Int8.required_bundle_files(),
        &[
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "preprocessor_config.json",
            "model.q8_0.gguf",
        ]
    );
}

#[test]
fn full_precision_compute_types_still_require_safetensors_weights() {
    for compute_type in [
        CandleWhisperComputeType::Automatic,
        CandleWhisperComputeType::Fp16,
        CandleWhisperComputeType::Fp32,
    ] {
        assert!(compute_type
            .required_bundle_files()
            .contains(&"model.safetensors"));
        assert!(!compute_type
            .required_bundle_files()
            .contains(&"model.q8_0.gguf"));
    }
}

#[cfg(feature = "candle")]
#[test]
fn candle_setup_validates_int8_against_the_q8_bundle_contract() {
    let bundle = tempfile::tempdir().unwrap();
    for file in CandleWhisperComputeType::Int8.required_bundle_files() {
        std::fs::write(bundle.path().join(file), []).unwrap();
    }
    let options = CandleWhisperOptions {
        device: NativeDevicePreference::Cpu,
        compute_type: CandleWhisperComputeType::Int8,
        model_bundle: Some(bundle.path().to_path_buf()),
        ..CandleWhisperOptions::default()
    };

    validate_candle_setup(&options, &CandleWhisperRuntimeControls::default()).unwrap();
}

#[test]
fn candle_whisper_cpu_fp16_is_rejected_clearly() {
    let error = CandleWhisperComputeType::Fp16
        .resolve_for_device(false)
        .unwrap_err()
        .to_string();

    assert!(error.contains("setup_error"));
    assert!(error.contains("fp16 requires a CUDA or Metal device"));
}

#[test]
fn only_automatic_candle_compute_type_is_setup_fallback_eligible() {
    assert!(CandleWhisperComputeType::Automatic.setup_fallback_eligible());
    assert!(!CandleWhisperComputeType::Fp16.setup_fallback_eligible());
    assert!(!CandleWhisperComputeType::Fp32.setup_fallback_eligible());
    assert!(!CandleWhisperComputeType::Int8.setup_fallback_eligible());
}

#[test]
fn provider_plan_reports_candle_primary_native_provider() {
    let plans = transcription_provider_plans();
    let candle = plans
        .iter()
        .find(|plan| plan.provider_id == "candle-whisper")
        .unwrap();
    assert!(candle.primary);
    assert!(!candle.external_runtime);
    assert!(plans
        .iter()
        .any(|plan| plan.provider_id == "whisperx-command" && !plan.primary));
}

#[test]
fn cuda_request_without_feature_returns_setup_error() {
    let mut provider = CandleWhisperTranscriber::new(CandleWhisperOptions {
        device: NativeDevicePreference::Cuda,
        ..CandleWhisperOptions::default()
    });
    let result = provider.transcribe(AsrRequest {
        audio: LoadedAudio {
            samples: vec![0.0; 16],
            sample_rate: 16_000,
            channels: 1,
            source: None,
        },
        chunks: vec![SpeechSpan::new(0.0, 0.001, 0.0).unwrap()],
        task: TranscriptionTask::Transcribe,
        language: None,
        model_id: "openai/whisper-large-v3".to_string(),
        speech_evidence: Default::default(),
    });
    let error = result.unwrap_err().to_string();
    assert!(error.contains("setup_error") || cfg!(feature = "cuda"));
}

#[test]
fn missing_model_bundle_returns_setup_error() {
    let temp = tempfile::tempdir().unwrap();
    let mut provider = CandleWhisperTranscriber::new(CandleWhisperOptions {
        model_dir: Some(temp.path().to_path_buf()),
        model_cache_only: true,
        ..CandleWhisperOptions::default()
    });
    let result = provider.transcribe(AsrRequest {
        audio: LoadedAudio {
            samples: vec![0.0; 16],
            sample_rate: 16_000,
            channels: 1,
            source: None,
        },
        chunks: vec![SpeechSpan::new(0.0, 0.001, 0.0).unwrap()],
        task: TranscriptionTask::Transcribe,
        language: None,
        model_id: "openai/whisper-large-v3".to_string(),
        speech_evidence: Default::default(),
    });
    let error = result.unwrap_err().to_string();
    assert!(error.contains("setup_error") || error.contains("unsupported_runtime"));
    assert!(error.contains("cache-only=true") || error.contains("model-bundles"));
}

#[test]
fn reusable_candle_provider_reports_unsupported_without_candle_feature() {
    #[cfg(not(feature = "candle"))]
    {
        let mut provider = ReusableCandleWhisperTranscriber::new(CandleWhisperOptions {
            model_bundle: Some(PathBuf::from("bundle")),
            ..CandleWhisperOptions::default()
        });
        let error = provider
            .transcribe(AsrRequest {
                audio: LoadedAudio {
                    samples: vec![0.0; 16],
                    sample_rate: 16_000,
                    channels: 1,
                    source: None,
                },
                chunks: vec![SpeechSpan::new(0.0, 0.001, 1.0).unwrap()],
                task: TranscriptionTask::Transcribe,
                language: Some("en".to_string()),
                model_id: "tiny.en".to_string(),
                speech_evidence: Default::default(),
            })
            .unwrap_err()
            .to_string();

        assert!(
            error.contains("unsupported_runtime") || error.contains("setup_error"),
            "{error}"
        );
        assert!(
            error.contains("candle") || error.contains("bundle"),
            "{error}"
        );
    }
}
