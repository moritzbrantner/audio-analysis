//! Chunk batching and the diagnostics it reports.

use super::*;

fn batch_test_chunks() -> Vec<SpeechSpan> {
    vec![
        SpeechSpan::new(0.0, 0.20, 1.0).unwrap(),
        SpeechSpan::new(0.20, 0.40, 1.0).unwrap(),
        SpeechSpan::new(0.40, 0.60, 1.0).unwrap(),
    ]
}

#[test]
fn batch_options_reject_zero_max_batch_size() {
    let mut vad = FixedVadProvider {
        segments: batch_test_chunks(),
    };
    let mut asr = MockAsrProvider;
    let result = run_transcription_pipeline(
        batch_test_request(CandleWhisperOptions {
            max_batch_size: Some(0),
            ..CandleWhisperOptions::default()
        }),
        &mut vad,
        &mut asr,
        None,
        None,
    );

    let error = result.unwrap_err().to_string();
    assert!(error.contains("invalid_request"));
    assert!(error.contains("max_batch_size"));
}

#[test]
fn candle_decode_runtime_defaults_to_autoregressive_kv_cache() {
    let options = CandleWhisperOptions::default();

    assert_eq!(
        options.decode_runtime,
        CandleWhisperDecodeRuntime::AutoregressiveKvCache
    );
    assert_eq!(
        options.decode_runtime.execution_id(),
        "candle-whisper-autoregressive-kv-cache"
    );
    validate_candle_batch_options(&options).unwrap();
}

#[test]
fn candle_decode_runtime_deserializes_active_row_tensor_batch() {
    let options: CandleWhisperOptions = serde_json::from_value(serde_json::json!({
        "decodeRuntime": "activeRowTensorBatch",
        "batchChunks": true,
        "maxBatchSize": 4
    }))
    .unwrap();

    assert_eq!(
        options.decode_runtime,
        CandleWhisperDecodeRuntime::ActiveRowTensorBatch
    );
    assert_eq!(
        options.decode_runtime.execution_id(),
        "candle-whisper-active-row-tensor-batch"
    );
}

#[test]
fn candle_active_row_decode_runtime_is_supported_when_batching_is_enabled() {
    let options = CandleWhisperOptions {
        decode_runtime: CandleWhisperDecodeRuntime::ActiveRowTensorBatch,
        batch_chunks: true,
        max_batch_size: Some(4),
        ..CandleWhisperOptions::default()
    };

    validate_candle_batch_options(&options).unwrap();
    assert!(options.decode_runtime.is_supported());
}

#[test]
fn candle_active_row_decode_runtime_requires_chunk_batching() {
    let options = CandleWhisperOptions {
        decode_runtime: CandleWhisperDecodeRuntime::ActiveRowTensorBatch,
        batch_chunks: false,
        max_batch_size: Some(4),
        ..CandleWhisperOptions::default()
    };

    let error = validate_candle_batch_options(&options)
        .unwrap_err()
        .to_string();
    assert!(error.contains("invalid_request"));
    assert!(error.contains("requires batch_chunks=true"));
}

#[test]
fn candle_active_row_decode_runtime_rejects_single_row_batching() {
    let options = CandleWhisperOptions {
        decode_runtime: CandleWhisperDecodeRuntime::ActiveRowTensorBatch,
        batch_chunks: true,
        max_batch_size: Some(1),
        ..CandleWhisperOptions::default()
    };

    let error = validate_candle_batch_options(&options)
        .unwrap_err()
        .to_string();
    assert!(error.contains("invalid_request"));
    assert!(error.contains("max_batch_size greater than one"));
}

#[test]
fn batch_chunking_preserves_transcript_order() {
    let mut vad = FixedVadProvider {
        segments: batch_test_chunks(),
    };
    let mut asr = MockAsrProvider;
    let response = run_transcription_pipeline(
        batch_test_request(CandleWhisperOptions {
            batch_chunks: true,
            max_batch_size: Some(2),
            ..CandleWhisperOptions::default()
        }),
        &mut vad,
        &mut asr,
        None,
        None,
    )
    .unwrap();

    let starts = response
        .transcript
        .segments
        .iter()
        .map(|segment| segment.start_seconds().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(starts, vec![0.0, 0.20, 0.40]);
}

#[test]
fn batch_chunking_reports_batch_diagnostics() {
    let mut vad = FixedVadProvider {
        segments: batch_test_chunks(),
    };
    let mut asr = MockAsrProvider;
    let response = run_transcription_pipeline(
        batch_test_request(CandleWhisperOptions {
            batch_chunks: true,
            max_batch_size: Some(2),
            ..CandleWhisperOptions::default()
        }),
        &mut vad,
        &mut asr,
        None,
        None,
    )
    .unwrap();

    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "chunkCount=3"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "batchChunks=true"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "maxBatchSize=2"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "batchCount=2"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "batchExecution=candle-whisper-autoregressive-kv-cache"));
}

#[test]
fn requested_active_row_runtime_reports_fallback_execution_without_native_proof() {
    let mut vad = FixedVadProvider {
        segments: batch_test_chunks(),
    };
    let mut asr = MockAsrProvider;
    let response = run_transcription_pipeline(
        batch_test_request(CandleWhisperOptions {
            decode_runtime: CandleWhisperDecodeRuntime::ActiveRowTensorBatch,
            batch_chunks: true,
            max_batch_size: Some(3),
            ..CandleWhisperOptions::default()
        }),
        &mut vad,
        &mut asr,
        None,
        None,
    )
    .unwrap();

    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "batchExecution=candle-whisper-autoregressive-kv-cache"));
    assert!(!response
        .diagnostics
        .iter()
        .any(|item| item == "batchExecution=candle-whisper-active-row-tensor-batch"));
}

#[test]
fn public_batch_diagnostics_do_not_claim_active_row_execution_by_request() {
    let diagnostics = candle_batch_diagnostics(
        &CandleWhisperOptions {
            decode_runtime: CandleWhisperDecodeRuntime::ActiveRowTensorBatch,
            batch_chunks: true,
            max_batch_size: Some(4),
            ..CandleWhisperOptions::default()
        },
        3,
    );

    assert!(diagnostics
        .iter()
        .any(|item| item == "batchExecution=candle-whisper-autoregressive-kv-cache"));
    assert!(!diagnostics
        .iter()
        .any(|item| item == "batchExecution=candle-whisper-active-row-tensor-batch"));
}

#[test]
fn batch_chunking_reports_unbounded_batch_diagnostics() {
    let mut vad = FixedVadProvider {
        segments: batch_test_chunks(),
    };
    let mut asr = MockAsrProvider;
    let response = run_transcription_pipeline(
        batch_test_request(CandleWhisperOptions {
            batch_chunks: true,
            max_batch_size: None,
            ..CandleWhisperOptions::default()
        }),
        &mut vad,
        &mut asr,
        None,
        None,
    )
    .unwrap();

    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "maxBatchSize=unbounded"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "batchCount=1"));
}

#[test]
fn batch_disabled_reports_sequential_diagnostics() {
    let mut vad = FixedVadProvider {
        segments: batch_test_chunks(),
    };
    let mut asr = MockAsrProvider;
    let response = run_transcription_pipeline(
        batch_test_request(CandleWhisperOptions {
            batch_chunks: false,
            max_batch_size: Some(2),
            ..CandleWhisperOptions::default()
        }),
        &mut vad,
        &mut asr,
        None,
        None,
    )
    .unwrap();

    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "batchChunks=false"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "batchCount=3"));
    assert!(response
        .diagnostics
        .iter()
        .any(|item| item == "batchExecution=candle-whisper-autoregressive-kv-cache"));
}
