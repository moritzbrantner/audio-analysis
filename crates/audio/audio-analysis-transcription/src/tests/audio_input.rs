//! Audio decoding, validation and resampling.

use super::*;

#[test]
fn empty_audio_returns_invalid_request() {
    let mut provider = CandleWhisperTranscriber::default();
    let result = provider.transcribe(AsrRequest {
        audio: LoadedAudio {
            samples: Vec::new(),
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
    assert!(error.contains("invalid_request"));
    assert!(error.contains("empty audio"));
}

#[test]
fn non_finite_audio_returns_invalid_request() {
    let mut provider = CandleWhisperTranscriber::default();
    let result = provider.transcribe(AsrRequest {
        audio: LoadedAudio {
            samples: vec![0.0, f32::NAN],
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
    assert!(error.contains("invalid_request"));
    assert!(error.contains("finite"));
}

#[cfg(not(feature = "audio-io"))]
#[test]
fn path_non_wav_returns_unsupported_runtime() {
    let result = LoadedAudio::mono_16khz_from_source(&TranscriptionSource::Path {
        path: PathBuf::from("clip.mp4"),
    });
    let error = result.unwrap_err().to_string();
    assert!(error.contains("unsupported_runtime"));
    assert!(error.contains("WAV"));
}

#[test]
fn wav_path_decodes_to_mono_16khz() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("stereo-8khz.wav");
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: 8_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&path, spec)?;
    for _ in 0..8_000 {
        writer.write_sample::<i16>(16_384)?;
        writer.write_sample::<i16>(0)?;
    }
    writer.finalize()?;

    let audio = LoadedAudio::mono_16khz_from_source(&TranscriptionSource::Path { path })?;
    assert_eq!(audio.sample_rate, 16_000);
    assert_eq!(audio.channels, 1);
    assert_eq!(audio.samples.len(), 16_000);
    assert!(audio.samples.iter().all(|sample| sample.is_finite()));
    assert!(audio.samples.iter().any(|sample| *sample > 0.20));
    Ok(())
}

#[test]
fn decode_diagnostics_report_direct_samples_route() {
    let (audio, diagnostics) =
        native_audio::mono_16khz_from_source_with_diagnostics(&TranscriptionSource::Samples {
            samples: vec![0.0, 1.0],
            sample_rate: 8_000,
            channels: 1,
            source: Some("inline".to_string()),
        })
        .unwrap();

    assert_eq!(diagnostics.decode_route, "direct-samples");
    assert_eq!(diagnostics.source_path_extension, None);
    assert_eq!(diagnostics.input_sample_rate, Some(8_000));
    assert_eq!(diagnostics.output_sample_rate, 16_000);
    assert_eq!(diagnostics.output_channels, 1);
    assert_eq!(audio.sample_rate, 16_000);
    assert_eq!(audio.channels, 1);
}

#[test]
fn decode_diagnostics_report_wav_route() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("diagnostic.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 8_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&path, spec)?;
    writer.write_sample::<i16>(16_384)?;
    writer.finalize()?;

    let (_audio, diagnostics) =
        native_audio::mono_16khz_from_source_with_diagnostics(&TranscriptionSource::Path { path })?;

    assert_eq!(diagnostics.decode_route, "native-wav-reader");
    assert_eq!(diagnostics.source_path_extension.as_deref(), Some("wav"));
    assert_eq!(diagnostics.input_sample_rate, Some(8_000));
    assert_eq!(diagnostics.output_sample_rate, 16_000);
    assert_eq!(diagnostics.output_channels, 1);
    Ok(())
}

#[test]
fn wav_path_still_uses_native_reader_without_audio_io(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("native-reader.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&path, spec)?;
    writer.write_sample::<i16>(16_384)?;
    writer.write_sample::<i16>(-16_384)?;
    writer.finalize()?;

    let audio =
        LoadedAudio::mono_16khz_from_source(&TranscriptionSource::Path { path: path.clone() })?;

    assert_eq!(audio.sample_rate, 16_000);
    assert_eq!(audio.channels, 1);
    assert_eq!(
        audio.source.as_deref(),
        Some(path.to_string_lossy().as_ref())
    );
    assert_eq!(audio.samples.len(), 2);
    assert!(audio.samples[0] > 0.49);
    assert!(audio.samples[1] < -0.49);
    Ok(())
}

#[cfg(feature = "audio-io")]
#[test]
#[ignore = "requires RUN_NATIVE_MEDIA_DECODE_TESTS=1 and a local FFmpeg-decodable media file"]
fn native_media_decode_when_requested() -> std::result::Result<(), Box<dyn std::error::Error>> {
    if std::env::var("RUN_NATIVE_MEDIA_DECODE_TESTS")
        .ok()
        .as_deref()
        != Some("1")
    {
        eprintln!("set RUN_NATIVE_MEDIA_DECODE_TESTS=1 to run native media decode smoke");
        return Ok(());
    }
    let path = std::env::var_os("TRANSCRIPTION_MEDIA_PATH")
        .map(PathBuf::from)
        .map(resolve_smoke_path)
        .ok_or("TRANSCRIPTION_MEDIA_PATH must point to a local media file")?;

    let (audio, diagnostics) =
        native_audio::mono_16khz_from_source_with_diagnostics(&TranscriptionSource::Path {
            path: path.clone(),
        })?;

    assert_eq!(audio.sample_rate, 16_000);
    assert_eq!(audio.channels, 1);
    assert!(!audio.samples.is_empty());
    assert!(audio.samples.iter().all(|sample| sample.is_finite()));
    assert_eq!(diagnostics.decode_route, "audio-io-media-decode");
    assert_eq!(diagnostics.output_sample_rate, 16_000);
    assert_eq!(diagnostics.output_channels, 1);
    assert!(diagnostics.input_sample_rate.is_some());
    assert_eq!(
        audio.source.as_deref(),
        Some(path.to_string_lossy().as_ref())
    );
    Ok(())
}

#[cfg(feature = "audio-io")]
#[test]
fn selected_media_pipeline_transcribes_distinguishable_tracks_and_preserves_default() {
    use audio_analysis_io::{
        is_ffmpeg_available, is_ffprobe_available, write_two_audio_stream_test_media,
    };

    if !(is_ffmpeg_available() && is_ffprobe_available()) {
        eprintln!("skipping selected-media test because ffmpeg/ffprobe is unavailable");
        return;
    }

    #[derive(Default)]
    struct FrequencyAsr;

    impl AudioTranscriptionProvider for FrequencyAsr {
        fn provider_id(&self) -> &str {
            "frequency-asr"
        }

        fn transcribe(&mut self, request: AsrRequest) -> Result<AsrResponse> {
            let crossings = request
                .audio
                .samples
                .windows(2)
                .filter(|window| window[0] <= 0.0 && window[1] > 0.0)
                .count();
            let label = if crossings > 120 { "high" } else { "low" };
            let segment = TranscriptSegmentContract::new(0, label)
                .with_time_range(Some(0.0), Some(request.audio.duration_seconds()))
                .map_err(|error| DetectError::InvalidArgument(error.to_string()))?;
            Ok(AsrResponse {
                model_id: request.model_id,
                language: Some("en".to_string()),
                transcript: transcription_from_segments(
                    request.audio.source,
                    Some("en".to_string()),
                    vec![segment],
                )
                .map_err(|error| DetectError::InvalidArgument(error.to_string()))?,
                diagnostics: Vec::new(),
            })
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("two-audio-streams.mkv");
    write_two_audio_stream_test_media(&path).unwrap();

    let run = |selection| {
        let mut request = sample_request();
        request.source = match selection {
            Some(audio_stream) => TranscriptionSource::Media {
                path: path.clone(),
                audio_stream,
            },
            None => TranscriptionSource::Path { path: path.clone() },
        };
        request.vad.enabled = false;
        let mut vad = EnergyVoiceActivityDetector;
        let mut asr = FrequencyAsr;
        let mut observer = RecordingObserver::default();
        run_transcription_pipeline_with_observer(
            request,
            &mut vad,
            &mut asr,
            None,
            None,
            &mut observer,
        )
        .unwrap()
        .transcript
        .text
        .unwrap()
    };

    assert_eq!(run(None), "low");
    assert_eq!(run(Some(0)), "low");
    assert_eq!(run(Some(1)), "high");
}

#[cfg(feature = "audio-io")]
#[test]
fn invalid_selected_media_is_typed_before_progress_or_provider_work() {
    use audio_analysis_io::{
        is_ffmpeg_available, is_ffprobe_available, write_two_audio_stream_test_media,
        AudioStreamSelection, AudioStreamSelectionErrorReason, FfmpegError,
    };

    if !(is_ffmpeg_available() && is_ffprobe_available()) {
        eprintln!("skipping selected-media test because ffmpeg/ffprobe is unavailable");
        return;
    }

    struct PanickingAsr;
    impl AudioTranscriptionProvider for PanickingAsr {
        fn provider_id(&self) -> &str {
            "panicking-asr"
        }

        fn transcribe(&mut self, _request: AsrRequest) -> Result<AsrResponse> {
            panic!("invalid selection must be rejected before provider work")
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("two-audio-streams.mkv");
    write_two_audio_stream_test_media(&path).unwrap();
    let mut request = sample_request();
    request.source = TranscriptionSource::Path { path };
    let mut vad = EnergyVoiceActivityDetector;
    let mut asr = PanickingAsr;
    let mut observer = RecordingObserver::default();

    let error = run_transcription_pipeline_from_selected_media_with_observer(
        request,
        Some(2),
        &mut vad,
        &mut asr,
        None,
        None,
        &mut observer,
    )
    .unwrap_err();

    let SelectedMediaTranscriptionError::Decode(audio_analysis_io::AudioIoError::Ffmpeg(
        FfmpegError::InvalidAudioStreamSelection {
            selection,
            reason,
            available_streams,
        },
    )) = error
    else {
        panic!("expected typed selected-stream error");
    };
    assert_eq!(selection, AudioStreamSelection::AudioOrdinal(2));
    assert_eq!(reason, AudioStreamSelectionErrorReason::OutOfRange);
    assert_eq!(available_streams.streams.len(), 3);
    assert!(observer.events.is_empty());
}

#[cfg(feature = "audio-io")]
fn resolve_smoke_path(path: PathBuf) -> PathBuf {
    if path.is_absolute() || path.exists() {
        return path;
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let Some(workspace_root) = manifest_dir.ancestors().nth(3) else {
        return path;
    };
    let workspace_path = workspace_root.join(&path);
    if workspace_path.exists() {
        workspace_path
    } else {
        path
    }
}

fn sampled_tone(freq_hz: f64, sample_rate: u32, seconds: f64) -> Vec<f32> {
    (0..(f64::from(sample_rate) * seconds) as usize)
        .map(|index| {
            let phase = std::f64::consts::TAU * freq_hz * index as f64 / f64::from(sample_rate);
            (0.5 * phase.sin()) as f32
        })
        .collect()
}

fn resampled_to_16khz(samples: Vec<f32>, sample_rate: u32) -> Vec<f32> {
    LoadedAudio::mono_16khz_from_source(&TranscriptionSource::Samples {
        samples,
        sample_rate,
        channels: 1,
        source: None,
    })
    .unwrap()
    .samples
}

#[test]
fn resampling_removes_content_above_8_khz() {
    for (freq_hz, sample_rate) in [(12_000.0, 48_000), (9_000.0, 48_000), (12_000.0, 44_100)] {
        let output = resampled_to_16khz(sampled_tone(freq_hz, sample_rate, 1.0), sample_rate);
        assert_eq!(output.len(), 16_000);
        // Skip the edges, where the tone starts and stops abruptly.
        let peak = output[1_000..15_000]
            .iter()
            .fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
        assert!(
            peak < 0.5e-3,
            "{freq_hz} Hz at {sample_rate} Hz left {peak}"
        );
    }
}

#[test]
fn resampling_keeps_speech_band_level_and_timing() {
    for sample_rate in [8_000, 11_025, 22_050, 32_000, 44_100, 48_000, 96_000] {
        for freq_hz in [100.0, 1_000.0, 3_000.0, 5_000.0, 7_000.0] {
            if freq_hz > f64::from(sample_rate) * 0.43 {
                continue;
            }
            let output = resampled_to_16khz(sampled_tone(freq_hz, sample_rate, 1.0), sample_rate);
            let expected = sampled_tone(freq_hz, 16_000, 1.0);
            assert_eq!(output.len(), expected.len());
            // Comparing sample by sample also rejects any delay.
            for index in 1_000..15_000 {
                let error = (output[index] - expected[index]).abs();
                assert!(
                    error < 2.0e-3,
                    "{freq_hz} Hz at {sample_rate} Hz, sample {index}: {error}"
                );
            }
        }
    }
}

#[test]
fn resampling_handles_very_short_audio() {
    assert_eq!(resampled_to_16khz(vec![0.5], 48_000).len(), 1);
    assert_eq!(resampled_to_16khz(vec![0.5; 100], 44_100).len(), 36);
}
