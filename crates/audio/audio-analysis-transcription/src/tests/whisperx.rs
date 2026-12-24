//! WhisperX import, process arguments and command execution.

use super::*;

#[test]
fn whisperx_import_preserves_provider_fields_and_nested_attributes() {
    let transcript = import_whisperx_json(
        br#"{
            "text": "hi there",
            "language": "en",
            "segment_count": 1,
            "providerRevision": "fixture-v1",
            "segments": [{
                "id": 7,
                "start": 1.0,
                "end": 2.0,
                "text": " hi there ",
                "words": [
                    {"word": "hi", "start": 1.1, "end": 1.3, "score": 0.9, "speaker": "S0", "token": 4}
                ],
                "chars": [
                    {"char": "h", "start": 1.1, "end": 1.2, "score": 0.8, "extra": "kept"}
                ]
            }]
        }"#,
    )
    .unwrap();

    assert_eq!(transcript.segments[0].index, 7);
    assert_eq!(transcript.segments[0].text, "hi there");
    assert_eq!(transcript.segments[0].language.as_deref(), Some("en"));
    assert_eq!(transcript.segments[0].speaker.as_deref(), Some("S0"));
    assert_eq!(
        transcript
            .attributes
            .get("providerRevision")
            .map(String::as_str),
        Some("fixture-v1")
    );
    assert_eq!(
        transcript.segments[0].words()[0]
            .attributes
            .get("token")
            .map(String::as_str),
        Some("4")
    );
    assert_eq!(
        transcript.segments[0].chars()[0]
            .attributes
            .get("extra")
            .map(String::as_str),
        Some("kept")
    );
}

#[test]
fn whisperx_import_attaches_flat_words_and_requires_segments() {
    let transcript = import_whisperx_json(
        br#"{
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
            "word_segments": [{"word": "hello", "start": 0.2, "end": 0.8, "speakerLabel": "S1"}]
        }"#,
    )
    .unwrap();

    assert_eq!(transcript.segments[0].words().len(), 1);
    assert_eq!(transcript.segments[0].speaker.as_deref(), Some("S1"));
    let error = import_whisperx_json(br#"{"text":"missing segments"}"#)
        .unwrap_err()
        .to_string();
    assert!(error.contains("segments array"));
}

#[test]
fn missing_command_returns_setup_error() {
    let result = transcribe(TranscriptionPipelineRequest {
        source: TranscriptionSource::Path {
            path: PathBuf::from("missing.wav"),
        },
        provider: TranscriptionProviderSelection::ExternalWhisperX(WhisperXCommandOptions {
            command: PathBuf::from("definitely-missing-whisperx-command"),
            ..WhisperXCommandOptions::default()
        }),
        vad: TranscriptionVadOptions::default(),
        alignment: AlignmentOptions::default(),
        diarization: DiarizationOptions::default(),
        output: TranscriptionOutputOptions::default(),
    });

    let error = result.unwrap_err().to_string();
    assert!(error.contains("setup_error"));
    assert!(error.contains("not found"));
}

#[test]
fn whisperx_json_bytes_prefers_current_source_stem() {
    let temp = tempfile::tempdir().expect("tempdir");
    fs::write(temp.path().join("a.json"), br#"{"text":"first"}"#).expect("a json");
    fs::write(temp.path().join("b.json"), br#"{"text":"second"}"#).expect("b json");

    let (path, bytes) =
        whisperx_json_bytes(Path::new("audio/b.wav"), temp.path(), b"{}").expect("json");

    assert_eq!(path, Some(temp.path().join("b.json")));
    assert_eq!(bytes, br#"{"text":"second"}"#);
}

#[test]
fn diarization_requires_token_before_spawn() {
    let result = transcribe(TranscriptionPipelineRequest {
        source: TranscriptionSource::Path {
            path: PathBuf::from("missing.wav"),
        },
        provider: TranscriptionProviderSelection::ExternalWhisperX(WhisperXCommandOptions {
            command: PathBuf::from("definitely-missing-whisperx-command"),
            diarize: true,
            hf_token_env: Some("VIDEO_ANALYSIS_TEST_MISSING_HF_TOKEN".to_string()),
            ..WhisperXCommandOptions::default()
        }),
        vad: TranscriptionVadOptions::default(),
        alignment: AlignmentOptions::default(),
        diarization: DiarizationOptions::default(),
        output: TranscriptionOutputOptions::default(),
    });

    let error = result.unwrap_err().to_string();
    assert!(error.contains("diarization requires"));
    assert!(!error.contains("not found"));
}

#[test]
fn mock_command_output_round_trips() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let command = temp.path().join("mock-whisperx.sh");
    let output_dir = temp.path().join("out");
    fs::write(
        &command,
        format!(
            "#!/usr/bin/env bash\nmkdir -p \"{}\"\nprintf 'Transcript: [0.29 --> 1.47]  hello\\n'\ncat > \"{}/sample.json\" <<'JSON'\n{{\"segments\":[{{\"start\":0.0,\"end\":1.0,\"text\":\" hello \",\"speaker\":\"SPEAKER_00\",\"words\":[{{\"word\":\"hello\",\"start\":0.0,\"end\":0.8,\"score\":0.9,\"speaker\":\"SPEAKER_00\"}}]}}]}}\nJSON\n",
            output_dir.display(),
            output_dir.display()
        ),
    )?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut permissions = fs::metadata(&command)?.permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&command, permissions)?;
    }

    let response = transcribe(TranscriptionPipelineRequest {
        source: TranscriptionSource::Path {
            path: PathBuf::from("speech.wav"),
        },
        provider: TranscriptionProviderSelection::ExternalWhisperX(WhisperXCommandOptions {
            command,
            output_dir: Some(output_dir),
            ..WhisperXCommandOptions::default()
        }),
        vad: TranscriptionVadOptions::default(),
        alignment: AlignmentOptions::default(),
        diarization: DiarizationOptions::default(),
        output: TranscriptionOutputOptions::default(),
    })?;

    assert!(response.accepted);
    assert_eq!(response.transcript.text.as_deref(), Some("hello"));
    assert_eq!(
        response.transcript.segments[0].words()[0]
            .speaker
            .as_deref(),
        Some("SPEAKER_00")
    );
    assert_eq!(response.vad_segments.len(), 1);
    assert_eq!(response.vad_segments[0].start_seconds, 0.29);
    assert_eq!(response.vad_segments[0].end_seconds, 1.47);
    Ok(())
}

#[test]
fn whisperx_stdout_vad_segments_parses_transcript_lines() {
    let segments = whisperx_stdout_vad_segments(
        b"noise\nTranscript: [0.29 --> 1.47]  This is a test.\nTranscript: [2.00 --> 3.25]  More speech.\n",
    );

    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0].start_seconds, 0.29);
    assert_eq!(segments[0].end_seconds, 1.47);
    assert_eq!(segments[1].start_seconds, 2.0);
    assert_eq!(segments[1].end_seconds, 3.25);
}

#[test]
fn whisperx_args_include_alignment_parity_flags() {
    let args = whisperx_args(
        Path::new("speech.wav"),
        Path::new("out"),
        &WhisperXCommandOptions {
            align_model: Some("facebook/wav2vec2-base-960h".to_string()),
            model_dir: Some(PathBuf::from("models")),
            model_cache_only: true,
            no_align: true,
            interpolate_method: AlignmentInterpolationMethod::Linear,
            return_char_alignments: true,
            ..WhisperXCommandOptions::default()
        },
    );

    assert!(args.iter().any(|arg| arg == "--no_align"));
    assert!(args
        .windows(2)
        .any(|pair| pair[0] == "--align_model" && pair[1] == "facebook/wav2vec2-base-960h"));
    assert!(args
        .windows(2)
        .any(|pair| pair[0] == "--model_dir" && pair[1] == "models"));
    assert!(args.iter().any(|arg| arg == "--model_cache_only"));
    assert!(args
        .windows(2)
        .any(|pair| pair[0] == "--interpolate_method" && pair[1] == "linear"));
    assert!(args.iter().any(|arg| arg == "--return_char_alignments"));
}

#[test]
fn whisperx_args_keep_hugging_face_credentials_out_of_process_arguments() {
    let command = whisperx_command(
        Path::new("speech.wav"),
        Path::new("out"),
        &WhisperXCommandOptions {
            diarize: true,
            ..WhisperXCommandOptions::default()
        },
        Some("secret-token"),
    );
    let args = command
        .get_args()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect::<Vec<_>>();

    assert!(!args.iter().any(|arg| arg == "--hf_token"));
    assert!(!args.iter().any(|arg| arg == "secret-token"));
    assert!(command.get_envs().any(|(name, value)| {
        name == "HF_TOKEN" && value.is_some_and(|value| value == "secret-token")
    }));
}

#[test]
fn whisperx_args_include_task_translate() {
    let args = whisperx_args(
        Path::new("speech.wav"),
        Path::new("out"),
        &WhisperXCommandOptions {
            task: TranscriptionTask::Translate,
            ..WhisperXCommandOptions::default()
        },
    );

    assert!(args
        .windows(2)
        .any(|pair| pair[0] == "--task" && pair[1] == "translate"));
}

#[test]
fn timeout_returns_typed_error() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let command = temp.path().join("slow-whisperx.sh");
    fs::write(&command, "#!/usr/bin/env bash\nsleep 2\n")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut permissions = fs::metadata(&command)?.permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&command, permissions)?;
    }

    let result = transcribe(TranscriptionPipelineRequest {
        source: TranscriptionSource::Path {
            path: PathBuf::from("speech.wav"),
        },
        provider: TranscriptionProviderSelection::ExternalWhisperX(WhisperXCommandOptions {
            command,
            timeout_seconds: Some(1),
            ..WhisperXCommandOptions::default()
        }),
        vad: TranscriptionVadOptions::default(),
        alignment: AlignmentOptions::default(),
        diarization: DiarizationOptions::default(),
        output: TranscriptionOutputOptions::default(),
    });
    assert!(result.unwrap_err().to_string().contains("timeout"));
    Ok(())
}
