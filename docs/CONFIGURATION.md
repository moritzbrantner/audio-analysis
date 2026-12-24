# Configuration

Every library takes its configuration as typed values from the caller. Environment variables are read only where this page says so. [.env.example](../.env.example) is a template for local runs with the same names.

## Libraries

| Variable | Default | Effect |
| --- | --- | --- |
| `HF_HOME` | `~/.cache/huggingface` | Hugging Face cache for Whisper and alignment models when the caller passes no model directory |
| `VIDEO_ANALYSIS_STUDIO_CACHE_DIR` | `video-analysis-studio` in `XDG_CACHE_HOME`, `LOCALAPPDATA` (Windows) or `~/.cache` | Cache of the whisper.cpp model store. The name is historical: another one would orphan models that are already downloaded |
| `DEMUCS_COMMAND` | `demucs` | Program that `is_demucs_available()` looks for. `HtdemucsOptions::command` names the program that separation runs |
| `ORT_DYLIB_PATH` | system lookup | ONNX Runtime shared library, read by `moenarch-runtime-onnx` |

## Servers

Every `-server` binds `127.0.0.1:3000`. `--addr <host:port>` changes it.

The Audio Inspector on localhost looks for a server at `http://127.0.0.1:3000`. `?backend=<base-url>` changes it. GitHub Pages never contacts one.

## Build and scripts

| Variable | Default | Effect |
| --- | --- | --- |
| `WHISPER_CPP_SOURCE_DIR` | `vendor/whisper.cpp` | whisper.cpp checkout that the `native` feature builds. Without one, native calls return an error |
| `AGENT_MIN_FREE_GIB` | `8` | Free disk space that `scripts/check-agent-readiness.sh` requires |
| `CODING_TOOLING_DIR` | `../coding-tooling` | Checkout used when `coding-tooling` is not installed |
| `HF_TOKEN` | none | Needed once by `scripts/prepare-pyannote-community-bundle.ts` to download the gated model. Never commit it |
| `XDG_CACHE_HOME` | `~/.cache` | The same script stores the bundle in `audio-analysis/pyannote-community-1` below it |

## Browser tests

| Variable | Default | Effect |
| --- | --- | --- |
| `PAGES_E2E_PORT` | `4173` | Port `scripts/check-pages-e2e.sh` serves the pages on |
| `PAGES_E2E_BASE_URL` | set by that script | Address the browser tests open |
| `PAGES_E2E_ARTIFACT_DIR` | none | Directory for screenshots |

## Opt-in model tests

These tests need models and recordings that the caller owns. A switch is on when it is `1`; without its switch the test reports that it was skipped. Tests without a switch are `#[ignore]`d and run with `-- --ignored`.

| Variable | Effect |
| --- | --- |
| `FFMPEG_EXTERNAL_TESTS` | Switch: decoding with FFmpeg |
| `RUN_NATIVE_MEDIA_DECODE_TESTS`, `TRANSCRIPTION_MEDIA_PATH` | Switch and media file of the decode test |
| `RUN_CANDLE_WHISPER_DECODE_TESTS` | Switch: Candle Whisper with a tiny bundle |
| `CANDLE_WHISPER_TINY_BUNDLE`, `CANDLE_WHISPER_SMALL_BUNDLE`, `CANDLE_WHISPER_Q8_BUNDLE` | Whisper bundles |
| `CANDLE_WHISPER_Q8_WAV`, `CANDLE_WHISPER_LANGUAGE_ID_WAV`, `CANDLE_WHISPER_GERMAN_WAV`, `CANDLE_WHISPER_GERMAN_LONG_WAV` | Recordings for the Whisper tests |
| `CANDLE_WHISPER_GERMAN_WHISPERX_ORACLE`, `CANDLE_WHISPER_GERMAN_MEL_ORACLE`, `CANDLE_WHISPER_GERMAN_LOGITS_ORACLE`, `CANDLE_WHISPER_GERMAN_LONG_WHISPERX_ORACLE` | Reference results they are compared with |
| `RUN_NATIVE_WHISPER_TESTS`, `WHISPER_CPP_MODEL_STORE`, `NATIVE_WHISPER_AUDIO_PATH` | Switch, model store and recording for whisper.cpp |
| `RUN_NATIVE_WHISPER_MODEL_CACHE_TESTS` | Switch: Whisper from the Hugging Face cache |
| `RUN_NATIVE_TRANSCRIPTION_TESTS`, `RUN_NATIVE_TRANSLATION_TESTS`, `RUN_NATIVE_ALIGNMENT_TESTS` | Switches for whole transcription, translation and alignment runs |
| `TRANSCRIPTION_AUDIO_PATH`, `TRANSCRIPTION_MODEL_ID`, `TRANSCRIPTION_MODEL_DIR`, `TRANSCRIPTION_MODEL_BUNDLE`, `ALIGNMENT_TRANSCRIPT_TEXT` | Recording, model and transcript for them |
| `NATIVE_WHISPERX_SILERO_ONNX`, `SILERO_VAD_AUDIO` | Silero VAD model and recording |
| `PYANNOTE_VAD_MODEL`, `PYANNOTE_VAD_AUDIO`, `PYANNOTE_VAD_EXPECTED_SEGMENTS` | pyannote VAD model, recording and expected number of segments |
| `RUN_NATIVE_SPEAKER_MODEL_TESTS`, `RUN_NATIVE_DIARIZATION_TESTS`, `DIARIZATION_AUDIO_PATH` | Switches and recording for the speaker tests |
| `SPEAKER_EMBEDDING_MODEL_BUNDLE`, `SPEAKER_EMBEDDING_MODEL_FILE`, `SPEAKER_EMBEDDING_DIMENSION`, `SPEAKER_EMBEDDING_INPUT_NAME`, `SPEAKER_EMBEDDING_OUTPUT_NAME` | Speaker embedding model of these tests |
| `AUDIO_SPEAKERS_WESPEAKER_ONNX`, `AUDIO_SPEAKERS_SINGLE_SPEAKER_WAV`, `AUDIO_SPEAKERS_MULTI_SPEAKER_WAV`, `AUDIO_SPEAKERS_MULTI_SPEAKER_RTTM`, `AUDIO_SPEAKERS_MULTI_SPEAKER_TRANSCRIPT` | Model, recordings and references of the ONNX diarizer tests (feature `external-tests`) |
| `ONNX_RUNTIME_LOAD_MODE` | Printed in the report of the speaker tests; changes nothing |
| `PYANNOTE_COMMUNITY_BUNDLE`, `PYANNOTE_TWO_SPEAKER_WAV`, `PYANNOTE_TEST_TMPDIR` | pyannote community-1 bundle, recording and temporary directory |
| `F5_BUNDLE`, `F5_MODEL_ID`, `VOCOS_BUNDLE`, `VOCOS_MODEL_ID` | F5 and Vocos bundles and model ids of the TTS tests |
| `RUN_REAL_DEMUCS_TESTS` | Switch: separation with an installed Demucs |
