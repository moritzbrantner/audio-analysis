use std::path::Path;

use media_core::{DetectError, Result};

use rubato::{
    audioadapter_buffers::direct::InterleavedSlice, Fft, FixedSync, Resampler, WindowFunction,
};

use crate::{invalid_request, LoadedAudio, TranscriptionSource};

/// How the input was decoded. Only the tests read it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct NativeDecodeDiagnostics {
    pub decode_route: &'static str,
    pub source_path_extension: Option<String>,
    pub input_sample_rate: Option<u32>,
    pub output_sample_rate: u32,
    pub output_channels: u16,
}

pub(crate) fn mono_16khz_from_source(source: &TranscriptionSource) -> Result<LoadedAudio> {
    Ok(mono_16khz_from_source_with_diagnostics(source)?.0)
}

#[cfg(feature = "audio-io")]
pub(crate) fn mono_16khz_from_selected_media(
    path: &Path,
    audio_stream_index: Option<usize>,
) -> audio_analysis_io::AudioIoResult<LoadedAudio> {
    let mut source = audio_analysis_io::SelectedMediaSource::new(path);
    if let Some(index) = audio_stream_index {
        source = source.audio_stream_index(index);
    }
    let (metadata, mono) = audio_analysis_io::decode_selected_media_to_mono_f32(
        source,
        audio_analysis_io::AudioInputOptions::recorded(),
        audio_analysis_io::ChannelMix::Average,
    )?;
    normalize_samples_source(
        &mono,
        metadata.sample_rate,
        1,
        Some(path.to_string_lossy().into_owned()),
    )
    .map_err(audio_analysis_io::AudioIoError::from)
}

pub(crate) fn mono_16khz_from_source_with_diagnostics(
    source: &TranscriptionSource,
) -> Result<(LoadedAudio, NativeDecodeDiagnostics)> {
    match source {
        TranscriptionSource::Samples {
            samples,
            sample_rate,
            channels,
            source,
        } => {
            let audio = normalize_samples_source(samples, *sample_rate, *channels, source.clone())?;
            let output_sample_rate = audio.sample_rate;
            let output_channels = audio.channels;
            Ok((
                audio,
                NativeDecodeDiagnostics {
                    decode_route: "direct-samples",
                    source_path_extension: None,
                    input_sample_rate: Some(*sample_rate),
                    output_sample_rate,
                    output_channels,
                },
            ))
        }
        TranscriptionSource::Path { path } => load_path_mono_16khz_with_diagnostics(path),
        #[cfg(feature = "audio-io")]
        TranscriptionSource::Media { path, audio_stream } => {
            let audio = mono_16khz_from_selected_media(path, Some(*audio_stream))
                .map_err(|error| invalid_request(error.to_string()))?;
            let output_sample_rate = audio.sample_rate;
            let output_channels = audio.channels;
            Ok((
                audio,
                NativeDecodeDiagnostics {
                    decode_route: "audio-io-selected-media-decode",
                    source_path_extension: path
                        .extension()
                        .and_then(|extension| extension.to_str())
                        .map(|extension| extension.to_ascii_lowercase()),
                    input_sample_rate: None,
                    output_sample_rate,
                    output_channels,
                },
            ))
        }
        #[cfg(not(feature = "audio-io"))]
        TranscriptionSource::Media { .. } => Err(crate::setup_error(
            "explicit media stream transcription requires the `audio-io` feature",
        )),
    }
}

fn load_path_mono_16khz_with_diagnostics(
    path: &Path,
) -> Result<(LoadedAudio, NativeDecodeDiagnostics)> {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.to_ascii_lowercase());
    if is_wav_path(path) {
        let (audio, input_sample_rate) = load_wav_mono_16khz_with_input_sample_rate(path)?;
        let output_sample_rate = audio.sample_rate;
        let output_channels = audio.channels;
        Ok((
            audio,
            NativeDecodeDiagnostics {
                decode_route: "native-wav-reader",
                source_path_extension: extension,
                input_sample_rate: Some(input_sample_rate),
                output_sample_rate,
                output_channels,
            },
        ))
    } else {
        let (audio, input_sample_rate) = load_media_mono_16khz_with_input_sample_rate(path)?;
        let output_sample_rate = audio.sample_rate;
        let output_channels = audio.channels;
        Ok((
            audio,
            NativeDecodeDiagnostics {
                decode_route: "audio-io-media-decode",
                source_path_extension: extension,
                input_sample_rate,
                output_sample_rate,
                output_channels,
            },
        ))
    }
}

fn load_wav_mono_16khz_with_input_sample_rate(path: &Path) -> Result<(LoadedAudio, u32)> {
    let mut reader = hound::WavReader::open(path).map_err(|error| {
        invalid_request(format!("failed to open WAV `{}`: {error}", path.display()))
    })?;
    let spec = reader.spec();
    if spec.sample_rate == 0 || spec.channels == 0 {
        return Err(DetectError::InvalidAudioFormat {
            sample_rate: spec.sample_rate,
            channels: spec.channels,
        });
    }
    let interleaved = match spec.sample_format {
        hound::SampleFormat::Float => {
            if spec.bits_per_sample != 32 {
                return Err(invalid_request(format!(
                    "unsupported float WAV bit depth {}; expected 32",
                    spec.bits_per_sample
                )));
            }
            reader
                .samples::<f32>()
                .map(|sample| {
                    sample.map_err(|error| {
                        invalid_request(format!(
                            "failed to read WAV `{}` sample: {error}",
                            path.display()
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?
        }
        hound::SampleFormat::Int => read_int_samples(&mut reader, spec.bits_per_sample, path)?,
    };
    if interleaved.is_empty() {
        return Err(invalid_request("empty audio"));
    }
    if interleaved.iter().any(|sample| !sample.is_finite()) {
        return Err(invalid_request("audio samples must be finite"));
    }
    let channels = spec.channels as usize;
    let mono = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(channels)
            .map(|frame| frame.iter().copied().sum::<f32>() / channels as f32)
            .collect::<Vec<_>>()
    };
    let samples = if spec.sample_rate == 16_000 {
        mono
    } else {
        resample_to_16khz(&mono, spec.sample_rate)?
    };
    Ok((
        LoadedAudio {
            samples,
            sample_rate: 16_000,
            channels: 1,
            source: Some(path.to_string_lossy().into_owned()),
        },
        spec.sample_rate,
    ))
}

#[cfg(feature = "audio-io")]
fn load_media_mono_16khz_with_input_sample_rate(path: &Path) -> Result<(LoadedAudio, Option<u32>)> {
    let (metadata, mono) = audio_analysis_io::decode_audio_to_mono_f32(
        audio_analysis_io::AudioInput::File(path.to_path_buf()),
        audio_analysis_io::AudioInputOptions::recorded(),
        audio_analysis_io::ChannelMix::Average,
    )?;
    let audio = normalize_samples_source(
        &mono,
        metadata.sample_rate,
        1,
        Some(path.to_string_lossy().into_owned()),
    )?;
    Ok((audio, Some(metadata.sample_rate)))
}

#[cfg(not(feature = "audio-io"))]
fn load_media_mono_16khz_with_input_sample_rate(
    _path: &Path,
) -> Result<(LoadedAudio, Option<u32>)> {
    Err(crate::unsupported_runtime(
        "native path decoding currently supports WAV files only; pass Samples, enable the audio-io feature for FFmpeg-backed container/video input, or use externalWhisperX",
    ))
}

fn is_wav_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("wav"))
}

fn read_int_samples(
    reader: &mut hound::WavReader<std::io::BufReader<std::fs::File>>,
    bits_per_sample: u16,
    path: &Path,
) -> Result<Vec<f32>> {
    match bits_per_sample {
        1..=8 => reader
            .samples::<i8>()
            .map(|sample| {
                sample.map(|sample| sample as f32 / 128.0).map_err(|error| {
                    invalid_request(format!(
                        "failed to read WAV `{}` sample: {error}",
                        path.display()
                    ))
                })
            })
            .collect(),
        9..=16 => reader
            .samples::<i16>()
            .map(|sample| {
                sample
                    .map(|sample| sample as f32 / 32_768.0)
                    .map_err(|error| {
                        invalid_request(format!(
                            "failed to read WAV `{}` sample: {error}",
                            path.display()
                        ))
                    })
            })
            .collect(),
        17..=32 => {
            let scale = 2_f32.powi(bits_per_sample as i32 - 1);
            reader
                .samples::<i32>()
                .map(|sample| {
                    sample.map(|sample| sample as f32 / scale).map_err(|error| {
                        invalid_request(format!(
                            "failed to read WAV `{}` sample: {error}",
                            path.display()
                        ))
                    })
                })
                .collect()
        }
        _ => Err(invalid_request(format!(
            "unsupported integer WAV bit depth {bits_per_sample}"
        ))),
    }
}

fn normalize_samples_source(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    source: Option<String>,
) -> Result<LoadedAudio> {
    if sample_rate == 0 || channels == 0 {
        return Err(DetectError::InvalidAudioFormat {
            sample_rate,
            channels,
        });
    }
    if samples.is_empty() {
        return Err(invalid_request("empty audio"));
    }
    if !samples.len().is_multiple_of(channels as usize) {
        return Err(invalid_request(
            "sample count must contain complete interleaved frames",
        ));
    }
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(invalid_request("audio samples must be finite"));
    }
    let mono = if channels == 1 {
        samples.to_vec()
    } else {
        samples
            .chunks_exact(channels as usize)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect::<Vec<_>>()
    };
    let samples = if sample_rate == 16_000 {
        mono
    } else {
        resample_to_16khz(&mono, sample_rate)?
    };
    Ok(LoadedAudio {
        samples,
        sample_rate: 16_000,
        channels: 1,
        source,
    })
}

/// Converts mono audio to 16 kHz, filtering out content the lower rate cannot
/// hold so that it does not alias into the speech band. Adds no delay.
fn resample_to_16khz(samples: &[f32], from_rate: u32) -> Result<Vec<f32>> {
    // Least input frames per FFT block: flat to 7.4 kHz from 48 kHz input.
    const MIN_BLOCK_FRAMES: usize = 1024;
    // Block size grows with the rate when it shares no factor with 16 kHz.
    const MAX_RATE: u32 = 1_000_000;
    if from_rate > MAX_RATE {
        return Err(invalid_request(format!(
            "unsupported sample rate {from_rate} Hz; expected at most {MAX_RATE} Hz"
        )));
    }
    let (mut divisor, mut remainder) = (from_rate as usize, 16_000);
    while remainder != 0 {
        (divisor, remainder) = (remainder, divisor % remainder);
    }
    // Blocks hold whole periods of the rate ratio. An even count keeps half a
    // block, the filter delay that gets trimmed, a whole number of samples.
    let unit = from_rate as usize / divisor;
    let block_frames = unit * MIN_BLOCK_FRAMES.div_ceil(unit).next_multiple_of(2);
    let resample_error =
        |error: &dyn std::fmt::Display| invalid_request(format!("failed to resample: {error}"));
    let mut resampler = Fft::<f32>::new_custom(
        from_rate as usize,
        16_000,
        block_frames,
        1,
        1,
        WindowFunction::BlackmanHarris2,
        FixedSync::Both,
    )
    .map_err(|error| resample_error(&error))?;
    let input =
        InterleavedSlice::new(samples, 1, samples.len()).map_err(|error| resample_error(&error))?;
    let mut output = resampler
        .process_all(&input, samples.len(), None)
        .map_err(|error| resample_error(&error))?
        .take_data();
    let output_len = (samples.len() as f64 * 16_000.0 / f64::from(from_rate))
        .round()
        .max(1.0) as usize;
    output.resize(output_len, 0.0);
    Ok(output)
}

pub(crate) fn validate_loaded_audio(audio: &LoadedAudio) -> Result<()> {
    if audio.sample_rate != 16_000 {
        return Err(invalid_request(format!(
            "native transcription expects 16 kHz audio, got {} Hz",
            audio.sample_rate
        )));
    }
    if audio.channels != 1 {
        return Err(invalid_request(format!(
            "native transcription expects mono audio, got {} channels",
            audio.channels
        )));
    }
    if audio.samples.is_empty() {
        return Err(invalid_request("empty audio"));
    }
    if audio.samples.iter().any(|sample| !sample.is_finite()) {
        return Err(invalid_request("audio samples must be finite"));
    }
    Ok(())
}
