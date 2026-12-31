//! Wav2Vec2 CTC emissions and the word and character timings aligned from them.

use std::path::Path;

use media_core::Result;

#[cfg(test)]
use crate::ctc::CtcVocabulary;
use crate::ctc::{
    backtrack_ctc, build_ctc_trellis, normalize_text_to_aligned_chars, tokens_to_segment_words,
    CtcAlignedToken,
};
use crate::native_device::ResolvedNativeDevice;
use crate::native_wav2vec2_bundle::{
    parse_ctc_vocabulary, parse_wav2vec2_ctc_config, parse_wav2vec2_preprocessor_config,
    resolve_wav2vec2_bundle_paths,
};
use crate::{
    invalid_request, model_output_mismatch, AlignedChar, AlignedWord, AlignmentInterpolationMethod,
    AlignmentRequest,
};

pub(crate) enum Wav2Vec2ModelLoadEvent {
    Start,
    End {
        duration_seconds: f64,
    },
    /// Share of the transcript's segment time that has been processed.
    Progress(f64),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Wav2Vec2CtcEmission {
    pub segment_index: u64,
    pub emissions: Vec<Vec<f32>>,
    pub token_ids: Vec<usize>,
    pub chars: Vec<AlignedInputChar>,
    pub blank_id: usize,
    pub transcript_words: Vec<String>,
    pub fallback_words: Vec<AlignedWord>,
    pub segment_start_seconds: f64,
    pub segment_end_seconds: f64,
    pub frame_seconds: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AlignedInputChar {
    pub char_index: usize,
    pub character: String,
    pub is_word_delimiter: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NativeAlignmentResult {
    pub words: Vec<AlignedWord>,
    pub chars: Vec<AlignedChar>,
    pub fallback_segment_indices: Vec<u64>,
}

#[cfg(test)]
pub(crate) fn emit_wav2vec2_ctc(
    bundle: &Path,
    request: &AlignmentRequest,
) -> Result<Vec<Vec<f32>>> {
    let cpu = ResolvedNativeDevice::Cpu;
    let emissions = emit_wav2vec2_ctc_segments(bundle, request, &cpu)?;
    Ok(emissions
        .into_iter()
        .flat_map(|segment| segment.emissions)
        .collect())
}

#[cfg(test)]
pub(crate) fn align_wav2vec2_ctc(
    bundle: &Path,
    request: &AlignmentRequest,
    device: &ResolvedNativeDevice,
    interpolate_method: AlignmentInterpolationMethod,
    return_char_alignments: bool,
) -> Result<NativeAlignmentResult> {
    align_wav2vec2_ctc_with_load_observer(
        bundle,
        request,
        device,
        interpolate_method,
        return_char_alignments,
        |_| {},
    )
}

pub(crate) fn align_wav2vec2_ctc_with_load_observer(
    bundle: &Path,
    request: &AlignmentRequest,
    device: &ResolvedNativeDevice,
    interpolate_method: AlignmentInterpolationMethod,
    return_char_alignments: bool,
    observe_load: impl FnMut(Wav2Vec2ModelLoadEvent),
) -> Result<NativeAlignmentResult> {
    let emission_segments =
        emit_wav2vec2_ctc_segments_with_load_observer(bundle, request, device, observe_load)?;
    align_wav2vec2_emission_segments(
        emission_segments,
        interpolate_method,
        return_char_alignments,
    )
}

fn align_wav2vec2_emission_segments(
    emission_segments: Vec<Wav2Vec2CtcEmission>,
    interpolate_method: AlignmentInterpolationMethod,
    return_char_alignments: bool,
) -> Result<NativeAlignmentResult> {
    let mut aligned_words = Vec::new();
    let mut aligned_chars = Vec::new();
    let mut fallback_segment_indices = Vec::new();
    for segment in emission_segments {
        let trellis = build_ctc_trellis(&segment.emissions, &segment.token_ids, segment.blank_id)?;
        if segment.token_ids.len() > segment.emissions.len() {
            aligned_words.extend(segment.fallback_words.iter().cloned());
            if return_char_alignments {
                let fallback_path = Vec::new();
                // The CTC evidence cannot support character timing for this segment. Preserve
                // the characters, but keep their timing/confidence explicitly unavailable.
                let segment_chars = tokens_to_segment_chars(
                    segment.segment_index,
                    &fallback_path,
                    &segment.chars,
                    segment.segment_start_seconds,
                    segment.segment_end_seconds,
                    segment.frame_seconds,
                    AlignmentInterpolationMethod::Ignore,
                )?;
                aligned_chars.extend(whisperx_compatible_segment_chars(
                    segment.segment_index,
                    segment_chars,
                ));
            }
            fallback_segment_indices.push(segment.segment_index);
            continue;
        }

        let path = backtrack_ctc(
            &trellis,
            &segment.emissions,
            &segment.token_ids,
            segment.blank_id,
        )?;
        aligned_words.extend(tokens_to_segment_words(
            segment.segment_index,
            &path,
            &segment.transcript_words,
            segment.segment_start_seconds,
            segment.segment_end_seconds,
            segment.frame_seconds,
        )?);
        if return_char_alignments {
            let segment_chars = tokens_to_segment_chars(
                segment.segment_index,
                &path,
                &segment.chars,
                segment.segment_start_seconds,
                segment.segment_end_seconds,
                segment.frame_seconds,
                interpolate_method,
            )?;
            aligned_chars.extend(whisperx_compatible_segment_chars(
                segment.segment_index,
                segment_chars,
            ));
        }
    }
    Ok(NativeAlignmentResult {
        words: aligned_words,
        chars: aligned_chars,
        fallback_segment_indices,
    })
}

#[cfg(test)]
pub(crate) fn emit_wav2vec2_ctc_segments(
    bundle: &Path,
    request: &AlignmentRequest,
    device: &ResolvedNativeDevice,
) -> Result<Vec<Wav2Vec2CtcEmission>> {
    emit_wav2vec2_ctc_segments_with_load_observer(bundle, request, device, |_| {})
}

pub(crate) fn emit_wav2vec2_ctc_segments_with_load_observer(
    bundle: &Path,
    request: &AlignmentRequest,
    device: &ResolvedNativeDevice,
    mut observe_load: impl FnMut(Wav2Vec2ModelLoadEvent),
) -> Result<Vec<Wav2Vec2CtcEmission>> {
    let paths = resolve_wav2vec2_bundle_paths(bundle)?;
    let config = parse_wav2vec2_ctc_config(&paths.config_json)?;
    let preprocessor = parse_wav2vec2_preprocessor_config(&paths.preprocessor_config_json)?;
    let vocab = parse_ctc_vocabulary(&paths.tokenizer_vocab, config.pad_token_id)?;
    if vocab.tokens.len() > config.vocab_size {
        return Err(model_output_mismatch(format!(
            "wav2vec2 tokenizer vocab has {} entries but config vocab_size is {}",
            vocab.tokens.len(),
            config.vocab_size
        )));
    }
    observe_load(Wav2Vec2ModelLoadEvent::Start);
    let load_started = std::time::Instant::now();
    let model = crate::native_wav2vec2_model::Wav2Vec2ForCtc::load(
        &paths.model_safetensors,
        config,
        preprocessor,
        device.candle_device()?,
    )?;
    observe_load(Wav2Vec2ModelLoadEvent::End {
        duration_seconds: load_started.elapsed().as_secs_f64(),
    });
    let audio_duration = request.audio.duration_seconds();
    let bounds = |segment: &media_core::TranscriptSegmentContract| {
        (
            segment.start_seconds().unwrap_or(0.0),
            segment.end_seconds().unwrap_or(audio_duration),
        )
    };
    let total_seconds: f64 = request
        .transcript
        .segments
        .iter()
        .map(bounds)
        .map(|(start, end)| end - start)
        .sum();
    let mut lines = Vec::new();
    for segment in &request.transcript.segments {
        let (segment_start, segment_end) = bounds(segment);
        if !segment_start.is_finite()
            || !segment_end.is_finite()
            || segment_end < segment_start
            || segment_end > audio_duration + 1e-6
        {
            return Err(invalid_request(
                "transcript segment timing is outside audio range",
            ));
        }
        let transcript_words = segment_words(segment);
        // A zero-length segment has no audio to align; keep it unaligned.
        if transcript_words.is_empty() || segment_end == segment_start {
            continue;
        }
        let fallback_words =
            fallback_words_from_segment(segment, &transcript_words, segment_start, segment_end);
        let transcript_text = transcript_words.join(" ");
        let aligned_chars = normalize_text_to_aligned_chars(&transcript_text, &vocab)?;
        let token_ids = aligned_chars
            .iter()
            .map(|character| character.token_id)
            .collect::<Vec<_>>();
        // Audio shorter than the conv receptive field yields no CTC frame (a
        // zero-length tensor fails on CUDA); keep the segment unaligned.
        if samples_between(request, segment_start, segment_end)?.len() < model.min_input_samples() {
            continue;
        }
        lines.push(Wav2Vec2CtcEmission {
            segment_index: segment.index,
            emissions: Vec::new(),
            token_ids,
            chars: aligned_chars
                .into_iter()
                .map(|character| AlignedInputChar {
                    char_index: character.char_index,
                    character: character.character,
                    is_word_delimiter: character.is_word_delimiter,
                })
                .collect(),
            blank_id: vocab.blank_id,
            transcript_words,
            fallback_words,
            segment_start_seconds: segment_start,
            segment_end_seconds: segment_end,
            frame_seconds: 0.0,
        });
    }

    let mut segments = Vec::with_capacity(lines.len());
    let mut finished_seconds = 0.0;
    let mut heard_until = 0.0;
    for stretch in stretches_of(lines) {
        if total_seconds > 0.0 {
            observe_load(Wav2Vec2ModelLoadEvent::Progress(f64::min(
                finished_seconds / total_seconds,
                1.0,
            )));
        }
        finished_seconds += stretch
            .iter()
            .map(|line| line.segment_end_seconds - line.segment_start_seconds)
            .sum::<f64>();
        let first_start = stretch[0].segment_start_seconds;
        let last_end = stretch
            .iter()
            .map(|line| line.segment_end_seconds)
            .fold(first_start, f64::max);
        let start = (first_start - STRETCH_MARGIN_SECONDS)
            .max(heard_until)
            .clamp(0.0, first_start);
        let end = (last_end + STRETCH_MARGIN_SECONDS).min(audio_duration);
        let (emissions, frame_seconds) = emit_between(&model, request, start, end)?;
        if let Some(ranges) = line_frames(&stretch, &emissions)? {
            for (mut line, (first, last)) in stretch.into_iter().zip(ranges) {
                line.segment_start_seconds = start + first as f64 * frame_seconds;
                line.segment_end_seconds = start + last as f64 * frame_seconds;
                line.frame_seconds = frame_seconds;
                line.emissions = emissions[first..last].to_vec();
                heard_until = line.segment_end_seconds;
                segments.push(line);
            }
            continue;
        }
        // More text than fits the stretch. Judge every segment by itself in its own time range.
        for mut line in stretch {
            (line.emissions, line.frame_seconds) = emit_between(
                &model,
                request,
                line.segment_start_seconds,
                line.segment_end_seconds,
            )?;
            segments.push(line);
        }
    }
    Ok(segments)
}

/// ASR times are rounded and can cut off words or miss them by seconds. Matching neighbouring
/// segments together, in order, corrects that without mistaking one line's words for another's.
const STRETCH_SECONDS: f64 = 30.0;
const STRETCH_MARGIN_SECONDS: f64 = 1.0;

fn stretches_of(lines: Vec<Wav2Vec2CtcEmission>) -> Vec<Vec<Wav2Vec2CtcEmission>> {
    let mut stretches: Vec<Vec<Wav2Vec2CtcEmission>> = Vec::new();
    for line in lines {
        let start = line.segment_start_seconds;
        match stretches.last_mut() {
            Some(stretch)
                if line.segment_end_seconds - stretch[0].segment_start_seconds
                    <= STRETCH_SECONDS
                    && stretch.last().is_some_and(|previous| {
                        start >= previous.segment_start_seconds
                            && start - previous.segment_end_seconds <= 2.0 * STRETCH_MARGIN_SECONDS
                    }) =>
            {
                stretch.push(line)
            }
            _ => stretches.push(vec![line]),
        }
    }
    stretches
}

/// Finds the frames of every line by matching all their text at once. The silence between two
/// lines is shared. Returns nothing when the text cannot fit the frames.
fn line_frames(
    lines: &[Wav2Vec2CtcEmission],
    emissions: &[Vec<f32>],
) -> Result<Option<Vec<(usize, usize)>>> {
    let token_ids = lines
        .iter()
        .flat_map(|line| line.token_ids.iter().copied())
        .collect::<Vec<_>>();
    if token_ids.len() > emissions.len() {
        return Ok(None);
    }
    let blank_id = lines[0].blank_id;
    let trellis = build_ctc_trellis(emissions, &token_ids, blank_id)?;
    let path = backtrack_ctc(&trellis, emissions, &token_ids, blank_id)?;
    let mut ranges = Vec::with_capacity(lines.len());
    let mut token = 0;
    let mut first = 0;
    for line in lines {
        token += line.token_ids.len();
        let last_frame = path[token - 1].frame_index + 1;
        let last = path.get(token).map_or(emissions.len(), |next| {
            last_frame.midpoint(next.frame_index)
        });
        ranges.push((first, last));
        first = last;
    }
    Ok(Some(ranges))
}

fn samples_between(request: &AlignmentRequest, start: f64, end: f64) -> Result<Vec<f32>> {
    slice_segment_samples(
        &request.audio.samples,
        request.audio.sample_rate,
        request.audio.channels,
        start,
        end,
    )
}

fn emit_between(
    model: &crate::native_wav2vec2_model::Wav2Vec2ForCtc,
    request: &AlignmentRequest,
    start: f64,
    end: f64,
) -> Result<(Vec<Vec<f32>>, f64)> {
    let emissions = model.emit_log_probs(&samples_between(request, start, end)?)?;
    let frame_seconds = (end - start) / emissions.len() as f64;
    if !frame_seconds.is_finite() || frame_seconds <= 0.0 {
        return Err(model_output_mismatch(
            "wav2vec2 CTC frame timing is invalid",
        ));
    }
    Ok((emissions, frame_seconds))
}

#[cfg(test)]
pub(crate) fn normalized_text_to_token_ids(
    text: &str,
    vocab: &CtcVocabulary,
) -> Result<Vec<usize>> {
    Ok(normalize_text_to_aligned_chars(text, vocab)?
        .into_iter()
        .map(|character| character.token_id)
        .collect())
}

fn tokens_to_segment_chars(
    segment_index: u64,
    tokens: &[CtcAlignedToken],
    chars: &[AlignedInputChar],
    segment_start: f64,
    segment_end: f64,
    frame_seconds: f64,
    interpolate_method: AlignmentInterpolationMethod,
) -> Result<Vec<AlignedChar>> {
    if chars.is_empty() {
        return Ok(Vec::new());
    }
    let mut projected = chars
        .iter()
        .enumerate()
        .map(|(position, character)| {
            let token = tokens.iter().find(|token| token.token_index == position);
            let (start_seconds, end_seconds, confidence) = token
                .map(|token| {
                    let start = segment_start + token.frame_index as f64 * frame_seconds;
                    let end = segment_start + (token.frame_index + 1) as f64 * frame_seconds;
                    (
                        Some(start.clamp(segment_start, segment_end)),
                        Some(end.clamp(segment_start, segment_end)),
                        Some(token.score),
                    )
                })
                .unwrap_or((None, None, None));
            AlignedChar {
                segment_index,
                char_index: character.char_index,
                character: character.character.clone(),
                start_seconds,
                end_seconds,
                confidence,
            }
        })
        .collect::<Vec<_>>();
    interpolate_missing_char_timings(
        &mut projected,
        segment_start,
        segment_end,
        interpolate_method,
    );
    Ok(projected)
}

fn whisperx_compatible_segment_chars(
    segment_index: u64,
    mut chars: Vec<AlignedChar>,
) -> Vec<AlignedChar> {
    if chars.is_empty()
        || chars
            .first()
            .is_some_and(|character| character.character == " ")
    {
        return chars;
    }
    for character in &mut chars {
        character.char_index += 1;
    }
    let mut projected = Vec::with_capacity(chars.len() + 1);
    projected.push(AlignedChar {
        segment_index,
        char_index: 0,
        character: " ".to_string(),
        start_seconds: None,
        end_seconds: None,
        confidence: None,
    });
    projected.extend(chars);
    projected
}

fn interpolate_missing_char_timings(
    chars: &mut [AlignedChar],
    segment_start: f64,
    segment_end: f64,
    method: AlignmentInterpolationMethod,
) {
    if method == AlignmentInterpolationMethod::Ignore {
        return;
    }
    for index in 0..chars.len() {
        if chars[index]
            .start_seconds
            .zip(chars[index].end_seconds)
            .is_some()
        {
            continue;
        }
        let previous = chars[..index]
            .iter()
            .rfind(|character| character.start_seconds.zip(character.end_seconds).is_some());
        let next = chars[index + 1..]
            .iter()
            .find(|character| character.start_seconds.zip(character.end_seconds).is_some());
        let midpoint = match method {
            AlignmentInterpolationMethod::Nearest => {
                nearest_midpoint(previous, next).unwrap_or((segment_start + segment_end) * 0.5)
            }
            AlignmentInterpolationMethod::Linear => linear_midpoint(index, previous, next, chars)
                .unwrap_or_else(|| {
                    nearest_midpoint(previous, next).unwrap_or((segment_start + segment_end) * 0.5)
                }),
            AlignmentInterpolationMethod::Ignore => continue,
        }
        .clamp(segment_start, segment_end);
        chars[index].start_seconds = Some(midpoint);
        chars[index].end_seconds = Some(midpoint);
    }
}

fn nearest_midpoint(previous: Option<&AlignedChar>, next: Option<&AlignedChar>) -> Option<f64> {
    match (previous, next) {
        (Some(previous), Some(next)) => {
            let previous_mid = char_midpoint(previous)?;
            let next_mid = char_midpoint(next)?;
            Some(if previous_mid.abs() <= next_mid.abs() {
                previous_mid
            } else {
                next_mid
            })
        }
        (Some(previous), None) => char_midpoint(previous),
        (None, Some(next)) => char_midpoint(next),
        (None, None) => None,
    }
}

fn linear_midpoint(
    index: usize,
    previous: Option<&AlignedChar>,
    next: Option<&AlignedChar>,
    chars: &[AlignedChar],
) -> Option<f64> {
    let previous = previous?;
    let next = next?;
    let previous_position = chars
        .iter()
        .position(|candidate| std::ptr::eq(candidate, previous))?;
    let next_position = chars
        .iter()
        .position(|candidate| std::ptr::eq(candidate, next))?;
    let denominator = (next_position - previous_position) as f64;
    if denominator <= 0.0 {
        return None;
    }
    let fraction = (index - previous_position) as f64 / denominator;
    Some(char_midpoint(previous)? + (char_midpoint(next)? - char_midpoint(previous)?) * fraction)
}

fn char_midpoint(character: &AlignedChar) -> Option<f64> {
    Some((character.start_seconds? + character.end_seconds?) * 0.5)
}

fn segment_words(segment: &media_core::TranscriptSegmentContract) -> Vec<String> {
    if segment.words().is_empty() {
        segment
            .text
            .split_whitespace()
            .map(|word| word.trim().to_string())
            .filter(|word| !word.is_empty())
            .collect()
    } else {
        segment
            .words()
            .iter()
            .map(|word| word.text.trim().to_string())
            .filter(|word| !word.is_empty())
            .collect()
    }
}

fn fallback_words_from_segment(
    segment: &media_core::TranscriptSegmentContract,
    transcript_words: &[String],
    segment_start: f64,
    segment_end: f64,
) -> Vec<AlignedWord> {
    if transcript_words.is_empty() {
        return Vec::new();
    }

    let source_words = segment
        .words()
        .iter()
        .filter(|word| !word.text.trim().is_empty())
        .collect::<Vec<_>>();
    let width = (segment_end - segment_start) / transcript_words.len() as f64;

    transcript_words
        .iter()
        .enumerate()
        .map(|(word_index, text)| {
            let source_word = source_words.get(word_index).copied();
            let synthetic_start = segment_start + word_index as f64 * width;
            let synthetic_end = (synthetic_start + width).min(segment_end);
            let (start_seconds, end_seconds) = source_word
                .and_then(|word| word.start_seconds().zip(word.end_seconds()))
                .map(|(start, end)| {
                    let start = start.clamp(segment_start, segment_end);
                    (start, end.clamp(start, segment_end))
                })
                .unwrap_or((synthetic_start, synthetic_end));
            AlignedWord {
                segment_index: segment.index,
                word_index,
                text: text.clone(),
                start_seconds,
                end_seconds,
                confidence: source_word.and_then(|word| word.confidence()),
            }
        })
        .collect()
}

fn slice_segment_samples(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    segment_start: f64,
    segment_end: f64,
) -> Result<Vec<f32>> {
    if sample_rate == 0 || channels == 0 {
        return Err(invalid_request(
            "audio sample rate and channels must be positive",
        ));
    }
    let channels = channels as usize;
    let frame_count = samples.len() / channels;
    let start_frame = (segment_start * sample_rate as f64)
        .round()
        .clamp(0.0, frame_count as f64) as usize;
    let end_frame = (segment_end * sample_rate as f64)
        .round()
        .clamp(start_frame as f64, frame_count as f64) as usize;
    let mut mono = Vec::with_capacity(end_frame - start_frame);
    for frame in start_frame..end_frame {
        let offset = frame * channels;
        let value = if channels == 1 {
            samples[offset]
        } else {
            samples[offset..offset + channels]
                .iter()
                .copied()
                .sum::<f32>()
                / channels as f32
        };
        mono.push(value);
    }
    Ok(mono)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};
    use media_core::TranscriptSegmentContract;

    use crate::wav2vec2_test_support::{
        alignment_request, minimal_tokenizer, tiny_model_tensors, write_tiny_bundle,
        write_tiny_weight_norm_bundle,
    };

    fn write_tiny_feature_norm_bundle(root: &Path, norm: &str) {
        write_tiny_bundle(root);
        std::fs::write(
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
                "feat_extract_norm": norm,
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
        let device = Device::Cpu;
        let mut tensors = tiny_model_tensors();
        tensors.insert(
            "wav2vec2.feature_extractor.conv_layers.0.layer_norm.weight".to_string(),
            Tensor::new(&[1.0f32], &device).unwrap(),
        );
        tensors.insert(
            "wav2vec2.feature_extractor.conv_layers.0.layer_norm.bias".to_string(),
            Tensor::new(&[0.0f32], &device).unwrap(),
        );
        candle_core::safetensors::save(&tensors, root.join("model.safetensors")).unwrap();
    }

    #[test]
    fn text_normalization_maps_words_to_ctc_ids() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("tokenizer.json");
        std::fs::write(&path, minimal_tokenizer()).unwrap();
        let vocab = parse_ctc_vocabulary(&path, None).unwrap();
        let ids = normalized_text_to_token_ids("hello world!", &vocab).unwrap();
        assert_eq!(
            ids,
            vec![1, 2, 3, 3, 4, 5, 6, 4, 7, 3, 8, crate::ctc::SILENT]
        );
    }

    #[test]
    fn wav2vec2_feature_extractor_group_norm_executes_tiny_bundle() {
        let temp = tempfile::tempdir().unwrap();
        write_tiny_feature_norm_bundle(temp.path(), "group");

        let emissions = emit_wav2vec2_ctc(temp.path(), &alignment_request("hello")).unwrap();

        assert!(!emissions.is_empty());
        assert!(emissions
            .iter()
            .all(|frame| frame.len() == 10 && frame.iter().all(|score| score.is_finite())));
    }

    #[test]
    fn wav2vec2_feature_extractor_layer_norm_executes_tiny_bundle() {
        let temp = tempfile::tempdir().unwrap();
        write_tiny_feature_norm_bundle(temp.path(), "layer");

        let emissions = emit_wav2vec2_ctc(temp.path(), &alignment_request("hello")).unwrap();

        assert!(!emissions.is_empty());
        assert!(emissions
            .iter()
            .all(|frame| frame.len() == 10 && frame.iter().all(|score| score.is_finite())));
    }

    #[test]
    fn positional_conv_weight_norm_rejects_bad_shape() {
        let temp = tempfile::tempdir().unwrap();
        write_tiny_weight_norm_bundle(temp.path(), false, true);

        let error = emit_wav2vec2_ctc(temp.path(), &alignment_request("hello"))
            .unwrap_err()
            .to_string();

        assert!(error.contains("model_output_mismatch"));
        assert!(error.contains("positional convolution weight norm"));
    }

    #[test]
    fn tiny_wav2vec2_model_emits_finite_log_probs() {
        let temp = tempfile::tempdir().unwrap();
        write_tiny_bundle(temp.path());
        let emissions = emit_wav2vec2_ctc(temp.path(), &alignment_request("hello")).unwrap();
        assert!(!emissions.is_empty());
        assert!(emissions
            .iter()
            .all(|frame| frame.len() == 10 && frame.iter().all(|score| score.is_finite())));
    }

    #[test]
    fn dense_segment_falls_back_to_segment_timing_without_failing_alignment() {
        let segment = Wav2Vec2CtcEmission {
            segment_index: 7,
            emissions: vec![vec![-0.1, -5.0], vec![-0.1, -5.0]],
            token_ids: vec![1, 1, 1],
            chars: vec![
                AlignedInputChar {
                    char_index: 0,
                    character: "a".to_string(),
                    is_word_delimiter: false,
                },
                AlignedInputChar {
                    char_index: 1,
                    character: "b".to_string(),
                    is_word_delimiter: false,
                },
                AlignedInputChar {
                    char_index: 2,
                    character: "c".to_string(),
                    is_word_delimiter: false,
                },
            ],
            blank_id: 0,
            transcript_words: vec!["abc".to_string()],
            fallback_words: vec![AlignedWord {
                segment_index: 7,
                word_index: 0,
                text: "abc".to_string(),
                start_seconds: 2.03,
                end_seconds: 2.17,
                confidence: Some(0.73),
            }],
            segment_start_seconds: 2.0,
            segment_end_seconds: 2.2,
            frame_seconds: 0.1,
        };

        let result = align_wav2vec2_emission_segments(
            vec![segment],
            AlignmentInterpolationMethod::Nearest,
            true,
        )
        .unwrap();

        assert_eq!(result.fallback_segment_indices, vec![7]);
        assert_eq!(result.words.len(), 1);
        assert_eq!(result.words[0].text, "abc");
        assert_eq!(result.words[0].start_seconds, 2.03);
        assert_eq!(result.words[0].end_seconds, 2.17);
        assert_eq!(result.words[0].confidence, Some(0.73));
        assert_eq!(result.chars.len(), 4);
        assert_eq!(result.chars[0].character, " ");
        assert!(result
            .chars
            .iter()
            .all(|character| character.start_seconds.is_none()
                && character.end_seconds.is_none()
                && character.confidence.is_none()));
    }

    #[test]
    fn neighbouring_lines_find_their_words_outside_their_own_times() {
        let line =
            |segment_index: u64, start: f64, end: f64, token_ids: Vec<usize>| Wav2Vec2CtcEmission {
                segment_index,
                emissions: Vec::new(),
                token_ids,
                chars: Vec::new(),
                blank_id: 0,
                transcript_words: Vec::new(),
                fallback_words: Vec::new(),
                segment_start_seconds: start,
                segment_end_seconds: end,
                frame_seconds: 0.0,
            };
        let lines = vec![line(1, 0.0, 1.0, vec![1]), line(2, 1.0, 2.0, vec![1, 2])];
        let far = line(3, 9.0, 10.0, vec![1]);
        let stretches = stretches_of(lines.iter().cloned().chain([far]).collect());
        assert_eq!(
            stretches.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![2, 1]
        );

        let emissions = [0, 0, 0, 0, 1, 0, 0, 1, 2, 0]
            .into_iter()
            .map(|id| {
                let mut row = vec![-7.0; 3];
                row[id] = -0.01;
                row
            })
            .collect::<Vec<_>>();
        assert_eq!(
            line_frames(&lines, &emissions).unwrap(),
            Some(vec![(0, 6), (6, 10)])
        );
        assert_eq!(line_frames(&lines, &emissions[..2]).unwrap(), None);
    }

    #[test]
    fn fallback_words_preserve_source_timing_and_only_fill_missing_ranges() {
        use media_core::TranscriptWordContract;

        let mut segment = TranscriptSegmentContract::new(9, "alpha beta")
            .with_time_range(Some(3.0), Some(4.0))
            .unwrap();
        segment
            .push_word(
                TranscriptWordContract::new("alpha")
                    .with_time_range(Some(3.10), Some(3.42))
                    .unwrap()
                    .with_confidence(Some(0.81))
                    .unwrap(),
            )
            .unwrap();
        segment
            .push_word(TranscriptWordContract::new("beta"))
            .unwrap();

        let words = fallback_words_from_segment(
            &segment,
            &["alpha".to_string(), "beta".to_string()],
            3.0,
            4.0,
        );

        assert_eq!(words.len(), 2);
        assert_eq!(words[0].start_seconds, 3.10);
        assert_eq!(words[0].end_seconds, 3.42);
        assert_eq!(words[0].confidence, Some(0.81));
        assert_eq!(words[1].start_seconds, 3.5);
        assert_eq!(words[1].end_seconds, 4.0);
        assert_eq!(words[1].confidence, None);
    }

    #[test]
    fn alignment_with_tiny_wav2vec2_bundle_returns_words() {
        let temp = tempfile::tempdir().unwrap();
        write_tiny_bundle(temp.path());
        let result = align_wav2vec2_ctc(
            temp.path(),
            &alignment_request("hello"),
            &ResolvedNativeDevice::Cpu,
            AlignmentInterpolationMethod::Nearest,
            true,
        )
        .unwrap();
        assert_eq!(result.words.len(), 1);
        assert_eq!(result.words[0].segment_index, 7);
        assert_eq!(result.words[0].text, "hello");
        assert!(result.words[0].start_seconds >= 0.0);
        assert!(result.words[0].end_seconds <= 1.0);
        assert!(result.words[0].end_seconds >= result.words[0].start_seconds);
        assert!(result.words[0].confidence.is_some());
        assert!(result.fallback_segment_indices.is_empty());
        assert_eq!(result.chars.len(), 6);
        assert_eq!(result.chars[0].character, " ");
        assert!(result.chars[0].start_seconds.is_none());
        assert_eq!(result.chars[1].character, "h");
        assert!(result.chars[1].start_seconds.is_some());
    }

    #[test]
    fn segment_too_short_for_the_conv_stack_stays_unaligned() {
        let temp = tempfile::tempdir().unwrap();
        write_tiny_bundle(temp.path());
        let mut request = alignment_request("hello");
        let stub = TranscriptSegmentContract::new(8, "thank you")
            .with_time_range(Some(0.5), Some(0.50002))
            .unwrap();
        request.transcript.segments.push(stub);

        let result = align_wav2vec2_ctc(
            temp.path(),
            &request,
            &ResolvedNativeDevice::Cpu,
            AlignmentInterpolationMethod::Nearest,
            false,
        )
        .unwrap();

        assert_eq!(result.words.len(), 1);
        assert_eq!(result.words[0].segment_index, 7);
    }

    #[test]
    fn whisperx_compatible_chars_include_leading_space_without_word_change() {
        let chars = vec![
            AlignedChar {
                segment_index: 3,
                char_index: 0,
                character: "T".to_string(),
                start_seconds: Some(0.1),
                end_seconds: Some(0.2),
                confidence: Some(0.9),
            },
            AlignedChar {
                segment_index: 3,
                char_index: 1,
                character: "h".to_string(),
                start_seconds: Some(0.2),
                end_seconds: Some(0.3),
                confidence: Some(0.9),
            },
        ];
        let projected = whisperx_compatible_segment_chars(3, chars);

        assert_eq!(projected.len(), 3);
        assert_eq!(projected[0].character, " ");
        assert_eq!(projected[0].char_index, 0);
        assert!(projected[0].start_seconds.is_none());
        assert_eq!(projected[1].character, "T");
        assert_eq!(projected[1].char_index, 1);
        assert_eq!(projected[2].char_index, 2);
    }

    #[test]
    fn smoke_sentence_char_projection_matches_whisperx_count() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("tokenizer.json");
        std::fs::write(&path, minimal_tokenizer()).unwrap();
        let vocab = parse_ctc_vocabulary(&path, None).unwrap();
        let chars = normalize_text_to_aligned_chars("This is a test.", &vocab).unwrap();
        let aligned = chars
            .iter()
            .map(|character| AlignedChar {
                segment_index: 0,
                char_index: character.char_index,
                character: character.character.clone(),
                start_seconds: Some(0.0),
                end_seconds: Some(0.01),
                confidence: Some(1.0),
            })
            .collect();
        let projected = whisperx_compatible_segment_chars(0, aligned);

        assert_eq!(projected.len(), 16);
        assert_eq!(projected[0].character, " ");
        assert!(projected[1..].iter().all(|character| {
            character.start_seconds.is_some() && character.end_seconds.is_some()
        }));
    }
}
