//! Timestamp token decoding, logit suppression rules and segment projection.

use crate::{
    invalid_request, model_output_mismatch, CandleWhisperDecodeRequestConfig,
    CandleWhisperTimingMode,
};
use candle_transformers::models::whisper;
#[cfg(test)]
use media_core::TranscriptWordContract;
use media_core::{Result, TranscriptSegmentContract};
#[cfg(test)]
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use tokenizers::Tokenizer;

use super::*;

const WHISPER_TIMESTAMP_SECONDS_PER_TOKEN: f64 = 0.02;
pub(super) const WHISPER_START_OF_PREV_TOKEN: &str = "<|startofprev|>";
const WHISPER_TIMESTAMP_TOKEN_COUNT: u32 =
    (whisper::CHUNK_LENGTH as f64 / WHISPER_TIMESTAMP_SECONDS_PER_TOKEN) as u32 + 1;

pub(super) fn decode_timestamp_window(
    tokenizer: &Tokenizer,
    token_ids: &[u32],
) -> Result<Option<WhisperDecodedWindow>> {
    let spec = whisper_timestamp_spec(tokenizer)?;
    decode_timestamp_window_with_spec(tokenizer, token_ids, &spec)
}

fn decode_timestamp_window_with_spec(
    tokenizer: &Tokenizer,
    token_ids: &[u32],
    spec: &WhisperTimestampSpec,
) -> Result<Option<WhisperDecodedWindow>> {
    let read = read_timestamp_tokens(tokenizer, token_ids, spec)?;
    if read.unclosed_text || !read.saw_timestamp {
        return Ok(None);
    }
    let text = read
        .segments
        .iter()
        .map(|segment| segment.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    Ok(Some(WhisperDecodedWindow {
        text,
        segments: read.segments,
    }))
}

/// What a timestamp-token stream closed and where it stopped.
struct TimestampTokenRead {
    /// The segments a start and an end timestamp bound.
    segments: Vec<WhisperDecodedSegment>,
    saw_timestamp: bool,
    /// Text follows the last closed segment and no timestamp ends it.
    unclosed_text: bool,
    /// Start of a segment the stream opened and did not close.
    open_segment_start: Option<f64>,
    /// Number of leading tokens up to the end timestamp of the last closed segment.
    closed_token_count: usize,
}

fn read_timestamp_tokens(
    tokenizer: &Tokenizer,
    token_ids: &[u32],
    spec: &WhisperTimestampSpec,
) -> Result<TimestampTokenRead> {
    let mut segments = Vec::new();
    let mut pending_text_tokens = Vec::new();
    let mut segment_start = None;
    let mut previous_timestamp = None;
    let mut saw_timestamp = false;
    let mut segment_open = false;
    let mut closed_token_count = 0;

    for (index, token_id) in token_ids.iter().enumerate() {
        if let Some(seconds) = timestamp_seconds(*token_id, spec) {
            saw_timestamp = true;
            // A timestamp after text ends that text's segment; any other timestamp starts one.
            segment_open = pending_text_tokens.is_empty();
            if !segment_open {
                closed_token_count = index + 1;
            }
            if let Some(previous) = previous_timestamp {
                if seconds < previous {
                    return Err(model_output_mismatch(format!(
                        "Whisper timestamp tokens are not monotonic: {seconds:.2} after {previous:.2}"
                    )));
                }
            }
            if !pending_text_tokens.is_empty() {
                let start_seconds = segment_start.unwrap_or(seconds);
                if seconds < start_seconds {
                    return Err(model_output_mismatch(format!(
                        "Whisper timestamp segment ends before it starts: {seconds:.2} < {start_seconds:.2}"
                    )));
                }
                let text = decode_text_tokens(tokenizer, &pending_text_tokens)?;
                if !text.is_empty() {
                    segments.push(WhisperDecodedSegment {
                        text,
                        start_seconds,
                        end_seconds: seconds,
                        token_ids: std::mem::take(&mut pending_text_tokens),
                    });
                } else {
                    pending_text_tokens.clear();
                }
            }
            segment_start = Some(seconds);
            previous_timestamp = Some(seconds);
        } else {
            pending_text_tokens.push(*token_id);
        }
    }

    let unclosed_text = !pending_text_tokens.is_empty();
    Ok(TimestampTokenRead {
        segments,
        saw_timestamp,
        unclosed_text,
        open_segment_start: (segment_open || unclosed_text)
            .then_some(segment_start)
            .flatten(),
        closed_token_count,
    })
}

/// The part of a window a timestamp decode did not transcribe.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct WhisperUnreadTail {
    /// Where the unread audio starts, in seconds from the window start.
    pub(super) start_seconds: f64,
    /// The segments the decode closed before it.
    pub(super) segments: Vec<WhisperDecodedSegment>,
    /// Number of leading tokens that belong to those segments.
    pub(super) closed_token_count: usize,
}

/// The audio a timestamp decode asks to be decoded separately.
///
/// When a window's audio stops inside an utterance, Whisper does not transcribe that utterance:
/// it emits the utterance's start timestamp and ends there (`… text<|27.20|><|27.20|>`), and the
/// next window is expected to start at that time, as in OpenAI Whisper's `transcribe`. Text after
/// the last closed segment that no timestamp ends is treated the same way. A stream that ends
/// with the end timestamp of its last segment has no unread tail.
pub(super) fn unread_tail(
    tokenizer: &Tokenizer,
    token_ids: &[u32],
) -> Result<Option<WhisperUnreadTail>> {
    let Some(spec) = optional_whisper_timestamp_spec(tokenizer)? else {
        return Ok(None);
    };
    let read = read_timestamp_tokens(tokenizer, token_ids, &spec)?;
    Ok(read
        .open_segment_start
        .map(|start_seconds| WhisperUnreadTail {
            start_seconds,
            segments: read.segments,
            closed_token_count: read.closed_token_count,
        }))
}

pub(super) fn whisper_timestamp_spec(tokenizer: &Tokenizer) -> Result<WhisperTimestampSpec> {
    let begin_token_id = token_id(tokenizer, "<|0.00|>").ok_or_else(|| {
        invalid_request("Whisper tokenizer is missing timestamp token `<|0.00|>`")
    })?;
    let end_token_id = token_id(tokenizer, "<|30.00|>")
        .map(|token| token + 1)
        .unwrap_or(begin_token_id + WHISPER_TIMESTAMP_TOKEN_COUNT);
    if end_token_id <= begin_token_id {
        return Err(invalid_request(
            "Whisper timestamp token range is empty or malformed",
        ));
    }
    Ok(WhisperTimestampSpec {
        begin_token_id,
        end_token_id,
        seconds_per_token: WHISPER_TIMESTAMP_SECONDS_PER_TOKEN,
    })
}

fn optional_whisper_timestamp_spec(tokenizer: &Tokenizer) -> Result<Option<WhisperTimestampSpec>> {
    if token_id(tokenizer, "<|0.00|>").is_none() {
        return Ok(None);
    }
    whisper_timestamp_spec(tokenizer).map(Some)
}

pub(super) fn timestamp_spec_for_timing_mode(
    tokenizer: &Tokenizer,
    mode: CandleWhisperTimingMode,
) -> Result<Option<WhisperTimestampSpec>> {
    match mode {
        CandleWhisperTimingMode::Auto => optional_whisper_timestamp_spec(tokenizer),
        CandleWhisperTimingMode::NoTimestamps => Ok(None),
        CandleWhisperTimingMode::TimestampTokensRequired => {
            whisper_timestamp_spec(tokenizer).map(Some)
        }
    }
}

pub(super) fn timestamp_seconds(token_id: u32, spec: &WhisperTimestampSpec) -> Option<f64> {
    (spec.begin_token_id..spec.end_token_id)
        .contains(&token_id)
        .then(|| (token_id - spec.begin_token_id) as f64 * spec.seconds_per_token)
}

/// The timestamp rules of OpenAI Whisper's `ApplyTimestampRules` (`whisper/decoding.py`), which
/// Transformers' `WhisperTimeStampLogitsProcessor` copies. `generated` holds the tokens sampled
/// after the prompt. The caller suppresses `<|notimestamps|>`.
pub(super) fn apply_timestamp_logit_rules(
    logits: &mut [f32],
    generated: &[u32],
    spec: &WhisperTimestampSpec,
    eos: u32,
    max_initial_timestamp_index: u32,
) {
    let begin = spec.begin_token_id;
    let end = spec.end_token_id;
    let is_timestamp = |token: &u32| timestamp_seconds(*token, spec).is_some();
    let last_was_timestamp = generated.last().is_some_and(is_timestamp);
    let penultimate_was_timestamp =
        generated.len() < 2 || is_timestamp(&generated[generated.len() - 2]);
    // "timestamps have to appear in pairs, except directly before EOT"
    if last_was_timestamp {
        if penultimate_was_timestamp {
            suppress_range(logits, begin, end);
        } else {
            suppress_range(logits, 0, eos);
        }
    }
    // "timestamps shouldn't decrease; [...] also force each segment to have a nonzero length":
    // only the timestamp that ends a segment may be repeated, to start the next one.
    if let Some(last_timestamp) = generated.iter().rev().find(|token| is_timestamp(token)) {
        let first_allowed = if last_was_timestamp && !penultimate_was_timestamp {
            *last_timestamp
        } else {
            *last_timestamp + 1
        };
        suppress_range(logits, begin, first_allowed);
    }
    if generated.is_empty() {
        // "suppress generating non-timestamp tokens at the beginning"
        suppress_range(logits, 0, begin);
        // "apply the `max_initial_timestamp` option"
        suppress_range(logits, begin + max_initial_timestamp_index + 1, end);
    }
    // "if sum of probability over timestamps is above any other token, sample timestamp"
    let timestamp_logprob = logsumexp_range(logits, begin, end);
    let max_text_logprob = max_finite_range(logits, 0, begin);
    if let (Some(timestamp_logprob), Some(max_text_logprob)) = (timestamp_logprob, max_text_logprob)
    {
        if timestamp_logprob > max_text_logprob {
            suppress_range(logits, 0, begin);
        }
    }
}

pub(super) fn suppress_token(logits: &mut [f32], token: u32) {
    if let Some(logit) = logits.get_mut(token as usize) {
        *logit = f32::NEG_INFINITY;
    }
}

pub(super) fn request_suppressed_token_ids(
    tokenizer: &Tokenizer,
    config: &CandleWhisperDecodeRequestConfig,
) -> BTreeSet<u32> {
    let mut suppressed = config
        .suppressed_token_ids
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    if config.suppress_numerals {
        suppressed.extend(
            tokenizer
                .get_vocab(true)
                .into_iter()
                .filter_map(|(token, token_id)| {
                    let special = token.starts_with("<|") && token.ends_with("|>");
                    (!special && token.chars().any(char::is_numeric)).then_some(token_id)
                }),
        );
    }
    suppressed
}

pub(super) fn suppress_range(logits: &mut [f32], start: u32, end: u32) {
    let start = start as usize;
    let end = (end as usize).min(logits.len());
    if start >= end {
        return;
    }
    for logit in &mut logits[start..end] {
        *logit = f32::NEG_INFINITY;
    }
}

pub(super) fn argmax_finite(logits: &[f32]) -> Option<usize> {
    logits
        .iter()
        .enumerate()
        .filter(|(_, logit)| logit.is_finite())
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index)
}

fn max_finite_range(logits: &[f32], start: u32, end: u32) -> Option<f32> {
    let start = start as usize;
    let end = (end as usize).min(logits.len());
    if start >= end {
        return None;
    }
    logits[start..end]
        .iter()
        .copied()
        .filter(|logit| logit.is_finite())
        .max_by(f32::total_cmp)
}

fn logsumexp_range(logits: &[f32], start: u32, end: u32) -> Option<f32> {
    let start = start as usize;
    let end = (end as usize).min(logits.len());
    if start >= end {
        return None;
    }
    let max = logits[start..end]
        .iter()
        .copied()
        .filter(|logit| logit.is_finite())
        .max_by(f32::total_cmp)?;
    let sum = logits[start..end]
        .iter()
        .copied()
        .filter(|logit| logit.is_finite())
        .map(|logit| (logit - max).exp())
        .sum::<f32>();
    (sum > 0.0).then(|| max + sum.ln())
}

pub(super) fn has_stable_timestamp_segments(
    decoded: &WhisperDecodedWindow,
    samples: &[f32],
) -> bool {
    let audio_duration = samples.len() as f64 / whisper::SAMPLE_RATE as f64;
    let joined_text = decoded
        .segments
        .iter()
        .map(|segment| segment.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    !joined_text.trim().is_empty()
        && joined_text
            .trim()
            .chars()
            .any(|character| character.is_alphanumeric())
        && decoded.segments.iter().all(|segment| {
            !segment.text.trim().is_empty()
                && segment.end_seconds > segment.start_seconds
                && segment.start_seconds >= 0.0
                && segment.end_seconds <= audio_duration + 0.5
        })
        && decoded
            .segments
            .last()
            .is_some_and(|segment| segment.end_seconds >= audio_duration * 0.85)
}

/// The text of `token_ids`. Timestamp tokens are left out, as in OpenAI Whisper's
/// `Tokenizer.decode`: the tokenizer files of some models do not mark them as special.
pub(super) fn decode_text_tokens(tokenizer: &Tokenizer, token_ids: &[u32]) -> Result<String> {
    let text_tokens = match optional_whisper_timestamp_spec(tokenizer)? {
        Some(spec) => token_ids
            .iter()
            .copied()
            .filter(|token| timestamp_seconds(*token, &spec).is_none())
            .collect(),
        None => token_ids.to_vec(),
    };
    tokenizer
        .decode(&text_tokens, true)
        .map(clean_decoded_text)
        .map_err(|error| model_output_mismatch(format!("failed to decode Whisper tokens: {error}")))
}

fn clean_decoded_text(text: String) -> String {
    text.replace("  ", " ").trim().to_string()
}

pub(super) fn window_fallback_segment(
    index: u64,
    text: String,
    start_seconds: f64,
    end_seconds: f64,
    language: Option<String>,
) -> Result<TranscriptSegmentContract> {
    let mut segment = TranscriptSegmentContract::new(index, text)
        .with_time_range(Some(start_seconds), Some(end_seconds))?;
    segment.language = language;
    segment
        .attributes
        .insert("provider".to_string(), "candle-whisper".to_string());
    segment
        .attributes
        .insert("timing".to_string(), "global".to_string());
    Ok(segment)
}

pub(super) fn decoded_window_to_contract_segments(
    decoded: WhisperDecodedWindow,
    next_index: &mut u64,
    window_start_seconds: f64,
    (clip_start_seconds, clip_end_seconds): (f64, f64),
    language: Option<String>,
) -> Result<Vec<TranscriptSegmentContract>> {
    let mut segments = Vec::new();
    for decoded_segment in decoded.segments {
        let text = decoded_segment.text.trim().to_string();
        if text.is_empty() {
            continue;
        }
        let global_start = (window_start_seconds + decoded_segment.start_seconds)
            .clamp(clip_start_seconds, clip_end_seconds);
        let global_end = (window_start_seconds + decoded_segment.end_seconds)
            .clamp(clip_start_seconds, clip_end_seconds);
        // Entirely inside the context padding, i.e. outside the speech chunk:
        // the neighbouring chunk owns that audio.
        if global_end <= global_start {
            continue;
        }
        let mut segment = TranscriptSegmentContract::new(*next_index, text)
            .with_time_range(Some(global_start), Some(global_end))?;
        *next_index += 1;
        segment.language = language.clone();
        segment
            .attributes
            .insert("provider".to_string(), "candle-whisper".to_string());
        segment
            .attributes
            .insert("timing".to_string(), "global".to_string());
        segment.attributes.insert(
            "timingSource".to_string(),
            "whisperTimestampTokens".to_string(),
        );
        segments.push(segment);
    }
    Ok(segments)
}

#[cfg(test)]
pub(super) fn project_words_from_timestamp_segment(
    segment: &WhisperDecodedSegment,
) -> Vec<TranscriptWordContract> {
    let text = segment.text.trim();
    let words = text.split_whitespace().collect::<Vec<_>>();
    if words.is_empty() {
        return Vec::new();
    }

    let word_count = words.len();
    let weights = words
        .iter()
        .map(|word| word.chars().count())
        .collect::<Vec<_>>();
    let total_chars = weights.iter().sum::<usize>();
    if total_chars == 0 {
        return Vec::new();
    }

    let start = segment.start_seconds;
    let end = segment.end_seconds;
    let duration = (end - start).max(0.0);
    let mut cursor = start;
    words
        .into_iter()
        .zip(weights)
        .enumerate()
        .map(|(index, (word, weight))| {
            let word_start = cursor.clamp(start, end);
            let projected_end = if index + 1 == word_count {
                end
            } else {
                cursor + duration * weight as f64 / total_chars as f64
            };
            let word_end = projected_end.clamp(word_start, end);
            cursor = word_end;
            let mut contract = TranscriptWordContract::new(word)
                .with_time_range(Some(word_start), Some(word_end))
                .expect("projected word timing stays inside its decoded segment");
            contract.attributes = BTreeMap::from([(
                "timing".to_string(),
                "whisperTimestampProjection".to_string(),
            )]);
            contract
        })
        .collect()
}

pub(super) fn token_id(tokenizer: &Tokenizer, token: &str) -> Option<u32> {
    tokenizer.token_to_id(token)
}

/// Whisper's no-speech token: `<|nospeech|>` from large-v3 on, `<|nocaptions|>`
/// in earlier vocabularies (tiny through large-v2), as in OpenAI's tokenizer.
pub(super) fn no_speech_token_id(tokenizer: &Tokenizer) -> Option<u32> {
    token_id(tokenizer, "<|nospeech|>").or_else(|| token_id(tokenizer, "<|nocaptions|>"))
}
