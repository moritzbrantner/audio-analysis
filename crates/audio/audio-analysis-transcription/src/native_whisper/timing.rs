//! The timing modes: which decodes a window gets, all from one encoder pass.

use crate::{model_output_mismatch, CandleWhisperTimingMode};
use media_core::Result;

use super::*;

/// How much of the temperature schedule a decode may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WhisperAttempts {
    /// The first temperature only.
    First,
    /// Every temperature, until one passes the thresholds.
    Schedule,
}

/// What the timing modes need from a model. The session implements it; tests count the calls.
pub(super) trait WhisperWindowDecoder {
    type Encoded;

    /// One encoder pass over `windows`.
    fn encode(&mut self, windows: &[ChunkWindow]) -> Result<Self::Encoded>;

    /// Decodes the rows `rows` of an encoder output, one result per row. `preceding_tokens`
    /// follow the request prompt.
    fn decode(
        &mut self,
        encoded: &Self::Encoded,
        rows: &[usize],
        mode: WhisperDecodeMode,
        attempts: WhisperAttempts,
        preceding_tokens: &[u32],
    ) -> Result<Vec<WhisperDecodeOutput>>;
}

/// Decodes `windows` in the timing mode `mode`. `timestamp_tokens` says whether the tokenizer
/// defines them.
///
/// The windows are encoded once, and every decode of a window reads that encoder output. Only
/// the unread tail of a window is encoded on its own, because it is other audio (see
/// [`decode_unread_tails`]).
///
/// `Auto` first decodes timestamp tokens at the first temperature alone. A window whose result
/// fails the decode thresholds or has no stable segments is decoded as plain text instead, and
/// only that decode walks the temperature schedule: the schedule is never spent on a result that
/// is discarded for its timing.
pub(super) fn decode_timed_windows<D: WhisperWindowDecoder>(
    decoder: &mut D,
    windows: &[ChunkWindow],
    mode: CandleWhisperTimingMode,
    timestamp_tokens: bool,
) -> Result<Vec<WhisperTimedWindow>> {
    if windows.is_empty() {
        return Ok(Vec::new());
    }
    let encoded = decoder.encode(windows)?;
    let all_rows = (0..windows.len()).collect::<Vec<_>>();
    match mode {
        CandleWhisperTimingMode::NoTimestamps => plain_windows(decoder, &encoded, &all_rows, None),
        CandleWhisperTimingMode::Auto if !timestamp_tokens => plain_windows(
            decoder,
            &encoded,
            &all_rows,
            Some("missingTimestampMetadata"),
        ),
        CandleWhisperTimingMode::Auto => {
            let attempts = WhisperAttempts::First;
            let mut results = vec![None; windows.len()];
            let mut rejected_rows = Vec::new();
            let mut rejected = Vec::new();
            for (row, decoded) in
                timestamp_windows_to_end(decoder, &encoded, windows, &all_rows, attempts)?
                    .into_iter()
                    .enumerate()
            {
                let reason = if decoded.diagnostics.thresholds_failed {
                    Some("timestampDecodeBelowThresholds")
                } else if has_stable_timestamp_segments(&decoded.window, &windows[row].samples) {
                    None
                } else {
                    Some("unstableTimestampSegments")
                };
                match reason {
                    None => results[row] = Some(timestamp_window(decoded)),
                    Some(reason) => {
                        rejected_rows.push(row);
                        rejected.push((reason, decoded.diagnostics));
                    }
                }
            }
            if !rejected_rows.is_empty() {
                let fallbacks = plain_windows(decoder, &encoded, &rejected_rows, None)?;
                for ((row, (reason, timestamp_diagnostics)), mut fallback) in
                    rejected_rows.into_iter().zip(rejected).zip(fallbacks)
                {
                    fallback.fallback_reason = Some(reason);
                    fallback
                        .diagnostics
                        .add_generation_counts_from(&timestamp_diagnostics);
                    fallback.diagnostics.timestamp_tokens_requested =
                        timestamp_diagnostics.timestamp_tokens_requested;
                    fallback.diagnostics.timestamp_tokens_present =
                        timestamp_diagnostics.timestamp_tokens_present;
                    fallback.diagnostics.decoded_token_ids =
                        timestamp_diagnostics.decoded_token_ids;
                    results[row] = Some(fallback);
                }
            }
            Ok(results
                .into_iter()
                .map(|result| result.expect("every Whisper window is decoded"))
                .collect())
        }
        CandleWhisperTimingMode::TimestampTokensRequired => {
            let attempts = WhisperAttempts::Schedule;
            timestamp_windows_to_end(decoder, &encoded, windows, &all_rows, attempts)?
                .into_iter()
                .zip(windows)
                .map(|(decoded, window)| {
                    if !has_stable_timestamp_segments(&decoded.window, &window.samples) {
                        return Err(model_output_mismatch(
                            "Whisper timestamp-token decode produced no stable bounded text segments",
                        ));
                    }
                    Ok(timestamp_window(decoded))
                })
                .collect()
        }
    }
}

/// Plain-text decodes of `rows`, timed by their windows.
fn plain_windows<D: WhisperWindowDecoder>(
    decoder: &mut D,
    encoded: &D::Encoded,
    rows: &[usize],
    fallback_reason: Option<&'static str>,
) -> Result<Vec<WhisperTimedWindow>> {
    Ok(decoder
        .decode(
            encoded,
            rows,
            WhisperDecodeMode::WithoutTimestamps,
            WhisperAttempts::Schedule,
            &[],
        )?
        .into_iter()
        .map(|decoded| WhisperTimedWindow {
            conditioning_token_ids: decoded.diagnostics.decoded_token_ids.clone(),
            decoded: decoded.window,
            timing: WhisperWindowTiming::ChunkWindow,
            fallback_reason,
            diagnostics: decoded.diagnostics,
        })
        .collect())
}

/// Timestamp-token decodes of `rows`, each continued over the audio the model left unread.
fn timestamp_windows_to_end<D: WhisperWindowDecoder>(
    decoder: &mut D,
    encoded: &D::Encoded,
    windows: &[ChunkWindow],
    rows: &[usize],
    attempts: WhisperAttempts,
) -> Result<Vec<WhisperDecodeOutput>> {
    let mode = WhisperDecodeMode::TimestampTokens;
    let decoded = decoder.decode(encoded, rows, mode, attempts, &[])?;
    rows.iter()
        .zip(decoded)
        .map(|(row, first)| {
            decode_unread_tails(&windows[*row].samples, first, |tail, preceding_tokens| {
                let encoded_tail = decoder.encode(&[ChunkWindow::standalone(tail)])?;
                let mut outputs =
                    decoder.decode(&encoded_tail, &[0], mode, attempts, preceding_tokens)?;
                Ok(outputs.remove(0))
            })
        })
        .collect()
}

fn timestamp_window(decoded: WhisperDecodeOutput) -> WhisperTimedWindow {
    WhisperTimedWindow {
        conditioning_token_ids: decoded.diagnostics.decoded_token_ids.clone(),
        decoded: decoded.window,
        timing: WhisperWindowTiming::WhisperTimestampTokens,
        fallback_reason: None,
        diagnostics: decoded.diagnostics,
    }
}
