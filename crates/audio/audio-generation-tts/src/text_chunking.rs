//! Sentence-boundary chunking of long input text.

use serde::{Deserialize, Serialize};

/// Native/provider-facing chunking report for long target text.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SpeechSynthesisTextChunkingReport {
    pub strategy: String,
    pub max_characters: usize,
    pub text_character_count: usize,
    pub chunk_count: usize,
    pub preserves_in_memory_output_contract: bool,
    pub chunks: Vec<SpeechSynthesisTextChunkReport>,
}

impl Default for SpeechSynthesisTextChunkingReport {
    fn default() -> Self {
        Self {
            strategy: TTS_TEXT_CHUNKING_STRATEGY.to_string(),
            max_characters: DEFAULT_TTS_TEXT_CHUNK_MAX_CHARS,
            text_character_count: 0,
            chunk_count: 0,
            preserves_in_memory_output_contract: true,
            chunks: Vec::new(),
        }
    }
}

/// A target text chunk span, expressed in character offsets.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SpeechSynthesisTextChunkReport {
    pub index: usize,
    pub start_char: usize,
    pub end_char: usize,
    pub character_count: usize,
}

const DEFAULT_TTS_TEXT_CHUNK_MAX_CHARS: usize = 120;

const TTS_TEXT_CHUNKING_STRATEGY: &str = "sentence-boundary";

/// Reports deterministic long-text chunking while preserving single-buffer PCM output.
pub fn speech_synthesis_text_chunking_report(text: &str) -> SpeechSynthesisTextChunkingReport {
    let chunks = speech_synthesis_text_chunk_spans(text)
        .into_iter()
        .enumerate()
        .map(
            |(index, (start_char, end_char))| SpeechSynthesisTextChunkReport {
                index,
                start_char,
                end_char,
                character_count: end_char.saturating_sub(start_char),
            },
        )
        .collect::<Vec<_>>();
    SpeechSynthesisTextChunkingReport {
        strategy: TTS_TEXT_CHUNKING_STRATEGY.to_string(),
        max_characters: DEFAULT_TTS_TEXT_CHUNK_MAX_CHARS,
        text_character_count: text.chars().count(),
        chunk_count: chunks.len(),
        preserves_in_memory_output_contract: true,
        chunks,
    }
}

pub(crate) fn speech_synthesis_text_chunks(text: &str) -> Vec<String> {
    speech_synthesis_text_chunk_spans(text)
        .into_iter()
        .filter_map(|(start, end)| text_by_char_range(text, start, end))
        .map(|chunk| chunk.trim().to_string())
        .filter(|chunk| !chunk.is_empty())
        .collect()
}

fn speech_synthesis_text_chunk_spans(text: &str) -> Vec<(usize, usize)> {
    let chars = text.chars().collect::<Vec<_>>();
    if chars.is_empty() {
        return Vec::new();
    }
    let mut spans = Vec::new();
    let mut start = leading_non_whitespace(&chars, 0);
    while start < chars.len() {
        let hard_end = (start + DEFAULT_TTS_TEXT_CHUNK_MAX_CHARS).min(chars.len());
        if hard_end == chars.len() {
            spans.push((start, chars.len()));
            break;
        }
        let minimum_soft_end = start + (DEFAULT_TTS_TEXT_CHUNK_MAX_CHARS / 3);
        let end = (minimum_soft_end..=hard_end)
            .rev()
            .find(|candidate| is_chunk_boundary(chars[*candidate - 1]))
            .unwrap_or(hard_end);
        spans.push((start, end));
        start = leading_non_whitespace(&chars, end);
    }
    spans
}

fn leading_non_whitespace(chars: &[char], mut index: usize) -> usize {
    while index < chars.len() && chars[index].is_whitespace() {
        index += 1;
    }
    index
}

fn is_chunk_boundary(character: char) -> bool {
    matches!(character, '.' | '?' | '!' | ';' | ':' | '\n') || character.is_whitespace()
}

fn text_by_char_range(text: &str, start_char: usize, end_char: usize) -> Option<&str> {
    let start_byte = byte_index_for_char(text, start_char)?;
    let end_byte = byte_index_for_char(text, end_char)?;
    Some(&text[start_byte..end_byte])
}

fn byte_index_for_char(text: &str, char_index: usize) -> Option<usize> {
    if char_index == text.chars().count() {
        return Some(text.len());
    }
    text.char_indices()
        .nth(char_index)
        .map(|(byte_index, _)| byte_index)
}
