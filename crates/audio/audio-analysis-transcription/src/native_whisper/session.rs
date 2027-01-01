//! Candle Whisper session: model load, window transcription and encoding.

use crate::native_device::ResolvedNativeDevice;
use crate::native_whisper_quantized::CandleQ8WhisperModel;
use crate::{
    candle_batch_count, invalid_request, model_output_mismatch, setup_error, AsrRequest,
    AsrResponse, CandleWhisperDecodeRequestConfig, CandleWhisperDecodeRuntime,
    CandleWhisperOptions, CandleWhisperRuntimeControls, CandleWhisperTimingMode,
    CandleWhisperTranscriptionRequestConfig,
};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::whisper;
use media_core::Result;
use tokenizers::Tokenizer;

use super::*;

pub(super) struct CandleWhisperSession {
    pub(super) setup: WhisperRunSetup,
    /// Decode language of the current request: the requested one, or the one
    /// detected from the first window when none was requested.
    pub(super) language: Option<String>,
    pub(super) device: Device,
    pub(super) model: WhisperModel,
    pub(super) tokenizer: Tokenizer,
    pub(super) generation: GenerationConfig,
    mel_filters: Vec<f32>,
    encoder_duration_seconds: f64,
    /// Windows and resumed tails the encoder has processed for the current request.
    encoded_window_count: usize,
    pub(super) decoder_duration_seconds: f64,
}

pub(super) fn whisper_max_generated_tokens(
    generation: &GenerationConfig,
    config: &whisper::Config,
    prompt_length: usize,
) -> usize {
    let total_max_length = generation
        .max_length
        .unwrap_or(config.max_target_positions)
        .min(config.max_target_positions);
    (total_max_length / 2).min(total_max_length.saturating_sub(prompt_length))
}

impl CandleWhisperSession {
    pub(super) fn load(setup: WhisperRunSetup) -> Result<Self> {
        let device = candle_device(&setup.resolved_device)?;
        let config: whisper::Config = read_json(&setup.bundle.config_json, "config.json")?;
        let mut generation: GenerationConfig = read_json(
            &setup.bundle.generation_config_json,
            "generation_config.json",
        )?;
        generation.resolve_multilingual(config.vocab_size);
        let _preprocessor: serde_json::Value = read_json(
            &setup.bundle.preprocessor_config_json,
            "preprocessor_config.json",
        )?;
        let tokenizer = Tokenizer::from_file(&setup.bundle.tokenizer_json).map_err(|error| {
            invalid_request(format!(
                "failed to load tokenizer `{}`: {error}",
                setup.bundle.tokenizer_json.display()
            ))
        })?;
        let model = match setup.model_format {
            WhisperModelFormat::Safetensors => {
                let vb = unsafe {
                    VarBuilder::from_mmaped_safetensors(
                        &[setup.bundle.model_safetensors.as_path()],
                        setup.model_weight_dtype,
                        &device,
                    )
                }
                .map_err(|error| {
                    setup_error(format!(
                        "failed to load Candle Whisper weights `{}`: {error}",
                        setup.bundle.model_safetensors.display()
                    ))
                })?;
                WhisperModel::Safetensors(CachedWhisper::load(&vb, config.clone()).map_err(
                    |error| {
                        setup_error(format!(
                            "failed to construct Candle Whisper model from `{}`: {error}",
                            setup.bundle.root.display()
                        ))
                    },
                )?)
            }
            WhisperModelFormat::GgufQ8_0 => {
                let path = setup
                    .bundle
                    .model_q8_0_gguf
                    .as_deref()
                    .expect("validated Q8 setup includes GGUF weights");
                WhisperModel::Q8(
                    CandleQ8WhisperModel::from_gguf(path, config.clone(), &device).map_err(
                        |error| {
                            setup_error(format!(
                                "failed to construct Q8_0 Candle Whisper model from `{}`: {error}",
                                path.display()
                            ))
                        },
                    )?,
                )
            }
        };
        let mel_filters =
            mel_filter_bank(config.num_mel_bins, whisper::N_FFT, whisper::SAMPLE_RATE);
        Ok(Self {
            language: setup.language.clone(),
            setup,
            device,
            model,
            tokenizer,
            generation,
            mel_filters,
            encoder_duration_seconds: 0.0,
            encoded_window_count: 0,
            decoder_duration_seconds: 0.0,
        })
    }

    pub(super) fn transcribe_chunks(
        &mut self,
        options: &CandleWhisperOptions,
        config: &CandleWhisperTranscriptionRequestConfig,
        request: AsrRequest,
        observe_progress: &mut dyn FnMut(f64) -> Result<()>,
    ) -> Result<AsrResponse> {
        let controls = &config.runtime;
        let mut decode = self.resolve_request_decode_config(&config.decode)?;
        if decode
            .no_speech_gate
            .limits_fallback_to_first_attempt(request.speech_evidence)
        {
            decode.search.temperature_schedule.truncate(1);
        }
        decode.no_speech_gate = decode.no_speech_gate.resolve(request.speech_evidence);
        let decode = &decode;
        let window_controls = &config.window;
        debug_assert!(!decode.search.temperature_schedule.is_empty());
        let mut segments = Vec::new();
        let mut next_index = 0_u64;
        let mut used_timestamp_tokens = false;
        let mut used_timestamp_word_projection = false;
        let mut timestamp_tokens_requested = false;
        let mut timestamp_tokens_present = false;
        let mut rejected_timestamp_segments = false;
        let mut timing_fallbacks = Vec::new();
        let mut decoder_prompt_prefill_count = 0_usize;
        let mut decoder_cached_token_step_count = 0_usize;
        let mut decoder_input_token_count = 0_usize;
        let mut generated_token_count = 0_usize;
        let mut decoder_completed_row_count = 0_usize;
        let mut decoder_max_active_row_batch_size = 0_usize;
        let mut decoder_effective_active_batch_sizes = Vec::new();
        let mut decoder_active_row_compaction_count = 0_usize;
        let mut decoder_self_attention_cache_reused = false;
        let mut decoder_cross_attention_cache_reused = false;
        let mut average_log_probabilities = Vec::new();
        let mut no_speech_probabilities = Vec::new();
        let mut compression_ratios = Vec::new();
        let mut attempted_temperatures = Vec::new();
        let mut no_speech_rejected = false;
        let mut compression_rejected_windows = 0_usize;
        let mut resumed_window_tails = 0_usize;
        let mut window_decode_evidence = Vec::new();
        let mut prompt_state = WhisperRequestPromptState::new(decode);
        self.encoder_duration_seconds = 0.0;
        self.encoded_window_count = 0;
        self.decoder_duration_seconds = 0.0;
        let request_started = std::time::Instant::now();
        let detected_language = match &self.setup.language {
            Some(language) => {
                self.language = Some(language.clone());
                None
            }
            None => {
                let detected = self.detect_language(&request.audio.samples)?;
                self.language = detected.as_ref().map(|(language, _)| language.clone());
                detected
            }
        };
        let max_prompt_tokens = (self.model.config().max_target_positions / 2).saturating_sub(1);
        let batch_size = candle_batch_size(options, request.chunks.len());
        let speech_seconds = |chunks: &[crate::SpeechSpan]| -> f64 {
            chunks
                .iter()
                .map(|chunk| chunk.end_seconds - chunk.start_seconds)
                .sum()
        };
        let total_seconds = speech_seconds(&request.chunks);
        let mut finished_seconds = 0.0_f64;
        for batch in request.chunks.chunks(batch_size) {
            let batch_seconds = speech_seconds(batch);
            let windows = collect_chunk_windows(
                &request.audio.samples,
                request.audio.sample_rate,
                batch,
                window_controls,
            )?;
            let timed_windows = match options.decode_runtime {
                CandleWhisperDecodeRuntime::AutoregressiveKvCache => {
                    let mut decoded = Vec::with_capacity(windows.len());
                    for (position, window) in windows.iter().enumerate() {
                        let mut window_decode = decode.clone();
                        window_decode.initial_prompt_tokens =
                            prompt_state.current_prompt_tokens(max_prompt_tokens);
                        let timed = self
                            .decode_windows_with_timing_mode(
                                std::slice::from_ref(window),
                                window_controls.timing_mode,
                                &window_decode,
                            )?
                            .remove(0);
                        prompt_state.record_generated_tokens(
                            &timed.conditioning_token_ids,
                            max_prompt_tokens,
                        );
                        decoded.push(timed);
                        let share = (position + 1) as f64 / windows.len() as f64;
                        let finished = finished_seconds + batch_seconds * share;
                        observe_progress((finished / total_seconds).min(1.0))?;
                    }
                    decoded
                }
                CandleWhisperDecodeRuntime::ActiveRowTensorBatch => self
                    .decode_windows_with_timing_mode(
                        &windows,
                        window_controls.timing_mode,
                        decode,
                    )?,
            };
            finished_seconds += batch_seconds;
            if options.decode_runtime == CandleWhisperDecodeRuntime::ActiveRowTensorBatch {
                observe_progress((finished_seconds / total_seconds).min(1.0))?;
            }
            for (window, timed) in windows.iter().zip(timed_windows) {
                debug_assert!(window.chunk_start_seconds <= window.global_start_seconds);
                debug_assert!(window.local_start_seconds <= window.local_end_seconds);
                timestamp_tokens_requested |= timed.diagnostics.timestamp_tokens_requested;
                timestamp_tokens_present |= timed.diagnostics.timestamp_tokens_present;
                decoder_prompt_prefill_count += timed.diagnostics.decoder_prompt_prefill_count;
                decoder_cached_token_step_count +=
                    timed.diagnostics.decoder_cached_token_step_count;
                decoder_input_token_count += timed.diagnostics.decoder_input_token_count;
                generated_token_count += timed.diagnostics.generated_token_count;
                decoder_completed_row_count += timed.diagnostics.decoder_completed_row_count;
                decoder_max_active_row_batch_size = decoder_max_active_row_batch_size
                    .max(timed.diagnostics.decoder_max_active_row_batch_size);
                decoder_effective_active_batch_sizes.extend(
                    timed
                        .diagnostics
                        .decoder_effective_active_batch_sizes
                        .iter()
                        .copied(),
                );
                decoder_active_row_compaction_count +=
                    timed.diagnostics.decoder_active_row_compaction_count;
                decoder_self_attention_cache_reused |=
                    timed.diagnostics.decoder_self_attention_cache_reused;
                decoder_cross_attention_cache_reused |=
                    timed.diagnostics.decoder_cross_attention_cache_reused;
                average_log_probabilities.push(timed.diagnostics.average_log_probability);
                if let Some(probability) = timed.diagnostics.no_speech_probability {
                    no_speech_probabilities.push(probability);
                }
                compression_ratios.push(timed.diagnostics.compression_ratio);
                attempted_temperatures
                    .extend(timed.diagnostics.attempted_temperatures.iter().copied());
                no_speech_rejected |= timed.diagnostics.no_speech_rejected;
                compression_rejected_windows += usize::from(timed.diagnostics.compression_rejected);
                resumed_window_tails += timed.diagnostics.resumed_tail_count;
                if let Some(reason) = timed.fallback_reason {
                    if !timing_fallbacks.contains(&reason) {
                        timing_fallbacks.push(reason);
                    }
                    rejected_timestamp_segments |= reason == "unstableTimestampSegments";
                }
                let (clip_start, clip_end) = window.transcript_bounds();
                window_decode_evidence.push(window_decode_evidence_entry(
                    clip_start,
                    clip_end,
                    &timed.diagnostics,
                ));
                if timed.timing == WhisperWindowTiming::ChunkWindow {
                    if timed.decoded.text.trim().is_empty() || clip_end <= clip_start {
                        continue;
                    }
                    segments.push(window_fallback_segment(
                        next_index,
                        timed.decoded.text,
                        clip_start,
                        clip_end,
                        self.language.clone(),
                    )?);
                    next_index += 1;
                } else {
                    used_timestamp_tokens = true;
                    let timestamp_segments = decoded_window_to_contract_segments(
                        timed.decoded,
                        &mut next_index,
                        window.global_start_seconds,
                        (clip_start, clip_end),
                        self.language.clone(),
                    )?;
                    if timestamp_segments
                        .iter()
                        .any(|segment| !segment.words().is_empty())
                    {
                        used_timestamp_word_projection = true;
                    }
                    segments.extend(timestamp_segments);
                }
            }
        }
        let transcript = crate::transcription_from_segments(
            request.audio.source,
            self.language.clone(),
            segments,
        )
        .map_err(|error| model_output_mismatch(error.to_string()))?;
        let mut diagnostics = whisper_setup_diagnostics(&self.setup);
        if let WhisperModel::Q8(model) = &self.model {
            diagnostics.extend(q8_execution_diagnostics(
                model.execution_route(),
                model.kernel_route().as_str(),
            ));
        }
        diagnostics.push("provider=candle-whisper".to_string());
        diagnostics.extend(self.setup.device_diagnostics.iter().cloned());
        diagnostics.extend([
            format!(
                "decoderThreads={}",
                decoder_threads_diagnostic(controls, &self.setup.resolved_device)
            ),
            format!("timingMode={}", window_controls.timing_mode.as_str()),
            format!(
                "leadingContextSeconds={}",
                window_controls.leading_context_seconds
            ),
            format!(
                "trailingContextSeconds={}",
                window_controls.trailing_context_seconds
            ),
            format!("modelId={}", self.setup.model_id),
            format!("bundle={}", self.setup.bundle.root.display()),
            format!("cuda={}", device_is_cuda(&self.setup.resolved_device)),
            format!("asrTask={}", self.setup.task.as_whisper_task()),
            if used_timestamp_tokens {
                "timing=whisperTimestampTokens".to_string()
            } else {
                "timing=expandedVadWindow".to_string()
            },
        ]);
        let decode_strategy = if decode.search.beam_size > 1 {
            "beamSearch"
        } else if decode.search.starts_with_greedy() {
            "greedy"
        } else {
            "temperatureSampling"
        };
        diagnostics.extend([
            format!("decodeStrategy={decode_strategy}"),
            format!(
                "initialPromptTokenCount={}",
                decode.initial_prompt_tokens.len()
            ),
            format!("suppressedTokenCount={}", decode.suppressed_token_ids.len()),
            format!("suppressNumerals={}", decode.suppress_numerals),
            format!(
                "conditionOnPreviousText={}",
                decode.condition_on_previous_text
            ),
            format!(
                "temperatureSchedule={}",
                decode
                    .search
                    .temperature_schedule
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            format!("bestOf={}", decode.search.best_of),
            format!("beamSize={}", decode.search.beam_size),
            format!("beamPatience={}", decode.search.patience),
            format!("lengthPenalty={}", decode.search.length_penalty),
            format!("samplingSeed={}", decode.search.seed),
            format!(
                "averageLogProbability={}",
                average_log_probabilities.iter().sum::<f64>()
                    / average_log_probabilities.len().max(1) as f64
            ),
            format!(
                "noSpeechProbability={}",
                no_speech_probabilities
                    .iter()
                    .copied()
                    .max_by(f64::total_cmp)
                    .map_or_else(|| "unavailable".to_string(), |value| value.to_string())
            ),
            format!(
                "compressionRatio={}",
                compression_ratios
                    .iter()
                    .copied()
                    .max_by(f64::total_cmp)
                    .unwrap_or(0.0)
            ),
            format!(
                "temperatureFallbackAttempts={}",
                attempted_temperatures
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            format!("noSpeechRejected={no_speech_rejected}"),
            format!("compressionRejectedWindows={compression_rejected_windows}"),
            format!("noSpeechGate={}", decode.no_speech_gate.as_str()),
            format!("windowDecodeEvidence={}", window_decode_evidence.join("|")),
        ]);
        if let Some(language) = &self.language {
            diagnostics.push(format!("language={language}"));
        }
        if let Some((_, probability)) = &detected_language {
            diagnostics.push("languageDetection=whisperFirstWindow".to_string());
            diagnostics.push(format!("languageProbability={probability}"));
        }
        let observed_batch_execution = observed_candle_batch_execution(
            options.decode_runtime,
            decoder_max_active_row_batch_size,
        );
        if used_timestamp_word_projection {
            diagnostics.push("wordTiming=whisperTimestampProjection".to_string());
        }
        diagnostics.push(format!(
            "timestampTokensRequested={timestamp_tokens_requested}"
        ));
        diagnostics.push(format!("timestampTokensPresent={timestamp_tokens_present}"));
        diagnostics.push(format!(
            "timestampSegmentsRejected={rejected_timestamp_segments}"
        ));
        diagnostics.push(format!("resumedWindowTails={resumed_window_tails}"));
        diagnostics.push(format!("encodedWindowCount={}", self.encoded_window_count));
        diagnostics.extend([
            format!("batchExecution={observed_batch_execution}"),
            format!("generation={}", generation_label(observed_batch_execution)),
            format!("completedRowCount={decoder_completed_row_count}"),
            format!("effectiveActiveBatchSize={decoder_max_active_row_batch_size}"),
            format!(
                "effectiveActiveBatchSizes={}",
                format_effective_active_batch_sizes(&decoder_effective_active_batch_sizes)
            ),
            format!("effectiveMaxBatchSize={decoder_max_active_row_batch_size}"),
            format!(
                "activeRowCompaction={}",
                decoder_active_row_compaction_count > 0
            ),
            format!("activeRowCompactionCount={decoder_active_row_compaction_count}"),
            format!(
                "cacheReuse={}",
                format_cache_reuse(
                    decoder_self_attention_cache_reused,
                    decoder_cross_attention_cache_reused
                )
            ),
            format!("decoderPromptPrefillCount={decoder_prompt_prefill_count}"),
            format!("decoderCachedTokenStepCount={decoder_cached_token_step_count}"),
            format!("decoderInputTokenCount={decoder_input_token_count}"),
            format!("generatedTokenCount={generated_token_count}"),
            format!("decoderCompletedRowCount={decoder_completed_row_count}"),
            format!("decoderMaxActiveRowBatchSize={decoder_max_active_row_batch_size}"),
            format!(
                "decoderEffectiveActiveBatchSizes={}",
                format_effective_active_batch_sizes(&decoder_effective_active_batch_sizes)
            ),
            format!("decoderActiveRowCompactionCount={decoder_active_row_compaction_count}"),
            format!(
                "decoderActiveRowCompactionOccurred={}",
                decoder_active_row_compaction_count > 0
            ),
            format!(
                "decoderSelfAttentionCacheReused={}",
                decoder_self_attention_cache_reused
            ),
            format!(
                "decoderCrossAttentionCacheReused={}",
                decoder_cross_attention_cache_reused
            ),
            format!(
                "phaseTiming.encoderSeconds={}",
                self.encoder_duration_seconds
            ),
            format!(
                "phaseTiming.decoderSeconds={}",
                self.decoder_duration_seconds
            ),
            format!(
                "phaseTiming.asrSeconds={}",
                request_started.elapsed().as_secs_f64()
            ),
        ]);
        diagnostics.extend(
            timing_fallbacks
                .into_iter()
                .map(|reason| format!("timingFallback={reason}")),
        );
        Ok(AsrResponse {
            model_id: request.model_id,
            language: self
                .setup
                .task
                .output_language_hint()
                .map(str::to_string)
                .or_else(|| self.language.clone()),
            transcript,
            diagnostics,
        })
    }

    /// Whisper language identification, as in OpenAI Whisper and WhisperX:
    /// encode the first 30 s of the request audio, run the decoder on the
    /// start-of-transcript token alone and take the most probable language
    /// token. English-only models define no language tokens and return `None`.
    pub(super) fn detect_language(&mut self, samples: &[f32]) -> Result<Option<(String, f64)>> {
        let candidates = language_candidates(&self.generation);
        if candidates.is_empty() || samples.is_empty() {
            return Ok(None);
        }
        let samples = &samples[..samples.len().min(whisper::N_SAMPLES)];
        let features = self.encode_window_batch(&[ChunkWindow::standalone(samples)])?;
        let start = Self::decoder_start_token_id(&self.generation, &self.tokenizer)?;
        let failed = |error: candle_core::Error| {
            model_output_mismatch(format!("Whisper language detection failed: {error}"))
        };
        let tokens = Tensor::new(&[start], &self.device)
            .and_then(|tokens| tokens.unsqueeze(0))
            .map_err(failed)?;
        self.model.reset_cache();
        let decoder_started = std::time::Instant::now();
        let (decoded, _) = self
            .model
            .decode(&tokens, &features, 0, true)
            .map_err(failed)?;
        self.decoder_duration_seconds += decoder_started.elapsed().as_secs_f64();
        let logits = self
            .model
            .project_logits(&decoded)
            .and_then(|logits| logits.i((0, 0, ..)))
            .and_then(|logits| logits.to_dtype(DType::F32))
            .and_then(|logits| logits.to_vec1::<f32>())
            .map_err(failed)?;
        Ok(pick_language(&logits, &candidates))
    }

    fn resolve_request_decode_config(
        &self,
        config: &CandleWhisperDecodeRequestConfig,
    ) -> Result<CandleWhisperDecodeRequestConfig> {
        let mut resolved = config.clone();
        if let Some(prompt) = config
            .initial_prompt
            .as_deref()
            .filter(|prompt| !prompt.is_empty())
        {
            let encoding = self.tokenizer.encode(prompt, false).map_err(|error| {
                invalid_request(format!(
                    "Candle Whisper could not tokenize initial_prompt: {error}"
                ))
            })?;
            resolved
                .initial_prompt_tokens
                .extend_from_slice(encoding.get_ids());
        }
        for token_id in &resolved.suppressed_token_ids {
            if self.tokenizer.id_to_token(*token_id).is_none() {
                return Err(invalid_request(format!(
                    "Whisper suppressed token id `{token_id}` is not in the tokenizer vocabulary"
                )));
            }
        }
        Ok(resolved)
    }

    /// Decodes windows in the requested timing mode, with one encoder pass for them.
    fn decode_windows_with_timing_mode(
        &mut self,
        windows: &[ChunkWindow],
        mode: CandleWhisperTimingMode,
        decode: &CandleWhisperDecodeRequestConfig,
    ) -> Result<Vec<WhisperTimedWindow>> {
        let timestamp_tokens = timestamp_spec_for_timing_mode(&self.tokenizer, mode)?.is_some();
        decode_timed_windows(
            &mut SessionWindowDecoder {
                session: self,
                decode,
            },
            windows,
            mode,
            timestamp_tokens,
        )
    }

    pub(super) fn encode_window_batch(&mut self, windows: &[ChunkWindow]) -> Result<Tensor> {
        // CUDA encodes one window at a time.
        let batch_size = if should_microbatch_encoder(&self.setup.resolved_device, windows.len()) {
            1
        } else {
            windows.len().max(1)
        };
        let mut encoded = Vec::with_capacity(windows.len().div_ceil(batch_size));
        for batch in windows.chunks(batch_size) {
            let mel = self.mel_tensor_batch(batch)?;
            let started = std::time::Instant::now();
            encoded.push(self.model.encode(&mel).map_err(|error| {
                model_output_mismatch(format!("Whisper encoder failed: {error}"))
            })?);
            self.encoder_duration_seconds += started.elapsed().as_secs_f64();
            self.encoded_window_count += batch.len();
        }
        if encoded.len() == 1 {
            return Ok(encoded.remove(0));
        }
        Tensor::cat(&encoded, 0).map_err(|error| {
            model_output_mismatch(format!("failed to stack Whisper encoder features: {error}"))
        })
    }

    pub(super) fn mel_tensor_batch(&self, windows: &[ChunkWindow]) -> Result<Tensor> {
        let n_mel = self.model.config().num_mel_bins;
        let mut features = Vec::with_capacity(windows.len() * n_mel * whisper::N_FRAMES);
        for window in windows {
            features.extend(pcm_to_log_mel(
                self.model.config(),
                &window.samples,
                &self.mel_filters,
            ));
        }
        let mel = Tensor::from_vec(
            features,
            (windows.len(), n_mel, whisper::N_FRAMES),
            &self.device,
        )
        .map_err(|error| model_output_mismatch(format!("failed to build mel tensor: {error}")))?;
        prepare_whisper_encoder_input(mel, self.setup.model_weight_dtype).map_err(|error| {
            model_output_mismatch(format!(
                "failed to convert mel tensor to {} for Whisper encoder: {error}",
                candle_dtype_name(self.setup.model_weight_dtype)
            ))
        })
    }

    fn tokens_to_decode_output(
        &self,
        decoded: WhisperTokenDecodeResult,
        mode: WhisperDecodeMode,
    ) -> Result<WhisperDecodeOutput> {
        let WhisperTokenDecodeResult {
            token_ids,
            stats: generation_stats,
            average_log_probability,
            no_speech_probability,
            compression_ratio,
            attempted_temperatures,
            no_speech_rejected,
            compression_rejected,
            thresholds_failed,
        } = decoded;
        let decoded_text = decode_text_tokens(&self.tokenizer, &token_ids)?;
        let mut diagnostics = WhisperDecodeDiagnostics {
            timestamp_tokens_requested: mode == WhisperDecodeMode::TimestampTokens,
            timestamp_tokens_present: timestamp_spec_for_timing_mode(
                &self.tokenizer,
                CandleWhisperTimingMode::Auto,
            )?
            .is_some_and(|spec| {
                token_ids
                    .iter()
                    .any(|token| timestamp_seconds(*token, &spec).is_some())
            }),
            decoded_token_ids: token_ids.clone(),
            average_log_probability,
            no_speech_probability,
            // Keep the pre-rejection ratio for fallback attempts, but still
            // measure ordinary batched decoding directly from its text.
            compression_ratio: match compression_ratio {
                Some(measured) => measured,
                None => text_compression_ratio(&decoded_text)?,
            },
            attempted_temperatures,
            no_speech_rejected,
            compression_rejected,
            thresholds_failed,
            ..WhisperDecodeDiagnostics::default()
        };
        generation_stats.extend(&mut diagnostics);
        let untimed = WhisperDecodedWindow {
            text: decoded_text,
            segments: Vec::new(),
        };
        match mode {
            WhisperDecodeMode::WithoutTimestamps => Ok(WhisperDecodeOutput {
                window: untimed,
                unread_tail: None,
                diagnostics,
            }),
            WhisperDecodeMode::TimestampTokens => Ok(WhisperDecodeOutput {
                window: decode_timestamp_window(&self.tokenizer, &token_ids)?.unwrap_or(untimed),
                unread_tail: unread_tail(&self.tokenizer, &token_ids)?,
                diagnostics,
            }),
        }
    }
}

/// The session as the model behind the timing modes, with one request's decode settings.
struct SessionWindowDecoder<'a> {
    session: &'a mut CandleWhisperSession,
    decode: &'a CandleWhisperDecodeRequestConfig,
}

impl WhisperWindowDecoder for SessionWindowDecoder<'_> {
    type Encoded = Tensor;

    fn encode(&mut self, windows: &[ChunkWindow]) -> Result<Tensor> {
        self.session.encode_window_batch(windows)
    }

    fn decode(
        &mut self,
        encoded: &Tensor,
        rows: &[usize],
        mode: WhisperDecodeMode,
        attempts: WhisperAttempts,
        preceding_tokens: &[u32],
    ) -> Result<Vec<WhisperDecodeOutput>> {
        let mut decode = self.decode.clone();
        if attempts == WhisperAttempts::First {
            decode.search.temperature_schedule.truncate(1);
        }
        decode
            .initial_prompt_tokens
            .extend_from_slice(preceding_tokens);
        let features = select_feature_rows(encoded, rows)?;
        self.session
            .decode_tokens_batch(&features, rows.len(), mode, &decode)?
            .into_iter()
            .map(|decoded| self.session.tokens_to_decode_output(decoded, mode))
            .collect()
    }
}

pub(super) fn decoder_threads_diagnostic(
    controls: &CandleWhisperRuntimeControls,
    resolved_device: &ResolvedNativeDevice,
) -> String {
    match (controls.decoder_threads, resolved_device.gpu_backend()) {
        (Some(_), Some(backend)) => format!("ignored({backend})"),
        (Some(threads), None) => threads.to_string(),
        (None, _) => "default".to_string(),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct WhisperDecodeOutput {
    pub(super) window: WhisperDecodedWindow,
    /// Set by a timestamp decode that stopped before the end of its audio.
    pub(super) unread_tail: Option<WhisperUnreadTail>,
    pub(super) diagnostics: WhisperDecodeDiagnostics,
}

/// A tail shorter than this is not decoded on its own: Whisper invents words ("you",
/// "Thank you.") for sub-second windows.
const MIN_RESUMED_TAIL_SECONDS: f64 = 0.5;

/// Upper bound on continuations of one window. A 30 s window whose audio stops inside an
/// utterance needs one; the bound keeps a model that never closes a segment from looping.
const MAX_TAIL_RESUMPTIONS: usize = 4;

/// Decodes the audio a timestamp decode left unread, so that a window is transcribed to its end.
///
/// `first` is the timestamp decode of `samples`. While a decode reports an unread tail (see
/// [`unread_tail`]), `decode_tail` decodes the samples from that tail's start, and the segments
/// closed before it are kept. `decode_tail` also receives the tokens of those segments: the tail
/// is a few seconds from the middle of a sentence, and Whisper hears it better with the
/// preceding text as its prompt. The result holds all segments on the time axis of `samples`. A
/// tail decode without usable timestamps contributes one segment that spans the tail, and a
/// segment that a tail decode ends after the audio ends there instead: on a tail of under a
/// second Whisper places the end of its text up to seconds late. Without this, a speech chunk
/// that ends inside an utterance loses the part of that utterance it contains: the next chunk
/// starts after it.
pub(super) fn decode_unread_tails(
    samples: &[f32],
    first: WhisperDecodeOutput,
    mut decode_tail: impl FnMut(&[f32], &[u32]) -> Result<WhisperDecodeOutput>,
) -> Result<WhisperDecodeOutput> {
    let sample_rate = whisper::SAMPLE_RATE as f64;
    let min_tail_samples = (MIN_RESUMED_TAIL_SECONDS * sample_rate) as usize;
    let mut segments = Vec::new();
    let mut token_ids = Vec::new();
    let mut diagnostics = first.diagnostics.clone();
    let mut offset = 0_usize;
    let mut current = first;
    while diagnostics.resumed_tail_count < MAX_TAIL_RESUMPTIONS {
        let Some(tail) = current.unread_tail.take() else {
            break;
        };
        let tail_offset = offset + (tail.start_seconds * sample_rate).round() as usize;
        // No progress, or too little audio left to decode on its own.
        if tail_offset == offset || samples.len().saturating_sub(tail_offset) < min_tail_samples {
            current.unread_tail = Some(tail);
            break;
        }
        segments.extend(shifted(tail.segments, offset as f64 / sample_rate));
        token_ids
            .extend_from_slice(&current.diagnostics.decoded_token_ids[..tail.closed_token_count]);
        let decoded = decode_tail(&samples[tail_offset..], &token_ids)?;
        diagnostics.add_generation_counts_from(&decoded.diagnostics);
        diagnostics
            .attempted_temperatures
            .extend(decoded.diagnostics.attempted_temperatures.iter().copied());
        diagnostics.thresholds_failed |= decoded.diagnostics.thresholds_failed;
        diagnostics.resumed_tail_count += 1;
        offset = tail_offset;
        current = decoded;
    }
    if diagnostics.resumed_tail_count == 0 {
        return Ok(current);
    }
    let offset_seconds = offset as f64 / sample_rate;
    let audio_seconds = samples.len() as f64 / sample_rate;
    if current.window.segments.is_empty() {
        let text = current.window.text.trim();
        if !text.is_empty() {
            segments.push(WhisperDecodedSegment {
                text: text.to_string(),
                start_seconds: offset_seconds,
                end_seconds: audio_seconds,
                token_ids: current.diagnostics.decoded_token_ids.clone(),
            });
        }
    } else {
        segments.extend(
            shifted(current.window.segments, offset_seconds).map(|mut segment| {
                segment.end_seconds = segment.end_seconds.min(audio_seconds);
                segment
            }),
        );
    }
    token_ids.extend_from_slice(&current.diagnostics.decoded_token_ids);
    diagnostics.decoded_token_ids = token_ids;
    let text = segments
        .iter()
        .map(|segment| segment.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    Ok(WhisperDecodeOutput {
        window: WhisperDecodedWindow { text, segments },
        unread_tail: None,
        diagnostics,
    })
}

fn shifted(
    segments: Vec<WhisperDecodedSegment>,
    seconds: f64,
) -> impl Iterator<Item = WhisperDecodedSegment> {
    segments.into_iter().map(move |mut segment| {
        segment.start_seconds += seconds;
        segment.end_seconds += seconds;
        segment
    })
}

fn candle_batch_size(options: &CandleWhisperOptions, chunk_count: usize) -> usize {
    match options.decode_runtime {
        CandleWhisperDecodeRuntime::AutoregressiveKvCache => {}
        CandleWhisperDecodeRuntime::ActiveRowTensorBatch => {
            return options.max_batch_size.unwrap_or(chunk_count.max(1)).max(1);
        }
    }
    if !options.batch_chunks {
        return 1;
    }
    if candle_batch_count(options, chunk_count) <= 1 {
        return chunk_count.max(1);
    }
    options.max_batch_size.unwrap_or(chunk_count.max(1)).max(1)
}

fn generation_label(observed_batch_execution: &str) -> &'static str {
    match observed_batch_execution {
        crate::CANDLE_WHISPER_ACTIVE_ROW_TENSOR_BATCH_EXECUTION => "active-row-tensor-batch",
        _ => "autoregressive-kv-cache",
    }
}

pub(super) fn observed_candle_batch_execution(
    runtime: CandleWhisperDecodeRuntime,
    decoder_max_active_row_batch_size: usize,
) -> &'static str {
    if runtime == CandleWhisperDecodeRuntime::ActiveRowTensorBatch
        && decoder_max_active_row_batch_size > 1
    {
        return crate::CANDLE_WHISPER_ACTIVE_ROW_TENSOR_BATCH_EXECUTION;
    }
    crate::CANDLE_WHISPER_AUTOREGRESSIVE_KV_CACHE_EXECUTION
}

pub(super) fn format_effective_active_batch_sizes(sizes: &[usize]) -> String {
    if sizes.is_empty() {
        return "none".to_string();
    }
    let mut sizes = sizes.to_vec();
    sizes.sort_unstable();
    sizes.dedup();
    sizes
        .into_iter()
        .map(|size| size.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

/// Language codes and token ids from `generation_config.json`'s `lang_to_id`
/// (empty for English-only models). Using the configured ids keeps detection
/// correct for both the pre-v3 (99) and v3 (100) language vocabularies.
pub(super) fn language_candidates(generation: &GenerationConfig) -> Vec<(String, u32)> {
    generation
        .lang_to_id
        .iter()
        .map(|(token, id)| {
            let code = token.trim_start_matches("<|").trim_end_matches("|>");
            (code.to_string(), *id)
        })
        .collect()
}

/// Softmax over the language-token logits only, then the most probable
/// language with its probability.
pub(super) fn pick_language(logits: &[f32], candidates: &[(String, u32)]) -> Option<(String, f64)> {
    let scored = candidates
        .iter()
        .filter_map(|(code, id)| {
            let logit = f64::from(*logits.get(*id as usize)?);
            logit.is_finite().then_some((code, logit))
        })
        .collect::<Vec<_>>();
    let (code, max) = scored
        .iter()
        .copied()
        .max_by(|left, right| left.1.total_cmp(&right.1))?;
    let total = scored
        .iter()
        .map(|(_, logit)| (logit - max).exp())
        .sum::<f64>();
    Some((code.clone(), 1.0 / total))
}

/// One bounded record of the decoder's own evidence for one window, so a
/// consumer can audit which window produced (or withheld) text and why. These
/// are Whisper decoder observations, not a speech/music classification.
pub(super) fn window_decode_evidence_entry(
    start_seconds: f64,
    end_seconds: f64,
    diagnostics: &WhisperDecodeDiagnostics,
) -> String {
    let outcome = if diagnostics.no_speech_rejected {
        "noSpeechRejected"
    } else if diagnostics.compression_rejected {
        "compressionRejected"
    } else {
        "decoded"
    };
    format!(
        "{start_seconds:.2}-{end_seconds:.2}:noSpeech={}:avgLogProb={:.3}:compression={:.2}:temperatures={}:outcome={outcome}",
        diagnostics
            .no_speech_probability
            .map_or_else(|| "unavailable".to_string(), |value| format!("{value:.3}")),
        diagnostics.average_log_probability,
        diagnostics.compression_ratio,
        diagnostics
            .attempted_temperatures
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(","),
    )
}

pub(super) fn format_cache_reuse(self_attention: bool, cross_attention: bool) -> &'static str {
    match (self_attention, cross_attention) {
        (true, true) => "self-and-cross-attention",
        (true, false) => "self-attention",
        (false, true) => "cross-attention",
        (false, false) => "none",
    }
}
