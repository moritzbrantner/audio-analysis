//! Whole-track rhythm analysis aimed at music and DJ preparation.
//!
//! This path keeps multiple tempo hypotheses visible, but no longer treats the
//! strongest autocorrelation lag as sufficient evidence by itself. Each tempo
//! candidate is rescored from the beat path it can actually support. The selected
//! tempo seeds a locally varying tempo trajectory which then drives beat tracking,
//! so recorded/live material is not forced onto one global period.

mod beats;
mod onset;
mod tempo;
#[cfg(test)]
mod test_support;

use audio_analysis_core::spectral::StftConfig;
use audio_contracts::{DetectError, Result};

use crate::track::beats::{
    infer_beat_trajectory, infer_downbeat_phase, tempo_evidence_beats, SHORT_EVIDENCE_BEATS,
    SHORT_EVIDENCE_MIN_MARGIN,
};
use crate::track::onset::{mean_at_frames, spectral_onset_features};
use crate::track::tempo::{
    drifting_tempo_median, estimate_tempo_candidates, low_band_weight,
    measure_strength_at_refined_periods, refine_candidate_periods, rescore_tempo_candidates,
};

/// Configuration for whole-track rhythm analysis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackRhythmConfig {
    /// Minimum tempo considered by the estimator.
    pub min_bpm: f32,
    /// Maximum tempo considered by the estimator.
    pub max_bpm: f32,
    /// FFT size used for onset analysis.
    pub fft_size: usize,
    /// Hop size used for onset analysis.
    pub hop_size: usize,
    /// Number of tempo hypotheses retained in the result.
    pub tempo_candidate_count: usize,
    /// Number of beats per bar used by the downbeat phase estimator.
    pub beats_per_bar: usize,
    /// Strength of the beat-period transition penalty in dynamic programming.
    pub beat_tightness: f32,
}

impl Default for TrackRhythmConfig {
    fn default() -> Self {
        Self {
            min_bpm: 55.0,
            max_bpm: 220.0,
            fft_size: 2048,
            hop_size: 512,
            tempo_candidate_count: 5,
            beats_per_bar: 4,
            beat_tightness: 1.25,
        }
    }
}

impl TrackRhythmConfig {
    /// Validates the configuration.
    pub fn validate(&self) -> Result<()> {
        if !self.min_bpm.is_finite()
            || !self.max_bpm.is_finite()
            || self.min_bpm <= 0.0
            || self.max_bpm <= self.min_bpm
        {
            return Err(DetectError::InvalidArgument(
                "track rhythm BPM range must be finite, positive, and increasing".to_string(),
            ));
        }
        StftConfig::new(self.fft_size, self.hop_size)?;
        if self.tempo_candidate_count == 0 {
            return Err(DetectError::InvalidArgument(
                "tempo_candidate_count must be greater than zero".to_string(),
            ));
        }
        if self.beats_per_bar == 0 {
            return Err(DetectError::InvalidArgument(
                "beats_per_bar must be greater than zero".to_string(),
            ));
        }
        if !self.beat_tightness.is_finite() || self.beat_tightness < 0.0 {
            return Err(DetectError::InvalidArgument(
                "beat_tightness must be finite and non-negative".to_string(),
            ));
        }
        Ok(())
    }
}

/// One tempo hypothesis returned by the whole-track estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TempoCandidate {
    /// Tempo in beats per minute.
    pub bpm: f32,
    /// Score combining octave-family periodicity, beat-path support, and a mild tactus prior.
    pub score: f32,
    /// Normalized onset-envelope autocorrelation at the candidate's period,
    /// read between whole-frame lags.
    pub autocorrelation_score: f32,
    /// Support from the candidate's actual dynamic-programming beat path.
    pub beat_support: f32,
}

/// One point in the variable-tempo beat map.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TempoPoint {
    /// Beat timestamp in seconds.
    pub timestamp_seconds: f64,
    /// Locally smoothed tempo at this beat.
    pub bpm: f32,
    /// Confidence from local onset strength and tempo-path continuity.
    pub confidence: f32,
}

/// One tracked beat.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackedBeat {
    /// Beat time in seconds.
    pub timestamp_seconds: f64,
    /// Novelty strength at the tracked beat.
    pub strength: f32,
    /// One-based position inside the inferred bar.
    pub beat_in_bar: usize,
    /// Whether this beat is the inferred downbeat.
    pub downbeat: bool,
    /// Locally smoothed tempo at this beat when enough neighbours exist.
    pub local_bpm: Option<f32>,
}

/// Per-frame musical descriptors retained for structural analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct StructuralDescriptor {
    /// Frame-center timestamp in seconds.
    pub timestamp_seconds: f64,
    /// Normalized onset novelty.
    pub onset_novelty: f32,
    /// Normalized low-band energy.
    pub low_energy: f32,
    /// Normalized mid-band energy.
    pub mid_energy: f32,
    /// Normalized high-band energy.
    pub high_energy: f32,
    /// Lightweight normalized spectral pitch-class energy, C through B.
    pub chroma: [f32; 12],
}

/// Whole-track rhythm result.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackRhythmAnalysis {
    /// Representative tempo, if rhythmic evidence was sufficient.
    ///
    /// `None` for silence, and for excerpts with under two bars of onsets whose
    /// best candidate does not clearly beat the runner-up; beats, downbeats and
    /// the tempo map are then empty while `tempo_candidates` stay visible.
    ///
    /// Stable maps retain the selected global candidate. Maps with at least eight
    /// local estimates and a 15% trimmed tempo spread use their trimmed median.
    pub bpm: Option<f32>,
    /// Confidence in the selected global candidate and beat path.
    /// This is not a separately calibrated confidence in the representative BPM.
    pub confidence: f32,
    /// Ranked alternative tempo hypotheses.
    pub tempo_candidates: Vec<TempoCandidate>,
    /// Globally tracked, individually timestamped beats.
    pub beats: Vec<TrackedBeat>,
    /// Convenience list of inferred downbeat times.
    pub downbeats: Vec<f64>,
    /// Confidence that one bar phase is more accented than the alternatives.
    pub downbeat_confidence: f32,
    /// Analysis hop duration in seconds.
    pub hop_seconds: f64,
    /// Local tempo attached to the real beat positions rather than a synthetic grid.
    pub tempo_map: Vec<TempoPoint>,
    /// Multi-band, onset, and harmonic descriptors for structural analysis.
    pub structural_descriptors: Vec<StructuralDescriptor>,
}

/// Analyzes a mono, normalized music track for tempo, beats, and downbeats.
///
/// The returned candidates deliberately remain visible because half/double
/// tempo ambiguity is intrinsic to musical audio. The selected candidate is
/// the one with the strongest combination of autocorrelation and real beat-path
/// evidence. It seeds a local tempogram path, and that path drives the final
/// dynamic-programming beat tracker.
pub fn analyze_rhythm_track(
    samples: &[f32],
    sample_rate: u32,
    config: TrackRhythmConfig,
) -> Result<TrackRhythmAnalysis> {
    config.validate()?;
    if sample_rate == 0 {
        return Err(DetectError::InvalidAudioFormat {
            sample_rate,
            channels: 1,
        });
    }
    if samples.is_empty() {
        return Err(DetectError::InvalidArgument(
            "track rhythm samples must not be empty".to_string(),
        ));
    }
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(DetectError::InvalidArgument(
            "track rhythm samples must contain only finite values".to_string(),
        ));
    }

    let features = spectral_onset_features(samples, sample_rate, config)?;
    let hop_seconds = config.hop_size as f64 / sample_rate as f64;
    if features.novelty.is_empty()
        || features.novelty.iter().copied().fold(0.0_f32, f32::max) <= f32::EPSILON
    {
        return Ok(empty_analysis(hop_seconds, features.structural_descriptors));
    }

    let frame_rate = sample_rate as f32 / config.hop_size as f32;
    let raw_count = config.tempo_candidate_count.saturating_mul(3).min(24);
    let mut candidates = estimate_tempo_candidates(
        &features.novelty,
        frame_rate,
        config.min_bpm,
        config.max_bpm,
        raw_count,
    );
    let mut low_candidates = estimate_tempo_candidates(
        &features.low_novelty,
        frame_rate,
        config.min_bpm,
        config.max_bpm,
        raw_count,
    );
    // The low band's share of the ranking is also its share of the envelope
    // that the beat tracker follows. It is taken at whole-frame lags, so the
    // tracker's envelope does not depend on how the candidates are measured.
    let low_weight = low_band_weight(&low_candidates);
    // Ranking compares the hypotheses between lags: at whole lags a beat that
    // is not a whole number of frames loses against its own multiples.
    for (hypotheses, envelope) in [
        (&mut candidates, &features.novelty),
        (&mut low_candidates, &features.low_novelty),
    ] {
        measure_strength_at_refined_periods(
            hypotheses,
            envelope,
            frame_rate,
            config.min_bpm,
            config.max_bpm,
        );
    }
    let (mut candidates, candidate_margin) = rescore_tempo_candidates(
        candidates,
        &features.novelty,
        &low_candidates,
        low_weight,
        frame_rate,
        config.beat_tightness,
        config.tempo_candidate_count,
    );
    // Beat tracking works in whole frames and stays anchored on the selected
    // whole-frame lag; the refined periods are what the analysis reports.
    let Some(anchor_bpm) = candidates.first().map(|candidate| candidate.bpm) else {
        return Ok(empty_analysis(hop_seconds, features.structural_descriptors));
    };
    refine_candidate_periods(
        &mut candidates,
        &features.novelty,
        frame_rate,
        config.min_bpm,
        config.max_bpm,
    );
    let Some(selected) = candidates.first().copied() else {
        return Ok(empty_analysis(hop_seconds, features.structural_descriptors));
    };

    // Use the same independent pulse evidence for observable beat positions;
    // correcting only the reported BPM would leave the tracker on subdivisions.
    let tracking_novelty = features
        .novelty
        .iter()
        .zip(&features.low_novelty)
        .map(|(mixed, low)| (1.0 - low_weight) * mixed + low_weight * low)
        .collect::<Vec<_>>();
    let mut trajectory =
        infer_beat_trajectory(&features, &tracking_novelty, frame_rate, config, anchor_bpm);
    let mut drifting_bpm = drifting_tempo_median(&trajectory.tempo_map);
    if let Some(median) =
        drifting_bpm.filter(|median| (median - anchor_bpm).abs() / anchor_bpm > 0.025)
    {
        // A drifting trajectory can expose an initial anchor in the wrong
        // octave near a track edge. Refine once from its robust central tempo;
        // local observations still own the changing beat periods.
        trajectory =
            infer_beat_trajectory(&features, &tracking_novelty, frame_rate, config, median);
        drifting_bpm = drifting_tempo_median(&trajectory.tempo_map).or(Some(median));
    }
    let (phase, downbeat_confidence) = infer_downbeat_phase(
        &trajectory.beat_frames,
        &tracking_novelty,
        &features.low_energy,
        config.beats_per_bar,
    );

    let beats = trajectory
        .beat_frames
        .iter()
        .enumerate()
        .map(|(index, frame)| {
            let beat_in_bar = ((index + config.beats_per_bar - phase) % config.beats_per_bar) + 1;
            TrackedBeat {
                timestamp_seconds: features.timestamps[*frame],
                strength: tracking_novelty[*frame],
                beat_in_bar,
                downbeat: beat_in_bar == 1,
                local_bpm: trajectory.tempo_map.get(index).map(|point| point.bpm),
            }
        })
        .collect::<Vec<_>>();
    let downbeats = beats
        .iter()
        .filter(|beat| beat.downbeat)
        .map(|beat| beat.timestamp_seconds)
        .collect::<Vec<_>>();

    let path_confidence = mean_at_frames(
        &trajectory.tempo_path.confidence_by_frame,
        &trajectory.beat_frames,
    );
    let confidence = (0.50 * selected.score
        + 0.20 * candidate_margin
        + 0.15 * downbeat_confidence
        + 0.15 * path_confidence)
        .clamp(0.0, 1.0);
    if tempo_evidence_beats(
        &features.novelty,
        frame_rate,
        drifting_bpm.unwrap_or(anchor_bpm),
    ) < SHORT_EVIDENCE_BEATS
        && candidate_margin < SHORT_EVIDENCE_MIN_MARGIN
    {
        // A few rubato notes cannot separate metrical levels: beat-path
        // support is flat and the winner is an arbitrary multiple of the
        // tatum. Keep the hypotheses visible, but claim no tempo.
        return Ok(TrackRhythmAnalysis {
            tempo_candidates: candidates,
            ..empty_analysis(hop_seconds, features.structural_descriptors)
        });
    }

    Ok(TrackRhythmAnalysis {
        bpm: Some(drifting_bpm.unwrap_or(selected.bpm)),
        confidence,
        tempo_candidates: candidates,
        beats,
        downbeats,
        downbeat_confidence,
        hop_seconds,
        tempo_map: trajectory.tempo_map,
        structural_descriptors: features.structural_descriptors,
    })
}

fn empty_analysis(
    hop_seconds: f64,
    structural_descriptors: Vec<StructuralDescriptor>,
) -> TrackRhythmAnalysis {
    TrackRhythmAnalysis {
        bpm: None,
        confidence: 0.0,
        tempo_candidates: Vec::new(),
        beats: Vec::new(),
        downbeats: Vec::new(),
        downbeat_confidence: 0.0,
        hop_seconds,
        tempo_map: Vec::new(),
        structural_descriptors,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dance_click_track(sample_rate: u32, bpm: f32, beats: usize) -> Vec<f32> {
        let period = (sample_rate as f32 * 60.0 / bpm).round() as usize;
        let mut samples = vec![0.0; period * beats + sample_rate as usize];
        for beat in 0..beats {
            let start = beat * period;
            let amplitude = if beat % 4 == 0 { 1.0 } else { 0.72 };
            for offset in 0..80.min(samples.len().saturating_sub(start)) {
                let decay = 1.0 - offset as f32 / 80.0;
                samples[start + offset] += amplitude * decay;
            }
        }
        samples
    }

    #[test]
    fn whole_track_keeps_authored_grid_under_one_loud_syncopated_pulse() {
        let sample_rate = 24_000;
        let config = TrackRhythmConfig::default();
        let expected = (0..9)
            .map(|index| 0.5 + index as f64 * 0.5)
            .collect::<Vec<_>>();
        // An anticipation, a delayed accent, and an offbeat must all preserve
        // the same independently authored 120-BPM quarter-note grid.
        for offset in [-0.12, 0.12, 0.24] {
            let mut samples = vec![0.0_f32; sample_rate as usize * 5];
            let mut pulse = |time: f64, amplitude: f32| {
                let start = (time * sample_rate as f64).round() as usize;
                let width = (0.08 * sample_rate as f64).round() as usize;
                for frame in 0..width {
                    let seconds = frame as f32 / sample_rate as f32;
                    samples[start + frame] += amplitude
                        * (-6.0 * seconds / 0.08).exp()
                        * (2.0 * std::f32::consts::PI * 70.0 * seconds).sin();
                }
            };
            for time in &expected {
                pulse(*time, 0.2);
            }
            pulse(expected[5] + offset, 0.8);
            let analysis = analyze_rhythm_track(&samples, sample_rate, config).unwrap();
            assert!(
                (analysis.bpm.unwrap() - 120.0).abs() < 3.0,
                "offset={offset}"
            );
            assert_eq!(analysis.beats.len(), expected.len(), "offset={offset}");
            let tolerance = 2.0 * config.hop_size as f64 / sample_rate as f64;
            for (beat, time) in analysis.beats.iter().zip(&expected) {
                assert!(
                    (beat.timestamp_seconds - time).abs() <= tolerance,
                    "offset={offset}, beat={}, expected={time}",
                    beat.timestamp_seconds
                );
            }
        }
    }

    #[test]
    fn whole_track_path_returns_music_ready_result() {
        let sample_rate = 8_000;
        let samples = dance_click_track(sample_rate, 120.0, 24);
        let analysis = analyze_rhythm_track(
            &samples,
            sample_rate,
            TrackRhythmConfig {
                fft_size: 512,
                hop_size: 128,
                ..TrackRhythmConfig::default()
            },
        )
        .expect("track rhythm analysis");
        let bpm = analysis.bpm.expect("stable track tempo");
        assert!((bpm - 120.0).abs() < 3.0, "bpm={bpm}");
        assert_eq!(bpm, analysis.tempo_candidates[0].bpm);
        assert!(analysis
            .tempo_candidates
            .iter()
            .any(|candidate| (candidate.bpm - 120.0).abs() < 4.0));
        assert!(!analysis.beats.is_empty());
        assert_eq!(analysis.tempo_map.len(), analysis.beats.len());
        assert!(!analysis.structural_descriptors.is_empty());
    }

    /// Kicks at an exact, constant rate: every kick starts at its own rounded
    /// sample, so no error accumulates over the track. `amplitude` gives the
    /// level of each kick by its index.
    fn kick_track(
        sample_rate: u32,
        kicks_per_minute: f64,
        seconds: f64,
        amplitude: impl Fn(usize) -> f64,
    ) -> Vec<f32> {
        let rate = sample_rate as f64;
        let mut samples = vec![0.0_f32; (seconds * rate) as usize];
        let kick_samples = (0.12 * rate) as usize;
        let mut kick = 0_usize;
        loop {
            let start = ((0.25 + kick as f64 * 60.0 / kicks_per_minute) * rate).round() as usize;
            if start + kick_samples > samples.len() {
                break;
            }
            let amplitude = amplitude(kick);
            for offset in 0..kick_samples {
                let time = offset as f64 / rate;
                // A falling sine with a short click on its attack.
                let body = (std::f64::consts::TAU * (50.0 + 60.0 * (-time / 0.03).exp()) * time)
                    .sin()
                    * (-time / 0.035).exp();
                let click = 0.3 * (-time / 0.0015).exp();
                samples[start + offset] += (amplitude * (body + click)) as f32;
            }
            kick += 1;
        }
        samples
    }

    /// Four-on-the-floor kicks: every beat carries one, the first of each bar
    /// a little louder.
    fn steady_kick_track(sample_rate: u32, bpm: f64, seconds: f64) -> Vec<f32> {
        kick_track(sample_rate, bpm, seconds, |beat| {
            if beat % 4 == 0 {
                0.9
            } else {
                0.7
            }
        })
    }

    /// [`steady_kick_track`] with a closed hi-hat halfway between the kicks:
    /// 4 ms of a 6 kHz sine that decays linearly.
    fn kick_and_offbeat_hat_track(sample_rate: u32, bpm: f64, seconds: f64) -> Vec<f32> {
        let mut samples = steady_kick_track(sample_rate, bpm, seconds);
        let rate = sample_rate as f64;
        let hat_samples = (0.004 * rate) as usize;
        for offbeat in 0.. {
            let start = ((0.25 + (offbeat as f64 + 0.5) * 60.0 / bpm) * rate).round() as usize;
            if start + hat_samples > samples.len() {
                break;
            }
            for offset in 0..hat_samples {
                let decay = 1.0 - offset as f64 / hat_samples as f64;
                let wave = (std::f64::consts::TAU * 6_000.0 * offset as f64 / rate).sin();
                samples[start + offset] += (0.25 * decay * wave) as f32;
            }
        }
        samples
    }

    /// Compound metre: every third kick is a beat, the two between are a
    /// fraction `weak` as loud.
    fn triplet_kick_track(sample_rate: u32, beat_bpm: f64, seconds: f64, weak: f64) -> Vec<f32> {
        kick_track(sample_rate, 3.0 * beat_bpm, seconds, |kick| {
            if kick % 3 == 0 {
                0.9
            } else {
                0.9 * weak
            }
        })
    }

    /// Tempos of `tracks` that the analysis does not report within 0.1 BPM,
    /// each with what it reports instead.
    fn tempo_misses(tracks: impl IntoIterator<Item = (u32, f64, Vec<f32>)>) -> Vec<String> {
        tracks
            .into_iter()
            .filter_map(|(sample_rate, expected, samples)| {
                let analysis =
                    analyze_rhythm_track(&samples, sample_rate, TrackRhythmConfig::default())
                        .expect("kick track analysis");
                let bpm = analysis.bpm.expect("kick track tempo");
                ((f64::from(bpm) - expected).abs() > 0.1)
                    .then(|| format!("{expected} BPM at {sample_rate} Hz reads {bpm:.3}"))
            })
            .collect()
    }

    #[test]
    fn steady_tempo_is_reported_below_the_resolution_of_one_analysis_frame() {
        // With the default 512-sample hop one frame is about 1 BPM wide near
        // 126 BPM, far more than a DJ can tolerate when matching two decks.
        let misses = tempo_misses([48_000, 44_100].into_iter().flat_map(|sample_rate| {
            [87.0, 93.0, 122.0, 126.0, 127.5, 128.0, 140.0, 160.0, 186.0]
                .into_iter()
                .map(move |bpm| (sample_rate, bpm, steady_kick_track(sample_rate, bpm, 30.0)))
        }));
        assert!(misses.is_empty(), "{misses:#?}");
    }

    #[test]
    fn a_kick_on_every_beat_is_not_read_at_a_fraction_of_its_tempo() {
        // One beat of these fast tempos lies between two frames while three
        // beats are nearly a whole number of them, so every third kick used
        // to repeat more strongly than every kick (#309). At 68 and 76 BPM a
        // side lobe of the beat's own peak competes with it.
        let tempos = [
            (48_000, [174.0, 192.0, 196.0].as_slice()),
            (44_100, [68.0, 76.0, 174.0, 176.0, 194.0, 196.0].as_slice()),
        ];
        let misses = tempo_misses(tempos.into_iter().flat_map(|(sample_rate, tempos)| {
            tempos.iter().map(move |bpm| {
                (
                    sample_rate,
                    *bpm,
                    steady_kick_track(sample_rate, *bpm, 40.0),
                )
            })
        }));
        assert!(misses.is_empty(), "{misses:#?}");
    }

    #[test]
    fn a_compound_metre_keeps_the_beat_of_its_strong_pulse() {
        // Two quieter kicks between the beats, as in 12/8: the tempo is that
        // of the strong pulse, a third of the rate of all kicks.
        let misses = tempo_misses([48_000, 44_100].into_iter().flat_map(|sample_rate| {
            [(58.0, 0.5), (62.0, 0.3), (66.0, 0.5)]
                .into_iter()
                .map(move |(beat, weak)| {
                    let samples = triplet_kick_track(sample_rate, beat, 30.0, weak);
                    (sample_rate, beat, samples)
                })
        }));
        assert!(misses.is_empty(), "{misses:#?}");
    }

    #[test]
    fn a_hat_between_the_kicks_does_not_move_the_tempo_to_two_thirds() {
        // The hat halves the period of the onsets, so a pulse at three halves
        // of the beat lands on an onset every time, on a kick and on a hat in
        // turn (#314).
        let misses = tempo_misses(
            [
                (48_000, 174.0, 120.0),
                (48_000, 192.0, 30.0),
                (44_100, 180.0, 120.0),
                (44_100, 196.0, 30.0),
            ]
            .into_iter()
            .map(|(sample_rate, bpm, seconds)| {
                let samples = kick_and_offbeat_hat_track(sample_rate, bpm, seconds);
                (sample_rate, bpm, samples)
            }),
        );
        assert!(misses.is_empty(), "{misses:#?}");
    }

    #[test]
    fn whole_track_bpm_represents_an_accelerating_pcm_beat_schedule() {
        let sample_rate = 8_000;
        // Sixty-four authored beats accelerate by one BPM per beat: 100..=163.
        // Their central tempo is 131.5 BPM, independent of the analysis algorithm.
        let mut beat_times = Vec::new();
        let mut time = 0.5;
        for beat in 0..64 {
            beat_times.push(time);
            time += 60.0 / (100.0 + beat as f64);
        }
        let mut samples = vec![0.0; ((time + 0.5) * sample_rate as f64) as usize];
        for (beat, time) in beat_times.iter().enumerate() {
            let start = (time * sample_rate as f64).round() as usize;
            let amplitude = if beat % 4 == 0 { 1.0 } else { 0.72 };
            for offset in 0..80 {
                samples[start + offset] += amplitude * (1.0 - offset as f32 / 80.0);
            }
        }

        let analysis = analyze_rhythm_track(
            &samples,
            sample_rate,
            TrackRhythmConfig {
                fft_size: 512,
                hop_size: 128,
                ..TrackRhythmConfig::default()
            },
        )
        .expect("accelerating PCM analysis");

        let bpm = analysis.bpm.expect("accelerating track tempo");
        assert!((bpm - 131.5).abs() < 5.0, "bpm={bpm}");
        assert_eq!(analysis.tempo_map.len(), analysis.beats.len());
        let early = analysis
            .tempo_map
            .iter()
            .take(8)
            .map(|point| point.bpm)
            .sum::<f32>()
            / 8.0;
        let late = analysis
            .tempo_map
            .iter()
            .rev()
            .take(8)
            .map(|point| point.bpm)
            .sum::<f32>()
            / 8.0;
        assert!(late > early + 25.0, "trajectory lost authored drift: selected={:?}, representative={:?}, early={early}, late={late}", analysis.tempo_candidates.first(), analysis.bpm);
        assert!(analysis.confidence.is_finite() && analysis.confidence > 0.0);
    }

    #[test]
    fn quarter_note_kicks_resist_four_against_three_high_band_pulses() {
        // Authored analogue of the 4:3 family error in mj-pia-solarity-acid-techno
        // (tests/fixtures/dj/real-music-corpus.v1.json, creator-declared 124 BPM).
        // Independent low quarter-note kicks and faster high-band pulses make
        // the semantic failure reproducible without copying the real audio.
        let sample_rate = 8_000;
        let bpm = 124.0;
        let period = 60.0 / bpm;
        let duration = 0.5 + 6.0 * period;
        let mut samples = vec![0.0; (duration * sample_rate as f64).ceil() as usize];
        for (count, pulse_period, frequency, amplitude, width) in [
            (6, period, 70.0, 0.30, 640),
            (8, period * 0.75, 1_400.0, 0.60, 80),
        ] {
            for pulse in 0..count {
                let start =
                    ((0.5 + pulse as f64 * pulse_period) * sample_rate as f64).round() as usize;
                for offset in 0..width {
                    if let Some(sample) = samples.get_mut(start + offset) {
                        let time = offset as f64 / sample_rate as f64;
                        *sample += (amplitude
                            * (std::f64::consts::TAU * frequency * time).sin()
                            * (-6.0 * offset as f64 / width as f64).exp())
                            as f32;
                    }
                }
            }
        }
        let analysis = analyze_rhythm_track(
            &samples,
            sample_rate,
            TrackRhythmConfig {
                fft_size: 512,
                hop_size: 128,
                max_bpm: 200.0,
                ..TrackRhythmConfig::default()
            },
        )
        .expect("four against three PCM analysis");
        let selected = analysis.bpm.expect("quarter-note tempo");
        assert!(
            (selected as f64 - bpm).abs() / bpm < 0.035,
            "bpm={selected}"
        );
        assert_eq!(analysis.beats.len(), 6, "extra subdivision beats");
        for beat in 0..6 {
            let expected = 0.5 + beat as f64 * period;
            assert!(
                analysis
                    .beats
                    .iter()
                    .any(|tracked| { (tracked.timestamp_seconds - expected).abs() < 0.07 }),
                "missing authored beat at {expected}"
            );
        }
    }

    #[test]
    fn repeated_offbeat_cymbals_do_not_move_an_authored_kick_grid() {
        // Authored quarter-note kicks continue while a brighter high-frequency
        // offbeat layer enters for sixteen beats and then disappears.
        let sample_rate = 8_000;
        let period = 60.0 / 124.0;
        let duration = 0.5 + 25.0 * period;
        let mut samples = vec![0.0; (duration * sample_rate as f64).ceil() as usize];
        for beat in 0..24 {
            let onset = 0.5 + beat as f64 * period;
            let start = (onset * sample_rate as f64).round() as usize;
            for offset in 0..640 {
                let time = offset as f64 / sample_rate as f64;
                samples[start + offset] += (0.20
                    * (std::f64::consts::TAU * 70.0 * time).sin()
                    * (-6.0 * offset as f64 / 640.0).exp())
                    as f32;
            }
            if (4..20).contains(&beat) {
                let offbeat = onset + period * 0.5;
                let start = (offbeat * sample_rate as f64).round() as usize;
                for offset in 0..120 {
                    let time = offset as f64 / sample_rate as f64;
                    samples[start + offset] += (0.85
                        * (std::f64::consts::TAU * 1_400.0 * time).sin()
                        * (-6.0 * offset as f64 / 120.0).exp())
                        as f32;
                }
            }
        }
        let analysis = analyze_rhythm_track(
            &samples,
            sample_rate,
            TrackRhythmConfig {
                fft_size: 512,
                hop_size: 128,
                max_bpm: 200.0,
                ..TrackRhythmConfig::default()
            },
        )
        .expect("authored kick and offbeat analysis");
        let bpm = analysis.bpm.expect("stable quarter-note tempo");
        assert!((bpm - 124.0).abs() < 4.0, "reported BPM={bpm}");
        let matched = (0..24)
            .filter(|beat| {
                let expected = 0.5 + *beat as f64 * period;
                analysis
                    .beats
                    .iter()
                    .any(|tracked| (tracked.timestamp_seconds - expected).abs() <= 0.07)
            })
            .count();
        assert_eq!(matched, 24, "missing an authored kick beat");
        assert!(analysis.beats.len() <= 25, "offbeats became extra beats");
    }

    #[test]
    fn long_four_on_floor_grid_survives_changing_offbeat_layers() {
        // Authored quarter-note kick positions remain stable as the prominent
        // upper-band rhythm changes between sections. No oracle timestamps
        // or real-audio fixture are used to establish the expected grid.
        let sample_rate = 8_000;
        let bpm = 124.0_f64;
        let period = 60.0 / bpm;
        let beat_count = 64;
        let duration = 0.5 + beat_count as f64 * period;
        let mut samples = vec![0.0; (duration * sample_rate as f64).ceil() as usize];
        let mut pulse = |start_seconds: f64, frequency: f64, amplitude: f64, width: usize| {
            let start = (start_seconds * sample_rate as f64).round() as usize;
            for offset in 0..width {
                if let Some(sample) = samples.get_mut(start + offset) {
                    let seconds = offset as f64 / sample_rate as f64;
                    *sample += (amplitude
                        * (std::f64::consts::TAU * frequency * seconds).sin()
                        * (-6.0 * offset as f64 / width as f64).exp())
                        as f32;
                }
            }
        };
        for beat in 0..beat_count {
            let time = 0.5 + beat as f64 * period;
            pulse(time, 70.0, 0.10, 640);
            match beat / 16 {
                0 | 3 => pulse(time + 0.5 * period, 1_400.0, 0.95, 80),
                1 => {
                    pulse(time, 1_400.0, 0.70, 80);
                    pulse(time + 0.75 * period, 1_400.0, 0.90, 80);
                }
                _ => pulse(time + 0.25 * period, 1_400.0, 0.90, 80),
            }
        }
        let analysis = analyze_rhythm_track(
            &samples,
            sample_rate,
            TrackRhythmConfig {
                fft_size: 512,
                hop_size: 128,
                max_bpm: 200.0,
                ..TrackRhythmConfig::default()
            },
        )
        .expect("authored multisection beat grid");
        let actual_bpm = analysis.bpm.expect("quarter-note tempo");
        assert!((actual_bpm as f64 - bpm).abs() < 4.0, "bpm={actual_bpm}");
        assert_eq!(analysis.beats.len(), beat_count, "beat count mismatch");
        for (index, beat) in analysis.beats.iter().enumerate() {
            let expected = 0.5 + index as f64 * period;
            assert!(
                (beat.timestamp_seconds - expected).abs() <= 0.07,
                "beat {index}: actual={}, expected={expected}",
                beat.timestamp_seconds
            );
        }
    }

    #[test]
    fn public_tempo_candidates_stay_inside_configured_bounds() {
        let config = TrackRhythmConfig {
            fft_size: 512,
            hop_size: 128,
            ..TrackRhythmConfig::default()
        };
        let samples = dance_click_track(8_000, 225.0, 24);
        let analysis = analyze_rhythm_track(&samples, 8_000, config).unwrap();
        assert!(!analysis.tempo_candidates.is_empty());
        assert!(
            analysis
                .tempo_candidates
                .iter()
                .all(|candidate| { (config.min_bpm..=config.max_bpm).contains(&candidate.bpm) }),
            "candidates={:?}",
            analysis.tempo_candidates
        );
    }

    #[test]
    fn silence_returns_an_empty_analysis() {
        let analysis = analyze_rhythm_track(
            &vec![0.0; 16_000],
            8_000,
            TrackRhythmConfig {
                fft_size: 512,
                hop_size: 128,
                ..TrackRhythmConfig::default()
            },
        )
        .expect("silence");
        assert_eq!(analysis.bpm, None);
        assert!(analysis.beats.is_empty());
        assert!(analysis.tempo_map.is_empty());
    }
}
