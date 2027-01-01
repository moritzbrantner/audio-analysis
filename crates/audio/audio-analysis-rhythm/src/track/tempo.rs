//! Tempo hypotheses, the local tempo path and the tempo map.

use crate::track::beats::{beat_path_support, track_beat_frames};
use crate::track::{TempoCandidate, TempoPoint};

#[derive(Debug, Clone, Copy)]
struct LocalTempoCandidate {
    bpm: f32,
    score: f32,
}

#[derive(Debug, Clone)]
pub(super) struct TempoPath {
    pub(super) bpm_by_frame: Vec<f32>,
    pub(super) confidence_by_frame: Vec<f32>,
}

pub(super) fn estimate_tempo_candidates(
    novelty: &[f32],
    frame_rate: f32,
    min_bpm: f32,
    max_bpm: f32,
    candidate_count: usize,
) -> Vec<TempoCandidate> {
    if novelty.len() < 3 || frame_rate <= 0.0 {
        return Vec::new();
    }
    let min_lag = ((60.0 * frame_rate / max_bpm).ceil() as usize).max(1);
    let max_lag =
        ((60.0 * frame_rate / min_bpm).floor() as usize).min(novelty.len().saturating_sub(1));
    if min_lag > max_lag {
        return Vec::new();
    }
    let Some(energy) = envelope_energy(novelty) else {
        return Vec::new();
    };

    let scored = (min_lag..=max_lag)
        .map(|lag| (lag, autocorrelation(novelty, lag, energy)))
        .collect::<Vec<_>>();

    let mut peaks = Vec::new();
    for index in 0..scored.len() {
        let (lag, score) = scored[index];
        if score <= 0.0 {
            continue;
        }
        let left = index.checked_sub(1).map_or(0.0, |item| scored[item].1);
        let right = scored.get(index + 1).map_or(0.0, |item| item.1);
        if score >= left && score >= right {
            let bpm = 60.0 * frame_rate / lag as f32;
            peaks.push(TempoCandidate {
                bpm,
                score,
                autocorrelation_score: score,
                beat_support: 0.0,
            });
        }
    }
    peaks.sort_by(|left, right| right.score.total_cmp(&left.score));

    let mut selected = Vec::new();
    for candidate in peaks {
        if selected.iter().any(|existing: &TempoCandidate| {
            ((existing.bpm - candidate.bpm).abs() / existing.bpm.max(candidate.bpm)) < 0.025
        }) {
            continue;
        }
        selected.push(candidate);
        if selected.len() == candidate_count {
            break;
        }
    }
    selected
}

fn envelope_energy(novelty: &[f32]) -> Option<f32> {
    let energy = novelty.iter().map(|value| value * value).sum::<f32>();
    (energy > f32::EPSILON).then_some(energy)
}

/// Share of the envelope's energy that repeats after `lag` frames.
fn autocorrelation(novelty: &[f32], lag: usize, energy: f32) -> f32 {
    let support = novelty
        .iter()
        .skip(lag)
        .zip(novelty.iter())
        .map(|(right, left)| right * left)
        .sum::<f32>();
    (support / energy).clamp(0.0, 1.0)
}

/// Replaces each candidate's autocorrelation at its whole-frame lag by the
/// autocorrelation at its refined period, see [`refined_period`].
///
/// A beat that is not a whole number of frames divides its autocorrelation
/// between the two lags around it, so the value at either lag undersells it.
/// At 174 BPM and 93.75 frames per second one beat is 32.33 frames, but three
/// beats are 96.98: measured at whole lags, every third kick of a steady kick
/// track repeats more strongly than every kick.
///
/// The value is read at the period the whole envelope supports, not at the
/// summit of a curve fitted to the three lags: a summit is never below the
/// middle lag, which would raise every weak candidate a little.
pub(super) fn measure_strength_at_refined_periods(
    candidates: &mut [TempoCandidate],
    novelty: &[f32],
    frame_rate: f32,
    min_bpm: f32,
    max_bpm: f32,
) {
    let Some(energy) = envelope_energy(novelty) else {
        return;
    };
    for candidate in candidates {
        let Some((lag, period)) =
            refined_period(novelty, frame_rate, candidate.bpm, min_bpm, max_bpm)
        else {
            continue;
        };
        let [before, at, after] =
            [lag - 1, lag, lag + 1].map(|lag| autocorrelation(novelty, lag, energy));
        let strength =
            autocorrelation_between_lags(before, at, after, (period - lag as f64) as f32);
        candidate.score = strength;
        candidate.autocorrelation_score = strength;
    }
}

/// Autocorrelation `offset` lags beside the middle one of three neighbouring
/// lags: the Gaussian through the three, the three-point estimator for a
/// sampled correlation peak.
///
/// Pulses one period apart lie at one of the two lags around that period, so
/// those two together bound the result. The bound also decides where the
/// Gaussian cannot: it grows without limit as the lag on the far side
/// approaches zero, and none passes through zero.
fn autocorrelation_between_lags(before: f32, middle: f32, after: f32, offset: f32) -> f32 {
    let (towards, away) = if offset < 0.0 {
        (before, after)
    } else {
        (after, before)
    };
    if middle <= 0.0 || towards <= 0.0 {
        return middle;
    }
    let bound = (middle + towards).min(1.0);
    if away <= 0.0 {
        return bound;
    }
    let (before, middle, after) = (before.ln(), middle.ln(), after.ln());
    let slope = 0.5 * (after - before);
    let curvature = before - 2.0 * middle + after;
    (middle + slope * offset + 0.5 * curvature * offset * offset)
        .exp()
        .min(bound)
}

/// Ranks the hypotheses by what the envelope supports.
///
/// `low_weight` is the share of the score that the low band's own pulse
/// family receives, see [`low_band_weight`].
pub(super) fn rescore_tempo_candidates(
    mut candidates: Vec<TempoCandidate>,
    novelty: &[f32],
    low_candidates: &[TempoCandidate],
    low_weight: f32,
    frame_rate: f32,
    tightness: f32,
    candidate_count: usize,
) -> (Vec<TempoCandidate>, f32) {
    merge_hypotheses_of_one_tempo(&mut candidates);
    for candidate in &mut candidates {
        let path = track_beat_frames(novelty, frame_rate, candidate.bpm, tightness);
        candidate.beat_support = beat_path_support(&path, novelty, frame_rate, candidate.bpm);
    }
    combine_tempo_candidate_scores(&mut candidates);
    apply_low_band_periodicity(&mut candidates, low_candidates, low_weight);
    // The tactus preference is a ranking prior, not new evidence. Keep the
    // pre-prior scores for confidence and the short-excerpt abstention rule.
    let evidence = candidates.clone();
    apply_tactus_prior(&mut candidates);
    candidates.sort_by(|left, right| right.score.total_cmp(&left.score));
    let evidence_margin = candidates.first().map_or(0.0, |chosen| {
        let chosen_score = evidence
            .iter()
            .find(|candidate| candidate.bpm == chosen.bpm)
            .map_or(0.0, |candidate| candidate.score);
        let runner_up = evidence
            .iter()
            .filter(|candidate| candidate.bpm != chosen.bpm)
            .map(|candidate| candidate.score)
            .fold(0.0_f32, f32::max);
        if chosen_score > f32::EPSILON {
            ((chosen_score - runner_up).max(0.0) / chosen_score).clamp(0.0, 1.0)
        } else {
            0.0
        }
    });
    candidates.truncate(candidate_count);
    (candidates, evidence_margin)
}

/// Harmonics of the beat rate whose periodicity votes for the refined period.
const PERIOD_HARMONICS: usize = 4;
/// Search points per null-to-peak width of the highest harmonic's spectral lobe.
const PERIOD_SEARCH_DENSITY: usize = 4;

/// Moves each ranked candidate off its whole-frame autocorrelation lag onto
/// the period the whole envelope supports, see [`refined_period`].
///
/// A lag is a whole number of analysis frames, which near 126 BPM is a step of
/// about 1 BPM for a 512-sample hop. The length of the track resolves far
/// finer steps. Ranking is decided before this: only `bpm` changes.
pub(super) fn refine_candidate_periods(
    candidates: &mut [TempoCandidate],
    novelty: &[f32],
    frame_rate: f32,
    min_bpm: f32,
    max_bpm: f32,
) {
    let frames_per_minute = 60.0 * f64::from(frame_rate);
    for candidate in candidates {
        if let Some((_, period)) =
            refined_period(novelty, frame_rate, candidate.bpm, min_bpm, max_bpm)
        {
            candidate.bpm = ((frames_per_minute / period) as f32).clamp(min_bpm, max_bpm);
        }
    }
}

/// Whole-frame lag of a hypothesis at `bpm` and the period in frames that the
/// whole envelope supports for it: at most one frame from the lag and inside
/// the configured tempo range.
fn refined_period(
    novelty: &[f32],
    frame_rate: f32,
    bpm: f32,
    min_bpm: f32,
    max_bpm: f32,
) -> Option<(usize, f64)> {
    let frames_per_minute = 60.0 * f64::from(frame_rate);
    let lag = (frames_per_minute / f64::from(bpm)).round();
    if !lag.is_finite() || lag < 1.0 {
        return None;
    }
    let shortest = (frames_per_minute / f64::from(max_bpm)).max(lag - 1.0);
    let longest = (frames_per_minute / f64::from(min_bpm)).min(lag + 1.0);
    let period = refine_period(novelty, lag as usize, shortest, longest)?;
    Some((lag as usize, period))
}

/// Period in frames, between `shortest` and `longest`, that maximizes the
/// harmonic-sum periodogram of `novelty`: the summed spectral power at the
/// beat rate and its first harmonics, the maximum-likelihood period of a
/// periodic signal in noise. Its resolution grows with the length of the
/// envelope instead of being one frame.
///
/// The envelope is cut into blocks of one coarse period. Bin `k` of a block's
/// DFT is harmonic `k` shifted to zero frequency and averaged over the block
/// (a zoom transform), so the search only has to follow how each bin's phase
/// advances from block to block.
fn refine_period(novelty: &[f32], lag: usize, shortest: f64, longest: f64) -> Option<f64> {
    use std::f64::consts::TAU;

    let harmonics = PERIOD_HARMONICS.min(lag / 4);
    if harmonics == 0 || shortest >= longest {
        return None;
    }
    let blocks = novelty.len() / lag;
    if blocks < 2 {
        return None;
    }

    let turn = (0..lag)
        .map(|offset| (TAU * offset as f64 / lag as f64).sin_cos())
        .collect::<Vec<_>>();
    // `bins[(k - 1) * blocks + block]` is DFT bin `k` of that block.
    let mut bins = vec![(0.0_f64, 0.0_f64); harmonics * blocks];
    for (block, frames) in novelty.chunks_exact(lag).enumerate() {
        for (offset, value) in frames.iter().enumerate() {
            if *value == 0.0 {
                continue;
            }
            let value = f64::from(*value);
            for harmonic in 1..=harmonics {
                let (sin, cos) = turn[harmonic * offset % lag];
                let bin = &mut bins[(harmonic - 1) * blocks + block];
                bin.0 += value * cos;
                bin.1 -= value * sin;
            }
        }
    }

    // Phase by which the beat rate of `period` advances over one block.
    let advance = |period: f64| TAU * (lag as f64 / period - 1.0);
    let first = advance(longest);
    let steps = ((advance(shortest) - first) * (PERIOD_SEARCH_DENSITY * harmonics * blocks) as f64
        / TAU)
        .ceil()
        .max(1.0) as usize;
    let step = (advance(shortest) - first) / steps as f64;
    let power = (0..=steps)
        .map(|index| {
            let advance = first + index as f64 * step;
            bins.chunks_exact(blocks)
                .zip(1..)
                .map(|(harmonic_bins, harmonic)| {
                    let (sin, cos) = (f64::from(harmonic) * advance).sin_cos();
                    // Horner's rule for the sum of `bin * e^(-i * block * harmonic * advance)`.
                    let (real, imaginary) =
                        harmonic_bins
                            .iter()
                            .rev()
                            .fold((0.0, 0.0), |(real, imaginary), bin| {
                                (
                                    real * cos + imaginary * sin + bin.0,
                                    imaginary * cos - real * sin + bin.1,
                                )
                            });
                    real * real + imaginary * imaginary
                })
                .sum::<f64>()
        })
        .collect::<Vec<_>>();

    let (best, strongest) = power
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))?;
    if *strongest <= 0.0 {
        return None;
    }
    // A parabola through the strongest point and its neighbours places the
    // maximum between search points.
    let mut position = best as f64;
    if best > 0 && best < steps {
        let (left, right) = (power[best - 1], power[best + 1]);
        let curvature = left - 2.0 * strongest + right;
        if curvature < 0.0 {
            position += 0.5 * (left - right) / curvature;
        }
    }
    let period = lag as f64 / (1.0 + (first + position * step) / TAU);
    Some(period.clamp(shortest, longest))
}

pub(super) fn low_band_weight(candidates: &[TempoCandidate]) -> f32 {
    0.60 * candidates
        .iter()
        .map(|candidate| candidate.autocorrelation_score)
        .fold(0.0_f32, f32::max)
}

fn apply_low_band_periodicity(
    candidates: &mut [TempoCandidate],
    low_candidates: &[TempoCandidate],
    low_weight: f32,
) {
    // The mixed envelope can favor a syncopated subdivision over the kick's
    // quarter-note family. Bound low-band influence by measured periodicity:
    // weak or absent periodicity leaves the mixed/path evidence dominant.
    for candidate in candidates {
        let low_support = family_periodicity(candidate.bpm, low_candidates);
        candidate.score = (1.0 - low_weight) * candidate.score + low_weight * low_support;
    }
}

/// Lowers every hypothesis by its squared distance in octaves from a beat of
/// 120 BPM. The preference is a weak tie-breaker, not a tempo range: clear
/// evidence still selects a slower or faster pulse. The rule is the same for
/// every hypothesis, whichever of its halves, doubles or thirds are among the
/// candidates.
fn apply_tactus_prior(candidates: &mut [TempoCandidate]) {
    const TACTUS_BPM: f32 = 120.0;
    const PRIOR_WEIGHT: f32 = 0.04;
    for candidate in candidates {
        let distance = (candidate.bpm / TACTUS_BPM).log2();
        candidate.score = (candidate.score - PRIOR_WEIGHT * distance * distance).max(0.0);
    }
}

fn combine_tempo_candidate_scores(candidates: &mut [TempoCandidate]) {
    let evidence = candidates.to_vec();
    for candidate in candidates {
        let family_autocorrelation = family_periodicity(candidate.bpm, &evidence);
        candidate.score =
            (0.45 * family_autocorrelation + 0.55 * candidate.beat_support).clamp(0.0, 1.0);
    }
}

/// Strongest autocorrelation that the pulses of one envelope lend to a tempo:
/// that of the pulse at `bpm` itself, or of one of its doubles and halves.
///
/// An accent on every other beat makes half a tempo repeat more strongly than
/// the tempo, and a kick on every other beat leaves the low band no pulse at
/// the tempo at all. So octave relatives share their periodicity, and the
/// beat path chooses between them.
///
/// A relative lends nothing when another pulse divides it in three (or in
/// any whole number that is no power of two) and repeats more strongly than
/// the pulse at `bpm` does: the relative is then a multiple of that pulse,
/// and `bpm` only crosses it, two against three. With
/// a kick on every beat of 174 BPM and a hat between the kicks, 58 BPM is
/// every third kick. 116 BPM lands on a kick and a hat in turn: it repeats
/// less than 174 BPM in the full band and not at all in the low band, and is
/// not carried by 58 BPM (#314).
fn family_periodicity(bpm: f32, pulses: &[TempoCandidate]) -> f32 {
    let own = pulses
        .iter()
        .filter(|pulse| (pulse.bpm / bpm).log2().abs() <= FAMILY_TOLERANCE_OCTAVES)
        .map(|pulse| pulse.autocorrelation_score)
        .fold(0.0_f32, f32::max);
    pulses
        .iter()
        .filter(|relative| same_octave_tempo_family(bpm, relative.bpm))
        .filter(|relative| {
            !pulses.iter().any(|pulse| {
                pulse.autocorrelation_score > own && subdivides_unevenly(pulse.bpm, relative.bpm)
            })
        })
        .map(|relative| relative.autocorrelation_score)
        .fold(own, f32::max)
}

/// Whether `fast_bpm` divides a beat of `slow_bpm` into a whole number of
/// parts that is no power of two: three, five, six and so on.
fn subdivides_unevenly(fast_bpm: f32, slow_bpm: f32) -> bool {
    let parts = fast_bpm / slow_bpm;
    let whole = parts.round();
    whole >= 3.0
        && (parts / whole).log2().abs() <= FAMILY_TOLERANCE_OCTAVES
        && !same_octave_tempo_family(fast_bpm, slow_bpm)
}

/// How far, in octaves, two tempos may be from a whole number of octaves
/// apart and still count as one pulse family.
const FAMILY_TOLERANCE_OCTAVES: f32 = 0.06;

fn same_octave_tempo_family(left_bpm: f32, right_bpm: f32) -> bool {
    if !left_bpm.is_finite() || !right_bpm.is_finite() || left_bpm <= 0.0 || right_bpm <= 0.0 {
        return false;
    }
    let ratio = left_bpm.max(right_bpm) / left_bpm.min(right_bpm);
    let octaves = ratio.log2();
    (octaves - octaves.round()).abs() <= FAMILY_TOLERANCE_OCTAVES
}

/// Keeps one hypothesis per tempo: of those closer together than the octave
/// family's tolerance, the one with the strongest autocorrelation.
///
/// Inside that tolerance two hypotheses share all their periodicity evidence.
/// A side lobe two frames beside a peak would otherwise compete with the peak
/// on beat-path support and the tactus prior alone, and win wherever the
/// prior slopes its way.
fn merge_hypotheses_of_one_tempo(candidates: &mut Vec<TempoCandidate>) {
    candidates.sort_by(|left, right| {
        right
            .autocorrelation_score
            .total_cmp(&left.autocorrelation_score)
    });
    let mut kept = Vec::<TempoCandidate>::with_capacity(candidates.len());
    for candidate in candidates.drain(..) {
        let same_tempo = |stronger: &TempoCandidate| {
            (candidate.bpm / stronger.bpm).log2().abs() <= FAMILY_TOLERANCE_OCTAVES
        };
        if !kept.iter().any(same_tempo) {
            kept.push(candidate);
        }
    }
    *candidates = kept;
}

fn fold_tempo_to_anchor_octave(bpm: f32, anchor_bpm: f32, min_bpm: f32, max_bpm: f32) -> f32 {
    if !bpm.is_finite()
        || !anchor_bpm.is_finite()
        || bpm <= 0.0
        || anchor_bpm <= 0.0
        || min_bpm <= 0.0
        || max_bpm < min_bpm
    {
        return bpm;
    }

    let mut best = bpm.clamp(min_bpm, max_bpm);
    let mut best_distance = (best / anchor_bpm).log2().abs();
    for octave in -4..=4 {
        let candidate = bpm * 2.0_f32.powi(octave);
        if candidate < min_bpm || candidate > max_bpm {
            continue;
        }
        let distance = (candidate / anchor_bpm).log2().abs();
        if distance < best_distance {
            best = candidate;
            best_distance = distance;
        }
    }
    best
}

fn fold_local_tempo_candidates(
    candidates: Vec<TempoCandidate>,
    anchor_bpm: f32,
    min_bpm: f32,
    max_bpm: f32,
) -> Vec<LocalTempoCandidate> {
    let mut folded = Vec::<LocalTempoCandidate>::new();
    for candidate in candidates {
        let bpm = fold_tempo_to_anchor_octave(candidate.bpm, anchor_bpm, min_bpm, max_bpm);
        if let Some(existing) = folded
            .iter_mut()
            .find(|existing| (existing.bpm - bpm).abs() / existing.bpm.max(bpm) < 0.025)
        {
            if candidate.score > existing.score {
                existing.bpm = bpm;
                existing.score = candidate.score;
            }
        } else {
            folded.push(LocalTempoCandidate {
                bpm,
                score: candidate.score,
            });
        }
    }
    folded
}

pub(super) fn estimate_local_tempo_path(
    novelty: &[f32],
    low_novelty: &[f32],
    frame_rate: f32,
    min_bpm: f32,
    max_bpm: f32,
    anchor_bpm: f32,
    tightness: f32,
) -> TempoPath {
    if novelty.is_empty() || frame_rate <= 0.0 || anchor_bpm <= 0.0 {
        return TempoPath {
            bpm_by_frame: vec![anchor_bpm; novelty.len()],
            confidence_by_frame: vec![0.0; novelty.len()],
        };
    }

    let radius = ((frame_rate * 4.0).round() as usize).max(1);
    let block_hop = ((frame_rate * 1.0).round() as usize).max(1);
    let mut centers = Vec::new();
    let mut blocks = Vec::new();
    let mut center = 0_usize;
    while center < novelty.len() {
        let start = center.saturating_sub(radius);
        let end = center.saturating_add(radius + 1).min(novelty.len());
        let mut raw_candidates =
            estimate_tempo_candidates(&novelty[start..end], frame_rate, min_bpm, max_bpm, 8);
        let low_candidates = estimate_tempo_candidates(
            low_novelty.get(start..end).unwrap_or(&[]),
            frame_rate,
            min_bpm,
            max_bpm,
            8,
        );
        let low_weight = low_band_weight(&low_candidates);
        apply_low_band_periodicity(&mut raw_candidates, &low_candidates, low_weight);
        let mut candidates =
            fold_local_tempo_candidates(raw_candidates, anchor_bpm, min_bpm, max_bpm);
        if !candidates.iter().any(|candidate| {
            (candidate.bpm - anchor_bpm).abs() / candidate.bpm.max(anchor_bpm) < 0.025
        }) {
            candidates.push(LocalTempoCandidate {
                bpm: anchor_bpm.clamp(min_bpm, max_bpm),
                score: 0.05,
            });
        }
        candidates.sort_by(|left, right| right.score.total_cmp(&left.score));
        centers.push(center);
        blocks.push(candidates);
        center = center.saturating_add(block_hop);
    }

    // Short syncopated windows can favor another pulse family despite stronger
    // whole-track evidence. A soft anchor prior preserves that global context;
    // strong local evidence can still follow real drift and tempo changes.
    let mut scores: Vec<Vec<f32>> = Vec::with_capacity(blocks.len());
    let mut back: Vec<Vec<usize>> = Vec::with_capacity(blocks.len());
    for (block_index, candidates) in blocks.iter().enumerate() {
        let mut block_scores = vec![f32::NEG_INFINITY; candidates.len()];
        let mut block_back = vec![0_usize; candidates.len()];
        if block_index == 0 {
            for (index, candidate) in candidates.iter().enumerate() {
                block_scores[index] =
                    candidate.score - local_anchor_penalty(candidate.bpm, anchor_bpm);
            }
        } else {
            for (current_index, current) in candidates.iter().enumerate() {
                let mut best_score = f32::NEG_INFINITY;
                let mut best_previous = 0_usize;
                for (previous_index, previous) in blocks[block_index - 1].iter().enumerate() {
                    let ratio = (current.bpm / previous.bpm).log2().abs();
                    let transition_penalty = tightness * 0.75 * ratio * ratio;
                    let score = scores[block_index - 1][previous_index] + current.score
                        - transition_penalty;
                    if score > best_score {
                        best_score = score;
                        best_previous = previous_index;
                    }
                }
                block_scores[current_index] =
                    best_score - local_anchor_penalty(current.bpm, anchor_bpm);
                block_back[current_index] = best_previous;
            }
        }
        scores.push(block_scores);
        back.push(block_back);
    }

    let mut selected = vec![0_usize; blocks.len()];
    if let Some(last_scores) = scores.last() {
        let mut state = last_scores
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.total_cmp(right))
            .map(|(index, _)| index)
            .unwrap_or(0);
        for block_index in (0..blocks.len()).rev() {
            selected[block_index] = state;
            if block_index > 0 {
                state = back[block_index][state];
            }
        }
    }

    let block_bpms = blocks
        .iter()
        .zip(selected.iter())
        .map(|(candidates, state)| candidates[*state].bpm)
        .collect::<Vec<_>>();
    let block_confidence = blocks
        .iter()
        .zip(selected.iter())
        .map(|(candidates, state)| {
            let selected_score = candidates[*state].score;
            let runner_up = candidates
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != *state)
                .map(|(_, candidate)| candidate.score)
                .fold(0.0_f32, f32::max);
            if selected_score <= f32::EPSILON {
                0.0
            } else {
                ((selected_score - runner_up).max(0.0) / selected_score).clamp(0.0, 1.0)
            }
        })
        .collect::<Vec<_>>();

    TempoPath {
        bpm_by_frame: interpolate_blocks(novelty.len(), &centers, &block_bpms, anchor_bpm),
        confidence_by_frame: interpolate_blocks(novelty.len(), &centers, &block_confidence, 0.0),
    }
}

fn local_anchor_penalty(bpm: f32, anchor_bpm: f32) -> f32 {
    let distance = (bpm / anchor_bpm).log2().abs();
    // Three-against-four rhythms create a persistent 4:3 tempo competitor,
    // even if the quarter-note kick continues. Require slightly stronger
    // local evidence to leave the established beat for that subdivision;
    // unrelated changes keep their preexisting continuity penalty.
    let ratio = bpm.max(anchor_bpm) / bpm.min(anchor_bpm);
    let weight = if (ratio - 4.0 / 3.0).abs() < 0.025 {
        0.60
    } else {
        0.40
    };
    weight * distance
}

fn interpolate_blocks(
    frame_count: usize,
    centers: &[usize],
    values: &[f32],
    fallback: f32,
) -> Vec<f32> {
    if frame_count == 0 {
        return Vec::new();
    }
    if centers.is_empty() || values.is_empty() {
        return vec![fallback; frame_count];
    }
    if centers.len() == 1 || values.len() == 1 {
        return vec![values[0]; frame_count];
    }

    let mut result = Vec::with_capacity(frame_count);
    let mut left_index = 0_usize;
    for frame in 0..frame_count {
        while left_index + 1 < centers.len() && centers[left_index + 1] < frame {
            left_index += 1;
        }
        if left_index + 1 >= centers.len() {
            result.push(*values.last().unwrap_or(&fallback));
            continue;
        }
        let left_center = centers[left_index];
        let right_center = centers[left_index + 1];
        if frame <= left_center || right_center <= left_center {
            result.push(values[left_index]);
            continue;
        }
        let amount = (frame - left_center) as f32 / (right_center - left_center) as f32;
        result.push(values[left_index] + (values[left_index + 1] - values[left_index]) * amount);
    }
    result
}

pub(super) fn build_tempo_map_with_path(
    beat_frames: &[usize],
    timestamps: &[f64],
    novelty: &[f32],
    tempo_path: &TempoPath,
) -> Vec<TempoPoint> {
    beat_frames
        .iter()
        .filter_map(|frame| {
            let bpm = tempo_path.bpm_by_frame.get(*frame).copied()?;
            if !bpm.is_finite() || bpm <= 0.0 {
                return None;
            }
            let onset = novelty.get(*frame).copied().unwrap_or(0.0);
            let path_confidence = tempo_path
                .confidence_by_frame
                .get(*frame)
                .copied()
                .unwrap_or(0.0);
            Some(TempoPoint {
                timestamp_seconds: *timestamps.get(*frame)?,
                bpm,
                confidence: (0.60 * onset + 0.40 * path_confidence).clamp(0.0, 1.0),
            })
        })
        .collect()
}

#[cfg(test)]
fn build_tempo_map(beat_frames: &[usize], timestamps: &[f64], novelty: &[f32]) -> Vec<TempoPoint> {
    if beat_frames.len() < 2 {
        return Vec::new();
    }
    let intervals = beat_frames
        .windows(2)
        .filter_map(|pair| {
            let left = *timestamps.get(pair[0])?;
            let right = *timestamps.get(pair[1])?;
            let interval = right - left;
            (interval.is_finite() && interval > 0.0).then_some(interval)
        })
        .collect::<Vec<_>>();
    if intervals.is_empty() {
        return Vec::new();
    }

    beat_frames
        .iter()
        .enumerate()
        .filter_map(|(index, frame)| {
            let start = index.saturating_sub(2).min(intervals.len() - 1);
            let end = (index + 2).min(intervals.len() - 1);
            let mut local = intervals[start..=end].to_vec();
            local.sort_by(f64::total_cmp);
            let interval = local[local.len() / 2];
            let bpm = (60.0 / interval) as f32;
            if !bpm.is_finite() || bpm <= 0.0 {
                return None;
            }
            let dispersion = local
                .iter()
                .map(|value| ((value - interval) / interval).abs() as f32)
                .sum::<f32>()
                / local.len() as f32;
            let onset = novelty.get(*frame).copied().unwrap_or(0.0);
            Some(TempoPoint {
                timestamp_seconds: *timestamps.get(*frame)?,
                bpm,
                confidence: (0.65 * onset + 0.35 * (1.0 - dispersion * 4.0).clamp(0.0, 1.0))
                    .clamp(0.0, 1.0),
            })
        })
        .collect()
}

/// Trimmed median tempo of a map whose tempo drifts, `None` for a stable map:
/// that one is represented by the selected global candidate.
pub(super) fn drifting_tempo_median(tempo_map: &[TempoPoint]) -> Option<f32> {
    const MIN_DRIFT_POINTS: usize = 8;
    const MIN_DRIFT_RATIO: f32 = 1.15;

    if tempo_map.len() < MIN_DRIFT_POINTS {
        return None;
    }

    let mut bpms = tempo_map
        .iter()
        .filter_map(|point| (point.bpm.is_finite() && point.bpm > 0.0).then_some(point.bpm))
        .collect::<Vec<_>>();
    if bpms.len() < MIN_DRIFT_POINTS {
        return None;
    }

    bpms.sort_by(f32::total_cmp);
    let trim = (bpms.len() / 10).min((bpms.len() - 1) / 2);
    let trimmed = &bpms[trim..bpms.len() - trim];
    let low = trimmed[0];
    let high = trimmed[trimmed.len() - 1];
    if high / low < MIN_DRIFT_RATIO {
        return None;
    }

    let middle = trimmed.len() / 2;
    Some(if trimmed.len() % 2 == 0 {
        (trimmed[middle - 1] + trimmed[middle]) * 0.5
    } else {
        trimmed[middle]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::beats::steady_local_tempo;
    use crate::track::test_support::pulse_envelope;

    #[test]
    fn tempo_candidates_recover_regular_pulse_rate() {
        let novelty = pulse_envelope(50, 20);
        let candidates = estimate_tempo_candidates(&novelty, 100.0, 55.0, 220.0, 8);
        assert!(candidates
            .iter()
            .any(|candidate| (candidate.bpm - 120.0).abs() < 1.0));
    }

    /// One pulse per beat on the nearest whole frame, as an onset envelope
    /// records a beat period that is not a whole number of frames.
    fn fractional_pulse_envelope(period: f64, frame_count: usize) -> Vec<f32> {
        let mut values = vec![0.0; frame_count];
        for beat in 0.. {
            let frame = (3.0 + beat as f64 * period).round() as usize;
            let Some(value) = values.get_mut(frame) else {
                break;
            };
            *value = if beat % 4 == 0 { 1.0 } else { 0.7 };
        }
        values
    }

    #[test]
    fn refined_period_resolves_a_fraction_of_a_frame() {
        // 126, 122 and 174 BPM at 93.75 frames per second, and a whole lag.
        for period in [44.642_857, 46.106_557, 32.327_586, 45.0] {
            let novelty = fractional_pulse_envelope(period, 3_750);
            let lag = period.round();
            let refined = refine_period(&novelty, lag as usize, lag - 1.0, lag + 1.0)
                .expect("periodic envelope");
            assert!(
                (refined - period).abs() < 0.005,
                "period={period}, refined={refined}"
            );
        }
    }

    #[test]
    fn an_envelope_shorter_than_two_periods_keeps_its_lag() {
        let novelty = fractional_pulse_envelope(44.6, 80);
        assert_eq!(refine_period(&novelty, 45, 44.0, 46.0), None);
    }

    #[test]
    fn refined_candidates_keep_rank_scores_and_the_configured_range() {
        // 222.2 BPM at 100 frames per second lies above the 220 BPM limit;
        // its lag-28 candidate may move towards the limit but not beyond it.
        let novelty = fractional_pulse_envelope(27.0, 2_400);
        let candidate = |bpm: f32, score: f32| TempoCandidate {
            bpm,
            score,
            autocorrelation_score: score,
            beat_support: score,
        };
        let coarse = [
            candidate(6_000.0 / 28.0, 0.9),
            candidate(6_000.0 / 54.0, 0.8),
        ];
        let mut refined = coarse;
        refine_candidate_periods(&mut refined, &novelty, 100.0, 55.0, 220.0);

        assert!(
            refined[0].bpm > coarse[0].bpm && refined[0].bpm <= 220.0,
            "{refined:?}"
        );
        assert!(
            (refined[1].bpm - 6_000.0 / 54.0).abs() < 0.01,
            "{refined:?}"
        );
        for (refined, coarse) in refined.iter().zip(&coarse) {
            assert_eq!(refined.score, coarse.score);
            assert_eq!(refined.autocorrelation_score, coarse.autocorrelation_score);
            assert_eq!(refined.beat_support, coarse.beat_support);
        }
    }

    #[test]
    fn beat_path_rescoring_keeps_real_path_support_visible() {
        let novelty = pulse_envelope(50, 24);
        let raw = estimate_tempo_candidates(&novelty, 100.0, 55.0, 220.0, 12);
        let (candidates, _) = rescore_tempo_candidates(raw, &novelty, &[], 0.0, 100.0, 1.25, 5);
        assert!(!candidates.is_empty());
        assert!(candidates
            .iter()
            .all(|candidate| candidate.beat_support > 0.0));
        assert!(candidates
            .iter()
            .any(|candidate| (candidate.bpm - 120.0).abs() < 1.0));
    }

    #[test]
    fn octave_family_periodicity_uses_beat_support_to_choose_pulse_level() {
        let mut candidates = vec![
            TempoCandidate {
                bpm: 59.84,
                score: 0.0,
                autocorrelation_score: 0.87,
                beat_support: 0.81,
            },
            TempoCandidate {
                bpm: 122.28,
                score: 0.0,
                autocorrelation_score: 0.64,
                beat_support: 0.83,
            },
            TempoCandidate {
                bpm: 80.36,
                score: 0.0,
                autocorrelation_score: 0.05,
                beat_support: 0.80,
            },
        ];
        combine_tempo_candidate_scores(&mut candidates);
        candidates.sort_by(|left, right| right.score.total_cmp(&left.score));

        assert!((candidates[0].bpm - 122.28).abs() < 0.01);
        assert!((candidates[1].bpm - 59.84).abs() < 0.01);
        assert!(candidates[0].score > candidates[1].score);
    }

    /// A hypothesis that has only a tempo and an autocorrelation.
    fn periodicity(bpm: f32, autocorrelation_score: f32) -> TempoCandidate {
        TempoCandidate {
            bpm,
            score: 0.0,
            autocorrelation_score,
            beat_support: 0.0,
        }
    }

    fn family_autocorrelations(hypotheses: &[TempoCandidate]) -> Vec<f32> {
        hypotheses
            .iter()
            .map(|candidate| family_periodicity(candidate.bpm, hypotheses))
            .collect()
    }

    #[test]
    fn a_pulse_divided_in_three_does_not_carry_its_double() {
        // A kick on every beat of 174 BPM with a hat between the kicks, 120 s
        // at 48 kHz (#314): 58 BPM is every third kick, 116 BPM crosses the
        // kicks and repeats less than they do.
        let kick_and_hat = [
            periodicity(116.0, 0.6334),
            periodicity(58.0, 0.9821),
            periodicity(174.0, 0.9183),
            periodicity(87.0, 0.9097),
        ];
        assert_eq!(
            family_autocorrelations(&kick_and_hat),
            [0.6334, 0.9821, 0.9183, 0.9183]
        );

        // Without the pulse at three times 58 BPM, or with one that repeats
        // less than 116 BPM does, 116 BPM is the double of 58 BPM.
        for weaker_triple in [0.0, 0.6] {
            let duple = [
                periodicity(116.0, 0.6334),
                periodicity(58.0, 0.9821),
                periodicity(174.0, weaker_triple),
            ];
            assert_eq!(family_autocorrelations(&duple)[0], 0.9821);
        }

        // The low band of the same track holds the kicks alone and has no
        // pulse at 116 BPM.
        let kicks = [
            periodicity(174.0, 0.9849),
            periodicity(87.0, 0.9831),
            periodicity(58.0, 0.9736),
        ];
        assert_eq!(family_periodicity(116.0, &kicks), 0.0);
        assert_eq!(family_periodicity(174.0, &kicks), 0.9849);
        assert_eq!(family_periodicity(87.0, &kicks), 0.9849);
        assert_eq!(family_periodicity(58.0, &kicks), 0.9736);
    }

    #[test]
    fn a_kick_on_every_other_beat_carries_the_beat() {
        // Nothing in the low band repeats at the beat itself, and nothing
        // divides the kick's pulse in three.
        let low_band = [periodicity(60.0, 0.8), periodicity(80.0, 0.3)];
        assert_eq!(family_periodicity(120.0, &low_band), 0.8);
        assert_eq!(family_periodicity(100.0, &low_band), 0.0);
    }

    #[test]
    fn half_time_accents_still_carry_the_beat() {
        // The full-band evidence of `vibe-ace` from the DJ oracle corpus,
        // 129.2 BPM by both oracles: snare and kick alternate, so the beat
        // repeats at 0.59 of its half. No pulse divides 64.6 BPM in three.
        let half_time_accents = [
            periodicity(64.600, 0.5448),
            periodicity(129.199, 0.3232),
            periodicity(86.133, 0.2141),
            periodicity(103.359, 0.1648),
            periodicity(172.266, 0.0982),
            periodicity(215.332, 0.0293),
        ];
        assert_eq!(family_autocorrelations(&half_time_accents)[1], 0.5448);
    }

    #[test]
    fn only_whole_numbers_outside_the_octaves_divide_unevenly() {
        assert!(subdivides_unevenly(174.0, 58.0));
        assert!(subdivides_unevenly(161.499, 55.570));
        assert!(subdivides_unevenly(200.0, 40.0));
        for (fast, slow) in [
            (116.0, 58.0),
            (232.0, 58.0),
            (58.0, 58.0),
            (58.0, 174.0),
            (145.0, 58.0),
            (165.441, 61.813),
        ] {
            assert!(!subdivides_unevenly(fast, slow), "{fast} over {slow}");
        }
    }

    /// A hypothesis whose three scores are all `score`.
    fn hypothesis(bpm: f32, score: f32) -> TempoCandidate {
        TempoCandidate {
            bpm,
            score,
            autocorrelation_score: score,
            beat_support: score,
        }
    }

    #[test]
    fn a_small_tactus_prior_breaks_ties_but_preserves_clear_evidence() {
        let mut half_time_tie = [hypothesis(64.0, 0.54), hypothesis(128.0, 0.528)];
        apply_tactus_prior(&mut half_time_tie);
        assert!(half_time_tie[1].score > half_time_tie[0].score);

        let mut clear_half_time = [hypothesis(68.0, 0.65), hypothesis(136.0, 0.615)];
        apply_tactus_prior(&mut clear_half_time);
        assert!(clear_half_time[0].score > clear_half_time[1].score);

        let mut higher_is_not_always_better = [hypothesis(90.0, 0.64), hypothesis(180.0, 0.638)];
        apply_tactus_prior(&mut higher_is_not_always_better);
        assert!(higher_is_not_always_better[0].score > higher_is_not_always_better[1].score);

        let mut unrelated = [hypothesis(95.0, 0.55), hypothesis(125.0, 0.54)];
        apply_tactus_prior(&mut unrelated);
        assert!(unrelated[0].score > unrelated[1].score);
    }

    #[test]
    fn the_tactus_prior_lowers_a_hypothesis_whatever_its_relatives() {
        // The evidence of a steady 174 BPM kick track at 48 kHz (#309). Its
        // third has no half or double among the hypotheses, the beat has one.
        let mut third_of_the_tempo = [
            hypothesis(58.0, 0.900),
            hypothesis(174.0, 0.9005),
            hypothesis(87.0, 0.8696),
        ];
        apply_tactus_prior(&mut third_of_the_tempo);
        assert!(third_of_the_tempo[1].score > third_of_the_tempo[0].score + 0.03);

        let mut alone = [hypothesis(60.0, 0.5)];
        apply_tactus_prior(&mut alone);
        assert!((alone[0].score - 0.46).abs() < 1e-6, "{alone:?}");
    }

    #[test]
    fn a_side_lobe_beside_a_peak_is_not_a_hypothesis_of_its_own() {
        // 68 BPM at 86.13 frames per second is lag 76; its peak has a side
        // lobe at lag 74, which is 69.8 BPM.
        let mut candidates = vec![
            hypothesis(69.84, 0.264),
            hypothesis(68.0, 0.958),
            hypothesis(136.0, 0.41),
            hypothesis(90.7, 0.30),
        ];
        merge_hypotheses_of_one_tempo(&mut candidates);
        let tempos = candidates
            .iter()
            .map(|candidate| candidate.bpm)
            .collect::<Vec<_>>();
        assert_eq!(tempos, [68.0, 136.0, 90.7]);
    }

    /// One pulse per beat, a frame or two wide and centred where the beat
    /// falls between frames, as the envelope of a sharp attack is.
    fn smooth_pulse_envelope(period: f64, frame_count: usize) -> Vec<f32> {
        let mut values = vec![0.0_f32; frame_count];
        for beat in 0.. {
            let centre = 3.0 + beat as f64 * period;
            if centre + 3.0 >= frame_count as f64 {
                break;
            }
            let first = centre.round() as usize - 3;
            for (index, value) in values[first..first + 7].iter_mut().enumerate() {
                let distance = (first + index) as f64 - centre;
                *value += (-distance * distance / (2.0 * 0.6 * 0.6)).exp() as f32;
            }
        }
        values
    }

    #[test]
    fn a_beat_between_two_frames_is_as_strong_as_its_multiple_on_a_frame() {
        // 174 BPM at 93.75 frames per second: one beat is 32.33 frames,
        // three beats are 96.98.
        let novelty = smooth_pulse_envelope(32.327_586, 3_750);
        let mut candidates = estimate_tempo_candidates(&novelty, 93.75, 55.0, 220.0, 12);
        let strengths = |candidates: &[TempoCandidate]| {
            [5_625.0 / 32.0, 5_625.0 / 97.0].map(|bpm: f32| {
                candidates
                    .iter()
                    .find(|candidate| (candidate.bpm - bpm).abs() < 0.01)
                    .expect("a candidate at this lag")
                    .autocorrelation_score
            })
        };

        let [beat, third] = strengths(&candidates);
        assert!(third > beat + 0.03, "whole lags: {beat} and {third}");

        measure_strength_at_refined_periods(&mut candidates, &novelty, 93.75, 55.0, 220.0);
        let [beat, third] = strengths(&candidates);
        assert!(beat > third, "refined periods: {beat} and {third}");
        for candidate in &candidates {
            assert_eq!(candidate.score, candidate.autocorrelation_score);
        }
    }

    #[test]
    fn the_autocorrelation_between_lags_passes_through_the_lags() {
        let (before, middle, after) = (0.31, 0.88, 0.66);
        let between = |offset| autocorrelation_between_lags(before, middle, after, offset);
        assert!((between(-1.0) - before).abs() < 1e-5);
        assert!((between(0.0) - middle).abs() < 1e-5);
        assert!((between(1.0) - after).abs() < 1e-5);
        // The summit lies towards the higher neighbour.
        assert!(between(0.3) > middle);
        assert!(between(-0.3) < middle);
    }

    #[test]
    fn the_two_lags_around_a_period_bound_its_autocorrelation() {
        let near = |value: f32, expected: f32| (value - expected).abs() < 1e-6;
        // Pulses one frame wide, half a frame off the lag: each of the two
        // lags holds half of them and the third none.
        assert!(near(autocorrelation_between_lags(0.0, 0.5, 0.5, 0.5), 1.0));
        // A vanishing far side does not inflate the near one.
        assert!(near(autocorrelation_between_lags(1e-6, 0.3, 0.2, 0.3), 0.5));
        assert!(near(autocorrelation_between_lags(0.0, 0.3, 0.2, 0.3), 0.5));
        // Nothing lies towards an empty lag.
        assert!(near(autocorrelation_between_lags(0.0, 0.3, 0.2, -0.3), 0.3));
    }

    #[test]
    fn local_tempo_candidates_preserve_selected_octave() {
        let folded = fold_local_tempo_candidates(
            vec![
                TempoCandidate {
                    bpm: 60.0,
                    score: 0.9,
                    autocorrelation_score: 0.9,
                    beat_support: 0.0,
                },
                TempoCandidate {
                    bpm: 120.0,
                    score: 0.6,
                    autocorrelation_score: 0.6,
                    beat_support: 0.0,
                },
                TempoCandidate {
                    bpm: 150.0,
                    score: 0.5,
                    autocorrelation_score: 0.5,
                    beat_support: 0.0,
                },
            ],
            120.0,
            55.0,
            220.0,
        );

        assert!(folded.iter().any(|candidate| {
            (candidate.bpm - 120.0).abs() < 1.0 && (candidate.score - 0.9).abs() < 0.001
        }));
        assert!(!folded.iter().any(|candidate| candidate.bpm < 90.0));
        assert!(folded
            .iter()
            .any(|candidate| (candidate.bpm - 150.0).abs() < 1.0));
    }

    #[test]
    fn local_tempo_path_preserves_selected_pulse_level_under_half_time_accents() {
        let mut novelty = vec![0.0_f32; 2_400];
        for beat in 0..48 {
            novelty[beat * 50] = if beat % 2 == 0 { 1.0 } else { 0.58 };
        }
        let path = estimate_local_tempo_path(&novelty, &[], 100.0, 55.0, 220.0, 120.0, 1.25);
        let center = path.bpm_by_frame[1_200];
        assert!(center > 100.0 && center < 140.0, "center={center}");
        assert!(path.bpm_by_frame.iter().all(|bpm| *bpm >= 90.0));
    }

    #[test]
    fn local_tempo_path_follows_a_tempo_change() {
        let mut novelty = vec![0.0_f32; 2_400];
        for frame in (0..1_200).step_by(60) {
            novelty[frame] = 1.0;
        }
        for frame in (1_200..2_400).step_by(40) {
            novelty[frame] = 1.0;
        }
        let path = estimate_local_tempo_path(&novelty, &[], 100.0, 60.0, 200.0, 120.0, 1.25);
        let early = path.bpm_by_frame[600];
        let late = path.bpm_by_frame[1_800];
        assert!(late > early + 20.0, "early={early}, late={late}");
    }

    #[test]
    fn three_against_four_subdivision_needs_more_support_than_an_unrelated_tempo() {
        let cross_rhythm = local_anchor_penalty(160.0, 120.0);
        let unrelated = local_anchor_penalty(150.0, 120.0);
        assert!(cross_rhythm > 0.2, "cross-rhythm penalty={cross_rhythm}");
        assert!(unrelated < 0.15, "unrelated penalty={unrelated}");
    }

    #[test]
    fn local_tempo_path_still_follows_a_real_four_to_three_ratio_change() {
        let mut novelty = vec![0.0_f32; 2_400];
        for frame in (0..1_200).step_by(50) {
            novelty[frame] = 1.0;
        }
        for beat in 0..32 {
            let frame = 1_200 + (beat as f32 * 37.5).round() as usize;
            if let Some(strength) = novelty.get_mut(frame) {
                *strength = 1.0;
            }
        }
        let path = estimate_local_tempo_path(&novelty, &[], 100.0, 60.0, 200.0, 120.0, 1.25);
        assert!(
            path.bpm_by_frame[1_900] > path.bpm_by_frame[500] + 20.0,
            "early={}, late={}",
            path.bpm_by_frame[500],
            path.bpm_by_frame[1_900]
        );
    }

    #[test]
    fn tighter_phase_tracking_requires_a_steady_local_tempo_path() {
        assert!(!steady_local_tempo(&[], 124.0));
        assert!(steady_local_tempo(&[123.6, 124.0, 125.0, 123.8], 124.0));
        assert!(!steady_local_tempo(&[100.0, 110.0, 130.0, 150.0], 120.0));
    }

    #[test]
    fn tempo_map_preserves_acceleration() {
        let mut timestamps = vec![0.0];
        let mut current = 0.0;
        for index in 0..20 {
            let bpm = 100.0 + index as f64 * 2.0;
            current += 60.0 / bpm;
            timestamps.push(current);
        }
        let frames = (0..timestamps.len()).collect::<Vec<_>>();
        let novelty = vec![1.0; timestamps.len()];
        let map = build_tempo_map(&frames, &timestamps, &novelty);
        assert_eq!(map.len(), frames.len());
        assert!(map.last().unwrap().bpm > map.first().unwrap().bpm + 20.0);
    }

    #[test]
    fn stable_tempo_map_leaves_the_tempo_to_the_global_candidate() {
        let tempo_map = (0..16)
            .map(|index| TempoPoint {
                timestamp_seconds: index as f64 * 0.5,
                bpm: 120.0 + (index % 3) as f32 - 1.0,
                confidence: 0.8,
            })
            .collect::<Vec<_>>();

        assert_eq!(drifting_tempo_median(&tempo_map), None);
    }

    #[test]
    fn drifting_tempo_summary_uses_robust_trajectory_median() {
        let mut tempo_map = (0..21)
            .map(|index| TempoPoint {
                timestamp_seconds: index as f64 * 0.5,
                bpm: 80.0 + index as f32 * 2.0,
                confidence: 0.8,
            })
            .collect::<Vec<_>>();
        tempo_map.push(TempoPoint {
            timestamp_seconds: 11.0,
            bpm: 220.0,
            confidence: 0.1,
        });

        let summary = drifting_tempo_median(&tempo_map).expect("drifting tempo map");
        assert!(summary > 96.0 && summary < 105.0, "summary={summary}");
    }
}
