//! Beat tracking along the tempo path, phase stabilization and downbeat phase.

use crate::track::onset::OnsetFeatures;
use crate::track::tempo::{build_tempo_map_with_path, estimate_local_tempo_path, TempoPath};
use crate::track::{TempoPoint, TrackRhythmConfig};

pub(super) struct BeatTrajectory {
    pub(super) tempo_path: TempoPath,
    pub(super) beat_frames: Vec<usize>,
    pub(super) tempo_map: Vec<TempoPoint>,
}

pub(super) fn infer_beat_trajectory(
    features: &OnsetFeatures,
    tracking_novelty: &[f32],
    frame_rate: f32,
    config: TrackRhythmConfig,
    anchor_bpm: f32,
) -> BeatTrajectory {
    let tempo_path = estimate_local_tempo_path(
        &features.novelty,
        &features.low_novelty,
        frame_rate,
        config.min_bpm,
        config.max_bpm,
        anchor_bpm,
        config.beat_tightness,
    );
    let supported_novelty = adjacent_pulse_support(
        tracking_novelty,
        frame_rate,
        &tempo_path.bpm_by_frame,
        anchor_bpm,
    );
    let raw_beat_frames = track_beat_frames_with_tempo_path(
        &supported_novelty,
        frame_rate,
        &tempo_path.bpm_by_frame,
        anchor_bpm,
        config.beat_tightness,
    );
    let beat_frames = stabilize_returning_phase_excursions(
        &raw_beat_frames,
        tracking_novelty,
        frame_rate,
        &tempo_path.bpm_by_frame,
        anchor_bpm,
    );
    let tempo_map = build_tempo_map_with_path(
        &beat_frames,
        &features.timestamps,
        tracking_novelty,
        &tempo_path,
    );
    BeatTrajectory {
        tempo_path,
        beat_frames,
        tempo_map,
    }
}

/// Under two 4/4 bars of onset-bearing material, beat-path evidence is too
/// thin to arbitrate between tempo hypotheses on its own...
pub(super) const SHORT_EVIDENCE_BEATS: f32 = 8.0;
/// ...so such excerpts report a tempo only when the selected candidate beats
/// the runner-up by this relative score margin.
pub(super) const SHORT_EVIDENCE_MIN_MARGIN: f32 = 0.03;
/// Normalized novelty above which a frame counts as rhythmic activity.
const ACTIVE_NOVELTY_THRESHOLD: f32 = 0.1;

/// Number of beats at `bpm` between the first and last salient onset.
/// Leading and trailing silence or reverb tails carry no tempo evidence.
pub(super) fn tempo_evidence_beats(novelty: &[f32], frame_rate: f32, bpm: f32) -> f32 {
    let active = |value: &f32| *value >= ACTIVE_NOVELTY_THRESHOLD;
    let (Some(first), Some(last)) = (
        novelty.iter().position(active),
        novelty.iter().rposition(active),
    ) else {
        return 0.0;
    };
    (last - first) as f32 / frame_rate * bpm / 60.0
}

pub(super) fn beat_path_support(path: &[usize], novelty: &[f32], frame_rate: f32, bpm: f32) -> f32 {
    if path.len() < 2 || novelty.len() < 2 || frame_rate <= 0.0 || bpm <= 0.0 {
        return 0.0;
    }
    let mean_novelty = path
        .iter()
        .filter_map(|frame| novelty.get(*frame))
        .sum::<f32>()
        / path.len() as f32;
    let coverage = (path[path.len() - 1] - path[0]) as f32 / (novelty.len() - 1) as f32;
    let gaps = path
        .windows(2)
        .map(|pair| (pair[1] - pair[0]) as f32)
        .collect::<Vec<_>>();
    let period = frame_rate * 60.0 / bpm;
    let onset_recall = beat_path_onset_recall(path, novelty, period);
    let onset_alignment = if mean_novelty + onset_recall > f32::EPSILON {
        2.0 * mean_novelty * onset_recall / (mean_novelty + onset_recall)
    } else {
        0.0
    };
    let expected = ((path[path.len() - 1] - path[0]) as f32 / period).max(1.0);
    let count_support =
        ((path.len() - 1) as f32 / expected).min(expected / (path.len() - 1) as f32);
    let smoothness = if gaps.len() < 2 {
        1.0
    } else {
        let change = gaps
            .windows(2)
            .map(|pair| (pair[1] / pair[0]).ln().abs())
            .sum::<f32>()
            / (gaps.len() - 1) as f32;
        (1.0 - change / 0.35).clamp(0.0, 1.0)
    };
    (0.55 * onset_alignment
        + 0.15 * coverage.clamp(0.0, 1.0)
        + 0.15 * smoothness
        + 0.15 * count_support.clamp(0.0, 1.0))
    .clamp(0.0, 1.0)
}

fn beat_path_onset_recall(path: &[usize], novelty: &[f32], period: f32) -> f32 {
    if path.is_empty() || novelty.is_empty() || !period.is_finite() || period <= 0.0 {
        return 0.0;
    }
    let total = novelty.iter().copied().sum::<f32>();
    if total <= f32::EPSILON {
        return 0.0;
    }
    let radius = ((period * 0.18).round() as usize).max(1);
    let mut covered = vec![false; novelty.len()];
    for frame in path {
        let start = frame.saturating_sub(radius);
        let end = frame.saturating_add(radius + 1).min(novelty.len());
        covered[start..end].fill(true);
    }
    novelty
        .iter()
        .zip(covered.iter())
        .filter_map(|(value, covered)| covered.then_some(*value))
        .sum::<f32>()
        / total
}

pub(super) fn track_beat_frames(
    novelty: &[f32],
    frame_rate: f32,
    bpm: f32,
    tightness: f32,
) -> Vec<usize> {
    track_beat_frames_with_tempo_path(novelty, frame_rate, &[], bpm, tightness)
}

fn track_beat_frames_with_tempo_path(
    novelty: &[f32],
    frame_rate: f32,
    tempo_path: &[f32],
    fallback_bpm: f32,
    tightness: f32,
) -> Vec<usize> {
    if novelty.is_empty() || frame_rate <= 0.0 || fallback_bpm <= 0.0 {
        return Vec::new();
    }
    let fallback_period = frame_rate * 60.0 / fallback_bpm;
    if !fallback_period.is_finite() || fallback_period < 1.0 {
        return Vec::new();
    }

    let slowest_bpm = tempo_path
        .iter()
        .copied()
        .filter(|value| value.is_finite() && *value > 0.0)
        .fold(fallback_bpm, f32::min)
        .max(1.0);
    let widest_period = frame_rate * 60.0 / slowest_bpm;
    let global_max_gap = (widest_period * 1.72).ceil().max(1.0) as usize;
    // Stronger phase continuity is useful for a supported, steady pulse but
    // over-constrains expressive beat placement. Tempo-candidate rescoring has
    // no local path and retains its original transition cost.
    let phase_tightness = if steady_local_tempo(tempo_path, fallback_bpm) {
        2.0 * tightness
    } else {
        tightness
    };
    let mut cumulative = vec![0.0_f32; novelty.len()];
    let mut back = vec![None; novelty.len()];

    for index in 0..novelty.len() {
        let local_bpm = tempo_path
            .get(index)
            .copied()
            .filter(|value| value.is_finite() && *value > 0.0)
            .unwrap_or(fallback_bpm);
        let period = frame_rate * 60.0 / local_bpm;
        let min_gap = (period * 0.58).floor().max(1.0) as usize;
        let max_gap = (period * 1.72)
            .ceil()
            .max(min_gap as f32)
            .min(global_max_gap as f32) as usize;
        let mut best_score = 0.0_f32;
        let mut best_previous = None;
        for gap in min_gap..=max_gap {
            if gap > index {
                break;
            }
            let previous = index - gap;
            let previous_bpm = tempo_path
                .get(previous)
                .copied()
                .filter(|value| value.is_finite() && *value > 0.0)
                .unwrap_or(local_bpm);
            let expected_period = frame_rate * 60.0 / ((local_bpm + previous_bpm) * 0.5);
            let ratio = gap as f32 / expected_period;
            let transition = -phase_tightness * ratio.ln().powi(2);
            let score = cumulative[previous] + transition;
            if best_previous.is_none() || score > best_score {
                best_score = score;
                best_previous = Some(previous);
            }
        }
        if best_score > 0.0 {
            cumulative[index] = novelty[index] + best_score;
            back[index] = best_previous;
        } else {
            cumulative[index] = novelty[index];
        }
    }

    let Some(mut endpoint) = cumulative
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index)
    else {
        return Vec::new();
    };
    if cumulative[endpoint] <= f32::EPSILON {
        return Vec::new();
    }

    let mut path = vec![endpoint];
    while let Some(previous) = back[endpoint] {
        if previous >= endpoint {
            break;
        }
        endpoint = previous;
        path.push(endpoint);
    }
    path.reverse();
    if path.len() < 2 {
        Vec::new()
    } else {
        path
    }
}

pub(super) fn steady_local_tempo(tempo_path: &[f32], anchor_bpm: f32) -> bool {
    if tempo_path.is_empty() || !anchor_bpm.is_finite() || anchor_bpm <= 0.0 {
        return false;
    }
    let nearby = tempo_path
        .iter()
        .filter(|bpm| bpm.is_finite() && (**bpm - anchor_bpm).abs() / anchor_bpm <= 0.04)
        .count();
    nearby as f32 / tempo_path.len() as f32 >= 0.95
}

/// Correct a short departure from an otherwise independently supported beat
/// phase when the steady-tempo path returns to that same phase afterward.
/// The grid is fitted robustly from the tracker's own beat positions, rather
/// than from an oracle or an assumed starting phase. Never insert an onset:
/// the replacement must have measurable novelty near the established grid.
fn stabilize_returning_phase_excursions(
    frames: &[usize],
    novelty: &[f32],
    frame_rate: f32,
    tempo_path: &[f32],
    anchor_bpm: f32,
) -> Vec<usize> {
    if frames.len() < 48 || novelty.is_empty() || !steady_local_tempo(tempo_path, anchor_bpm) {
        return frames.to_vec();
    }
    let interval = (frames[frames.len() - 1] - frames[0]) as f64 / (frames.len() - 1) as f64;
    let anchor_interval = frame_rate as f64 * 60.0 / anchor_bpm as f64;
    if !interval.is_finite()
        || interval < 1.0
        || (interval - anchor_interval).abs() / anchor_interval > 0.035
    {
        return frames.to_vec();
    }

    let mut origins = frames
        .iter()
        .enumerate()
        .map(|(index, frame)| *frame as f64 - index as f64 * interval)
        .collect::<Vec<_>>();
    origins.sort_by(f64::total_cmp);
    let origin = origins[origins.len() / 2];
    let radius = (interval * 0.18).max(1.0);
    let grid_frame = |index: usize| origin + index as f64 * interval;
    let aligned = frames
        .iter()
        .enumerate()
        .map(|(index, frame)| (*frame as f64 - grid_frame(index)).abs() <= radius)
        .collect::<Vec<_>>();
    if aligned.iter().filter(|same_phase| **same_phase).count() * 10 < frames.len() * 9 {
        return frames.to_vec();
    }

    let mut corrected = frames.to_vec();
    let mut index = 1;
    while index + 1 < frames.len() {
        if aligned[index] {
            index += 1;
            continue;
        }
        let start = index;
        while index + 1 < frames.len() && !aligned[index] {
            index += 1;
        }
        // A permanent new phase, a long breakdown, or an unbracketed edge is
        // not a justified correction from the evidence available here.
        if !aligned[start - 1] || !aligned[index] || index - start > 16 {
            continue;
        }
        for beat in start..index {
            let target = grid_frame(beat);
            let first = (target - radius).ceil().max(0.0) as usize;
            let end = ((target + radius).floor() as usize + 1).min(novelty.len());
            if first >= end {
                continue;
            }
            let (best_offset, strength) = novelty[first..end]
                .iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| left.total_cmp(right))
                .expect("non-empty candidate window");
            if *strength >= 0.02
                && *strength >= 0.20 * novelty.get(frames[beat]).copied().unwrap_or(0.0)
            {
                corrected[beat] = first + best_offset;
            }
        }
    }
    corrected
}

// An isolated strong anticipation must not earn the same beat reward as an
// onset supported by neighboring pulses at the selected local tempo. This
// scores onset evidence; the tempo trajectory still owns the expected period.
fn adjacent_pulse_support(
    novelty: &[f32],
    frame_rate: f32,
    tempo_path: &[f32],
    fallback_bpm: f32,
) -> Vec<f32> {
    novelty
        .iter()
        .enumerate()
        .map(|(index, strength)| {
            let bpm = tempo_path
                .get(index)
                .copied()
                .filter(|value| value.is_finite() && *value > 0.0)
                .unwrap_or(fallback_bpm);
            let period = frame_rate * 60.0 / bpm;
            let gap = period.round() as isize;
            // Same onset-alignment tolerance used by beat-path recall.
            let radius = (period * 0.18).round().max(1.0) as isize;
            let mut support = 0.0_f32;
            let mut neighbors = 0;
            for center in [index as isize - gap, index as isize + gap] {
                let start = (center - radius).max(0) as usize;
                let end = (center + radius + 1).max(0).min(novelty.len() as isize) as usize;
                if start < end {
                    support += novelty[start..end].iter().copied().fold(0.0_f32, f32::max);
                    neighbors += 1;
                }
            }
            if neighbors > 0 {
                strength * support / neighbors as f32
            } else {
                0.0
            }
        })
        .collect()
}

pub(super) fn infer_downbeat_phase(
    beat_frames: &[usize],
    novelty: &[f32],
    low_energy: &[f32],
    beats_per_bar: usize,
) -> (usize, f32) {
    if beats_per_bar == 0 || beat_frames.is_empty() {
        return (0, 0.0);
    }
    let mut sums = vec![0.0_f32; beats_per_bar];
    let mut counts = vec![0_usize; beats_per_bar];
    for (beat_index, frame) in beat_frames.iter().enumerate() {
        let novelty_strength = novelty.get(*frame).copied().unwrap_or(0.0);
        let low = low_energy.get(*frame).copied().unwrap_or(0.0);
        let accent = 0.65 * novelty_strength + 0.35 * low;
        let phase = beat_index % beats_per_bar;
        sums[phase] += accent;
        counts[phase] += 1;
    }
    let mut scores = sums
        .iter()
        .zip(counts.iter())
        .enumerate()
        .map(|(phase, (sum, count))| {
            let score = if *count == 0 {
                0.0
            } else {
                *sum / *count as f32
            };
            (phase, score)
        })
        .collect::<Vec<_>>();
    scores.sort_by(|left, right| right.1.total_cmp(&left.1));
    let best = scores.first().copied().unwrap_or((0, 0.0));
    let second = scores.get(1).copied().unwrap_or((0, 0.0));
    let confidence = if best.1 <= f32::EPSILON || beat_frames.len() < beats_per_bar * 2 {
        0.0
    } else {
        ((best.1 - second.1).max(0.0) / best.1).clamp(0.0, 1.0)
    };
    (best.0, confidence)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::test_support::pulse_envelope;

    #[test]
    fn beat_path_support_penalizes_missing_salient_onsets() {
        let mut novelty = vec![0.0_f32; 50 * 24 + 1];
        for beat in 0..24 {
            novelty[beat * 50] = if beat % 2 == 0 { 0.65 } else { 1.0 };
        }
        for frame in (25..novelty.len()).step_by(50) {
            novelty[frame] = 0.15;
        }

        let half_time = track_beat_frames(&novelty, 100.0, 60.0, 1.25);
        let authored = track_beat_frames(&novelty, 100.0, 120.0, 1.25);
        let double_time = track_beat_frames(&novelty, 100.0, 240.0, 1.25);
        let half_support = beat_path_support(&half_time, &novelty, 100.0, 60.0);
        let authored_support = beat_path_support(&authored, &novelty, 100.0, 120.0);
        let double_support = beat_path_support(&double_time, &novelty, 100.0, 240.0);

        assert!(
            authored_support > half_support,
            "authored={authored_support}, half={half_support}"
        );
        assert!(
            authored_support > double_support,
            "authored={authored_support}, double={double_support}"
        );
    }

    #[test]
    fn isolated_anticipation_does_not_displace_a_supported_beat() {
        // Independent authored grid: nine pulses at 120 BPM, 100 frames/s.
        let expected = (0..=400).step_by(50).collect::<Vec<_>>();
        for extra_frame in [238, 262] {
            let mut novelty = vec![0.0; 401];
            for frame in &expected {
                novelty[*frame] = 0.5;
            }
            novelty[extra_frame] = 1.0;
            // Isolate beat placement from both onset extraction and tempo
            // inference: the old DP displaces frame 250 onto the extra pulse.
            let supported = adjacent_pulse_support(&novelty, 100.0, &[], 120.0);
            let beats = track_beat_frames(&supported, 100.0, 120.0, 1.25);
            assert_eq!(beats, expected, "extra frame={extra_frame}");
        }
    }

    #[test]
    fn sustained_anticipation_does_not_rephase_a_steady_kick_grid() {
        // Independent 120-BPM quarter notes over 160 beats, with a 12-beat
        // run of louder anticipations 110 ms before the authored quarter note.
        // Both phases have adjacent-pulse support during that run; only the
        // quarter-note phase is supported by the entire recording.
        let expected = (0..160).map(|index| index * 50).collect::<Vec<_>>();
        let mut novelty = vec![0.0_f32; 160 * 50];
        for frame in &expected {
            novelty[*frame] = 0.45;
        }
        for beat in 80..92 {
            novelty[expected[beat] - 11] = 1.0;
        }
        let tempo_path = vec![120.0_f32; novelty.len()];
        let supported = adjacent_pulse_support(&novelty, 100.0, &tempo_path, 120.0);
        let raw = track_beat_frames_with_tempo_path(&supported, 100.0, &tempo_path, 120.0, 1.25);
        let actual =
            stabilize_returning_phase_excursions(&raw, &novelty, 100.0, &tempo_path, 120.0);
        assert_eq!(
            actual, expected,
            "steady grid displaced by a sustained accent"
        );
    }

    #[test]
    fn returning_phase_excursion_without_grid_onsets_is_preserved() {
        let mut frames = (0..160).map(|index| index * 50).collect::<Vec<_>>();
        for frame in &mut frames[80..92] {
            *frame -= 11;
        }
        let mut novelty = vec![0.0_f32; 160 * 50];
        for frame in &frames {
            novelty[*frame] = 0.45;
        }
        let tempo_path = vec![120.0_f32; novelty.len()];
        assert_eq!(
            stabilize_returning_phase_excursions(&frames, &novelty, 100.0, &tempo_path, 120.0),
            frames,
            "do not invent a kick on a grid with no supporting onset"
        );
    }

    #[test]
    fn dynamic_programming_tracks_regular_beats() {
        let novelty = pulse_envelope(40, 16);
        let beats = track_beat_frames(&novelty, 80.0, 120.0, 1.25);
        assert!(beats.len() >= 14);
        assert!(beats.windows(2).all(|pair| {
            let gap = pair[1] - pair[0];
            (23..=69).contains(&gap)
        }));
    }

    #[test]
    fn variable_tempo_tracker_uses_local_periods() {
        let mut novelty = vec![0.0_f32; 2_000];
        for frame in (0..1_000).step_by(60) {
            novelty[frame] = 1.0;
        }
        for frame in (1_000..2_000).step_by(40) {
            novelty[frame] = 1.0;
        }
        let mut tempo_path = vec![100.0_f32; novelty.len()];
        tempo_path[1_000..].fill(150.0);
        let beats = track_beat_frames_with_tempo_path(&novelty, 100.0, &tempo_path, 120.0, 1.25);
        let early_gaps = beats
            .windows(2)
            .filter(|pair| pair[1] < 1_000)
            .map(|pair| pair[1] - pair[0])
            .collect::<Vec<_>>();
        let late_gaps = beats
            .windows(2)
            .filter(|pair| pair[0] >= 1_000)
            .map(|pair| pair[1] - pair[0])
            .collect::<Vec<_>>();
        assert!(!early_gaps.is_empty() && !late_gaps.is_empty());
        let early = early_gaps.iter().sum::<usize>() as f32 / early_gaps.len() as f32;
        let late = late_gaps.iter().sum::<usize>() as f32 / late_gaps.len() as f32;
        assert!(late < early - 10.0, "early={early}, late={late}");
    }

    #[test]
    fn downbeat_phase_finds_four_beat_accent() {
        let novelty = pulse_envelope(20, 16);
        let beats = (0..16).map(|beat| beat * 20).collect::<Vec<_>>();
        let mut low = vec![0.1; novelty.len()];
        for beat in (0..16).step_by(4) {
            low[beat * 20] = 1.0;
        }
        let (phase, confidence) = infer_downbeat_phase(&beats, &novelty, &low, 4);
        assert_eq!(phase, 0);
        assert!(confidence > 0.0);
    }
}
