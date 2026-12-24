//! Scalar level measures of a sample slice.

/// Returns rms.
pub fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    // A running f32 sum stops registering samples after a few minutes of audio.
    let square_sum = samples
        .iter()
        .map(|&sample| f64::from(sample) * f64::from(sample))
        .sum::<f64>();
    (square_sum / samples.len() as f64).sqrt() as f32
}

/// Returns peak.
pub fn peak(samples: &[f32]) -> f32 {
    samples
        .iter()
        .map(|sample| sample.abs())
        .fold(0.0_f32, f32::max)
}

/// Returns mean absolute.
pub fn mean_absolute(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum = samples
        .iter()
        .map(|sample| f64::from(sample.abs()))
        .sum::<f64>();
    (sum / samples.len() as f64) as f32
}

/// Returns zero crossing rate for adjacent sample pairs.
pub fn zero_crossing_rate(samples: &[f32]) -> f32 {
    if samples.len() < 2 {
        return 0.0;
    }
    let crossings = samples
        .windows(2)
        .filter(|pair| pair[0].is_sign_positive() != pair[1].is_sign_positive())
        .filter(|pair| pair[0] != 0.0 && pair[1] != 0.0)
        .count();
    crossings as f32 / (samples.len() - 1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::assert_approx_eq;

    #[test]
    fn scalar_level_helpers_are_empty_safe() {
        assert_approx_eq(rms(&[1.0, -1.0]), 1.0, 1.0e-6);
        assert_eq!(peak(&[]), 0.0);
        assert_eq!(mean_absolute(&[]), 0.0);
    }

    #[test]
    fn levels_stay_accurate_for_long_audio() {
        // Six minutes at 48 kHz.
        let samples = vec![0.1; 6 * 60 * 48_000];
        assert_approx_eq(rms(&samples), 0.1, 1.0e-6);
        assert_approx_eq(mean_absolute(&samples), 0.1, 1.0e-6);
    }
}
