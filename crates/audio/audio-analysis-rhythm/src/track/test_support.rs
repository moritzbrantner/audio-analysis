//! Fixtures shared by the unit tests.

pub(crate) fn pulse_envelope(period: usize, beat_count: usize) -> Vec<f32> {
    let mut values = vec![0.0; period * beat_count + 1];
    for beat in 0..beat_count {
        values[beat * period] = if beat % 4 == 0 { 1.0 } else { 0.7 };
    }
    values
}
