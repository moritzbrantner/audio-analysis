//! Fixtures shared by the unit tests.

use audio_contracts::{Timebase, Timestamp};

pub(crate) fn assert_approx_eq(actual: f32, expected: f32, tolerance: f32) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {actual} to be within {tolerance} of {expected}"
    );
}

pub(crate) fn ts() -> Timestamp {
    Timestamp::new(0, Timebase::new(1, 48_000))
}
