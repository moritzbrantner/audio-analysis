//! Fixtures shared by the unit tests.

use audio_contracts::{AudioBuffer, OwnedAudioFrame, Timebase, Timestamp};

pub(crate) fn frame(samples: Vec<f32>, channels: u16) -> OwnedAudioFrame {
    OwnedAudioFrame::new(
        Timestamp::new(0, Timebase::new(1, 48_000)),
        48_000,
        channels,
        AudioBuffer::F32(samples),
    )
    .unwrap()
}

pub(crate) fn samples(frame: &OwnedAudioFrame) -> &[f32] {
    match &frame.data {
        AudioBuffer::F32(samples) => samples,
        _ => panic!("expected f32 samples"),
    }
}

pub(crate) fn sine(freq_hz: f32, sample_rate: u32, len: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let t = index as f32 / sample_rate as f32;
            (2.0 * std::f32::consts::PI * freq_hz * t).sin()
        })
        .collect()
}
