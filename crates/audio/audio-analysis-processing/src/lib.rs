#![doc = include_str!("../README.md")]

pub mod contracts;
mod effects;
mod energy;
mod filters;
mod loudness;
mod offline;
pub mod operations;
mod source;
pub mod surface;
#[cfg(test)]
mod test_support;
mod transform;

pub use effects::*;
pub use energy::{audio_buffer_rms, AudioEnergyAnalyzer};
pub use filters::{
    BiquadFilter, BiquadSpec, DcBlock, Gain, HardClip, Mono, NoiseGate, NoiseGateSpec,
};
pub use loudness::{analyze_loudness, LoudnessOptions, LoudnessReport};
/// Re-exports the biquad kind API.
pub use math_signal_core::BiquadDesign as BiquadKind;
pub use offline::*;
pub use source::{collect_audio_frames, process_audio_source, ProcessedAudioSource};
pub use transform::{AudioProcessor, AudioTransform};
