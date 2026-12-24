#![doc = include_str!("../README.md")]

pub mod capture;
mod clip;
mod features;
mod format;
mod framing;
mod levels;
mod samples;
pub mod spectral;
pub mod surface;
#[cfg(test)]
mod test_support;
mod timing;
mod waveform_batch;

pub use capture::{capture_metrics, CaptureMetrics, CaptureMetricsConfig, CaptureMetricsMeter};
pub use clip::{AudioClip, ConcatPolicy, FadeCurve, MixPolicy};
pub use features::{
    summarize_feature_series, windowed_level_series, AudioFeaturePoint, AudioFeatureSeries,
    AudioFeatureSummary,
};
pub use format::AudioFormatSpec;
pub use framing::{
    AudioFrames, AudioWindow, FrameSpec, StreamingFrameBuffer, StreamingFrameConfig,
};
pub use levels::{mean_absolute, peak, rms, zero_crossing_rate};
/// Re-exports the math signal core API.
pub use math_signal_core::{
    BiquadCoefficients, BiquadDesign, FirKernel1d, FrameStride, InterpolationMode, ResampleRatio,
    ResampleSpec, SampleRate, WindowFunction, WindowSpec,
};
pub use samples::{
    interleaved_to_mono, mono_samples, mono_samples_with_mix, normalized_samples, zero_pad_to,
    ChannelMix, MonoSamples,
};
pub use timing::{
    sample_to_timestamp, samples_to_seconds, seconds_to_samples, timestamp_to_sample,
};
pub use waveform_batch::{AudioWaveformBatchView, OwnedAudioWaveformBatch};
