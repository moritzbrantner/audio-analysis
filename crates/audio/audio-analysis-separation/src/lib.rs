#![doc = include_str!("../README.md")]

mod demucs;
mod stem;
pub mod surface;
mod task;

pub use demucs::{
    is_demucs_available, is_demucs_command_available, DemucsModel, HtdemucsOptions,
    HtdemucsSeparator, SeparatedStem, SeparationCommand, SeparationExecution,
    SeparationOutputFormat, SeparationResult, SeparationRunMode,
};
pub use stem::{Stem, StemLayout};
pub use task::{
    separate_sources, SeparatedStemPrediction, SourceSeparationBackend, SourceSeparationRequest,
    SourceSeparationResponse,
};
#[cfg(feature = "jobs")]
pub use task::{spawn_source_separation_job, SourceSeparationJobHandle};
