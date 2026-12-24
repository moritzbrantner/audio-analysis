//! Fixtures shared by the unit tests.

use media_core::Result;

use crate::silero_vad::SILERO_SAMPLE_RATE;
use crate::{LoadedAudio, VadOptions, VadResponse, VoiceActivityDetector};

pub(crate) struct VadRequest {
    pub(crate) audio: LoadedAudio,
    pub(crate) options: VadOptions,
}

pub(crate) trait DetectRequest {
    fn detect_request(&mut self, request: VadRequest) -> Result<VadResponse>;
}

impl<T: VoiceActivityDetector> DetectRequest for T {
    fn detect_request(&mut self, request: VadRequest) -> Result<VadResponse> {
        self.detect_speech(&request.audio.speaker_audio()?, &request.options)
    }
}

pub(crate) fn vad_request(duration_seconds: f64) -> VadRequest {
    let samples = (duration_seconds * SILERO_SAMPLE_RATE as f64).ceil() as usize;
    VadRequest {
        audio: LoadedAudio {
            samples: vec![0.0; samples],
            sample_rate: SILERO_SAMPLE_RATE,
            channels: 1,
            source: Some("mock.wav".to_string()),
        },
        options: VadOptions {
            max_chunk_seconds: Some(30.0),
            ..VadOptions::default()
        },
    }
}
