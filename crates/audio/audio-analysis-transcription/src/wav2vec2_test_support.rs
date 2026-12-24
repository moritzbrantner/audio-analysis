//! Fixtures shared by the unit tests.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{Device, Tensor};
use media_core::TranscriptSegmentContract;

use crate::AlignmentRequest;

pub(crate) fn write_valid_bundle(root: &Path, nested: bool) {
    let file_root = if nested {
        std::fs::create_dir(root.join("files")).unwrap();
        root.join("files")
    } else {
        root.to_path_buf()
    };
    std::fs::write(
        file_root.join("config.json"),
        serde_json::json!({
            "model_type": "wav2vec2",
            "architectures": ["Wav2Vec2ForCTC"],
            "vocab_size": 10,
            "word_delimiter_token": "|",
            "hidden_size": 1,
            "num_hidden_layers": 0,
            "num_attention_heads": 1,
            "intermediate_size": 1,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-5,
            "feat_extract_activation": "gelu",
            "conv_dim": [1],
            "conv_stride": [1],
            "conv_kernel": [1],
            "conv_bias": false,
            "num_conv_pos_embeddings": 0,
            "num_conv_pos_embedding_groups": 1
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(file_root.join("tokenizer.json"), minimal_tokenizer()).unwrap();
    std::fs::write(file_root.join("preprocessor_config.json"), "{}").unwrap();
    std::fs::write(file_root.join("model.safetensors"), "").unwrap();
}

pub(crate) fn minimal_tokenizer() -> String {
    serde_json::json!({
        "version": "1.0",
        "word_delimiter_token": "|",
        "model": {
            "type": "WordLevel",
            "vocab": {
                "[PAD]": 0,
                "H": 1,
                "E": 2,
                "L": 3,
                "O": 4,
                "|": 5,
                "W": 6,
                "R": 7,
                "D": 8,
                "<unk>": 9
            },
            "unk_token": "<unk>"
        }
    })
    .to_string()
}

pub(crate) fn write_tiny_bundle(root: &Path) {
    write_valid_bundle(root, false);
    std::fs::write(
        root.join("preprocessor_config.json"),
        serde_json::json!({
            "sampling_rate": 16000,
            "do_normalize": false,
            "return_attention_mask": false
        })
        .to_string(),
    )
    .unwrap();
    let tensors = tiny_model_tensors();
    candle_core::safetensors::save(&tensors, root.join("model.safetensors")).unwrap();
}

pub(crate) fn tiny_model_tensors() -> HashMap<String, Tensor> {
    let device = Device::Cpu;
    let mut tensors = HashMap::new();
    tensors.insert(
        "wav2vec2.feature_extractor.conv_layers.0.conv.weight".to_string(),
        Tensor::new(&[1.0f32], &device)
            .unwrap()
            .reshape((1, 1, 1))
            .unwrap(),
    );
    tensors.insert(
        "wav2vec2.feature_projection.layer_norm.weight".to_string(),
        Tensor::new(&[1.0f32], &device).unwrap(),
    );
    tensors.insert(
        "wav2vec2.feature_projection.layer_norm.bias".to_string(),
        Tensor::new(&[0.0f32], &device).unwrap(),
    );
    tensors.insert(
        "wav2vec2.feature_projection.projection.weight".to_string(),
        Tensor::new(&[1.0f32], &device)
            .unwrap()
            .reshape((1, 1))
            .unwrap(),
    );
    tensors.insert(
        "wav2vec2.feature_projection.projection.bias".to_string(),
        Tensor::new(&[0.0f32], &device).unwrap(),
    );
    tensors.insert(
        "lm_head.weight".to_string(),
        Tensor::new(&[0.0f32; 10], &device)
            .unwrap()
            .reshape((10, 1))
            .unwrap(),
    );
    tensors.insert(
        "lm_head.bias".to_string(),
        Tensor::new(&[0.0f32; 10], &device).unwrap(),
    );
    tensors
}

pub(crate) fn write_pos_conv_config(root: &Path) {
    std::fs::write(
        root.join("config.json"),
        serde_json::json!({
            "model_type": "wav2vec2",
            "architectures": ["Wav2Vec2ForCTC"],
            "vocab_size": 10,
            "word_delimiter_token": "|",
            "hidden_size": 1,
            "num_hidden_layers": 0,
            "num_attention_heads": 1,
            "intermediate_size": 1,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-5,
            "feat_extract_activation": "gelu",
            "conv_dim": [1],
            "conv_stride": [1],
            "conv_kernel": [1],
            "num_conv_pos_embeddings": 2,
            "num_conv_pos_embedding_groups": 1
        })
        .to_string(),
    )
    .unwrap();
}

pub(crate) fn write_tiny_weight_norm_bundle(
    root: &Path,
    parametrization_layout: bool,
    bad_g: bool,
) {
    write_tiny_bundle(root);
    write_pos_conv_config(root);
    let device = Device::Cpu;
    let mut tensors = tiny_model_tensors();
    let (g_name, v_name) = if parametrization_layout {
        (
            "wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original0",
            "wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original1",
        )
    } else {
        (
            "wav2vec2.encoder.pos_conv_embed.conv.weight_g",
            "wav2vec2.encoder.pos_conv_embed.conv.weight_v",
        )
    };
    let weight_g = if bad_g {
        Tensor::new(&[1.0f32, 2.0, 3.0], &device).unwrap()
    } else {
        Tensor::new(&[10.0f32], &device)
            .unwrap()
            .reshape((1, 1, 1))
            .unwrap()
    };
    tensors.insert(g_name.to_string(), weight_g);
    tensors.insert(
        v_name.to_string(),
        Tensor::new(&[3.0f32, 4.0], &device)
            .unwrap()
            .reshape((1, 1, 2))
            .unwrap(),
    );
    candle_core::safetensors::save(&tensors, root.join("model.safetensors")).unwrap();
}

pub(crate) fn alignment_request(text: &str) -> AlignmentRequest {
    let segment = TranscriptSegmentContract::new(7, text)
        .with_time_range(Some(0.0), Some(1.0))
        .unwrap();
    let transcript =
        crate::transcription_from_segments(None, Some("en".to_string()), vec![segment]).unwrap();
    AlignmentRequest {
        audio: crate::LoadedAudio {
            samples: vec![0.0; 16_000],
            sample_rate: 16_000,
            channels: 1,
            source: None,
        },
        transcript,
        language: Some("en".to_string()),
        model_id: "facebook/wav2vec2-base-960h".to_string(),
    }
}
