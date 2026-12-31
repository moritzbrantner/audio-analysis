"""Writes tiny random Wav2Vec2 CTC models and the log probabilities Hugging Face computes for them.

uv run --no-project --with torch --with transformers python generate.py
"""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

SAMPLES = [((i * 37) % 101) / 101 - 0.5 for i in range(200)]

for name, stable, norm in [("post_norm", False, "group"), ("pre_norm", True, "layer")]:
    torch.manual_seed(7)
    config = Wav2Vec2Config(
        vocab_size=6,
        hidden_size=8,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=12,
        conv_dim=(4, 4),
        conv_kernel=(10, 3),
        conv_stride=(5, 2),
        conv_bias=stable,
        num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2,
        do_stable_layer_norm=stable,
        feat_extract_norm=norm,
        architectures=["Wav2Vec2ForCTC"],
    )
    model = Wav2Vec2ForCTC(config).eval()
    with torch.no_grad():
        # The usual initialization is so small that a wrong architecture barely changes the output.
        for parameter in model.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.5)
        logits = model(torch.tensor([SAMPLES])).logits
    root = Path(__file__).parent / name
    root.mkdir(exist_ok=True)
    save_file(
        {key: value.clone().contiguous() for key, value in model.state_dict().items()},
        root / "model.safetensors",
    )
    (root / "config.json").write_text(json.dumps(config.to_dict(), indent=2, sort_keys=True) + "\n")
    log_probs = torch.log_softmax(logits, -1)[0].tolist()
    rows = [[round(value, 5) for value in row] for row in log_probs]
    (root / "log_probs.json").write_text(json.dumps(rows) + "\n")
