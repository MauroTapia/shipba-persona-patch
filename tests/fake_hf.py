"""Tiny random Qwen3.5-architecture checkpoint in the HF multimodal key layout (like Qwen3.8-27B)."""

from __future__ import annotations

import json
from pathlib import Path


def tiny_qwen35_config():
    from transformers import Qwen3_5TextConfig

    return Qwen3_5TextConfig(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, linear_conv_kernel_dim=4, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, max_position_embeddings=512,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25, "mrope_section": [2, 1, 1]},
        eos_token_id=2, tie_word_embeddings=False,
    )


def make_fake_qwen35_repo(root: str | Path, n_shards: int = 3, seed: int = 1234) -> Path:
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen3_5ForCausalLM

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    cfg = tiny_qwen35_config()
    m = Qwen3_5ForCausalLM(cfg).float()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n and p.dim() == 1:
                p.add_(torch.randn_like(p) * 0.1)
    sd = {}
    for k, v in m.state_dict().items():
        nk = k.replace("model.", "model.language_model.", 1) if k.startswith("model.") else k
        sd[nk] = v.contiguous().clone()
    sd["model.visual.dummy.weight"] = torch.zeros(3)
    sd["mtp.dummy.weight"] = torch.zeros(3)
    keys = sorted(sd)
    wm, total = {}, 0
    for i in range(n_shards):
        part = {k: sd[k] for k in keys[i::n_shards]}
        fn = f"model-{i + 1:05d}-of-{n_shards:05d}.safetensors"
        save_file(part, str(root / fn), metadata={"format": "pt"})
        wm.update({k: fn for k in part})
        total += sum(v.numel() * v.element_size() for v in part.values())
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": wm}))
    tc = cfg.to_dict()
    tc["model_type"] = "qwen3_5_text"
    (root / "config.json").write_text(json.dumps(
        {"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": tc, "tie_word_embeddings": False}, indent=1))
    return root
