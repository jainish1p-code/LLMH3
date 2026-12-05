"""Count parameters and estimate inference cache from two public Qwen configs."""

import json
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText


def component(name: str) -> str:
    parts = name.split(".")
    if "visual" in parts:
        return "vision_encoder"
    for segment, label in (
        ("embed_tokens", "token_embedding"), ("lm_head", "untied_output_head"),
        ("linear_attn", "linear_attention"), ("self_attn", "full_attention"),
        ("mlp", "feedforward"), ("mtp", "multi_token_prediction"),
    ):
        if segment in parts:
            return label
    return "normalization_and_other"


def measure(repo: str, hybrid: bool) -> dict:
    cfg = AutoConfig.from_pretrained(repo)
    text = cfg.get_text_config()
    factory = AutoModelForImageTextToText if hybrid else AutoModelForCausalLM
    with torch.device("meta"):
        model = factory.from_config(cfg)
        model.tie_weights()
    counts = Counter()
    for name, param in model.named_parameters():
        counts[component(name)] += param.numel()
    types = getattr(text, "layer_types", ["full_attention"] * text.num_hidden_layers)
    full_layers = types.count("full_attention")
    width = text.head_dim
    kv_bytes_per_token = full_layers * 2 * text.num_key_value_heads * width * 2
    result = {
        "model": repo, "revision": getattr(cfg, "_commit_hash", None),
        "parameters_by_component": dict(counts), "parameters_total": sum(counts.values()),
        "full_attention_layers": full_layers, "linear_attention_layers": types.count("linear_attention"),
        "declared_context_tokens": text.max_position_embeddings,
        "bf16_kv_bytes_per_token": kv_bytes_per_token,
        "bf16_kv_bytes": {n: kv_bytes_per_token * n for n in (32768, 262144)},
    }
    if hybrid:
        key_width = text.linear_num_key_heads * text.linear_key_head_dim
        value_width = text.linear_num_value_heads * text.linear_value_head_dim
        result["linear_state_elements"] = result["linear_attention_layers"] * (
            text.linear_num_value_heads * text.linear_key_head_dim * text.linear_value_head_dim
            + (2 * key_width + value_width) * text.linear_conv_kernel_dim
        )
    return result


def main():
    out = Path("outputs/hw3/architecture")
    out.mkdir(parents=True, exist_ok=True)
    results = [measure("Qwen/Qwen3.5-2B", True), measure("Qwen/Qwen3-1.7B", False)]
    (out / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
