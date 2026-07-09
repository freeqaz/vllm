#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build a tiny gemma4_unified_text checkpoint for the global-head-dim repro.

Produces ``~/gemma4_tiny_text`` (config default): a random-weight,
6-layer clone of the real extracted text-only Gemma-4-12B base
(``~/gemma4_12b_text``, arch ``Gemma4UnifiedForCausalLM`` /
model_type ``gemma4_unified_text``) that keeps the checkpoint's per-layer
shape *contract* — heterogeneous head_dim (256 sliding / 512 global),
k_eq_v duplication on the global layer, tied embeddings, no lm_head — but
shrinks every dimension so the tiny model fits comfortably on a single
GPU (or even CPU) for a fast crash/parity repro.

Layer-shape contract (verified against the real checkpoint's safetensors
header, see ``W_VLLMFIX_repro.md``):

  sliding layer (layer_types[i] == "sliding_attention"):
    q_proj  [num_attention_heads * head_dim, hidden_size]
    k_proj  [num_key_value_heads * head_dim, hidden_size]
    v_proj  [num_key_value_heads * head_dim, hidden_size]
    o_proj  [hidden_size, num_attention_heads * head_dim]
    q_norm, k_norm  [head_dim]

  full/global layer (layer_types[i] == "full_attention"):
    q_proj  [num_attention_heads * global_head_dim, hidden_size]
    k_proj  [num_global_key_value_heads * global_head_dim, hidden_size]
    v_proj  ABSENT (attention_k_eq_v=true duplicates k -> v at load time)
    o_proj  [hidden_size, num_attention_heads * global_head_dim]
    q_norm, k_norm  [global_head_dim]

  every layer additionally has:
    input_layernorm, post_attention_layernorm,
    pre_feedforward_layernorm, post_feedforward_layernorm  [hidden_size]
    layer_scalar  [1]
    mlp.gate_proj, mlp.up_proj  [intermediate_size, hidden_size]
    mlp.down_proj               [hidden_size, intermediate_size]

  model.embed_tokens.weight [vocab_size, hidden_size]
  model.norm.weight         [hidden_size]
  NO lm_head (tie_word_embeddings=true)
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

REAL_CHECKPOINT_DIR = Path.home() / "gemma4_12b_text"
DEFAULT_OUT_DIR = Path.home() / "gemma4_tiny_text"

# Tiny-model dimensions (per T1 spec). These deliberately keep the
# heterogeneous head_dim / global_head_dim split and the k_eq_v global
# layer, which is the whole point of the repro.
TINY_NUM_HIDDEN_LAYERS = 6
TINY_HIDDEN_SIZE = 256
TINY_INTERMEDIATE_SIZE = 512
TINY_NUM_ATTENTION_HEADS = 4
TINY_NUM_KEY_VALUE_HEADS = 2
TINY_NUM_GLOBAL_KEY_VALUE_HEADS = 1
TINY_HEAD_DIM = 256
TINY_GLOBAL_HEAD_DIM = 512
TINY_MAX_POSITION_EMBEDDINGS = 8192

# layer_types: keep the real checkpoint's 6-periodic pattern (5 sliding,
# then 1 full) so a single 6-layer tiny model exercises exactly one of
# each layer kind.
TINY_LAYER_TYPES = ["sliding_attention"] * 5 + ["full_attention"]

WEIGHT_STD = 0.02


def build_tiny_config(real_config: dict) -> dict:
    """Clone the real config, shrinking dims but preserving every field
    that governs shape/behavior (rope_parameters, k_eq_v, softcapping,
    tie_word_embeddings, model_type, architectures, ...)."""
    cfg = copy.deepcopy(real_config)
    cfg["num_hidden_layers"] = TINY_NUM_HIDDEN_LAYERS
    cfg["layer_types"] = list(TINY_LAYER_TYPES)
    cfg["hidden_size"] = TINY_HIDDEN_SIZE
    cfg["intermediate_size"] = TINY_INTERMEDIATE_SIZE
    cfg["num_attention_heads"] = TINY_NUM_ATTENTION_HEADS
    cfg["num_key_value_heads"] = TINY_NUM_KEY_VALUE_HEADS
    cfg["num_global_key_value_heads"] = TINY_NUM_GLOBAL_KEY_VALUE_HEADS
    cfg["head_dim"] = TINY_HEAD_DIM
    cfg["global_head_dim"] = TINY_GLOBAL_HEAD_DIM
    cfg["max_position_embeddings"] = TINY_MAX_POSITION_EMBEDDINGS
    cfg["attention_k_eq_v"] = True
    # Keep vocab_size / vocab_size_per_layer_input / tie_word_embeddings /
    # rope_parameters / final_logit_softcapping / model_type / architectures
    # / dtype exactly as in the real checkpoint (unchanged by deepcopy).
    assert cfg["model_type"] == "gemma4_unified_text"
    assert cfg["architectures"] == ["Gemma4UnifiedForCausalLM"]
    assert cfg["tie_word_embeddings"] is True
    return cfg


def _randn(shape, generator: torch.Generator) -> torch.Tensor:
    return (
        torch.randn(shape, generator=generator, dtype=torch.float32)
        .mul_(WEIGHT_STD)
        .to(torch.bfloat16)
    )


def build_tiny_state_dict(cfg: dict, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    hidden = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    global_kv_heads = cfg["num_global_key_value_heads"]
    head_dim = cfg["head_dim"]
    global_head_dim = cfg["global_head_dim"]
    vocab = cfg["vocab_size"]

    sd: dict[str, torch.Tensor] = {}
    sd["model.embed_tokens.weight"] = _randn((vocab, hidden), g)
    sd["model.norm.weight"] = _randn((hidden,), g)

    for i, layer_type in enumerate(cfg["layer_types"]):
        prefix = f"model.layers.{i}."
        is_global = layer_type == "full_attention"
        this_head_dim = global_head_dim if is_global else head_dim
        this_kv_heads = global_kv_heads if is_global else kv_heads

        q_out = heads * this_head_dim
        kv_out = this_kv_heads * this_head_dim

        sd[prefix + "self_attn.q_proj.weight"] = _randn((q_out, hidden), g)
        sd[prefix + "self_attn.k_proj.weight"] = _randn((kv_out, hidden), g)
        if not is_global:
            # k_eq_v: the global/full layer has no v_proj at all; k is
            # duplicated into v at load time (attention_k_eq_v=true).
            sd[prefix + "self_attn.v_proj.weight"] = _randn((kv_out, hidden), g)
        sd[prefix + "self_attn.o_proj.weight"] = _randn((hidden, q_out), g)
        sd[prefix + "self_attn.q_norm.weight"] = _randn((this_head_dim,), g)
        sd[prefix + "self_attn.k_norm.weight"] = _randn((this_head_dim,), g)

        sd[prefix + "input_layernorm.weight"] = _randn((hidden,), g)
        sd[prefix + "post_attention_layernorm.weight"] = _randn((hidden,), g)
        sd[prefix + "pre_feedforward_layernorm.weight"] = _randn((hidden,), g)
        sd[prefix + "post_feedforward_layernorm.weight"] = _randn((hidden,), g)
        sd[prefix + "layer_scalar"] = _randn((1,), g)

        sd[prefix + "mlp.gate_proj.weight"] = _randn((inter, hidden), g)
        sd[prefix + "mlp.up_proj.weight"] = _randn((inter, hidden), g)
        sd[prefix + "mlp.down_proj.weight"] = _randn((hidden, inter), g)

    # tie_word_embeddings=true -> no separate lm_head.weight tensor.
    return sd


def verify_against_real_header(real_dir: Path) -> None:
    """Sanity-check the per-layer shape contract this script assumes
    against the REAL checkpoint's safetensors header (layer 0 = sliding,
    layer 5 = the first full/global layer)."""
    import struct

    path = real_dir / "model.safetensors"
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))

    def shape(key: str) -> list[int]:
        return header[key]["shape"]

    # sliding layer 0
    assert shape("model.layers.0.self_attn.q_proj.weight") == [4096, 3840]
    assert shape("model.layers.0.self_attn.k_proj.weight") == [2048, 3840]
    assert shape("model.layers.0.self_attn.v_proj.weight") == [2048, 3840]
    assert shape("model.layers.0.self_attn.o_proj.weight") == [3840, 4096]
    assert shape("model.layers.0.self_attn.q_norm.weight") == [256]
    assert shape("model.layers.0.self_attn.k_norm.weight") == [256]
    # full/global layer 5
    assert shape("model.layers.5.self_attn.q_proj.weight") == [8192, 3840]
    assert shape("model.layers.5.self_attn.k_proj.weight") == [512, 3840]
    assert "model.layers.5.self_attn.v_proj.weight" not in header
    assert shape("model.layers.5.self_attn.o_proj.weight") == [3840, 8192]
    assert shape("model.layers.5.self_attn.q_norm.weight") == [512]
    assert shape("model.layers.5.self_attn.k_norm.weight") == [512]
    assert "lm_head.weight" not in header
    print(f"[verify] real checkpoint per-layer shape contract confirmed ({path})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--real-dir", type=Path, default=REAL_CHECKPOINT_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--skip-verify",
        action="store_true",
        help="skip checking the real checkpoint's safetensors header",
    )
    args = ap.parse_args()

    if not args.skip_verify:
        verify_against_real_header(args.real_dir)

    real_config = json.loads((args.real_dir / "config.json").read_text())
    tiny_config = build_tiny_config(real_config)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps(tiny_config, indent=2) + "\n")

    for fname in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        shutil.copyfile(args.real_dir / fname, args.out_dir / fname)

    sd = build_tiny_state_dict(tiny_config, seed=args.seed)
    save_file(sd, str(args.out_dir / "model.safetensors"), metadata={"format": "pt"})

    total_params = sum(t.numel() for t in sd.values())
    print(
        f"[build] wrote {len(sd)} tensors ({total_params:,} params) to {args.out_dir}"
    )
    summary_keys = (
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "num_global_key_value_heads",
        "head_dim",
        "global_head_dim",
        "layer_types",
        "model_type",
        "architectures",
    )
    summary = {k: tiny_config[k] for k in summary_keys}
    print(f"[build] config: {json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
