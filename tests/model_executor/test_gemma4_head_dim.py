# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Gemma4's heterogeneous per-layer head-dim handling.

Gemma4's ``gemma4_unified`` / ``gemma4_unified_text`` architectures mix
sliding-attention layers (``head_dim``, e.g. 256) with global/full-attention
layers (``global_head_dim``, e.g. 512). vLLM must size each layer's attention
(and therefore its ``o_proj`` input) from that layer's own head dim.

This test pins that behaviour on a minimal heterogeneous config, on CPU, with
no model weights or GPU required:

* ``Gemma4DecoderLayer`` gives the sliding layer ``head_size == 256`` /
  ``o_proj`` input ``num_heads * 256`` and the full-attention layer
  ``head_size == 512`` / ``o_proj`` input ``num_heads * 512``. This is the
  crash the fix targets: a uniform ``head_dim`` sizes ``o_proj`` for one head
  size while attention emits the other -> ``mat1 and mat2 shapes cannot be
  multiplied``.
"""

import contextlib
import os
import tempfile
from types import SimpleNamespace

import pytest

from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.models.gemma4 import Gemma4DecoderLayer

# Minimal-but-realistic heterogeneous text config: 2 layers, one sliding
# (head_dim=256) and one full-attention (global_head_dim=512), 4 heads.
SLIDING_HEAD_DIM = 256
GLOBAL_HEAD_DIM = 512
NUM_HEADS = 4


def _make_text_config(*, global_head_dim: int) -> SimpleNamespace:
    """A flat gemma4_unified_text-style config with a sliding + a full layer.

    ``global_head_dim == head_dim`` yields a homogeneous config; passing a
    larger value yields the heterogeneous case the fix targets.
    """
    return SimpleNamespace(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=SLIDING_HEAD_DIM,
        global_head_dim=global_head_dim,
        attention_k_eq_v=True,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=128,
        rms_norm_eps=1e-6,
        attention_bias=False,
        hidden_activation="gelu_pytorch_tanh",
        max_position_embeddings=1024,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
            },
        },
        attn_logit_softcapping=None,
        num_kv_shared_layers=0,
        use_double_wide_mlp=False,
        hidden_size_per_layer_input=0,
    )


@pytest.fixture
def cpu_vllm_config():
    """A CPU VllmConfig set as current, with single-rank model parallel.

    Mirrors tests/conftest.py::dist_init but pins the device to CPU (gloo) so
    building ``Gemma4DecoderLayer`` never touches a GPU or a CUDA-only attention
    backend.
    """
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    fd, temp_file = tempfile.mkstemp()
    os.close(fd)
    try:
        with set_current_vllm_config(config):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{temp_file}",
                local_rank=0,
                backend="gloo",
            )
            initialize_model_parallel(1, 1)
            yield config
        cleanup_dist_env_and_memory()
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temp_file)


def test_decoder_layers_size_attention_per_layer_head_dim(cpu_vllm_config):
    """Each layer's attention + o_proj are sized from that layer's head dim."""
    config = _make_text_config(global_head_dim=GLOBAL_HEAD_DIM)

    sliding = Gemma4DecoderLayer(config, prefix="model.layers.0")
    full = Gemma4DecoderLayer(config, prefix="model.layers.1")

    # Sliding layer uses head_dim (256).
    assert sliding.is_full_attention is False
    assert sliding.self_attn.head_dim == SLIDING_HEAD_DIM
    assert sliding.self_attn.attn.head_size == SLIDING_HEAD_DIM
    assert sliding.self_attn.o_proj.input_size == NUM_HEADS * SLIDING_HEAD_DIM

    # Full-attention layer uses global_head_dim (512). Before the fix this
    # layer's o_proj was sized for 256 while attention emitted 512 -> the
    # (..x8192 and 4096x..) matmul crash.
    assert full.is_full_attention is True
    assert full.self_attn.head_dim == GLOBAL_HEAD_DIM
    assert full.self_attn.attn.head_size == GLOBAL_HEAD_DIM
    assert full.self_attn.o_proj.input_size == NUM_HEADS * GLOBAL_HEAD_DIM
