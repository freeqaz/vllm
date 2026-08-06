# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MergedColumnParallelLinearWithLoRA.expand_packed_lora.

Covers the None-tolerance fix (upstream #47640): an adapter targeting only a
subset of a fused packed group (e.g. ``in_proj_qkv`` without ``in_proj_z``)
reaches expand_packed_lora with a ``None`` group member. Before the fix the
unguarded ``b_i.shape[0]`` raised AttributeError; the siblings slice_lora_b()
and the set_lora() stacking loop were already None-tolerant.
"""

import pytest
import torch

from vllm.lora.layers.column_parallel_linear import MergedColumnParallelLinearWithLoRA

# GDN in_proj_qkvz layout: adapter groups [in_proj_qkv (Q+K+V), in_proj_z]
# against a 4-slice layer [q, k, v, z].
OUTPUT_SIZES = [1024, 512, 512, 2048]
RANK = 8


def _make_layer(
    output_sizes: list[int] = OUTPUT_SIZES,
) -> MergedColumnParallelLinearWithLoRA:
    """expand_packed_lora only reads n_slices and output_sizes; build the
    instance without the distributed init the full constructor requires."""
    layer = MergedColumnParallelLinearWithLoRA.__new__(
        MergedColumnParallelLinearWithLoRA
    )
    layer.output_sizes = output_sizes
    layer.n_slices = len(output_sizes)
    return layer


def _group_tensors() -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    qkv_rows = sum(OUTPUT_SIZES[:3])
    z_rows = OUTPUT_SIZES[3]
    lora_a = [torch.randn(RANK, 16), torch.randn(RANK, 16)]
    lora_b = [torch.randn(qkv_rows, RANK), torch.randn(z_rows, RANK)]
    return lora_a, lora_b


def test_full_group_expands_to_all_slices():
    layer = _make_layer()
    lora_a, lora_b = _group_tensors()
    expanded_a, expanded_b = layer.expand_packed_lora(lora_a, lora_b)
    assert len(expanded_a) == len(expanded_b) == layer.n_slices
    # qkv's a replicated over its three slices, z's a on the last.
    assert all(a is lora_a[0] for a in expanded_a[:3])
    assert expanded_a[3] is lora_a[1]
    # b split by output_sizes.
    start = 0
    for i in range(3):
        size = OUTPUT_SIZES[i]
        assert torch.equal(expanded_b[i], lora_b[0][start : start + size, :])
        start += size
    assert torch.equal(expanded_b[3], lora_b[1])


def test_trailing_none_group_member_yields_none_slices():
    """in_proj_qkv adapted, in_proj_z not: trailing None must expand to None
    placeholders instead of raising on b_i.shape."""
    layer = _make_layer()
    lora_a, lora_b = _group_tensors()
    lora_a[1] = None
    lora_b[1] = None
    expanded_a, expanded_b = layer.expand_packed_lora(lora_a, lora_b)
    assert len(expanded_a) == len(expanded_b) == layer.n_slices
    assert all(a is lora_a[0] for a in expanded_a[:3])
    assert expanded_a[3] is None
    assert expanded_b[3] is None
    start = 0
    for i in range(3):
        size = OUTPUT_SIZES[i]
        assert torch.equal(expanded_b[i], lora_b[0][start : start + size, :])
        start += size


def test_unalignable_rows_still_raise():
    layer = _make_layer()
    lora_a = [torch.randn(RANK, 16)]
    # Rows match no cumulative slice boundary.
    lora_b = [torch.randn(OUTPUT_SIZES[0] + 1, RANK)]
    with pytest.raises(ValueError, match="Cannot determine how to split"):
        layer.expand_packed_lora(lora_a, lora_b)
