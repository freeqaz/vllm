# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""T2.4: per-pass drafter LoRA mapping built inside ``propose``.

Drives ``SpecDecodeBaseProposer._apply_draft_loras`` at both forward layouts
(pass-0 repeat-by-query-length and the autoregressive loop's repeat-by-1) and
asserts, on the drafter manager's *real* punica wrapper:

* the token->lora index buffer holds the adapter's slot index at every real
  query position and ``-1`` at every trailing padding row -- the mapping length
  must equal the padded forward size or cudagraph replay reads stale rows;
* the punica index buffer keeps the same object identity across calls (updated
  in place), which is what makes per-step mapping safe under cudagraphs;
* repeating an unchanged mapping is a cheap early-out and never reallocates.

The wiring lives in the V1 GPU model runner, so the engine is booted in-process
and introspected via ``collective_rpc``.
"""

import os

import pytest

# Reuse the T2.3 boot helper + artifact path (drafter LoRA on the 1B draft).
from tests.v1.spec_decode.test_eagle import (
    _DRAFTER_LORA_1B,
    _build_drafter_lora_llm,
)
from vllm.platforms import current_platform


def _drive_draft_lora_mapping(worker):
    """Exercise ``_apply_draft_loras`` inside the worker; return primitives."""
    import numpy as np

    from vllm.lora.model_manager import DEFAULT_LANGUAGE_WRAPPER_KEY

    mr = worker.model_runner
    proposer = mr.drafter
    adapter_manager = mr.drafter_lora_manager._adapter_manager
    punica = adapter_manager.punica_wrapper_mapping[DEFAULT_LANGUAGE_WRAPPER_KEY]

    buf_ids: list[int] = []
    result: dict = {
        # The single static adapter (int id 1) sits in slot 0, so real query
        # positions carry index 0 in the token->lora buffer.
        "lora_index_to_id_0": adapter_manager.lora_index_to_id[0],
    }

    # Pass-0 layout: 3 requests with query lengths [2, 3, 1] = 6 real tokens,
    # padded to 8 -> six slot-0 rows then two -1 rows.
    proposer._apply_draft_loras(3, np.array([2, 3, 1], dtype=np.int32), 8)
    buf_ids.append(id(punica._token_lora_indices))
    result["pass0"] = punica._token_lora_indices[:8].tolist()

    # Loop layout: 3 requests, one token each, padded to 4.
    proposer._apply_draft_loras(3, None, 4)
    buf_ids.append(id(punica._token_lora_indices))
    result["loop"] = punica._token_lora_indices[:4].tolist()

    # Repeating the loop mapping must be a cheap early-out (unchanged mapping)
    # and must not reallocate the buffer.
    proposer._apply_draft_loras(3, None, 4)
    buf_ids.append(id(punica._token_lora_indices))
    result["loop_repeat"] = punica._token_lora_indices[:4].tolist()

    result["buffer_identity_stable"] = len(set(buf_ids)) == 1
    return result


def _drive_no_manager(worker):
    """``_apply_draft_loras`` must be a no-op when drafter LoRA is disabled."""
    import numpy as np

    proposer = worker.model_runner.drafter
    ok = proposer.lora_manager is None
    # Must not raise even with no manager attached.
    proposer._apply_draft_loras(2, np.array([1, 1], dtype=np.int32), 4)
    proposer._apply_draft_loras(2, None, 4)
    return {"lora_manager_is_none": ok}


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
@pytest.mark.skipif(
    not os.path.isdir(_DRAFTER_LORA_1B), reason="drafter LoRA artifact absent"
)
def test_apply_draft_loras_both_layouts(monkeypatch):
    from vllm.distributed import cleanup_dist_env_and_memory

    llm = _build_drafter_lora_llm(monkeypatch, with_drafter_lora=True)
    try:
        info = llm.collective_rpc(_drive_draft_lora_mapping)[0]
    finally:
        del llm
        cleanup_dist_env_and_memory()

    # The static adapter is registered + activated in slot 0.
    assert info["lora_index_to_id_0"] == 1

    # Pass-0: 6 real rows (slot 0) then 2 padding rows (-1), length 8.
    assert info["pass0"] == [0, 0, 0, 0, 0, 0, -1, -1]
    # Loop: 3 real rows then 1 padding row, length 4.
    assert info["loop"] == [0, 0, 0, -1]
    assert info["loop_repeat"] == [0, 0, 0, -1]

    # In-place punica update: same buffer object across every call.
    assert info["buffer_identity_stable"]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
def test_apply_draft_loras_noop_without_manager(monkeypatch):
    from vllm.distributed import cleanup_dist_env_and_memory

    llm = _build_drafter_lora_llm(monkeypatch, with_drafter_lora=False)
    try:
        info = llm.collective_rpc(_drive_no_manager)[0]
    finally:
        del llm
        cleanup_dist_env_and_memory()

    assert info["lora_manager_is_none"]
