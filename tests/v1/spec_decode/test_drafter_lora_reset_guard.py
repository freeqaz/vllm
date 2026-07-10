# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression: ``_maybe_reset_drafter_lora`` must not crash the V2 boot.

``GPUModelRunner._maybe_reset_drafter_lora`` is a V1-only warmup hook. It used
to dereference ``self.drafter_lora_manager`` / ``self.drafter_lora_request``
unconditionally, so a *no-spec* engine -- which runs on the V2 model runner and
never sets those attributes -- crashed at boot with ``AttributeError`` even with
``drafter_lora`` unset (a zero-regression violation on the no-spec path). The fix
guards both lookups with ``getattr(..., None)`` and early-returns.

These tests exercise the method directly on a mock ``self`` (no GPU, no engine
boot), mirroring the mapping test's "no-op without manager" assertion but at CPU
speed so the regression is caught in the portable lane:

* the guard path: a runner missing the drafter attributes returns cleanly;
* the active path: when the manager + static request are present, the reset does
  the target-mirroring ``remove_all_adapters`` -> re-``add_adapter`` teardown, in
  that order, with the fixed static request.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

from vllm.v1.worker.gpu_model_runner import GPUModelRunner

# Unbound method under test; called with an explicit mock ``self`` so no
# GPUModelRunner instance (and no CUDA/engine state) is constructed.
_maybe_reset_drafter_lora = GPUModelRunner._maybe_reset_drafter_lora


def test_reset_guard_noop_when_attrs_absent():
    """The V2-boot regression: a runner with neither attribute must not raise."""
    runner = SimpleNamespace()  # no drafter_lora_manager, no drafter_lora_request
    assert _maybe_reset_drafter_lora(runner) is None


def test_reset_guard_noop_when_attrs_none():
    """Attributes present but None (drafter LoRA disabled) is also a no-op."""
    runner = SimpleNamespace(drafter_lora_manager=None, drafter_lora_request=None)
    assert _maybe_reset_drafter_lora(runner) is None


def test_reset_guard_noop_when_only_manager_set():
    """A half-initialized runner (manager but no request) must still no-op."""
    runner = SimpleNamespace(
        drafter_lora_manager=MagicMock(), drafter_lora_request=None
    )
    assert _maybe_reset_drafter_lora(runner) is None
    runner.drafter_lora_manager.remove_all_adapters.assert_not_called()
    runner.drafter_lora_manager.add_adapter.assert_not_called()


def test_reset_restores_static_adapter_when_enabled():
    """Active path: mirror the target teardown then re-register the static req."""
    manager = MagicMock()
    request = MagicMock(name="static_drafter_lora_request")
    runner = SimpleNamespace(drafter_lora_manager=manager, drafter_lora_request=request)

    assert _maybe_reset_drafter_lora(runner) is None

    manager.remove_all_adapters.assert_called_once_with()
    manager.add_adapter.assert_called_once_with(request)
    # Order matters: clearing leftover warmup dummies must precede re-adding the
    # real static adapter, or the re-add is clobbered by the teardown.
    assert [c[0] for c in manager.mock_calls] == [
        "remove_all_adapters",
        "add_adapter",
    ]
