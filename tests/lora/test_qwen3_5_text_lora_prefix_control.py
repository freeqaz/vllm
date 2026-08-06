# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Control: the unconsumed-adapter guard fires on the *pre-fix* mapper.

A guard that has never been observed failing is an untested branch, not
evidence. These cases drive the shipped guard
(`LoRAModelManager._check_adapter_consumed`) with the real
`Qwen3_5ForConditionalGeneration` weights mapper and real adapter key shapes,
in both states:

* **pre-fix** — the mapper as it stood before `with_mm_text_lora_fallback()`:
  `model.language_model.` -> `language_model.model.` with no bare `model.`
  rule. A text-only PEFT adapter keyed `model.layers.N...` maps to nothing,
  every tensor is dropped, and serving is a silent no-op. The guard must
  raise.
* **post-fix** — the same mapper with the fallback appended. Every adapter
  module must resolve and the guard must stay silent.

The optional `test_real_adapter_*` cases run the same comparison over a real
published adapter's safetensors keys when one is present on this machine;
they skip otherwise. Point `VLLM_TEST_QWEN35_ADAPTER` at an adapter directory
to run them.
"""

import os

import pytest

from vllm.lora.model_manager import LoRAModelManager
from vllm.lora.utils import parse_fine_tuned_lora_name

ADAPTER_DIR = os.environ.get(
    "VLLM_TEST_QWEN35_ADAPTER",
    os.path.expanduser("~/.cache/adapters/il-lifter-v8-qwen35-dec"),
)

# Leaves a Qwen3.5 text adapter targets, and the vLLM packed parents they are
# merged into before the guard runs.
TEXT_LEAVES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_b",
    "linear_attn.in_proj_a",
    "linear_attn.out_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def _real_mapper():
    """The LoRA-path mapper of the model the adapter is served against."""
    from vllm.model_executor.models.qwen3_5 import (
        Qwen3_5ForConditionalGeneration,
    )

    return Qwen3_5ForConditionalGeneration.hf_to_vllm_mapper.get_unstacked_mapper()


def _adapter_module_names(tensor_names, mapper):
    """Adapter tensor names -> module paths, via the real LoRA name parser."""
    modules = set()
    for name in tensor_names:
        module_name, _ = parse_fine_tuned_lora_name(name, mapper)
        modules.add(module_name)
    return modules


def _synthetic_tensor_names(num_layers=2):
    """PEFT keys in the shape a real Qwen3.5 text adapter ships."""
    names = []
    for layer in range(num_layers):
        for leaf in TEXT_LEAVES:
            stem = f"base_model.model.model.layers.{layer}.{leaf}"
            names.append(f"{stem}.lora_A.weight")
            names.append(f"{stem}.lora_B.weight")
    return names


def _model_module_paths(num_layers=2):
    """The model's LoRA-wrapped module paths, in vLLM's packed namespace.

    Derived from the base checkpoint namespace (`model.language_model.`)
    through the mapper's own rule (-> `language_model.model.`), then packed
    the way `_create_merged_loras_inplace` packs them.
    """
    packed_leaves = (
        "self_attn.qkv_proj",
        "self_attn.o_proj",
        "linear_attn.in_proj_qkvz",
        "linear_attn.in_proj_ba",
        "linear_attn.out_proj",
        "mlp.gate_up_proj",
        "mlp.down_proj",
    )
    return {
        f"language_model.model.layers.{layer}.{leaf}"
        for layer in range(num_layers)
        for leaf in packed_leaves
    }


# The real packing map, keyed by packed parent -> constituent sub-modules.
PACKED_SUFFIXES = {
    "self_attn.qkv_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "linear_attn.in_proj_qkvz": (
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
    ),
    "linear_attn.in_proj_ba": ("linear_attn.in_proj_b", "linear_attn.in_proj_a"),
    "mlp.gate_up_proj": ("mlp.gate_proj", "mlp.up_proj"),
}


def _apply_packing(adapter_modules, model_modules):
    """Reproduce the key rewriting `_create_merged_loras_inplace` performs.

    For each packed parent the model owns, if any constituent sub-module key
    is present it is replaced by the parent key and the sub-keys are dropped.
    """
    packed = set(adapter_modules)
    for parent in model_modules:
        for suffix, subs in PACKED_SUFFIXES.items():
            if not parent.endswith(suffix):
                continue
            stem = parent[: -len(suffix)]
            sub_keys = {f"{stem}{sub}" for sub in subs}
            if packed & sub_keys:
                packed -= sub_keys
                packed.add(parent)
    return packed


class _GuardHarness:
    """Drives the *shipped* guard over given key sets.

    `_check_adapter_consumed` and `_consumed_lora_keys` are taken unbound from
    `LoRAModelManager`, so this exercises the real code, not a restatement of
    it. They read only `self.modules`, `self.is_pooling_model` and the
    adapter's key set.
    """

    is_pooling_model = False

    _consumed_lora_keys = LoRAModelManager._consumed_lora_keys
    _check_adapter_consumed = LoRAModelManager._check_adapter_consumed
    _resolve_lora_key = LoRAModelManager._resolve_lora_key

    def __init__(self, model_modules):
        self.modules = {name: None for name in model_modules}


class _FakeLoRAModel:
    def __init__(self, module_names, lora_id=1):
        self.id = lora_id
        self.loras = {name: object() for name in module_names}

    def check_lora_name(self, name):
        return name in self.loras


def _run_guard(adapter_modules, model_modules):
    harness = _GuardHarness(model_modules)
    packed = _apply_packing(adapter_modules, model_modules)
    harness._check_adapter_consumed(_FakeLoRAModel(packed))
    return packed


def test_prefix_control_pre_fix_mapper_raises():
    """THE CONTROL: the pre-fix mapper makes the guard fire."""
    mapper = _real_mapper()
    # Pre-fix state: the bare `model.` fallback removed.
    pre_fix = mapper.__class__(
        orig_to_new_prefix={
            k: v
            for k, v in mapper.orig_to_new_prefix.items()
            if k not in ("model.", "model")
        },
        orig_to_new_substr=mapper.orig_to_new_substr,
        orig_to_new_suffix=mapper.orig_to_new_suffix,
        orig_to_new_stacked=mapper.orig_to_new_stacked,
    )

    adapter_modules = _adapter_module_names(_synthetic_tensor_names(), pre_fix)
    model_modules = _model_module_paths()

    with pytest.raises(ValueError) as exc_info:
        _run_guard(adapter_modules, model_modules)

    message = str(exc_info.value)
    assert "silent no-op" in message
    # Both key spaces are shown, so the prefix mismatch reads off the error.
    assert "model.layers.0." in message
    assert "language_model.model.layers.0." in message


def test_prefix_control_post_fix_mapper_is_clean():
    """With the fallback in place every adapter module resolves."""
    mapper = _real_mapper().with_mm_text_lora_fallback()
    adapter_modules = _adapter_module_names(_synthetic_tensor_names(), mapper)
    model_modules = _model_module_paths()

    packed = _run_guard(adapter_modules, model_modules)

    # Nothing raised, and every packed adapter key is a real model module.
    assert packed <= model_modules
    assert packed == model_modules


def _real_adapter_tensor_names():
    path = os.path.join(ADAPTER_DIR, "adapter_model.safetensors")
    if not os.path.isfile(path):
        pytest.skip(f"no local Qwen3.5 adapter at {ADAPTER_DIR}")
    import safetensors

    with safetensors.safe_open(path, framework="pt") as f:
        return list(f.keys())


def _real_model_module_paths(tensor_names):
    """Packed model paths for exactly the layers the real adapter covers."""
    layers = set()
    for name in tensor_names:
        parts = name.split(".layers.")
        if len(parts) == 2:
            layers.add(int(parts[1].split(".")[0]))
    paths = set()
    for layer in sorted(layers):
        for leaf in (
            "self_attn.qkv_proj",
            "self_attn.o_proj",
            "linear_attn.in_proj_qkvz",
            "linear_attn.in_proj_ba",
            "linear_attn.out_proj",
            "mlp.gate_up_proj",
            "mlp.down_proj",
        ):
            paths.add(f"language_model.model.layers.{layer}.{leaf}")
    return paths


def test_real_adapter_pre_fix_mapper_raises():
    """Same control, driven by a real published adapter's keys."""
    tensor_names = _real_adapter_tensor_names()
    mapper = _real_mapper()
    pre_fix = mapper.__class__(
        orig_to_new_prefix={
            k: v
            for k, v in mapper.orig_to_new_prefix.items()
            if k not in ("model.", "model")
        },
        orig_to_new_substr=mapper.orig_to_new_substr,
        orig_to_new_suffix=mapper.orig_to_new_suffix,
        orig_to_new_stacked=mapper.orig_to_new_stacked,
    )
    adapter_modules = _adapter_module_names(tensor_names, pre_fix)
    model_modules = _real_model_module_paths(tensor_names)

    with pytest.raises(ValueError, match="silent no-op"):
        _run_guard(adapter_modules, model_modules)


def test_real_adapter_post_fix_mapper_is_clean():
    """The real adapter fully resolves once the fallback is in place."""
    tensor_names = _real_adapter_tensor_names()
    mapper = _real_mapper().with_mm_text_lora_fallback()
    adapter_modules = _adapter_module_names(tensor_names, mapper)
    model_modules = _real_model_module_paths(tensor_names)

    packed = _run_guard(adapter_modules, model_modules)

    assert packed, "adapter resolved to nothing"
    assert packed <= model_modules
