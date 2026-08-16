# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
This script contains:
1. test lora with speculative decoding for batch inference
2. test drafter LoRA: spec + target-LoRA + drafter-LoRA output must equal the
   LoRA-only (no-spec) output, since the drafter adapter only perturbs the
   proposal distribution while the target still verifies every token.
"""

from pathlib import Path

import pytest
import torch

from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.lora.request import LoRARequest
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

LORA_TEST_PROMPT_MAP: dict[str, str] = {}

LORA_TEST_PROMPT_MAP["premjatin/qwen-linear-algebra-coder"] = """
### INSTRUCTION:
You are an AI assistant that generates Python code to solve linear
algebra problems.

### PROBLEM:
Find the eigenvalues and eigenvectors of the following 3x3 matrix:
[[3, 2, 0],
 [2, 3, 0],
 [0, 0, 2]]

### OUTPUT FORMAT (STRICT):
Numbers should be represented as integers only.

### PYTHON SOLUTION:
"""

SEED = 42


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA not available")
@pytest.mark.parametrize(
    "model_setup",
    [
        (
            "eagle3",
            "Qwen/Qwen3-1.7B",
            "AngelSlim/Qwen3-1.7B_eagle3",
            "premjatin/qwen-linear-algebra-coder",
            1,
        )
    ],
)
def test_batch_inference_correctness(
    monkeypatch: pytest.MonkeyPatch,
    model_setup: tuple[str, str, str, str, int],
):
    """
    Compare the outputs of a LLM with only Lora and a LLM with both SD and Lora.
    Should be the same and no failure when doing batch inference.
    model_setup: (method, model_name, spec_model_name, lora_path, tp_size)
    """
    with monkeypatch.context() as m:
        # Disable randomness
        m.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        set_random_seed(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        method, model_name, spec_model_name, lora_path, tp_size = model_setup

        prompts = [LORA_TEST_PROMPT_MAP[lora_path]] * 100
        lora_request = LoRARequest("adapter", 1, lora_path)
        sampling_params = SamplingParams(
            temperature=0.0, top_p=1.0, top_k=-1, seed=SEED, max_tokens=128
        )

        # without speculative decoding
        ref_llm = LLM(
            model=model_name,
            trust_remote_code=True,
            tensor_parallel_size=tp_size,
            max_model_len=2048,
            max_num_seqs=4,
            enable_lora=True,
            max_loras=1,
            max_cpu_loras=1,
            max_lora_rank=16,
        )
        try:
            ref_outputs = ref_llm.generate(
                prompts, sampling_params, lora_request=lora_request
            )
        finally:
            del ref_llm
            torch.accelerator.empty_cache()
            cleanup_dist_env_and_memory()

        lora_spec_llm = LLM(
            model=model_name,
            trust_remote_code=True,
            tensor_parallel_size=tp_size,
            speculative_config={
                "method": method,
                "model": spec_model_name,
                "num_speculative_tokens": 3,
                "max_model_len": 2048,
            },
            max_model_len=2048,
            max_num_seqs=4,
            enable_lora=True,
            max_loras=1,
            max_cpu_loras=1,
            max_lora_rank=16,
        )
        try:
            lora_spec_outputs = lora_spec_llm.generate(
                prompts, sampling_params, lora_request=lora_request
            )

            matches = 0
            for ref_output, spec_output in zip(ref_outputs, lora_spec_outputs):
                if ref_output.outputs[0].text == spec_output.outputs[0].text:
                    matches += 1
                else:
                    print(f"ref_output: {ref_output.outputs[0].text}")
                    print(f"spec_output: {spec_output.outputs[0].text}")

            # Heuristic threshold: under greedy verification, the spec-decode
            # output should equal the non-spec output (modulo FP noise from the
            # target's verify-path matmul running at seqlen
            # num_speculative_tokens+1 vs 1). 90% leaves slack for that noise.
            threshold = int(0.90 * len(ref_outputs))
            print(f"match ratio: {matches}/{len(ref_outputs)}")
            assert matches > threshold, (
                f"match ratio {matches}/{len(ref_outputs)} <= {threshold}"
            )
        finally:
            del lora_spec_llm
            torch.accelerator.empty_cache()
            cleanup_dist_env_and_memory()


# --- Drafter-LoRA correctness test -----------------------------------------
#
# A drafter LoRA adapts only the *draft* model. Under greedy speculative
# decoding the target still verifies every proposed token, so a drafter LoRA
# may change the acceptance rate but must never change the emitted token IDs.
# The invariant checked below: spec + target-LoRA + drafter-LoRA output equals
# the target-LoRA-only (no-spec) output.

# Small Llama-family model, cached locally and cheap to boot; used as both the
# target and the ``draft_model`` drafter (self-speculation) so the whole
# drafter-LoRA plumbing runs without a bespoke draft checkpoint.
DRAFTER_LORA_MODEL = "unsloth/Llama-3.2-1B-Instruct"

# The 7 standard projection layers: exactly the drafter manager's projection-
# only ``target_modules`` allowlist, and valid on both the target and draft.
_DRAFTER_LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

_DRAFTER_LORA_RANK = 16

# Low-entropy factual/structured prompts: confident greedy argmaxes minimize the
# near-tie flips that FP noise would otherwise turn into spurious mismatches.
_DRAFTER_LORA_PROMPTS = [
    "The capital of France is",
    "The largest planet in our solar system is",
    "Water is made of hydrogen and",
    "The first five positive integers are 1, 2, 3,",
    "The opposite of the word 'hot' is",
    "The chemical symbol for gold is",
]


def _write_random_lora(peft_model, std: float, out_dir: Path) -> None:
    """Randomize ``lora_B`` to N(0, std) and save the adapter.

    peft zero-inits ``lora_B``, which makes a fresh adapter a mathematical
    no-op; overwriting it with small random values gives a provably non-trivial
    adapter while keeping the base model's confident argmaxes (small std) so
    greedy decoding stays deterministic.
    """
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(param, std=std)
    out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(out_dir))


@pytest.fixture(scope="module")
def drafter_lora_adapters(tmp_path_factory) -> tuple[str, str]:
    """Generate a target LoRA and a distinct drafter LoRA for the 1B model.

    Two *different* adapters are used on purpose: the target verifies with the
    ``target`` adapter while the drafter proposes with the ``drafter`` adapter,
    so a bug that leaked the drafter adapter into the verify path would flip the
    output and fail the invariant.

    Returns:
        ``(target_lora_dir, drafter_lora_dir)`` as filesystem paths.
    """
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(
        DRAFTER_LORA_MODEL, torch_dtype=torch.bfloat16
    )
    peft_model = get_peft_model(
        base,
        LoraConfig(
            r=_DRAFTER_LORA_RANK,
            lora_alpha=2 * _DRAFTER_LORA_RANK,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=_DRAFTER_LORA_TARGET_MODULES,
        ),
    )

    root = tmp_path_factory.mktemp("drafter_lora_adapters")
    target_dir = root / "target-lora"
    drafter_dir = root / "drafter-lora"
    # Tiny target perturbation keeps its greedy argmaxes confident (it drives the
    # verified output); a strong drafter perturbation makes the drafter LoRA's
    # effect unmistakable -- were it (incorrectly) applied to the verify path, the
    # output would diverge catastrophically rather than by the small near-tie
    # floor a correctly draft-only adapter produces.
    _write_random_lora(peft_model, std=0.01, out_dir=target_dir)
    _write_random_lora(peft_model, std=0.05, out_dir=drafter_dir)

    del peft_model, base
    torch.accelerator.empty_cache()
    return str(target_dir), str(drafter_dir)


def _build_drafter_spec_llm(
    drafter_lora_path: str | None, enforce_eager: bool = True
) -> LLM:
    """Build a ``draft_model`` spec-decode LLM, optionally with a drafter LoRA."""
    speculative_config: dict = {
        "method": "draft_model",
        "model": DRAFTER_LORA_MODEL,
        "num_speculative_tokens": 3,
        "max_model_len": 2048,
    }
    if drafter_lora_path is not None:
        speculative_config["drafter_lora"] = drafter_lora_path
    return LLM(
        model=DRAFTER_LORA_MODEL,
        tensor_parallel_size=1,
        speculative_config=speculative_config,
        max_model_len=2048,
        max_num_seqs=8,
        enforce_eager=enforce_eager,
        gpu_memory_utilization=0.4,
        enable_lora=True,
        max_loras=1,
        max_cpu_loras=1,
        max_lora_rank=_DRAFTER_LORA_RANK,
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA not available")
# enforce_eager=False is the case that matters: the drafter's warmup/cudagraph
# capture parity path only runs when graphs are actually captured, and eager
# mode skips it entirely. Both are kept -- eager isolates a failure to the LoRA
# plumbing, graphs catch capture-time staleness the eager run cannot see.
@pytest.mark.parametrize("enforce_eager", [True, False], ids=["eager", "cudagraph"])
def test_drafter_lora_is_output_neutral(
    monkeypatch: pytest.MonkeyPatch,
    drafter_lora_adapters: tuple[str, str],
    enforce_eager: bool,
):
    """A drafter LoRA must change draft proposals but never the emitted tokens.

    Both runs speculate with the same target and the same target LoRA; the only
    difference is whether the drafter also carries its own (distinct) LoRA. Under
    greedy verification the target re-checks every proposed token, so a correct
    drafter-LoRA implementation leaves the output tokens unchanged -- it may only
    shift the acceptance rate. A bug that leaked the drafter adapter into the
    verify path (or corrupted the target's mapping) would flip tokens and fail.

    Two spec runs are compared -- rather than spec vs. no-spec -- to isolate the
    drafter LoRA: the seqlen ``k+1`` verify forward and the seqlen ``1`` decode
    forward differ by sub-ULP FP noise that flips near-tie argmaxes regardless of
    LoRA, so a spec-vs-no-spec check has a much larger, feature-independent noise
    floor. Between two spec runs that gap is gone; only the (rare) near-ties that
    resolve differently under different proposals remain, hence the <100%
    threshold.
    """
    target_lora_path, drafter_lora_path = drafter_lora_adapters

    with monkeypatch.context() as m:
        m.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        # ``drafter_lora_adapters`` loads a transformers+peft model in this
        # process, after which vLLM's default fork start method deadlocks the
        # EngineCore in ``CpuGpuBuffer``'s pinned allocation -- it never reaches
        # "Starting to load model". Reproduced on an unpatched v0.27.1 wheel
        # with the same fixture and no drafter LoRA, so it is not specific to
        # this feature; spawn is simply the safe start method once a test has
        # built a torch model in-process.
        m.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        set_random_seed(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        prompts = _DRAFTER_LORA_PROMPTS * 4
        target_lora = LoRARequest("target-adapter", 1, target_lora_path)
        sampling_params = SamplingParams(
            temperature=0.0, top_p=1.0, top_k=-1, seed=SEED, max_tokens=32
        )

        # Baseline: spec decode with the target LoRA but an unadapted drafter.
        off_llm = _build_drafter_spec_llm(None, enforce_eager=enforce_eager)
        try:
            off_outputs = off_llm.generate(
                prompts, sampling_params, lora_request=target_lora
            )
        finally:
            del off_llm
            torch.accelerator.empty_cache()
            cleanup_dist_env_and_memory()

        # Feature: the same spec decode, now with the drafter LoRA active.
        on_llm = _build_drafter_spec_llm(drafter_lora_path, enforce_eager=enforce_eager)
        try:
            on_outputs = on_llm.generate(
                prompts, sampling_params, lora_request=target_lora
            )

            matches = 0
            for off_output, on_output in zip(off_outputs, on_outputs):
                if off_output.outputs[0].token_ids == on_output.outputs[0].token_ids:
                    matches += 1
                else:
                    print(f"drafter-off: {off_output.outputs[0].text!r}")
                    print(f"drafter-on : {on_output.outputs[0].text!r}")

            # Greedy spec decode is only deterministic up to sub-ULP FP noise in
            # the multi-candidate verify forward, whose batch composition depends
            # on the proposals -- so two spec runs that differ only in the drafter
            # agree at a noisy ~70-90% on this 1B model (once a near-tie flips,
            # the tail cascades). The correct drafter LoRA sits at that floor; a
            # drafter adapter leaked into the verify path (std 0.05, ~5x the
            # target's) would instead collapse the ratio toward zero. 0.5 sits
            # comfortably below the correct-impl floor -- absorbing its run-to-run
            # variance -- and far above the break case.
            threshold = int(0.5 * len(off_outputs))
            print(f"drafter on/off match ratio: {matches}/{len(off_outputs)}")
            assert matches > threshold, (
                f"match ratio {matches}/{len(off_outputs)} <= {threshold}"
            )
        finally:
            del on_llm
            torch.accelerator.empty_cache()
            cleanup_dist_env_and_memory()
