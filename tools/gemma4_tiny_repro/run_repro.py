#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU repro runner for the gemma4_unified_text global-head-dim bug.

Loads the tiny checkpoint built by ``make_tiny_gemma4_text.py`` (default
``~/gemma4_tiny_text``) with ``vllm.LLM`` and runs a short greedy
generation. Intended to be run twice:

  * PRE-FIX (this repo's HEAD before the registry/attention fix lands):
    expected to log ``Resolved architecture: TransformersForCausalLM``
    (native ``Gemma4UnifiedForCausalLM`` isn't registered yet, so vLLM
    falls back to the Transformers backend, which sizes every layer's
    attention uniformly at ``get_head_size() == max(head_dim,
    global_head_dim)``) and then crash on the very first forward with a
    ``mat1 and mat2 shapes cannot be multiplied`` RuntimeError on a
    sliding-layer o_proj (attention output sized for the global head_dim
    fed into an o_proj sized for the sliding head_dim).

  * POST-FIX: expected to log the native ``gemma4`` resolution and
    complete generation without error.

GPU discipline: caller must have already checked
``nvidia-smi --query-compute-apps`` and confirmed no foreign process
holds >1GB on GPU1 before invoking this script. This script itself sets
``CUDA_VISIBLE_DEVICES=1`` (unless already set in the environment) so
the *visible* device 0 inside the process is physical GPU1.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model",
        default=os.path.expanduser("~/gemma4_tiny_text"),
        help="path to the tiny gemma4_unified_text checkpoint",
    )
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument(
        "--prompt",
        default="int main(int argc, char **argv) {\n    return",
    )
    args = ap.parse_args()

    # Physical GPU1 only, one job at a time (repo GPU discipline).
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

    # Import after CUDA_VISIBLE_DEVICES is set so device enumeration is scoped.
    from vllm import LLM, SamplingParams  # noqa: E402

    print(
        f"[run_repro] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
    )
    print(f"[run_repro] model={args.model}")

    try:
        llm = LLM(
            model=args.model,
            enforce_eager=True,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
        )
    except Exception:
        print("[run_repro] OUTCOME: CRASH during LLM() construction / first forward")
        traceback.print_exc()
        return 1

    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    try:
        outputs = llm.generate([args.prompt], sampling)
    except Exception:
        print("[run_repro] OUTCOME: CRASH during generate()")
        traceback.print_exc()
        return 1

    for out in outputs:
        print(f"[run_repro] prompt={out.prompt!r}")
        print(f"[run_repro] completion={out.outputs[0].text!r}")
    print("[run_repro] OUTCOME: PASS (generation completed without error)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
