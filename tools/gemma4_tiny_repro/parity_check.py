#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HF-transformers vs fork-vLLM parity check for the tiny
``gemma4_unified_text`` global-head-dim fix (T3 of W_VLLMFIX).

Compares, on 3 fixed 64-token prompts (tokenized from deterministic
strings), two signals between HF ``transformers`` (eager attention,
source of truth) and this fork's vLLM (``enforce_eager=True``, post-fix
native ``gemma4`` resolution):

  1. Per-position argmax of the *prompt* logprobs — HF's is computed by
     shifting ``logits`` and taking ``argmax(log_softmax(...))``; vLLM's
     is read directly off ``RequestOutput.prompt_logprobs`` (rank==1
     entry per position, requested via ``prompt_logprobs=1``).
     Threshold: >=95% agreement across all positions/prompts.
  2. Greedy 32-token continuations (``temperature=0``).
     Threshold: >=90% token agreement across all prompts.

GPU discipline: caller must have already checked
``nvidia-smi --query-compute-apps`` and confirmed no foreign process
holds >1GB on GPU1. HF and vLLM are run as **separate subprocess
invocations of this same script** (``--phase hf`` / ``--phase vllm``),
never concurrently, so each engine's CUDA context is fully released
before the next one starts (the CUDA_VISIBLE_DEVICES=1 remap makes
physical GPU1 appear as device 0 inside each subprocess). ``--phase all``
(the default) drives hf -> vllm -> compare serially and prints the final
report.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_MODEL = os.path.expanduser("~/gemma4_tiny_text")
SEQ_LEN = 64
GEN_TOKENS = 32
PROMPT_ARGMAX_THRESHOLD = 0.95
CONTINUATION_THRESHOLD = 0.90

# 3 fixed, deterministic strings (repeated as needed to reach SEQ_LEN
# tokens after tokenization -- exact token count depends on the tokenizer
# but is fixed for a given tokenizer, hence "deterministic").
PROMPTS = [
    "int main(int argc, char **argv) {\n    return 0;\n}\n" * 4,
    (
        "class Foo : public Bar {\n"
        "public:\n"
        "    virtual void Update(float dt) override;\n"
        "private:\n"
        "    int m_count;\n"
        "};\n"
    )
    * 3,
    "for (int i = 0; i < n; ++i) {\n    sum += array[i] * scale;\n}\n" * 4,
]


def _tokenize_fixed(tokenizer, text: str, seq_len: int) -> list[int]:
    """Tokenize ``text`` (repeating it if needed) to exactly ``seq_len``
    token ids, deterministically."""
    ids = tokenizer(text, add_special_tokens=True)["input_ids"]
    extra_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    while len(ids) < seq_len:
        ids = ids + extra_ids
    return ids[:seq_len]


def _build_prompt_token_ids(model_path: str) -> list[list[int]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    return [_tokenize_fixed(tok, text, SEQ_LEN) for text in PROMPTS]


def run_hf(model_path: str, out_path: str) -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    import torch
    from transformers import AutoModelForCausalLM

    prompt_ids_list = _build_prompt_token_ids(model_path)

    print(f"[parity_check/hf] loading {model_path!r} (eager, bf16, cuda:0)")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to("cuda:0")
    model.eval()

    results = []
    for ids in prompt_ids_list:
        input_ids = torch.tensor([ids], device="cuda:0")
        with torch.no_grad():
            logits = model(input_ids=input_ids).logits[0]  # [L, V]
            argmax_positions = [
                int(torch.argmax(torch.log_softmax(logits[i - 1].float(), dim=-1)))
                for i in range(1, SEQ_LEN)
            ]
            gen = model.generate(
                input_ids=input_ids,
                max_new_tokens=GEN_TOKENS,
                do_sample=False,
            )
            continuation = gen[0, SEQ_LEN:].tolist()
        results.append(
            {
                "prompt_ids": ids,
                "argmax": argmax_positions,
                "continuation": continuation,
            }
        )
        print(
            f"[parity_check/hf] prompt len={len(ids)} "
            f"continuation_len={len(continuation)}"
        )

    Path(out_path).write_text(json.dumps({"engine": "hf", "results": results}))
    print(f"[parity_check/hf] wrote {out_path}")


def run_vllm(model_path: str, out_path: str) -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    prompt_ids_list = _build_prompt_token_ids(model_path)

    print(f"[parity_check/vllm] loading {model_path!r} (enforce_eager)")
    llm = LLM(
        model=model_path,
        enforce_eager=True,
        gpu_memory_utilization=0.35,
        max_model_len=2048,
    )

    tprompts = [TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids_list]

    sp_logprob = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
    outs_logprob = llm.generate(tprompts, sp_logprob)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=GEN_TOKENS)
    outs_gen = llm.generate(tprompts, sp_gen)

    results = []
    for ids, out_lp, out_gen in zip(prompt_ids_list, outs_logprob, outs_gen):
        argmax_positions = []
        plp = out_lp.prompt_logprobs
        for i in range(1, SEQ_LEN):
            entry = plp[i] if plp is not None else None
            if not entry:
                # Should not happen for i>=1 with prompt_logprobs=1, but
                # guard defensively rather than crash the comparison.
                argmax_positions.append(None)
                continue
            rank1 = [tid for tid, lp in entry.items() if lp.rank == 1]
            if rank1:
                top_id = rank1[0]
            else:
                top_id = max(entry.items(), key=lambda kv: kv[1].logprob)[0]
            argmax_positions.append(int(top_id))
        continuation = list(out_gen.outputs[0].token_ids)
        results.append(
            {
                "prompt_ids": ids,
                "argmax": argmax_positions,
                "continuation": continuation,
            }
        )
        print(
            f"[parity_check/vllm] prompt len={len(ids)} "
            f"continuation_len={len(continuation)}"
        )

    Path(out_path).write_text(json.dumps({"engine": "vllm", "results": results}))
    print(f"[parity_check/vllm] wrote {out_path}")


def compare(hf_path: str, vllm_path: str) -> int:
    hf = json.loads(Path(hf_path).read_text())["results"]
    vl = json.loads(Path(vllm_path).read_text())["results"]

    if len(hf) != len(vl):
        print(
            f"[parity_check/compare] MISMATCHED result counts: "
            f"hf={len(hf)} vllm={len(vl)}"
        )
        return 1

    total_argmax = 0
    agree_argmax = 0
    total_cont = 0
    agree_cont = 0

    for idx, (h, v) in enumerate(zip(hf, vl)):
        if h["prompt_ids"] != v["prompt_ids"]:
            print(
                f"[parity_check/compare] prompt {idx}: token id mismatch "
                f"between hf/vllm inputs!"
            )
            return 1

        h_argmax = h["argmax"]
        v_argmax = v["argmax"]
        n = min(len(h_argmax), len(v_argmax))
        prompt_agree = sum(1 for a, b in zip(h_argmax[:n], v_argmax[:n]) if a == b)
        total_argmax += n
        agree_argmax += prompt_agree
        pct = 100.0 * prompt_agree / n if n else 0.0
        print(
            f"[parity_check/compare] prompt {idx}: prompt-argmax agreement "
            f"{prompt_agree}/{n} ({pct:.1f}%)"
        )

        h_cont = h["continuation"]
        v_cont = v["continuation"]
        m = min(len(h_cont), len(v_cont))
        cont_agree = sum(1 for a, b in zip(h_cont[:m], v_cont[:m]) if a == b)
        total_cont += m
        agree_cont += cont_agree
        pct_c = 100.0 * cont_agree / m if m else 0.0
        print(
            f"[parity_check/compare] prompt {idx}: continuation agreement "
            f"{cont_agree}/{m} ({pct_c:.1f}%)"
        )

    argmax_ratio = agree_argmax / total_argmax if total_argmax else 0.0
    cont_ratio = agree_cont / total_cont if total_cont else 0.0

    print(
        f"[parity_check/compare] TOTAL prompt-argmax agreement: "
        f"{agree_argmax}/{total_argmax} ({100.0 * argmax_ratio:.2f}%), "
        f"threshold {100.0 * PROMPT_ARGMAX_THRESHOLD:.0f}%"
    )
    print(
        f"[parity_check/compare] TOTAL continuation agreement: "
        f"{agree_cont}/{total_cont} ({100.0 * cont_ratio:.2f}%), "
        f"threshold {100.0 * CONTINUATION_THRESHOLD:.0f}%"
    )

    ok = (
        argmax_ratio >= PROMPT_ARGMAX_THRESHOLD and cont_ratio >= CONTINUATION_THRESHOLD
    )
    print("[parity_check/compare] OUTCOME:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument(
        "--phase",
        choices=["all", "hf", "vllm", "compare"],
        default="all",
    )
    ap.add_argument(
        "--out-dir",
        default=os.path.join(os.path.dirname(__file__), ".parity_out"),
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_path = out_dir / "hf.json"
    vllm_path = out_dir / "vllm.json"

    if args.phase == "hf":
        run_hf(args.model, str(hf_path))
        return 0
    if args.phase == "vllm":
        run_vllm(args.model, str(vllm_path))
        return 0
    if args.phase == "compare":
        return compare(str(hf_path), str(vllm_path))

    # phase == "all": drive hf -> vllm -> compare as separate subprocesses
    # so each engine's CUDA context is fully torn down before the next
    # one starts (never two GPU jobs at once).
    this_script = os.path.abspath(__file__)
    for phase in ("hf", "vllm"):
        print(f"[parity_check] === running phase={phase} as a subprocess ===")
        rc = subprocess.call(
            [
                sys.executable,
                this_script,
                "--model",
                args.model,
                "--phase",
                phase,
                "--out-dir",
                str(out_dir),
            ]
        )
        if rc != 0:
            print(f"[parity_check] phase={phase} FAILED with exit code {rc}")
            return rc

    return compare(str(hf_path), str(vllm_path))


if __name__ == "__main__":
    sys.exit(main())
