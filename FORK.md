# freeqaz/vllm fork notes

This fork of [vllm-project/vllm](https://github.com/vllm-project/vllm) carries a
patch stack of ~20 functional commits plus FORK.md records, primarily the
**drafter-LoRA MVP** (per-request LoRA on
the speculative-decoding draft model). This file documents the branch layout,
the patch stack, and the procedure for rebasing onto new upstream releases.

## Branch layout

| Branch | Base | Role |
| --- | --- | --- |
| `fork-v0.27.1` | tag `v0.27.1` | Landed lane (2026-08-16), kept for the branch boundary. |
| `main` | tag `v0.27.1` | Canonical (default branch) as of the v0.27.1 base. `fork-v0.27.1` was landed here 2026-08-16 (gated on the RTX 5090 hardware smoke banked at decomp-bench `archive/runs/2026-08-16-vllm-0271-unmerged-lora-smoke/`); before that `fork-v0.26.0` on 2026-08-06 and `lora-guard-verify` on 2026-08-13 — all via `merge --no-ff`. |
| `fork-v0.26.0` | tag `v0.26.0` | Landed lane, kept for the branch boundary. |
| `fork-consolidated` | `bc44f9feb` (`v0.23.1rc0-967-gbc44f9feb`) | Frozen. Full patch stack on the original development base, kept as the known-good pre-rebase reference. |

Superseded branches (`lora-unconsumed-adapter-guard`, `lora-guard-verify`,
`feat/drafter-lora-mvp`, `fix/gemma4-unified-text-global-headdim`,
`fix/spec-decode-shared-embed-stale-lora`) are all patch-equivalent subsets of
`main` — verified with `git cherry` (every commit reported `-`).
They are kept for provenance only; do not build on them.

## The patch stack

Three themes, in stack order:

1. **Drafter-LoRA** (9 commits, `[Spec Decode][LoRA]` prefix): `drafter_lora`
   config on `SpeculativeConfig`, role-aware LoRA mixin, drafter-scoped LoRA
   manager in the V1 runner, per-pass LoRA mapping in `propose()`,
   warmup/cudagraph parity, warmup-reset guards for V1 and V2 runners, e2e +
   CPU regression tests. Includes the shared-embedding stale-LoRA bugfix
   (drafter must share the base weight, not the target's LoRA wrapper).
2. **Gemma4 unified-text** (6 commits): `Gemma4UnifiedForCausalLM`
   registration, heterogeneous head-dim fix, tiny-checkpoint builder +
   HF-vs-vLLM parity tooling under `tools/gemma4_tiny_repro/`.
3. **LoRA robustness** (5 commits): bare `model.` prefix fallback for
   `language_model` wrappers (mirror of upstream PR #49525), `None` group
   members tolerated in `expand_packed_lora` (mirror of upstream PR #47640),
   a fail-loud guard for adapter tensors no module consumes, and a control
   test driving that guard over the real `Qwen3_5ForConditionalGeneration`
   mapper in both prefix regimes (pre-fix it raises, post-fix it is silent).

### Upstream watch list

Commits marked *mirror of upstream #NNNNN* duplicate still-open upstream PRs.
When rebasing, check whether they have merged:

```bash
git log --oneline --grep="#47640" <new-base>
git log --oneline --grep="#49525" <new-base>
```

If a PR has merged, **drop the corresponding mirror commit** during the rebase
(it will usually apply cleanly anyway, so this must be checked manually —
git will not conflict on a semantically duplicate change).
As of 2026-08-13 neither had merged — both still `OPEN`, confirmed with
`gh pr view <n> --repo vllm-project/vllm --json state,mergedAt`, which is more
reliable than grepping the log for the PR number. Both mirror commits retained.

## Why a stable tag, not a main commit

The fork lanes target a release tag rather than a recent `origin/main`
commit because:

- Tags are fixed, CI-validated points with published wheels
  (`VLLM_USE_PRECOMPILED` works against them).
- Release tags live on release branches, not on `main` — neither `v0.26.0` nor
  `v0.27.1` is an ancestor of `origin/main`. Basing on a main commit would mean
  carrying an unreleased, unvalidated snapshot (~1017 commits past the v0.26.0
  branch point as of 2026-08-13).
- Prefer the newest `vX.Y.Z` over any `rcN`: at the 2026-08-13 rebase `v0.27.2rc0`
  existed (tagged the previous day) and was passed over for `v0.27.1`.
- A reproducible base makes "is this breakage ours or upstream's?" answerable.

Revisit per rebase; if a needed upstream feature only exists on `main`, a
pinned main commit is acceptable — record the SHA and rationale here.

## Rebase procedure

Performed for v0.26.0 on 2026-08-06; repeat for future releases.

```bash
git fetch origin --tags --prune
OLD_BASE=$(git merge-base fork-vX.Y.Z origin/main)   # or the recorded base SHA
git branch fork-vNEW.REL fork-vX.Y.Z
git rebase --onto vNEW.REL $OLD_BASE fork-vNEW.REL
```

Verification checklist:

1. **Diff parity** — the stack's cumulative diff must be identical on both
   bases (barring deliberately dropped commits):
   `diff <(git diff --stat $OLD_BASE fork-old) <(git diff --stat vNEW fork-new)`
2. **Byte-compile** all touched `vllm/` source files with the venv Python.
3. **CPU/1-GPU test sweep** over the fork-added tests:
   - `tests/lora/test_expand_packed_lora.py`
   - `tests/lora/test_lora_manager.py`
   - `tests/lora/test_mm_text_lora_fallback.py`
   - `tests/model_executor/test_gemma4_head_dim.py`
   - `tests/test_config.py -k drafter_lora` (plus the rest of the file)
   - `tests/v1/spec_decode/test_drafter_lora_mapping.py`
   - `tests/v1/spec_decode/test_drafter_lora_reset_guard.py`
   - `tests/v1/spec_decode/test_eagle.py -k "lora or drafter"`
   - `tests/lora/test_qwen3_5_text_lora_prefix_control.py`
   - `tests/v1/e2e/spec_decode/draft_model/test_lora.py -k drafter` (slow;
     builds a LoRA adapter and runs full spec-decode inference. Was
     `tests/v1/e2e/spec_decode/test_lora_with_spec_decode.py` before upstream
     #50330 reorganised the directory)
4. **Parity of failures** — any failure on the new base must be reproduced on
   the old base before being written off as environmental.
5. **Supersession review** — before assuming the stack is still needed, check
   whether upstream has implemented it independently. Cheapest probes:
   `git grep -in drafter_lora vNEW -- vllm/`, the registry entries the stack
   adds, and `git log vOLD..vNEW -- <each patched file>` to see whether the
   churn is adjacent or unrelated.

### v0.26.0 rebase results (2026-08-06)

- All 19 commits applied with zero conflicts; cumulative diff byte-identical
  at `--stat` level to the old base.
- All fork-added CPU/1-GPU tests pass, including the e2e
  `test_lora_with_spec_decode.py -k drafter` run (validated on a rented
  vast.ai RTX 3090: stock `vllm/vllm-openai:v0.26.0` image with the fork's 11
  modified `vllm/*.py` files overlaid onto the installed package — the stack
  is pure Python, so no rebuild was needed. `1 passed in 9m13s`, drafter
  on/off match ratio 22/24 against a >12 threshold). The local dev-box run
  had been killed under unrelated load, so this remote run is the record.
  Wrinkle: the box needed `HF_HUB_DISABLE_XET=1` — the HF xet download
  backend failed with a network error on that host.
- Known environmental failures, identical on both bases (not regressions):
    - `test_config.py::test_rope_customization`, `::test_is_encoder_decoder
    [meta-llama/...]`, `::test_eagle_draft_model_config` and
    `test_eagle.py::test_load_model_shares_base_layer_not_lora_wrapper[eagle/eagle3]`
    require gated `meta-llama` HF repos (401 without a token).

### v0.27.1 rebase results (2026-08-13)

Base moved `v0.26.0` → `v0.27.1` (577 upstream commits). Lane `fork-v0.27.1`,
linear: 24 commits rebased from the v0.26.0 stack, plus the fork/spawn fix
described below and this file's records added on top. (Don't restate an exact
lane total here — a commit that corrects the count changes the count.)

**Supersession review — nothing upstream replaced any of the three themes:**

- **Drafter-LoRA: not superseded.** `git grep -in "drafter_lora\|draft_lora"
  v0.27.1 -- vllm/` returns nothing, and `lora_model_runner_mixin.py` has no
  `draft`/`role` notion. Upstream did add
  `tests/v1/e2e/spec_decode/draft_model/test_lora.py`, but it covers LoRA on
  the **target** with a draft model attached — not LoRA on the drafter.
- **Gemma4 unified-text: not superseded.** Upstream's registry still has no
  `Gemma4UnifiedForCausalLM` (text-only, `model_type gemma4_unified_text`)
  entry; it registers only the `...ForConditionalGeneration` variants.
- **LoRA robustness: not superseded.** Both mirrored PRs (#47640, #49525) are
  still `OPEN`, so both mirror commits were kept.
- Upstream churn on the 11 patched `vllm/` files was unrelated to the stack —
  the only commits touching `models/utils.py` and `lora/model_manager.py` were
  a transcription-frontend feature (#48543) and the `FusedMoE` →
  `FusedMoEFactory` rename (#44941). Three files
  (`lora_model_runner_mixin.py`, `lora/worker_manager.py`,
  `lora/layers/column_parallel_linear.py`) had **zero** upstream churn and are
  byte-identical between the old and new lane tips.

**Rebase mechanics:**

- `main` carried the drafter-LoRA + gemma4 stack **twice** — once as direct
  commits and once via the `fork-v0.26.0` merge. All 15 pairs were confirmed
  identical by `git patch-id --stable` before any were dropped; the rebase
  auto-dropped 9 as empty and 6 were skipped explicitly. The resulting lane is
  de-duplicated, which is why it is 24 commits and not 39.
- Two commits (`Register Gemma4Unified…` / `Drop forced-uniform…`) survived as
  a self-cancelling ±70-line `gemma4.py` pair, because the first copy of the
  pair had already returned the file to baseline, so the second copy applied
  cleanly instead of registering as empty. Dropped with a second
  `rebase --onto`; the resulting tree hash is unchanged, verified against tag
  `backup-fork-v0.27.1-predrop`.
- Parity was verified **at the end of the rebase, before** the two deliberate
  additions this lane then made (this FORK.md section, and the 8-line spawn fix
  in the e2e test). Re-running the parity diff now shows exactly those two and
  nothing else. At the rebase point the only difference was the path below.
- The **only** `--stat` difference vs. the v0.26.0 stack is the e2e test path:
  upstream #50330 renamed `tests/v1/e2e/spec_decode/test_lora_with_spec_decode.py`
  → `draft_model/test_lora.py`. That file was always upstream's; our commit
  adds 213 lines to it. Rename detection carried the addition across correctly
  — the added lines are identical modulo the diff header. Parity is exact once
  the path is normalised.

**Verification:**

- Byte-compile of all 11 changed `vllm/*.py` plus changed `tests/` and
  `tools/`: OK.
- CPU sweep, `21 passed` (`test_expand_packed_lora`,
  `test_mm_text_lora_fallback`, `test_qwen3_5_text_lora_prefix_control`,
  `test_gemma4_head_dim`, `test_drafter_lora_mapping`,
  `test_drafter_lora_reset_guard`).
- `test_lora_manager.py` + `test_config.py` + `test_eagle.py`:
  `212 passed, 5 failed in 9m26s`. The 5 are exactly the environmental set
  recorded for v0.26.0 (gated `meta-llama` repos), each failing with a visible
  `401 Client Error ... gated repo` — base-independent, so they were not
  re-run on the old base.
- **e2e `draft_model/test_lora.py -k drafter`: PASSES on this base.** Run on a
  local RTX 3090, `1 passed in 45.70s`, drafter on/off match ratio **23/24**
  against a threshold of 12 (repeat runs gave 21/24 and 17/24 — 71–96%, inside
  the ~70–90% band the test's own docstring predicts). Validated with the same
  overlay method as v0.26.0 but without docker: stock `vllm==0.27.1` wheel in a
  throwaway venv, the fork's 11 `vllm/*.py` overlaid onto it. All 11 were
  confirmed byte-identical to the `v0.27.1` tag *before* overlay, so the patch
  stack is the only delta under test. Run from a copied `tests/` tree, since
  `tests/__init__.py` otherwise puts the repo root on `sys.path` and the
  in-repo `vllm/` shadows the installed wheel.

#### The fork/spawn hang (cost most of the debugging; read before re-running)

The test first hung indefinitely — no output past engine init, killed at 50 min.
`VLLM_WORKER_MULTIPROC_METHOD` defaults to `fork`; the `drafter_lora_adapters`
fixture builds a transformers+peft model in the pytest process, and the forked
EngineCore then deadlocks in `CpuGpuBuffer.__init__` at
`torch.zeros(..., pin_memory=True)`, never reaching "Starting to load model".
Fixed in the lane by setting `spawn` inside the test's existing monkeypatch
context (`get_mp_context()` re-reads the var per call, so this works).

Attribution, because it looked at first like a regression: the hang reproduces
on a **stock, unpatched v0.27.1 wheel** given the same fixture shape and no
`drafter_lora`, while the identical engine config built from a plain script
*under* the full patch stack succeeds in 86 s. So it is a harness/upstream
interaction, not the feature.

Two plausible-sounding causes that measurement killed — do not re-derive them:

- *"`torch.accelerator.empty_cache()` initializes CUDA in the parent"* — false.
  It leaves `torch.cuda.is_initialized()` False.
- *"It's the standard fork-after-CUDA-init deadlock"* — also false. CUDA was
  measured **not** initialized in the hanging run, and vLLM's
  `_maybe_force_spawn()` already auto-switches to spawn in that case. The
  trigger is something else the HF/peft load leaves in the parent.

Tooling note: `py-spy` cannot attach on this box (`ptrace_scope=1`, no
passwordless sudo). Use `PYTHONFAULTHANDLER=1` plus `kill -ABRT <pid>` to get
Python tracebacks out of a stuck EngineCore.

- Note: the dev-box editable install still reports
  `0.23.1rc1.dev917+gf7fc0ca99` — its compiled extension predates this base.
  The stack is pure Python and the tests above import from the live tree, but
  anything touching kernels needs a real rebuild first.

#### The compile-cache bug the cudagraph case exposed

Adding an `enforce_eager=False` case to the drafter e2e (the stack's
warmup/cudagraph-parity commit had never run under real graph capture) failed
immediately, and unwound into one root cause with two faces:

**`drafter_lora` was missing from `SpeculativeConfig.compute_hash()`.** That
method's docstring says to add any field that affects the computation graph, and
a drafter LoRA does — the punica tensors join the drafter forward and change its
arity. So a drafter-LoRA engine and a plain one shared a `torch.compile` cache
directory and loaded each other's artifacts:

- non-AOT piecewise → `ValueError: not enough values to unpack (expected 20, got 7)`
- AOT → `KeyError: 'weight'`

This is **not** test-only: the cache lives on disk, so a host running both
variants poisons one from the other across restarts.

The AOT face had been seen before and misdiagnosed as a torch bug ("AOT wrongly
binds the LoRA-wrapped drafter"), and worked around with
`os.environ.setdefault("VLLM_USE_AOT_COMPILE", "0")` in `VllmConfig`. That
workaround was doubly bad: it never fixed the real bug, it mutated the process
environment permanently so *any* later engine in the same process silently lost
AOT compile, and it cost drafter-LoRA users AOT for nothing.

Both are fixed: `drafter_lora` added to `compute_hash`, workaround deleted.
Proof the diagnosis is right — revert *only* the `compute_hash` fix and rerun
with `VLLM_USE_AOT_COMPILE=1`, and `KeyError: 'weight'` comes straight back.

Lesson for the next rebase: **eager-only e2e coverage hid a startup-crashing
bug for the entire life of this stack.** Keep the `[cudagraph]` case.

## Environment notes (dev box)

- FlashInfer JIT needs the CUDA toolkit; on Arch it lives at `/opt/cuda`, so
  run tests with `CUDA_HOME=/opt/cuda PATH=/opt/cuda/bin:$PATH`.
- The box also has ROCm installed, which confuses vLLM's precompiled-wheel
  autodetection; pin `VLLM_PRECOMPILED_WHEEL_LOCATION` when reinstalling.
