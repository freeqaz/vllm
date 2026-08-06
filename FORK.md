# freeqaz/vllm fork notes

This fork of [vllm-project/vllm](https://github.com/vllm-project/vllm) carries a
19-commit patch stack, primarily the **drafter-LoRA MVP** (per-request LoRA on
the speculative-decoding draft model). This file documents the branch layout,
the patch stack, and the procedure for rebasing onto new upstream releases.

## Branch layout

| Branch | Base | Role |
| --- | --- | --- |
| `main` | tag `v0.26.0` | **Canonical (default branch).** `fork-v0.26.0` was landed here 2026-08-06 via `merge --no-ff`; tree verified identical to the lane tip. New work happens here. |
| `fork-v0.26.0` | tag `v0.26.0` | Landed lane, kept for the branch boundary. |
| `fork-consolidated` | `bc44f9feb` (`v0.23.1rc0-967-gbc44f9feb`) | Frozen. Full patch stack on the original development base, kept as the known-good pre-rebase reference. |

Superseded branches (`lora-unconsumed-adapter-guard`,
`feat/drafter-lora-mvp`, `fix/gemma4-unified-text-global-headdim`,
`fix/spec-decode-shared-embed-stale-lora`) are all patch-equivalent subsets of
`fork-consolidated` — verified with `git cherry` (every commit reported `-`).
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
3. **LoRA robustness** (4 commits): bare `model.` prefix fallback for
   `language_model` wrappers (mirror of upstream PR #49525), `None` group
   members tolerated in `expand_packed_lora` (mirror of upstream PR #47640),
   and a fail-loud guard for adapter tensors no module consumes.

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
As of 2026-08-06 neither had merged (checked against `origin/main`).

## Why a stable tag, not a main commit

`fork-v0.26.0` targets the release tag rather than a recent `origin/main`
commit because:

- Tags are fixed, CI-validated points with published wheels
  (`VLLM_USE_PRECOMPILED` works against them).
- Release tags live on release branches, not on `main` — `v0.26.0` is *not* an
  ancestor of `origin/main`. Basing on a main commit would mean carrying an
  unreleased, unvalidated snapshot (~713 commits past the v0.26.0 branch
  point at the time of the rebase).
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
   - `tests/v1/e2e/spec_decode/test_lora_with_spec_decode.py -k drafter` (slow;
     builds a LoRA adapter and runs full spec-decode inference)
4. **Parity of failures** — any failure on the new base must be reproduced on
   the old base before being written off as environmental.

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

## Environment notes (dev box)

- FlashInfer JIT needs the CUDA toolkit; on Arch it lives at `/opt/cuda`, so
  run tests with `CUDA_HOME=/opt/cuda PATH=/opt/cuda/bin:$PATH`.
- The box also has ROCm installed, which confuses vLLM's precompiled-wheel
  autodetection; pin `VLLM_PRECOMPILED_WHEEL_LOCATION` when reinstalling.
