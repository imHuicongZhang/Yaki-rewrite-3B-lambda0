# Yaki-rewrite-3B-lambda0

This repository finishes the **λ=0 rewritten corpus** for the *Know Your Sources* 3B experiment (600M-doc pool) on a GPU node, then tokenizes it for Nanotron and uploads it. It does no training.

## What it does

Inputs are pinned to commit `81af93f545b43fcb869ede2535c6821adf3f5552` of the HF dataset `wytro/3B-rewrite`, which is read-only here. Your HF account needs read access to it.

1. **Generate:** rewrite the 545,569 documents that were never rewritten, with both production prompts. Qwen2.5-7B-Instruct, bf16, greedy decoding, the production prompts byte-for-byte, and distill applied to the **original** text.
2. **Merge:** combine the new outputs with the 9.69M production rewrites already in the package.
3. **Retain:** apply the production strip rules, then **global λ=0 retention**:
   - keep every status-2 Wikipedia output;
   - top up with distill outputs in q order until 10B train tokens;
   - whole documents only; overshoot or shortfall is reported, never padded.
4. **Assemble:** add the shared 10B base exactly once.
5. **Shuffle and tokenize** with the 3B recipe: seed 42, Llama-2 tokenizer, `</s>` appended, no BOS.
6. **Validate and upload** to *your* HF dataset repo.

## Quick start

```bash
git clone https://github.com/imHuicongZhang/Yaki-rewrite-3B-lambda0 && cd Yaki-rewrite-3B-lambda0
cp configs/operator.template.yaml configs/operator.yaml   # fill in the <PLACEHOLDERS>
export HF_TOKEN=...     # or a normal `hf auth login`; never put a token in any file of this repo
./setup.sh            # checks the host, builds <WORK_ROOT>/envs/rewrite, downloads and verifies inputs and model
./run.sh smoke        # on-device smoke test of both prompts (required before production)
./run.sh              # the whole pipeline; re-run the same command to resume after any interruption
./run.sh status       # progress, workers, failures, next action (also in <WORK_ROOT>/STATUS.md)
./run.sh stop         # stop this host's workers; ./run.sh resumes
```

### Placeholders

`configs/operator.yaml` is the **only** file you edit. Every command refuses to start while any placeholder is unresolved.

| key | meaning |
|---|---|
| `work_root: <WORK_ROOT>` | One directory with ≥400 GB free. Everything (environment, inputs, model, caches, outputs, logs) goes under it. |
| `gpus: "<GPU_IDS>"` | e.g. `"0,1,2,3"`. Ordinals **within your allocation**: if `CUDA_VISIBLE_DEVICES` is set (by Slurm or by you, indices or UUIDs), `0` means its first entry. One single-GPU worker per id (tensor parallel is always 1). |
| `output_repo: <YAKI_HF_NAMESPACE>/<OUTPUT_DATASET_NAME>` | Your HF dataset repo for the final corpus: in your own namespace or one of your orgs, never the input repo. An existing repo must hold nothing but this export. |
| `output_private: <true_or_false>` | Required, an unquoted YAML boolean. Used when the repo is created; an existing repo must already have this visibility (the tool never changes it). |
| `launcher`, `slurm.*`, `cpu_workers`, `wandb` | Optional. Local processes by default, or a Slurm array. |

Everything scientific (model, prompts, decoding, λ, budgets, seed, tokenizer) is fixed in `configs/release.yaml` and checked at start-up.

## Layout

```
configs/      release.yaml (fixed, pinned) · operator.template.yaml (yours to fill)
l0yaki/       cli · config · envcheck · fetch · generate · launch · liveness · smoke · post · runlayout · inputs_schema · upload · state
vendor/       kys3b_c593e44  (production rewriting/post-processing code, verbatim)
              nanotron_f9dee35d (3B tokenization tools, verbatim, Apache-2.0)   + PROVENANCE.json
requirements/ runtime.lock.txt (production freeze + datatrove) · per-arch hash locks · test.txt
scripts/      create_env.sh · run_tests.sh
prep/         preparer-side scripts that built the HF input package (not used at run time)
tests/        CPU tests (mock generation backend, clearly labelled) + the production reference test
docs/         TECHNICAL_HANDOFF.md
```

`docs/TECHNICAL_HANDOFF.md` has the full technical description: provenance, counts, invariants, resumability, what is tested, and what must still be confirmed on the GB200.
