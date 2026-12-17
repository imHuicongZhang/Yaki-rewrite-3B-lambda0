# λ=0 rewriting completion: technical handoff

This document is self-contained: someone holding only this repository and access to the HF input dataset can finish the corpus.

## 1. The experiment

*Know Your Sources: Data Selection Matters when Rewriting for Data-Constrained Pretraining* (`Know_Your_Sources.pdf`, sha256 `a7aed70a…81b5`; page header "Under review as a conference paper at ICLR 2027", anonymous submission, PDF dated 2026-09-26), 3B model, 600M-document pool.

- **Selection:** the disagreement-aware strategy selects source documents by u = q + λ√v, where q is the mean and v the variance of three quality percentiles (fastText, FineWeb-Edu, ModernBERT). The paper uses λ=0.5.
- **This ablation** sets **λ=0**. The selection was already made: 10,236,834 documents and 20,000,000,790 train tokens, doc_ids sha256 `192569dd…5075`. This repository never changes it.

Every selected document is rewritten twice with Qwen2.5-7B-Instruct, once per prompt:

| pass | prompt file | sha256 | md5 |
|---|---|---|---|
| `p1` (Wikipedia-style rephrasing, grounded) | `prompts/wikipedia_style_rephrasing_grounded.md` | `b83360f326a0f41834b48d2248344be29aaf4c3fa051dea3e81b539a8201d179` | `bca104fe6e298615e5ccb9c9c747073b` |
| `distill` | `prompts/distill/distill_prompt.txt` | `b2e5ed20f5a6f0f9fda38d27abfbb32dd296abe7e161d711a41a434a7b325e41` | `538700534e99d5e80b268fd9b2408b48` |

The final corpus is:
- the shared 10B base (identical for every 3B setting), **plus**
- ≈10B retained rewritten tokens: all status-2 `p1` outputs, then `distill` outputs by u descending until the budget is met.

At λ=0 the u key equals q, bit for bit.

## 2. What is already done and what is left

95% of the λ=0 documents were rewritten in the original 3B production run (λ=0.5 disagreement-aware, quality-first, or diversity-oriented). Those outputs were produced by:
- the same code (commit e7c6f27), model revision and prompt bytes;
- the same decoding and runtime (vLLM 0.22.0).

They are reused **unchanged**.

| | docs | pass tasks |
|---|---:|---:|
| A: shared with λ=0.5, reuse disagreement-aware outputs | 9,099,549 | — |
| B: λ=0 only, reuse quality-first / diversity-oriented outputs | 591,716 | — |
| C: never rewritten, **generate both passes** | **545,569** (1.05B source tokens) | **1,091,138** (110 units) |

Of the reused records:
- `p1`: 9,662,089 are retainable (status 2); 9,149 hit the input drop (status 0) and 20,027 the length cap (status 1).
- `distill`: 9,669,393 retainable; 11,211 status 0; 10,661 status 1.

Statuses 0 and 1 are completed attempts and are never retained, exactly as in production. The full accounting is in `manifests/reconciliation.json` in the input package.

**Reuse rule.** Per document: the first of DA > QF > DIV whose selection contains it; both passes come from that setting.

**Validation of reused records:**
- the original text is byte-compared;
- every Llama-2 count is recomputed;
- the Qwen templated length is re-checked on a 1/97 sample;
- 0 problems were found.

**Repeated greedy generation is not byte-reproducible.** Batch-dependent reduction order means only 13–16% of identical-input generations in production were byte-identical, although status and lengths agree. Hence reuse is preferred, and new outputs are judged statistically.

## 3. Pipeline (`./run.sh`)

| stage | what | key checks |
|---|---|---|
| fetch | `snapshot_download` of `wytro/3B-rewrite` at the **pinned commit** `81af93f5…` (3,207 data files, 39.4 GB); Qwen2.5-7B-Instruct at `a09a35458c702b33eeacc393d103063234e8bc28` | `manifests/SHA256SUMS` itself pinned by digest `93b87be3…` in `release.yaml`; `INPUTS_READY.json` must name that digest and data revision `59901dc7…`; strict sums parsing (no duplicates, absolute or `..` paths); exact file count and bytes; every file sha256; stale extra files in the consumed directories refused; a cache from another revision refused; table schemas checked; inputs set read-only |
| smoke gate | needs the **latest** `./run.sh smoke` attempt to have passed, under the same `release.yaml`, inputs and vLLM/torch/transformers | the smoke evidence itself is verified: sha256 of the report and of both passes' outputs and sidecars (all required in the record), the report equal to the record, every required check present and ok, sidecars bound to the attempt, runtime and backend; starting a new attempt revokes the previous pass at once; every production worker re-checks the gate before loading the model and again against its own GPU class, compute capability, attention backend and effective engine (Slurm workers included); a GPU-count change does not need a new smoke |
| generate | one TP=1 worker per allocated GPU; `gpus` are ordinals **within** the allocation (`CUDA_VISIBLE_DEVICES`, indices or UUIDs); units = (pass, 10k-doc shard) claims in shared storage | each worker must see exactly one CUDA device; engine kwargs exactly production's; effective values read back and compared, failing closed when a value cannot be read; `quantization=None`; bf16; the attention backend vLLM actually chose is parsed from the worker's own log and recorded |
| validate_generation | every unit present, task hash matches, rows = input rows | |
| merge | 1,024 shards per pass: reused records plus new records, aligned with the selection | each doc exactly once per pass |
| strip | production `strip_shard` (p1 prefix and instruction leak; distill 120-character preamble) | reused rows must reproduce production's stripped counts exactly |
| retain | `sort_key_values("u", ft, fw, mb, lam=cfg.lam)` (λ=0 → q) + `assemble_flat(..., "pass1_then_key")`, global | key == q == package `u_lambda0`; report overshoot/shortfall |
| assemble | strategy rows labelled `wikipedia` / `distill` | no cross-prompt dedup (production rule) |
| base | copy the shared base | sha256 against the package manifest |
| shuffle | `check_no_overlap`, then `bucketed_shuffle(seed 42, 16 buckets, 500k rows/part)` | row and token conservation |
| tokenize | vendored Nanotron `preprocess_data_parquet.py` (datatrove 0.5.0, Llama-2, `</s>` appended, no BOS) + `fix_ds_metadata.py` | exact token totals; every doc ends in id 2; no doc starts with BOS; a sample re-encoded exactly |
| validate_final | `FINAL_VALIDATION.json` | |
| final corpus check | `corpus_check` inside validate_final, independent of every stage record | wikipedia/distill rows == selection[keep mask] exactly (per-shard doc_id order checked against the selection first), original rows == the pinned base exactly once, nothing else; exact sorted doc_ids per label + an order-independent digest of (label, doc_id, tokens, text); dual-prompt docs allowed, no cross-prompt dedup |
| upload | to `output_repo` (must be in the logged-in user's own namespace or one of their orgs; never the input repo) with `output_private` (a YAML boolean) | the export is an explicit payload list taken from the stage records (no Hub cache, no `READY.json`, no stale files in `SHA256SUMS`); token must have write scope; an existing repo's visibility must match and is never changed; foreign files refuse the upload; the full remote set is checked by size, LFS sha256 and git blob id; every occupied path of the export must already match by size and hash (nothing is overwritten; exact partial uploads are not re-sent); the transfer cache is bound to destination and export; `READY.json` (exact canonical bytes) is committed **last** with a parent-commit guard; then the live head must be that READY commit, its parent the verified commit, both trees exactly the payload; a later run re-verifies the live repo before answering with the receipt and stops on a changed target or drift. Before production work, a read-only `preflight` checks login, namespace, confirmed write grant, visibility and foreign files (not for `--no-upload` or smoke). Limit: `upload_large_folder` has no parent guard, so a third party writing one of the export's own paths during the transfer is detected afterwards, not prevented |

**Budgets.** The source selection is 20.0B train tokens. Retention targets 10e9 rewritten train tokens (Σ(tokens+1)), with whole documents and stopping at the first sum ≥ target. With the 10B base the corpus is ≈20B.

The "+1" per document is the `</s>` appended by the tokenizer. Documents whose stripped text is empty stay in the parquet but produce no tokens; production had 8 of these. They are reported.

**Expected outcome (projection).** Pass 1 gives ≈6.8B tokens and distill fills ≈3.2B of the ≈5.3B available, so no shortfall is expected. Overshoot is below one document.

## 4. Resumability

- **Atomic writes:** every unit and stage writes to a temporary name and renames into place.
- **Stage records** (`<WORK_ROOT>/run/_stages/*.json`) are bound to the namespace, stage, release.yaml sha256, input identity (revision and `SHA256SUMS` digest), the digests of the records they depend on, the post-processing runtime, and an inventory (size and sha256) of every file the stage produced. A record is trusted only if all of these still hold; downstream stages and the publisher re-check the inventories (a deep, hashing check before export). An untrusted record is moved to `_stages/invalid/` with the reason and only that stage and its dependents are recomputed; valid upstream results are kept.
- **One controller:** `./run.sh` and `./run.sh smoke` hold a controller claim on the namespace, so two controllers cannot interleave stages.
- **Claims:**
  - exclusive-create files with a heartbeat every 300 s, considered stale after 1800 s;
  - a dead worker on the same host is detected immediately by pid, process start time and boot id (a reused pid or a zombie counts as dead);
  - Slurm jobs are checked with `squeue`.
- **Interrupted units** are re-done. A finished unit whose task hash (prompt, model, engine, sampling, input sha256, runtime) differs is an **error**, never a silent regeneration. A finished unit whose output bytes no longer match its sidecar is moved to `generation/_quarantine/` and regenerated.
- **Worker count:** changing the number of GPUs changes only throughput; the set of units is fixed. Tests show 1 interrupted worker plus a resume, and 3 concurrent workers, give byte-identical outputs with the mock backend.
- **Restart:** re-running `./run.sh` skips completed stages, after checking every stage record DEEPLY (sha256 of every artifact). Artifacts that no longer match are moved to `<ns>/_quarantine/<time>/` (with `WHY.txt`, never deleted) and only what depends on them is recomputed; an inconsistent existing output can therefore never be resumed from, nor block a recomputation. Every positional retention mask is applied only after the shard's doc_ids were compared with the selection, row by row.
- **Status files:** `STATUS.md`, `state.json`, `HANDOFF.md` and `RUNBOOK.md` under `<WORK_ROOT>` are rewritten after every stage and by `./run.sh status`. They give counts, workers, the last error and the next action.

## 5. Environment

The lock is the production runtime: Python 3.11, vLLM 0.22.0, torch 2.11.0 (CUDA 13.0), transformers 4.57.6, plus datatrove 0.5.0.
- It is installed from hash-pinned wheels into `<WORK_ROOT>/envs/rewrite` by `scripts/create_env.sh`.
- No source builds and no resolver.
- Every pin has manylinux aarch64 and x86_64 wheels.

**GB200 notes:**
- The driver must be ≥ R580 for CUDA 13.
- The vLLM and torch wheels contain sm_100 kernels.
- The production attention backend (FlashAttention-3, Hopper-only) does not exist on Blackwell, so vLLM picks another. This is the one expected departure; the smoke report records it.

Details: `reports/ENVIRONMENT_GB200.md` in the input package. That report is frozen with the input package (revision `81af93f5`) and describes the **original 196-pin lock**. This code pins **201** packages: the same 196 unchanged, plus pandas 2.3.3, python-dateutil 2.9.0.post0, six 1.17.0, pytz 2025.2 and tzdata 2025.2, which the vendored strip step needs (audit 2026-12-16). `requirements/runtime.lock.txt` is authoritative.

## 6. Tests

`scripts/run_tests.sh`, on CPU. The mock generation backend is labelled and can never be exported.

| test file | what it covers |
|---|---|
| `test_static.py` | placeholder and credential rejection; no preparer-site paths in runtime files; λ audit (hidden default 0.5 never used; key == q); prompt bytes and hashes; chat template and token overheads (150/185); distill reads original text; WRAP prompts unreachable |
| `test_e2e_mock.py` | resume after interrupt and SIGKILL (including a worker killed while holding a claim); 1 vs 2 vs 3 workers byte-identical; task-hash changes refused; corrupted units quarantined and regenerated; targeted recovery of one stage; full post-processing; independent re-implementation of λ=0 retention including ties and a partial distill top-up; tokenization (EOS, no BOS, exact counts); idempotent resume; mock never exportable |
| `test_followup.py` | the 2026-12-17 follow-up (OBS1–7): same-size doc_id substitution and merged-shard edits repaired; consistently recorded id swaps refused; final corpus check against text, ids, swaps, omit+repeat, labels, tokens, base repeats, foreign ids, and the clean dual-prompt corpus; smoke evidence (same-size report, sidecar and output edits, required artifacts, failed checks, interruption, worker enforcement); destination (conflicting README/LFS files, exact partial resume, changed target or visibility, transfer cache, drift, forged or replaced READY, read-only preflight, production switch) |
| `test_gates.py` | the smoke gate refuses no-smoke, mock or other-release records; the mock backend cannot write the production namespace |
| `test_audit_fixes.py` | the 2026-12-16 audit: pandas pinned and the vendored strip working on int32 tables; explicit export payload; fake-Hub upload with interruptions (during upload, after verification, after remote READY), identity, token scope, visibility, foreign files and the parent-commit guard; stage-record binding (marker-only records, same-size corruption, upstream changes, controller lock); smoke attempts and device/engine/runtime binding; input-cache verification (empty, truncated, stale, corrupt, partial, other revision, unsafe sums lines); GPU ordinal mapping (indices and UUIDs) for local and Slurm; effective-engine and envcheck failing closed; liveness (zombies, reused pids); operator-file parsing |
| `test_retention_reference.py` | *preparer site only*: the retention path reproduces production DA (λ=0.5) retained ids for both passes and the total 10,000,000,041 exactly |

**Still to confirm on the GB200** (CPU tests cannot show these):
- environment creation on aarch64 (the wheel set resolves binary-only for cp311 aarch64; installing and importing it has not been tried on aarch64);
- `./run.sh smoke`: real generation, the attention backend actually selected on sm_100 and the effective-engine read-back;
- for Slurm: that each array task sees exactly one GPU and passes the smoke gate;
- throughput;
- the full run.

## 7. Resources

| item | size |
|---|---|
| Input download | ≈37 GB |
| Model | ≈15 GB |
| Environment | ≈9 GB (measured on x86_64) |
| Run peak | merged and stripped copies ≈40 GB, final parquet ≈32 GB, shuffled ≈32 GB, tokenized ≈40 GB |
| Recommended free space | **≥400 GB** (`envcheck` enforces it) |
| GPU | ≈29 GPU-hours of generation measured on H100/H200 (19–36), plus start-up |
| CPU post-processing | several hours with ≥16 cores and ≥64 GB RAM (the shuffle uses bounded memory: 16 buckets) |
