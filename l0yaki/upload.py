"""Publish the FINAL λ=0 corpus + audit artifacts to the operator's HF dataset repo, verify, mark READY.

Export layout (built with hard links where possible, else copies):
  data/shuffled/part_*.parquet            final training corpus (base + retained rewrites, shuffled)
  tokenized/*.ds|.ds.index|.ds.metadata   Nanotron/datatrove tokenized corpus (llama-2, '</s>' per doc)
  tokenizer/llama2/*                      the exact tokenizer (run fix_ds_metadata.py against it)
  generation/{p1,distill}/shard_*         the NEW raw per-pass outputs (+ sidecars) generated in this run
  retention/                              keep masks, retained doc_ids per pass, retention_report.json
  manifests/                              stage records, validation, smoke, engine records, release.yaml, SHA256SUMS
  README.md
Reused per-pass outputs are referenced (input repo + revision), not duplicated.
READY.json is uploaded LAST, only after every remote file's size and sha256 match the local export.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from .config import INPUT_REPO, REPO, Config, sha256_file
from .runlayout import Layout


def _link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size and os.path.samefile(src, dst):
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def build_export(cfg: Config, lay: Layout) -> Path:
    v = lay.stage_done("validated")
    if not v:
        raise RuntimeError("final validation has not passed; refusing to export")
    if lay.ns != "run":
        raise RuntimeError(f"only the production namespace can be exported (this is {lay.ns!r})")
    gv = lay.stage_done("generation_validated")
    if gv["backend"] != "vllm":
        raise RuntimeError("generation backend is not vllm; refusing to publish")
    ex = lay.root / "export"
    r = lay.root
    for p in sorted((r / "final/shuffled").glob("part_*.parquet")):
        _link(p, ex / "data/shuffled" / p.name)
    for p in sorted((r / "tokenized").glob("*")):
        if p.is_file():
            _link(p, ex / "tokenized" / p.name)
    for p in sorted(cfg.paths.llama2.glob("*")):
        if p.is_file() and not p.name.startswith("_"):
            _link(p, ex / "tokenizer/llama2" / p.name)
    for pn in ("p1", "distill"):
        for p in sorted((r / "generation" / pn).glob("shard_*")):
            _link(p, ex / "generation" / pn / p.name)
    for p in sorted((r / "retention").glob("*")):
        _link(p, ex / "retention" / p.name)
    for p in sorted((r / "_stages").glob("*.json")):
        _link(p, ex / "manifests/stages" / p.name)
    for p in sorted((r / "generation/_workers").glob("engine_*.json")):
        _link(p, ex / "manifests/engines" / p.name)
    for p in [r / "reports/FINAL_VALIDATION.json", cfg.paths.smoke / "reports/SMOKE_REPORT.json",
              cfg.paths.work / "reports/envcheck.json"]:
        if p.exists():
            _link(p, ex / "manifests" / p.name)
    shutil.copyfile(REPO / "configs/release.yaml", ex / "manifests/release.yaml")
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        commit, dirty = "unknown", "unknown"
    prov = dict(input_repo=INPUT_REPO, input_revision=cfg.input_revision, code_commit=commit, code_dirty=bool(dirty),
                release_sha256=cfg.release_sha256, model=cfg.release["model"]["hf_repo"],
                model_revision=cfg.release["model"]["revision"], lam=cfg.lam,
                reused_outputs=f"hf://datasets/{INPUT_REPO}@{cfg.input_revision}/lambda0/reusable",
                created=time.strftime("%Y-%m-%dT%H:%M:%S"))
    (ex / "manifests/provenance.json").write_text(json.dumps(prov, indent=1))
    (ex / "README.md").write_text(_card(cfg, v, prov))
    lines = []
    for p in sorted(ex.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            lines.append(f"{sha256_file(p)}  {p.relative_to(ex).as_posix()}")
    (ex / "manifests/SHA256SUMS").write_text("\n".join(lines) + "\n")
    return ex


def _card(cfg, v, prov) -> str:
    return f"""---
license: other
tags: [pretraining, rewriting, data-selection]
---
# KYS 3B / 600M — DISAGREEMENT-AWARE source selection at λ = 0 (final corpus)

Final training corpus of the λ=0 ablation: identical 10B shared raw base + rewritten strategy block retained
GLOBALLY at λ=0 (all status-2 Wikipedia-style rewrites, then distill rewrites ordered by consensus quality q
until 10B train tokens). Inputs: `{prov['input_repo']}` @ `{prov['input_revision']}`; code commit `{prov['code_commit']}`.

| | value |
|---|---:|
| rows | {v['rows']:,} |
| corpus train tokens (tokens_llama2 + 1 per doc) | {v['corpus_train_tokens']:,} |
| shared base | {v['base']['docs']:,} docs / {v['base']['train_tokens']:,} tok |
| retained wikipedia (p1) | {v['strategy']['p1']['rows']:,} / {v['strategy']['p1']['train_tokens']:,} tok |
| retained distill | {v['strategy']['distill']['rows']:,} / {v['strategy']['distill']['train_tokens']:,} tok |
| strategy overshoot vs 10B | {v['strategy_overshoot']:,} |
| tokenized tokens (no BOS, one `</s>` per non-empty doc) | {v['tokenized_tokens']:,} |

`data/shuffled/` is the training input (columns orig_doc_id, text, source_prompt, tokens_llama2).
`tokenized/` holds datatrove/Nanotron shards; run `fix_ds_metadata.py --tokenizer-dir <path to tokenizer/llama2>`
after download. See `manifests/` for every stage record, the smoke report and checksums.
"""


def upload(cfg: Config, lay: Layout) -> dict:
    from huggingface_hub import HfApi

    repo = cfg.output_repo()
    if repo.lower() == INPUT_REPO.lower():
        raise RuntimeError("refusing to write to the input repository")
    ex = build_export(cfg, lay)
    api = HfApi()
    who = api.whoami()["name"]
    lay.log(f"uploading {ex} to {repo} as HF user {who}")
    api.create_repo(repo, repo_type="dataset", private=bool(cfg.operator.get("output_private")), exist_ok=True)
    api.upload_large_folder(repo_id=repo, repo_type="dataset", folder_path=str(ex),
                            ignore_patterns=["READY.json", ".cache/**"])
    res = verify_remote(api, repo, ex)
    ready = dict(ready=True, repo=repo, verified_commit=res["commit"], files=res["files"], bytes=res["bytes"],
                 verified_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                 meaning="every file listed in manifests/SHA256SUMS matched size and sha256 on the Hub at verified_commit")
    (ex / "READY.json").write_text(json.dumps(ready, indent=1))
    info = api.upload_file(path_or_fileobj=str(ex / "READY.json"), path_in_repo="READY.json", repo_id=repo,
                           repo_type="dataset", commit_message="READY: final λ=0 corpus verified")
    ready["ready_commit"] = getattr(info, "oid", None) or api.repo_info(repo, repo_type="dataset").sha
    lay.mark_stage("uploaded", ready)
    return ready


def verify_remote(api, repo: str, ex: Path) -> dict:
    sums = {}
    for ln in (ex / "manifests/SHA256SUMS").read_text().splitlines():
        h, rel = ln.split(None, 1)
        sums[rel] = h
    sums["manifests/SHA256SUMS"] = sha256_file(ex / "manifests/SHA256SUMS")
    commit = api.repo_info(repo, repo_type="dataset").sha
    remote = {f.path: f for f in api.list_repo_tree(repo, repo_type="dataset", recursive=True, expand=True,
                                                     revision=commit) if hasattr(f, "size")}
    bad = []
    nbytes = 0
    for rel, h in sums.items():
        f = remote.get(rel)
        if f is None:
            bad.append(f"missing {rel}")
            continue
        size = (ex / rel).stat().st_size
        nbytes += size
        if f.size != size:
            bad.append(f"size {rel}")
        elif getattr(f, "lfs", None):
            if f.lfs.sha256 != h:
                bad.append(f"sha256 {rel}")
        else:
            from huggingface_hub import hf_hub_download

            p = hf_hub_download(repo, rel, repo_type="dataset", revision=commit)
            if sha256_file(p) != h:
                bad.append(f"sha256 {rel}")
    if bad:
        raise RuntimeError(f"remote verification failed for {len(bad)} files, e.g. {bad[:5]}; re-run `l0 run` to resume")
    return dict(commit=commit, files=len(sums), bytes=nbytes)
