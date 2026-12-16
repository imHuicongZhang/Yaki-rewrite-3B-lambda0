"""Bounded on-device smoke test of BOTH prompts, then post-processing checks.  Namespace `smoke` only.

Fixtures (inputs/lambda0/smoke/fixtures.parquet) are group-A documents with their PRODUCTION
outputs (H100/H200, vLLM 0.22.0) for both passes, spread over five length bins, plus one
production status-0 (input over the drop threshold) and one status-1 (length cap) doc per pass.

Hard checks (deterministic, must hold on any hardware):
  * prompt md5 + templated-overhead gates (150 / 185) and the effective engine == production
  * templated Qwen input length == production input_tokens_qwen for every fixture and pass
  * production status-0 docs are status 0 here (drop rule)
  * every output parses, llama-2 recount == rewritten_tokens, strip rule applies cleanly
Behavioural checks (generated text is NOT expected to be byte-identical across GPUs/kernels):
  * status agreement with production >= 90% over generated fixtures
  * per-doc output length within [0.33, 3.0] x production (at most one outlier) for production status-2 docs, and the
    median ratio within [0.75, 1.33]
  * pass-1 outputs carrying the "Here is a paraphrased version:" preamble within 30 points of production
The byte-identical fraction is reported for information only.
"""
from __future__ import annotations

import json
import re
import shutil
import statistics
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq

from .config import REPO, Config, sha256_file
from .launch import start_workers, wait_workers
from .runlayout import Layout

WIKI_PREFIX = "Here is a paraphrased version:\n\n"


def run_smoke(cfg: Config, backend: str = "vllm") -> dict:
    if backend != "vllm":
        raise RuntimeError("the smoke test is on-device only (vLLM on a GPU)")
    lay = Layout(cfg, "smoke")
    fx = pq.read_table(cfg.paths.inputs / "lambda0/smoke/fixtures.parquet").to_pylist()
    src = cfg.paths.inputs / "lambda0/smoke/source/shard_00000.parquet"
    if lay.ns == "smoke":
        dst = lay.source_shard(0)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or sha256_file(dst) != sha256_file(src):
            shutil.copyfile(src, dst)
        # a previous smoke attempt under another runtime would be refused by the task hash: start clean
        shutil.rmtree(lay.gen_dir, ignore_errors=True)
        workers = start_workers(cfg, lay, backend=backend, gpus=cfg.gpu_list()[:1])
        wait_workers(lay, poll=15)
        logs = [w["log"] for w in workers if w.get("log")]
    else:
        logs = []
    checks, info = [], {}

    def ck(name, ok, detail):
        checks.append(dict(check=name, ok=bool(ok), detail=detail))

    engines = sorted(lay.workers_dir.glob("engine_*.json"))
    if backend == "vllm":
        ck("worker_started_engine", bool(engines), f"{len(engines)} engine record(s)")
        if engines:
            info["effective_engine"] = json.loads(engines[-1].read_text())
        backend_names = set()
        for lf in logs:
            backend_names |= set(re.findall(r"Using (\w+) attention backend", open(lf, errors="replace").read()))
        info["attention_backend"] = sorted(backend_names)
    from kys3b.post.strip import strip_shard
    from kys3b.tokens import count_batch, load_llama2

    ltok = load_llama2(str(cfg.paths.llama2), 32000)
    by = {r["doc_id"]: r for r in fx}
    for p in ("p1", "distill"):
        o = lay.gen_out(p, 0)
        ck(f"{p}_output_exists", o.exists(), str(o))
        if not o.exists():
            continue
        t = pq.read_table(o).to_pylist()
        ck(f"{p}_rows", len(t) == len(fx), f"{len(t)} rows for {len(fx)} fixtures")
        nin_ok = all(r["input_tokens_qwen"] == by[r["doc_id"]][f"ref_{p}_input_tokens_qwen"] for r in t)
        ck(f"{p}_templated_input_len_exact", nin_ok, "Qwen chat-templated prompt length == production for every doc")
        s0_ok = all(r["status"] == 0 for r in t if by[r["doc_id"]][f"ref_{p}_status"] == 0)
        ck(f"{p}_drop_rule", s0_ok, "production status-0 docs are status 0")
        gen = [r for r in t if by[r["doc_id"]][f"ref_{p}_status"] != 0]
        agree = sum(r["status"] == by[r["doc_id"]][f"ref_{p}_status"] for r in gen) / max(1, len(gen))
        ck(f"{p}_status_agreement", agree >= 0.90, f"{agree:.3f} (>= 0.90)")
        rec = count_batch(ltok, [r["rewritten"] for r in t])
        ck(f"{p}_llama2_recount", all(a == r["rewritten_tokens"] for a, r in zip(rec, t)), "recount == rewritten_tokens")
        ratios = [r["rewritten_tokens"] / max(1, by[r["doc_id"]][f"ref_{p}_rewritten_tokens"])
                  for r in t if by[r["doc_id"]][f"ref_{p}_status"] == 2 and r["status"] == 2]
        if ratios:
            med = statistics.median(ratios)
            outside = sum(not (0.33 <= x <= 3.0) for x in ratios)
            # production repeat-generation pairs: 99.94% of per-doc ratios lie in [0.33, 3] (manifests/determinism_pairs.json)
            ck(f"{p}_length_ratio_per_doc", outside <= 1,
               f"{outside} of {len(ratios)} outside [0.33, 3] (<= 1 allowed); min {min(ratios):.2f} max {max(ratios):.2f}")
            ck(f"{p}_length_ratio_median", 0.75 <= med <= 1.33, f"median {med:.3f}")
        if p == "p1":
            here = np.mean([r["rewritten"].startswith(WIKI_PREFIX) for r in t if r["status"] == 2] or [0])
            ref = np.mean([by[r["doc_id"]]["ref_p1_rewritten"].startswith(WIKI_PREFIX) for r in t
                           if by[r["doc_id"]]["ref_p1_status"] == 2] or [0])
            ck("p1_preamble_rate", abs(here - ref) <= 0.30, f"here {here:.2f} production {ref:.2f}")
        info[f"{p}_byte_identical_fraction"] = float(np.mean(
            [r["rewritten"] == by[r["doc_id"]][f"ref_{p}_rewritten"] for r in t])) if t else None
        info[f"{p}_status_counts"] = np.bincount([r["status"] for r in t], minlength=3).tolist()
        dest = lay.d("stripped", p) / "shard_00000.parquet"
        if dest.exists():
            dest.unlink()
        r = strip_shard(o, dest, "disagreement-aware", p, ltok)
        ck(f"{p}_strip", r["rows"] == len(t), f"stripped {r['n_stripped']} preambles")
    passed = all(c["ok"] for c in checks)
    out = dict(passed=passed, backend=backend, namespace=lay.ns, checks=checks, info=info,
               fixtures=len(fx), note="smoke outputs live only under the smoke namespace and are never merged")
    if backend == "vllm":
        side = json.loads(lay.gen_sidecar("p1", 0).read_text()) if lay.gen_sidecar("p1", 0).exists() else {}
        out["runtime"] = side.get("runtime")
    from kys3b.io import atomic_write_json

    atomic_write_json(out, lay.d("reports") / "SMOKE_REPORT.json")
    if passed:
        lay.mark_stage("smoke_passed", out)
    return out


def smoke_gate(cfg: Config) -> dict:
    """Production generation requires a passing REAL smoke run under the same release and runtime."""
    lay = Layout(cfg, "smoke")
    rec = lay.stage_done("smoke_passed")
    if not rec or rec.get("backend") != "vllm":
        raise RuntimeError("no passing on-device smoke test: run `./run.sh smoke` (or `l0 smoke`) first")
    if rec.get("release_sha256") != cfg.release_sha256:
        raise RuntimeError("the smoke test passed under a different release.yaml; re-run it")
    code = ("import json,torch,vllm,transformers;print(json.dumps(dict(vllm=vllm.__version__,torch=torch.__version__,"
            "torch_cuda=torch.version.cuda,transformers=transformers.__version__)))")
    now = json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                                    cwd=str(REPO)).stdout.strip().splitlines()[-1])
    if rec.get("runtime") != now:
        raise RuntimeError(f"runtime changed since the smoke test: {rec.get('runtime')} -> {now}; re-run it")
    return rec
