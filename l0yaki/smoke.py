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

Attempt binding (fail closed):
  * starting an attempt FIRST moves any previous smoke_passed record to _stages/history/ and writes
    _stages/smoke_attempt.json {attempt_id, status: running}; a crash leaves status running -> no pass
  * a pass is recorded only for that attempt_id, with release/input identity, runtime versions, the device
    class (name, compute capability), the effective engine and the attention backend vLLM selected
  * smoke_gate() accepts only: latest attempt passed AND smoke_passed names that attempt AND its stage
    binding/artifacts are intact AND the runtime is the same; production workers (local or Slurm) call it
    again after loading the engine with their own device/engine/backend, which must match
  * the number of GPUs is not part of the binding: changing `gpus` needs no new smoke test
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import time
import uuid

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
    with lay.controller():
        attempt = begin_attempt(lay)
        try:
            out = _run_smoke(cfg, lay, backend, attempt)
        except BaseException as e:
            end_attempt(lay, attempt, "failed", f"{type(e).__name__}: {e}")
            raise
        end_attempt(lay, attempt, "passed" if out["passed"] else "failed",
                    None if out["passed"] else [c for c in out["checks"] if not c["ok"]])
        return out


def _attempt_path(lay: Layout):
    return lay.stage_dir / "smoke_attempt.json"


def begin_attempt(lay: Layout) -> str:
    from kys3b.io import atomic_write_json

    from .liveness import my_identity

    prev = lay.stage_dir / "smoke_passed.json"
    if prev.exists():          # invalidate the old success BEFORE anything else can fail
        os.replace(prev, lay.d("_stages", "history") / f"smoke_passed.{time.strftime('%Y%m%dT%H%M%S')}.json")
    attempt = uuid.uuid4().hex
    atomic_write_json(dict(attempt_id=attempt, status="running", started=time.strftime("%Y-%m-%dT%H:%M:%S"),
                           **my_identity()), _attempt_path(lay))
    lay.log(f"smoke attempt {attempt} started (any previous pass is no longer valid)")
    return attempt


def end_attempt(lay: Layout, attempt: str, status: str, detail) -> None:
    from kys3b.io import atomic_write_json

    cur = json.loads(_attempt_path(lay).read_text())
    if cur.get("attempt_id") != attempt:
        raise RuntimeError("another smoke attempt replaced this one; refusing to record a result")
    cur.update(status=status, ended=time.strftime("%Y-%m-%dT%H:%M:%S"), detail=detail)
    atomic_write_json(cur, _attempt_path(lay))


def _run_smoke(cfg: Config, lay: Layout, backend: str, attempt: str) -> dict:
    fx = pq.read_table(cfg.paths.inputs / "lambda0/smoke/fixtures.parquet").to_pylist()
    src = cfg.paths.inputs / "lambda0/smoke/source/shard_00000.parquet"
    dst = lay.source_shard(0)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or sha256_file(dst) != sha256_file(src):
        shutil.copyfile(src, dst)
    # outputs of an earlier attempt are never reused: kept aside, the attempt starts clean
    if lay.gen_dir.exists():
        os.replace(lay.gen_dir, lay.d("_attempts") / f"generation.{time.strftime('%Y%m%dT%H%M%S')}")
    for d in ("stripped", "reports"):
        if (lay.root / d).exists():
            shutil.rmtree(lay.root / d)
    workers = start_workers(cfg, lay, backend=backend, gpus=cfg.gpu_list()[:1],
                            extra_env=dict(L0_SMOKE_ATTEMPT=attempt))
    wait_workers(lay, poll=15)
    checks, info = [], {}

    def ck(name, ok, detail):
        checks.append(dict(check=name, ok=bool(ok), detail=detail))

    from .generate import check_effective

    engines = [json.loads(e.read_text()) for e in sorted(lay.workers_dir.glob("engine_*.json"))]
    engines = [e for e in engines if e.get("smoke_attempt") == attempt]
    ck("worker_started_engine", len(engines) == 1, f"{len(engines)} engine record(s) for attempt {attempt[:8]}")
    eng = engines[0] if engines else {}
    eff = eng.get("effective_engine") or {}
    info["effective_engine"] = eff
    info["device"] = eng.get("device")
    info["attention_backend"] = eff.get("attention_backend")
    bad = check_effective(cfg, eff) if eff else ["no engine record"]
    ck("effective_engine_matches_production", not bad, "; ".join(bad) or "all fixed + effective settings match")
    ck("attention_backend_recorded", bool(eff.get("attention_backend")),
       f"vLLM selected {eff.get('attention_backend')!r} on {eff.get('device')} sm_{''.join(map(str, eff.get('capability') or []))}")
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
        else:                       # never silently skipped: no comparable status-2 pair is itself a failure
            ck(f"{p}_length_ratio_per_doc", False, "no fixture is status 2 both here and in production")
            ck(f"{p}_length_ratio_median", False, "no fixture is status 2 both here and in production")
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
    sides = [json.loads(lay.gen_sidecar(p, 0).read_text()) for p in ("p1", "distill") if lay.gen_sidecar(p, 0).exists()]
    rts = {json.dumps(x.get("runtime"), sort_keys=True) for x in sides} | {json.dumps(eng.get("runtime"), sort_keys=True)}
    ck("single_runtime", len(rts) == 1 and len(sides) == 2, f"{len(rts)} runtime(s) across engine record and sidecars")
    passed = all(c["ok"] for c in checks)
    out = dict(passed=passed, backend=backend, namespace=lay.ns, checks=checks, info=info, attempt_id=attempt,
               fixtures=len(fx), runtime=eng.get("runtime"), device_class=_device_class(eff),
               engine_binding=_engine_binding(eff), host=socket.gethostname(),
               note="smoke outputs live only under the smoke namespace and are never merged")
    missing = sorted(set(REQUIRED_CHECKS) - {c["check"] for c in checks})
    if missing:
        checks.append(dict(check="required_checks_present", ok=False, detail=f"missing {missing}"))
        out["passed"] = passed = False
    from kys3b.io import atomic_write_json

    from .runlayout import inventory

    atomic_write_json(out, lay.d("reports") / "SMOKE_REPORT.json")
    if passed:
        lay.mark_stage("smoke_passed", out, inventory([lay.root / r for r in required_artifacts()], lay.root))
    return out


PASS_CHECKS = ("output_exists", "rows", "templated_input_len_exact", "drop_rule", "status_agreement", "llama2_recount",
               "length_ratio_per_doc", "length_ratio_median", "strip")
REQUIRED_CHECKS = ("worker_started_engine", "effective_engine_matches_production", "attention_backend_recorded",
                   "single_runtime", "p1_preamble_rate") + tuple(f"{p}_{c}" for p in ("p1", "distill") for c in PASS_CHECKS)


def required_artifacts() -> list[str]:
    """Relative to the smoke namespace root: the evidence a pass must carry, every file sha256-bound."""
    return (["reports/SMOKE_REPORT.json"] + [f"generation/{p}/shard_00000.{e}" for p in ("p1", "distill")
                                              for e in ("parquet", "json")])


BINDING_KEYS = ("tensor_parallel_size", "max_model_len", "gpu_memory_utilization", "max_num_batched_tokens",
                "enable_prefix_caching", "enable_chunked_prefill", "kv_cache_dtype", "quantization", "dtype",
                "cudagraph_mode", "attention_backend")


def _device_class(eff: dict) -> dict:
    return dict(device=eff.get("device"), capability=eff.get("capability"))


def _engine_binding(eff: dict) -> dict:
    return {k: (str(eff.get(k)) if eff.get(k) is not None else None) for k in BINDING_KEYS}


class SmokeGateError(RuntimeError):
    pass


def smoke_gate(cfg: Config, engine: dict | None = None, runtime: dict | None = None) -> dict:
    """Production generation requires the LATEST smoke attempt to have passed, on-device, under the same
    release, inputs, runtime -- and, when `engine` is given (inside a worker), the same device class,
    effective engine and attention backend."""
    lay = Layout(cfg, "smoke")
    fix = " Run `./run.sh smoke` on the GPU type that will do the production run."
    ap = _attempt_path(lay)
    if not ap.exists():
        raise SmokeGateError("no passing on-device smoke test: no smoke attempt recorded." + fix)
    att = json.loads(ap.read_text())
    if att.get("status") != "passed":
        raise SmokeGateError(f"no passing on-device smoke test: latest attempt {att.get('attempt_id', '?')[:8]} is "
                             f"{att.get('status')!r} (failed or interrupted)." + fix)
    probs = lay.stage_problems("smoke_passed", deep=True)       # sha256 of every inventoried file, not just sizes
    if probs:
        raise SmokeGateError(f"no passing on-device smoke test: record not trusted ({'; '.join(probs)[:300]})." + fix)
    rec = lay.raw_record("smoke_passed")
    if rec.get("backend") != "vllm" or rec.get("passed") is not True:
        raise SmokeGateError("no passing on-device smoke test: the record is not an on-device (vLLM) pass." + fix)
    if rec.get("attempt_id") != att.get("attempt_id"):
        raise SmokeGateError("no passing on-device smoke test: the pass belongs to an older attempt." + fix)
    bad = evidence_problems(lay, rec)
    if bad:
        raise SmokeGateError(f"no passing on-device smoke test: the evidence is incomplete or inconsistent "
                             f"({'; '.join(bad)[:400]})." + fix)
    if runtime is None:
        code = ("import json,torch,vllm,transformers;print(json.dumps(dict(vllm=vllm.__version__,torch=torch.__version__,"
                "torch_cuda=torch.version.cuda,transformers=transformers.__version__)))")
        runtime = json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                                            cwd=str(REPO)).stdout.strip().splitlines()[-1])
    if rec.get("runtime") != runtime:
        raise SmokeGateError(f"runtime changed since the smoke test: {rec.get('runtime')} -> {runtime}." + fix)
    if engine is not None:
        if _device_class(engine) != rec.get("device_class"):
            raise SmokeGateError(f"this worker's GPU {_device_class(engine)} differs from the smoke-tested "
                                 f"{rec.get('device_class')}." + fix)
        if _engine_binding(engine) != rec.get("engine_binding"):
            diff = {k: (rec.get("engine_binding", {}).get(k), v) for k, v in _engine_binding(engine).items()
                    if rec.get("engine_binding", {}).get(k) != v}
            raise SmokeGateError(f"effective engine/attention backend differ from the smoke test: {diff}." + fix)
    return rec


def evidence_problems(lay: Layout, rec: dict) -> list[str]:
    """The smoke evidence itself, cross-checked: the required files are all in the (hash-verified) inventory, the
    report says what the record says, every required check is present and ok, and both passes' outputs and
    sidecars belong to this attempt, runtime and backend."""
    bad = []
    arts = rec.get("artifacts") or {}
    for r in required_artifacts():
        if r not in arts:
            bad.append(f"{r} is not in the record's inventory")
    if bad:
        return bad
    try:
        rep = json.loads((lay.root / "reports/SMOKE_REPORT.json").read_text())
    except ValueError:
        return ["SMOKE_REPORT.json is not valid JSON"]
    for k in ("passed", "backend", "attempt_id", "runtime", "device_class", "engine_binding", "checks", "fixtures"):
        if rep.get(k) != rec.get(k):
            bad.append(f"report {k} != record")
    if rep.get("passed") is not True:
        bad.append("report says passed != true")
    checks = {c.get("check"): c for c in rep.get("checks") or [] if isinstance(c, dict)}
    failed = sorted(k for k, c in checks.items() if c.get("ok") is not True)
    if failed:
        bad.append(f"checks not ok: {failed[:6]}")
    missing = sorted(set(REQUIRED_CHECKS) - set(checks))
    if missing:
        bad.append(f"required checks missing: {missing[:6]}")
    for p in ("p1", "distill"):
        o, sc = lay.gen_out(p, 0), lay.gen_sidecar(p, 0)
        try:
            side = json.loads(sc.read_text())
        except ValueError:
            bad.append(f"{p} sidecar is not valid JSON")
            continue
        want = dict(pass_name=p, shard=0, backend="vllm", runtime=rec.get("runtime"), smoke_attempt=rec.get("attempt_id"),
                    sha256=sha256_file(o), rows=pq.ParquetFile(o).metadata.num_rows)
        for k, v in want.items():
            if side.get(k) != v:
                bad.append(f"{p} sidecar {k}={str(side.get(k))[:40]!r} != {str(v)[:40]!r}")
        if want["rows"] != rec.get("fixtures"):
            bad.append(f"{p} output has {want['rows']} rows for {rec.get('fixtures')} fixtures")
    return bad
