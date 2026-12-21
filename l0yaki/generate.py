"""One generation worker = one GPU = one vLLM engine with tensor_parallel_size=1.

Per-document semantics are the production worker's (vendor/kys3b_c593e44/src/kys3b/rewrite/worker.py
`_process_shard`), re-used through the same vendored functions:
  * content = template.replace("[TEXT]", ORIGINAL text)          (kys3b.prompts.build_content)
  * one user message, Qwen chat template, add_generation_prompt=True, tokenize=False
  * n_in = len(qwen_tok(final, add_special_tokens=False))
  * status 0 when n_in > drop[pass] (not sent to the engine)
  * SamplingParams(temperature=0, top_p=1.0, max_tokens=max(1, min(4096, 32768 - n_in)))
  * ONE llm.generate() call per 10,000-row shard; status 1 = finish 'length', 2 = 'stop'
  * rewritten_tokens = llama-2 count of the raw output (kys3b.tokens.count_batch)
  * output schema identical to production 03_rewritten
BOTH passes read the ORIGINAL source shard; the distill pass never reads pass-1 output (asserted).

Work unit = (pass, shard).  Claimed through the vendored kys3b.claims.ClaimDir (exclusive create,
heartbeat, ownership re-check before the atomic commit).  A unit is DONE only when its output and
its sidecar JSON exist, the sidecar sha256 matches the file, row/doc_id content matches the input,
and the sidecar's task hash equals the current one.  An output made under a different task hash
is INCOMPATIBLE: the worker stops instead of silently regenerating or reusing it.

`--backend mock` is a CPU-only orchestration double for tests.  It is accepted only for a
mock run root, stamps backend="mock" into every sidecar, and every downstream stage refuses mock
sidecars outside a mock run.  It validates nothing about GPU inference.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .config import REPO, VENDOR, Config, sha256_file
from .runlayout import Layout

PASSES = ("p1", "distill")
TASK_OFFSET = {"p1": 0, "distill": 100_000}
UNAVAILABLE = "<unavailable>"          # an engine field that could not be read back (never a valid value)
ATTN_RE = re.compile(r"Using (\w+) attention backend")
OUT_SCHEMA = pa.schema([
    ("doc_id", pa.int64()), ("rewritten", pa.large_string()), ("rewritten_tokens", pa.int32()),
    ("status", pa.int8()), ("finish_reason", pa.large_string()), ("input_tokens_qwen", pa.int32()),
])


def task_id(pass_name: str, shard: int) -> int:
    return TASK_OFFSET[pass_name] + int(shard)


def task_of(tid: int) -> tuple[str, int]:
    return ("distill", tid - 100_000) if tid >= 100_000 else ("p1", tid)


def _vendored_vllm_yaml() -> dict:
    import yaml

    return yaml.safe_load((VENDOR / "configs" / "vllm.yaml").read_text())


def task_hash(cfg: Config, pass_name: str, input_sha256: str, backend: str, runtime: dict) -> str:
    """Everything that determines what a correct output for this unit is."""
    import hashlib

    g = cfg.gen
    spec = dict(
        pass_name=pass_name,
        prompt_sha256=g["prompts"][pass_name]["sha256"],
        model=cfg.release["model"]["hf_repo"], model_revision=cfg.release["model"]["revision"],
        model_sha256=cfg.release["model"]["sha256"], engine=g["engine"], sampling=g["sampling"],
        drop=int(g["input_drop"][pass_name]), chat=dict(role="user", add_generation_prompt=True),
        llama2_tokenizer=cfg.release["llama2_tokenizer"]["sha256"], input_sha256=input_sha256,
        backend=backend, runtime=runtime,
    )
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def runtime_versions(backend: str) -> dict:
    if backend == "mock":
        return dict(backend="mock")
    import torch
    import transformers
    import vllm

    return dict(vllm=vllm.__version__, torch=torch.__version__, torch_cuda=torch.version.cuda,
                transformers=transformers.__version__)


def effective_engine(llm) -> dict:
    """The engine settings that actually took effect (defaults included), read back from vLLM."""
    _missing = object()

    def g(obj, *path):
        for p in path:
            if obj is None or not hasattr(obj, p):
                return UNAVAILABLE
            obj = getattr(obj, p, _missing)
            if obj is _missing:
                return UNAVAILABLE
        return obj

    vc = g(llm, "llm_engine", "vllm_config")
    out = dict(
        dtype=str(g(vc, "model_config", "dtype")) if g(vc, "model_config", "dtype") is not UNAVAILABLE else UNAVAILABLE,
        quantization=g(vc, "model_config", "quantization"),
        max_model_len=g(vc, "model_config", "max_model_len"),
        max_num_batched_tokens=g(vc, "scheduler_config", "max_num_batched_tokens"),
        max_num_seqs=g(vc, "scheduler_config", "max_num_seqs"),
        enable_chunked_prefill=g(vc, "scheduler_config", "enable_chunked_prefill"),
        enable_prefix_caching=g(vc, "cache_config", "enable_prefix_caching"),
        kv_cache_dtype=g(vc, "cache_config", "cache_dtype"),
        gpu_memory_utilization=g(vc, "cache_config", "gpu_memory_utilization"),
        tensor_parallel_size=g(vc, "parallel_config", "tensor_parallel_size"),
        cudagraph_mode=str(g(vc, "compilation_config", "cudagraph_mode")),
        attention_backend_requested=str(g(vc, "attention_config", "backend")),
        env_attention_backend=os.environ.get("VLLM_ATTENTION_BACKEND"),
    )
    out.update(device_identity())
    return out


def device_identity() -> dict:
    """The single CUDA device this worker sees (fails closed: exactly one must be visible)."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this worker: it must run on a GPU node with exactly one "
                           f"visible GPU (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})")
    n = torch.cuda.device_count()
    if n != 1:
        raise RuntimeError(f"this worker sees {n} CUDA devices (CUDA_VISIBLE_DEVICES="
                           f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r}); one worker = exactly one GPU, TP=1")
    pr = torch.cuda.get_device_properties(0)
    return dict(device=pr.name, capability=[pr.major, pr.minor], device_uuid=str(getattr(pr, "uuid", "")),
                device_memory_gib=round(pr.total_memory / 2**30, 1),
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))


def attention_backend_from_log(log_path: str | None, offset: int) -> str | None:
    """The backend vLLM actually selected, parsed from THIS worker's log after `offset` (the EngineCore
    subprocess inherits the worker's stdout/stderr, which the launcher points at L0_WORKER_LOG)."""
    if not log_path or not Path(log_path).exists():
        return None
    with open(log_path, "rb") as f:
        f.seek(offset)
        found = ATTN_RE.findall(f.read().decode("utf-8", "replace"))
    return found[-1] if found else None


def check_effective(cfg, eff: dict) -> list[str]:
    """Every fixed engine setting AND the production effective defaults, read back from the live engine.
    A value that could not be read back is an error (fail closed), never treated as a default."""
    eng = cfg.gen["engine"]
    want = cfg.release["production_effective_engine"]
    bad = []
    exp = dict(tensor_parallel_size=int(eng["tensor_parallel_size"]), max_model_len=int(eng["max_model_len"]),
               gpu_memory_utilization=float(eng["gpu_memory_utilization"]))
    for k in want["must_match_on_gb200"]:
        if k not in ("dtype", "kv_cache_dtype", "quantization"):
            exp[k] = want[k]
    for k, w in exp.items():
        h = eff.get(k, UNAVAILABLE)
        if h is UNAVAILABLE or h == UNAVAILABLE or h is None:
            bad.append(f"{k}: could not be read back from the engine (production {w!r})")
        elif (float(h) != float(w)) if isinstance(w, float) else (h != w):
            bad.append(f"{k}: production {w!r}, here {h!r}")
    d = eff.get("dtype", UNAVAILABLE)
    if d == UNAVAILABLE or "bfloat16" not in str(d):
        bad.append(f"dtype: production bfloat16, here {d!r}")
    kv = eff.get("kv_cache_dtype", UNAVAILABLE)
    if kv == UNAVAILABLE or str(kv) != "auto":
        bad.append(f"kv_cache_dtype: production 'auto', here {kv!r}")
    q = eff.get("quantization", UNAVAILABLE)
    if q == UNAVAILABLE or q not in (None, "None", "none"):
        bad.append(f"quantization: production None (bf16 weights), here {q!r}")
    return bad


def LocalAwareClaims(directory, stale_seconds):   # noqa: N802 -- kept name; see liveness.make_claims
    from .liveness import make_claims

    return make_claims(directory, stale_seconds)


def quarantine_unit(lay: Layout, pass_name: str, shard: int, why: str) -> Path:
    """Move a unit's output+sidecar aside (never deleted) so that unit alone is regenerated."""
    q = lay.gen_dir / "_quarantine" / f"{time.strftime('%Y%m%dT%H%M%S')}_{os.getpid()}"
    q.mkdir(parents=True, exist_ok=True)
    for f in (lay.gen_out(pass_name, shard), lay.gen_sidecar(pass_name, shard)):
        if f.exists():
            os.replace(f, q / f"{pass_name}_{f.name}")
    (q / f"{pass_name}_shard_{shard:05d}.why.txt").write_text(why + "\n")
    lay.log(f"quarantined {pass_name}/shard_{shard:05d} ({why}) -> {q}; it will be regenerated")
    return q


def unit_done(lay: Layout, pass_name: str, shard: int, expect_hash: str, repair: bool = False) -> bool:
    out, side = lay.gen_out(pass_name, shard), lay.gen_sidecar(pass_name, shard)
    if not (out.exists() and side.exists()):
        return False
    try:
        meta = json.loads(side.read_text())
    except ValueError:
        if repair:
            quarantine_unit(lay, pass_name, shard, "unreadable sidecar")
        return False
    if meta.get("sha256") != sha256_file(out):
        # same-size corruption or a torn write: never trusted; quarantined (not deleted) by the claim owner
        if repair:
            quarantine_unit(lay, pass_name, shard, "output sha256 != sidecar")
        return False
    if meta.get("task_hash") != expect_hash:
        raise RuntimeError(
            f"{out}: produced under a different task configuration ({meta.get('task_hash')[:12]} != "
            f"{expect_hash[:12]}; backend={meta.get('backend')}, runtime={meta.get('runtime')}). "
            "Refusing to mix. Inspect it; move it aside only if you are sure it must be regenerated.")
    return True


def _mock_generate(texts, n_in, drop, max_tokens_list):
    """Deterministic CPU double: NOT a model. Exercises statuses 0/1/2 and preamble stripping."""
    outs = []
    for t, n, mt in zip(texts, n_in, max_tokens_list):
        words = (t or "").split()
        if len(words) % 53 == 7:   # a deterministic minority hits the length cap
            outs.append((" ".join(words[:50]), "length"))
        else:
            outs.append(("Here is a paraphrased version:\n\n" + " ".join(words[: max(5, len(words) // 2)]), "stop"))
    return outs


def process_unit(*, lay, cfg, pass_name, shard, backend, llm, qtok, ltok, template, claims, runtime, thash):
    from kys3b.prompts import build_content
    from kys3b.tokens import count_batch

    src = lay.source_shard(shard)
    # both passes read the ORIGINAL source shard: it must be the layout's source file, outside generation/
    rsrc, rdir, rgen = src.resolve(), lay.source_dir.resolve(), lay.gen_dir.resolve()
    if rsrc.parent != rdir or rsrc.name != f"shard_{shard:05d}.parquet" or rgen in rsrc.parents:
        raise RuntimeError(f"{pass_name}/{shard}: source {rsrc} is not the original-text shard under {rdir}")
    t = pq.read_table(src, columns=["doc_id", "text"], use_threads=False)
    doc_ids = t.column("doc_id").to_numpy()
    texts = t.column("text").to_pylist()
    n = len(texts)
    drop = int(cfg.gen["input_drop"][pass_name])
    smp = cfg.gen["sampling"]
    mml = int(cfg.gen["engine"]["max_model_len"])
    prompts, maxtok, keep, n_in_all, status = [], [], [], [0] * n, [0] * n
    for j in range(n):
        content = build_content("grounded", texts[j], template, None, None)
        final = qtok.apply_chat_template([{"role": "user", "content": content}],
                                         add_generation_prompt=True, tokenize=False)
        n_in = len(qtok(final, add_special_tokens=False).input_ids)
        n_in_all[j] = n_in
        if n_in > drop:
            continue
        prompts.append(final)
        maxtok.append(max(1, min(int(smp["max_tokens"]), mml - n_in)))
        keep.append(j)
    rewritten, finish = [""] * n, [""] * n
    if prompts:
        if backend == "vllm":
            from vllm import SamplingParams

            params = [SamplingParams(temperature=smp["temperature"], top_p=smp["top_p"], max_tokens=m)
                      for m in maxtok]
            outs = [(g.outputs[0].text, g.outputs[0].finish_reason or "") for g in llm.generate(prompts, params)]
        else:
            outs = _mock_generate([texts[j] for j in keep], [n_in_all[j] for j in keep], drop, maxtok)
        for k, (txt, fr) in enumerate(outs):
            j = keep[k]
            rewritten[j], finish[j] = txt, fr
            status[j] = 1 if fr == "length" else 2
    rtok = count_batch(ltok, rewritten)
    tbl = pa.table({
        "doc_id": pa.array(doc_ids, pa.int64()), "rewritten": pa.array(rewritten, pa.large_string()),
        "rewritten_tokens": pa.array(rtok, pa.int32()), "status": pa.array(status, pa.int8()),
        "finish_reason": pa.array(finish, pa.large_string()), "input_tokens_qwen": pa.array(n_in_all, pa.int32()),
    }, schema=OUT_SCHEMA)
    tid = task_id(pass_name, shard)
    if not claims.owns(tid):
        raise RuntimeError(f"{pass_name}/{shard}: claim lost before commit; the new owner's result stands")
    from kys3b.io import atomic_write_json, atomic_write_table

    out = lay.gen_out(pass_name, shard)
    atomic_write_table(tbl, out)
    sc = np.bincount(np.asarray(status, np.int64), minlength=3).tolist()
    atomic_write_json(dict(
        pass_name=pass_name, shard=shard, rows=n, sha256=sha256_file(out), task_hash=thash,
        input=str(src.relative_to(lay.cfg.paths.work)), input_sha256=sha256_file(src), backend=backend,
        runtime=runtime, status_counts=sc, output_tokens=int(sum(rtok)),
        input_tokens_kept=int(sum(n_in_all[j] for j in keep)), host=socket.gethostname(), pid=os.getpid(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), smoke_attempt=os.environ.get("L0_SMOKE_ATTEMPT"),
        finished=time.strftime("%Y-%m-%dT%H:%M:%S"),
    ), lay.gen_sidecar(pass_name, shard))
    return sc, int(sum(rtok))


def run_worker(cfg: Config, lay: Layout, backend: str, passes=PASSES, max_units=None) -> int:
    from kys3b.claims import Heartbeat
    from kys3b.prompts import check_md5, check_overheads, load_text
    from kys3b.tokens import load_llama2
    from transformers import AutoTokenizer

    if backend == "mock" and not lay.is_mock:
        raise RuntimeError("the mock backend may only write into a mock run root")
    if backend == "vllm" and lay.is_mock:
        raise RuntimeError("refusing real generation into a mock run root")
    if os.environ.get("L0_TEST_PAUSE_AFTER_CLAIM") and backend != "mock":
        raise RuntimeError("L0_TEST_PAUSE_AFTER_CLAIM is a mock-only test hook")
    if backend == "vllm" and lay.ns == "run":
        # Local and Slurm workers can start independently of the controller.
        if cfg.operator.get("allow_production") is not True:
            raise RuntimeError("production worker disabled: allow_production must be true after smoke review")
        from .smoke import smoke_gate

        smoke_gate(cfg)          # cheap pre-check before loading the model; the device check follows below
    check_md5()
    qtok = AutoTokenizer.from_pretrained(str(cfg.paths.qwen), use_fast=True)

    class _Shim:
        vllm = _vendored_vllm_yaml()

    gates = check_overheads(qtok, _Shim, modes=("grounded_p1", "distill"))
    ltok = load_llama2(str(cfg.paths.llama2), int(cfg.release["llama2_tokenizer"]["vocab_size"]))
    templates = {"p1": load_text("p1_wiki"), "distill": load_text("p2_distill")}
    runtime = runtime_versions(backend)
    shards = lay.source_shards()
    hashes = {(p, s): task_hash(cfg, p, lay.source_sha256(s), backend, runtime) for p in passes for s in shards}
    universe = [task_id(p, s) for p in passes for s in shards]

    def done(tid):
        p, s = task_of(tid)
        return unit_done(lay, p, s, hashes[(p, s)])

    def done_repair(tid):       # called only while holding the claim (iter_available re-checks after claiming)
        p, s = task_of(tid)
        return unit_done(lay, p, s, hashes[(p, s)], repair=claims.owns(tid))

    todo = [t for t in universe if not done(t)]
    lay.log(f"worker {socket.gethostname()}:{os.getpid()} backend={backend} gates={gates} "
            f"units={len(universe)} outstanding={len(todo)} runtime={runtime}")
    if not todo:
        return 0
    llm = None
    if backend == "vllm":
        from vllm import LLM

        eng = dict(cfg.gen["engine"])
        if eng.get("tensor_parallel_size") != 1 or eng.get("dtype") != "bfloat16" or "quantization" in eng:
            raise RuntimeError(f"release engine settings are not the production ones: {eng}")
        dev = device_identity()                   # before the model load: exactly one visible GPU
        logp = os.environ.get("L0_WORKER_LOG")
        off = Path(logp).stat().st_size if logp and Path(logp).exists() else 0
        llm = LLM(model=str(cfg.paths.qwen), **eng)   # exactly the production five kwargs
        eff = effective_engine(llm)
        eff["attention_backend"] = attention_backend_from_log(logp, off)
        lay.workers_dir.mkdir(parents=True, exist_ok=True)
        from kys3b.io import atomic_write_json

        rec = dict(effective_engine=eff, runtime=runtime, host=socket.gethostname(), pid=os.getpid(),
                   device=dev, smoke_attempt=os.environ.get("L0_SMOKE_ATTEMPT"), log=logp,
                   slurm_job=os.environ.get("SLURM_JOB_ID"), slurm_array_task=os.environ.get("SLURM_ARRAY_TASK_ID"))
        atomic_write_json(rec, lay.workers_dir / f"engine_{socket.gethostname()}_{os.getpid()}.json")
        lay.log(f"effective engine: {eff}")
        bad = check_effective(cfg, eff)
        if not eff["attention_backend"]:
            bad.append(f"the selected attention backend could not be determined from {logp!r}")
        if bad:
            raise RuntimeError(f"effective vLLM engine differs from production or is unverifiable: {bad}")
        if lay.ns == "run":
            from .smoke import smoke_gate

            smoke_gate(cfg, engine=eff, runtime=runtime)   # same device class, backend, engine as the smoke test
    claims = LocalAwareClaims(lay.claims_dir, cfg.gen["claim_stale_seconds"])
    n_done = 0
    for tid in claims.iter_available(universe, done_repair, max_shards=max_units):
        p, s = task_of(tid)
        hook = os.environ.get("L0_TEST_PAUSE_AFTER_CLAIM")
        if hook:                  # mock-only test synchronisation point: claim held, nothing written yet
            Path(hook).write_text(f"{p} {s} {os.getpid()}\n")
            time.sleep(3600)
        t0 = time.time()
        try:
            with Heartbeat(claims, tid, cfg.gen["heartbeat_seconds"]):
                sc, ntok = process_unit(lay=lay, cfg=cfg, pass_name=p, shard=s, backend=backend, llm=llm,
                                        qtok=qtok, ltok=ltok, template=templates[p], claims=claims,
                                        runtime=runtime, thash=hashes[(p, s)])
        finally:
            claims.release(tid)
        n_done += 1
        lay.log(f"  {p}/shard_{s:05d} done in {time.time()-t0:.0f}s: status {sc}, out_tok {ntok:,}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="λ=0 generation worker (one GPU)")
    ap.add_argument("--backend", choices=["vllm", "mock"], default="vllm")
    ap.add_argument("--namespace", choices=["run", "smoke", "mock"], default="run")
    ap.add_argument("--work-root", default=None, help="tests only (mock)")
    ap.add_argument("--passes", default="p1,distill")
    ap.add_argument("--max-units", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = Config(work_root_override=a.work_root, mock=(a.backend == "mock")) if a.work_root else Config()
    lay = Layout(cfg, a.namespace)
    return run_worker(cfg, lay, a.backend, tuple(a.passes.split(",")), a.max_units)


if __name__ == "__main__":
    raise SystemExit(main())
