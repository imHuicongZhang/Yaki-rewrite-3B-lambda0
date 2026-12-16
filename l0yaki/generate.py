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
    def g(obj, *path):
        for p in path:
            obj = getattr(obj, p, None)
            if obj is None:
                return None
        return obj

    vc = g(llm, "llm_engine", "vllm_config")
    out = dict(
        dtype=str(g(vc, "model_config", "dtype")),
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
        attention_backend=str(g(vc, "attention_config", "backend") or os.environ.get("VLLM_ATTENTION_BACKEND")),
    )
    try:
        import torch

        out["device"] = torch.cuda.get_device_name(0)
        out["capability"] = list(torch.cuda.get_device_capability(0))
    except Exception:  # noqa: BLE001
        pass
    return out


def check_effective(cfg, eff: dict) -> list[str]:
    want = cfg.release["production_effective_engine"]
    bad = []
    for k in want["must_match_on_gb200"]:
        if k == "dtype":
            if "bfloat16" not in str(eff.get("dtype")):
                bad.append(f"dtype {eff.get('dtype')}")
            continue
        w, h = want[k], eff.get(k)
        if k == "kv_cache_dtype":
            ok = str(h) in ("auto", "None")
        elif k == "quantization":
            ok = h in (None, "None", "none")
        else:
            ok = h == w
        if not ok:
            bad.append(f"{k}: production {w!r}, here {h!r}")
    if eff.get("tensor_parallel_size") not in (None, 1):
        bad.append(f"tensor_parallel_size {eff.get('tensor_parallel_size')}")
    return bad


class LocalAwareClaims:
    """Vendored ClaimDir plus a same-host dead-pid check (no Slurm needed on a single machine)."""

    def __new__(cls, directory, stale_seconds):
        from kys3b.claims import ClaimDir

        class _C(ClaimDir):
            def _meta_is_stale(self, meta, path=None):  # noqa: D401
                if meta and meta.get("host") == socket.gethostname() and meta.get("pid"):
                    try:
                        os.kill(int(meta["pid"]), 0)
                    except ProcessLookupError:
                        return True
                    except PermissionError:
                        pass
                return super()._meta_is_stale(meta, path)

        return _C(directory, stale_seconds=stale_seconds)


def unit_done(lay: Layout, pass_name: str, shard: int, expect_hash: str) -> bool:
    out, side = lay.gen_out(pass_name, shard), lay.gen_sidecar(pass_name, shard)
    if not (out.exists() and side.exists()):
        return False
    meta = json.loads(side.read_text())
    if meta.get("sha256") != sha256_file(out):
        return False  # torn/partial: redo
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
    assert "generation" not in str(src) and "p1" not in src.name, "distill must read ORIGINAL text"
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
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), finished=time.strftime("%Y-%m-%dT%H:%M:%S"),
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

    todo = [t for t in universe if not done(t)]
    lay.log(f"worker {socket.gethostname()}:{os.getpid()} backend={backend} gates={gates} "
            f"units={len(universe)} outstanding={len(todo)} runtime={runtime}")
    if not todo:
        return 0
    llm = None
    if backend == "vllm":
        from vllm import LLM

        eng = dict(cfg.gen["engine"])
        assert eng["tensor_parallel_size"] == 1 and eng["dtype"] == "bfloat16"
        llm = LLM(model=str(cfg.paths.qwen), **eng)   # exactly the production five kwargs
        eff = effective_engine(llm)
        lay.workers_dir.mkdir(parents=True, exist_ok=True)
        from kys3b.io import atomic_write_json

        atomic_write_json(dict(effective_engine=eff, runtime=runtime, host=socket.gethostname(), pid=os.getpid(),
                               cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES")),
                          lay.workers_dir / f"engine_{socket.gethostname()}_{os.getpid()}.json")
        lay.log(f"effective engine: {eff}")
        bad = check_effective(cfg, eff)
        if bad:
            raise RuntimeError(f"effective vLLM engine differs from production: {bad}")
    claims = LocalAwareClaims(lay.claims_dir, cfg.gen["claim_stale_seconds"])
    n_done = 0
    for tid in claims.iter_available(universe, done, max_shards=max_units):
        p, s = task_of(tid)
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
