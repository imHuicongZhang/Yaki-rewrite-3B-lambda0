"""Start, find and wait for generation workers.

One worker per configured GPU: `CUDA_VISIBLE_DEVICES=<id> python -m l0yaki.generate`.  The number
of workers never changes tensor parallelism (always 1) or task membership: units are (pass, shard)
claims in shared storage, so 1, 4 or 72 workers produce the same set of outputs.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from .config import REPO, Config
from .runlayout import Layout


def _proc_start(pid: int) -> str | None:
    """(state, start time in clock ticks) from /proc, or None if the pid does not exist."""
    try:
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return f"{f[0]}:{f[19]}"
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return None


def _alive(pid: int, started_ticks: str | None = None) -> bool:
    """A recorded worker is alive iff its pid exists, is not a zombie, and (when recorded) has the same
    start time -- so an exited worker is never confused with a later process that reused its pid."""
    st = _proc_start(pid)
    if st is None:
        return False
    state, ticks = st.split(":")
    if state in ("Z", "X"):
        try:                               # our own child: reap it
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass
        return False
    return started_ticks is None or ticks == started_ticks


def registry(lay: Layout) -> Path:
    return lay.workers_dir / f"launch_{socket.gethostname()}.json"


def live_workers(lay: Layout) -> list[dict]:
    """Workers recorded on THIS host whose pid is alive, plus Slurm jobs still queued/running."""
    out = []
    for f in lay.workers_dir.glob("launch_*.json"):
        reg = json.loads(f.read_text())
        for w in reg.get("workers", []):
            if w.get("host") == socket.gethostname() and w.get("pid") and _alive(int(w["pid"]), w.get("start_ticks")):
                out.append(w)
            elif w.get("slurm_job"):
                r = subprocess.run(["squeue", "-h", "-j", str(w["slurm_job"]), "-o", "%i"],
                                   capture_output=True, text=True)
                if r.returncode == 0 and r.stdout.strip():
                    out.append(w)
    return out


def start_workers(cfg: Config, lay: Layout, backend: str = "vllm", gpus: list[str] | None = None,
                  extra_args: list[str] | None = None) -> list[dict]:
    live = live_workers(lay)
    if live:
        lay.log(f"{len(live)} worker(s) already running; not starting more: {live}")
        return live
    gpus = gpus or cfg.gpu_list()
    lay.workers_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **cfg.runtime_env(), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONPATH=str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    for v in ("TMPDIR", "VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE"):
        Path(env[v]).mkdir(parents=True, exist_ok=True)
    workers = []
    if cfg.operator.get("launcher", "local") == "slurm":
        return _start_slurm(cfg, lay, env, gpus, backend, extra_args)
    for g in gpus:
        wenv = dict(env, CUDA_VISIBLE_DEVICES=g,
                    VLLM_RPC_BASE_PATH=str(Path("/tmp") / f"l0_{os.getpid()}_{g}"))
        Path(wenv["VLLM_RPC_BASE_PATH"]).mkdir(parents=True, exist_ok=True)
        logf = lay.cfg.paths.logs / f"worker_{lay.ns}_gpu{g}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        logf.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "l0yaki.generate", "--backend", backend, "--namespace", lay.ns] + (extra_args or [])
        if lay.is_mock:
            cmd += ["--work-root", str(cfg.paths.work)]
        p = subprocess.Popen(cmd, cwd=str(REPO), env=wenv, stdout=open(logf, "a"), stderr=subprocess.STDOUT,
                             start_new_session=True)
        st = _proc_start(p.pid)
        workers.append(dict(host=socket.gethostname(), pid=p.pid, start_ticks=st.split(":")[1] if st else None,
                            gpu=g, log=str(logf), cmd=cmd,
                            started=time.strftime("%Y-%m-%dT%H:%M:%S")))
    reg = dict(namespace=lay.ns, workers=workers)
    tmp = registry(lay).with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, indent=1))
    os.replace(tmp, registry(lay))
    lay.log(f"started {len(workers)} worker(s) on GPUs {gpus}")
    return workers


def _start_slurm(cfg, lay, env, gpus, backend, extra_args):
    s = cfg.operator.get("slurm") or {}
    n = len(gpus)
    script = lay.workers_dir / "worker.sbatch"
    exports = "\n".join(f"export {k}={json.dumps(str(v))}" for k, v in cfg.runtime_env().items())
    script.write_text(f"""#!/usr/bin/env bash
#SBATCH --job-name=l0_rewrite
#SBATCH --array=0-{n - 1}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time={s.get('time') or '48:00:00'}
#SBATCH --output={cfg.paths.logs}/worker_slurm_%A_%a.log
{f'#SBATCH --partition={s["partition"]}' if s.get('partition') else ''}
{f'#SBATCH --account={s["account"]}' if s.get('account') else ''}
{f'#SBATCH --qos={s["qos"]}' if s.get('qos') else ''}
set -euo pipefail
{exports}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH={REPO}
export VLLM_RPC_BASE_PATH=/tmp/l0_${{SLURM_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}; mkdir -p $VLLM_RPC_BASE_PATH
cd {REPO}
exec {sys.executable} -m l0yaki.generate --backend {backend} --namespace {lay.ns} {' '.join(extra_args or [])}
""")
    cmd = ["sbatch", "--parsable"] + list(s.get("extra_sbatch_args") or []) + [str(script)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    job = r.stdout.strip().split(";")[0]
    workers = [dict(slurm_job=job, array=n, submitted=time.strftime("%Y-%m-%dT%H:%M:%S"))]
    registry(lay).write_text(json.dumps(dict(namespace=lay.ns, workers=workers), indent=1))
    lay.log(f"submitted Slurm array {job} with {n} single-GPU tasks")
    return workers


def wait_workers(lay: Layout, poll: int = 60) -> None:
    while True:
        live = live_workers(lay)
        if not live:
            return
        time.sleep(poll)
