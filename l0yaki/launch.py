"""Start, find and wait for generation workers.

One worker per configured GPU.  The number of workers never changes tensor parallelism (always 1) or
task membership: units are (pass, shard) claims in shared storage, so 1, 4 or 72 workers produce the same
set of outputs.

Device selection.  `gpus` in operator.yaml are ORDINALS into the GPUs this launcher may use:
  * local launcher: if CUDA_VISIBLE_DEVICES is set (by you or a scheduler) ordinal i is its i-th entry
    (index or GPU-/MIG- UUID), passed to the child verbatim, so children stay inside the allocation;
    otherwise ordinal i is physical device i (validated against nvidia-smi)
  * slurm launcher: one single-GPU array task per entry; Slurm sets CUDA_VISIBLE_DEVICES (never overridden)
Every worker re-checks on its own node that it sees exactly one CUDA device before loading the model.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from .config import REPO, Config, ConfigError, resolve_gpus
from .liveness import alive, boot_id, proc_start
from .runlayout import Layout


def _alive(pid: int, started_ticks: str | None = None) -> bool:
    """Alive iff the pid exists, is not a zombie and has the recorded start time (pid reuse is not life)."""
    return bool(alive(pid, started_ticks))


def physical_gpu_count() -> int | None:
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    return sum(1 for ln in r.stdout.splitlines() if ln.startswith("GPU "))


def local_devices(cfg: Config) -> list[str]:
    """CUDA_VISIBLE_DEVICES values for the local children (see module docstring)."""
    return resolve_gpus(cfg.gpu_list(), os.environ.get("CUDA_VISIBLE_DEVICES"),
                        None if "CUDA_VISIBLE_DEVICES" in os.environ else physical_gpu_count())


def registry(lay: Layout) -> Path:
    return lay.workers_dir / f"launch_{socket.gethostname()}.json"


def live_workers(lay: Layout) -> list[dict]:
    """Workers recorded on THIS host whose pid is alive, plus Slurm jobs still queued/running."""
    out = []
    for f in lay.workers_dir.glob("launch_*.json"):
        reg = json.loads(f.read_text())
        for w in reg.get("workers", []):
            if (w.get("host") == socket.gethostname() and w.get("pid")
                    and alive(int(w["pid"]), w.get("start_ticks"), w.get("host"), w.get("boot_id"))):
                out.append(w)
            elif w.get("slurm_job"):
                r = subprocess.run(["squeue", "-h", "-j", str(w["slurm_job"]), "-o", "%i"],
                                   capture_output=True, text=True)
                if r.returncode == 0 and r.stdout.strip():
                    out.append(w)
    return out


def start_workers(cfg: Config, lay: Layout, backend: str = "vllm", gpus: list[str] | None = None,
                  extra_args: list[str] | None = None, extra_env: dict | None = None) -> list[dict]:
    """`gpus` are ordinals (default: operator `gpus`); see the module docstring for how they map."""
    live = live_workers(lay)
    if live:
        lay.log(f"{len(live)} worker(s) already running; not starting more: {live}")
        return live
    ordinals = gpus or cfg.gpu_list()
    lay.workers_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **cfg.runtime_env(), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONPATH=str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""), **(extra_env or {}))
    for v in ("TMPDIR", "VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE"):
        Path(env[v]).mkdir(parents=True, exist_ok=True)
    workers = []
    if cfg.operator.get("launcher", "local") == "slurm":
        return _start_slurm(cfg, lay, env, ordinals, backend, extra_args, extra_env)
    if backend == "mock":
        devices = list(ordinals)          # CPU double: no device semantics
    else:
        all_dev = resolve_gpus(cfg.gpu_list(), os.environ.get("CUDA_VISIBLE_DEVICES"),
                               None if "CUDA_VISIBLE_DEVICES" in os.environ else physical_gpu_count())
        pos = {o: i for i, o in enumerate(cfg.gpu_list())}
        if any(o not in pos for o in ordinals):
            raise ConfigError(f"requested ordinals {ordinals} are not in operator gpus {cfg.gpu_list()}")
        devices = [all_dev[pos[o]] for o in ordinals]
    for o, g in zip(ordinals, devices):
        tag = f"{o}"
        wenv = dict(env, CUDA_VISIBLE_DEVICES=g,
                    VLLM_RPC_BASE_PATH=str(Path("/tmp") / f"l0_{os.getpid()}_{tag}"))
        Path(wenv["VLLM_RPC_BASE_PATH"]).mkdir(parents=True, exist_ok=True)
        logf = lay.cfg.paths.logs / f"worker_{lay.ns}_gpu{tag}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        wenv["L0_WORKER_LOG"] = str(logf)
        logf.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "l0yaki.generate", "--backend", backend, "--namespace", lay.ns] + (extra_args or [])
        if lay.is_mock:
            cmd += ["--work-root", str(cfg.paths.work)]
        p = subprocess.Popen(cmd, cwd=str(REPO), env=wenv, stdout=open(logf, "a"), stderr=subprocess.STDOUT,
                             start_new_session=True)
        st = proc_start(p.pid)
        workers.append(dict(host=socket.gethostname(), boot_id=boot_id(), pid=p.pid, start_ticks=st[1] if st else None,
                            gpu_ordinal=o, cuda_visible_devices=g, log=str(logf), cmd=cmd,
                            started=time.strftime("%Y-%m-%dT%H:%M:%S")))
    reg = dict(namespace=lay.ns, workers=workers)
    tmp = registry(lay).with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, indent=1))
    os.replace(tmp, registry(lay))
    lay.log(f"started {len(workers)} worker(s): ordinals {ordinals} -> CUDA_VISIBLE_DEVICES {devices}")
    return workers


def _start_slurm(cfg, lay, env, gpus, backend, extra_args, extra_env=None):
    import shlex

    s = cfg.operator.get("slurm") or {}
    n = len(gpus)
    if n < 1:
        raise ConfigError("no GPUs requested")
    script = lay.workers_dir / "worker.sbatch"
    exports = "\n".join(f"export {k}={shlex.quote(str(v))}"
                        for k, v in {**cfg.runtime_env(), **(extra_env or {})}.items())
    script.write_text(f"""#!/usr/bin/env bash
#SBATCH --job-name=l0_rewrite
#SBATCH --array=0-{n - 1}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time={s.get('time') or '48:00:00'}
#SBATCH --output={cfg.paths.logs}/worker_slurm_{lay.ns}_%A_%a.log
{f'#SBATCH --partition={s["partition"]}' if s.get('partition') else ''}
{f'#SBATCH --account={s["account"]}' if s.get('account') else ''}
{f'#SBATCH --qos={s["qos"]}' if s.get('qos') else ''}
set -euo pipefail
{exports}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH={shlex.quote(str(REPO))}
# Slurm sets CUDA_VISIBLE_DEVICES for the one allocated GPU; it is never overridden here
[[ -n "${{CUDA_VISIBLE_DEVICES:-}}" ]] || {{ echo "Slurm allocated no GPU (CUDA_VISIBLE_DEVICES empty)"; exit 3; }}
export L0_WORKER_LOG={shlex.quote(str(cfg.paths.logs))}/worker_slurm_{lay.ns}_${{SLURM_ARRAY_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}.log
export VLLM_RPC_BASE_PATH=/tmp/l0_${{SLURM_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}; mkdir -p "$VLLM_RPC_BASE_PATH"
nvidia-smi -L || true
cd {shlex.quote(str(REPO))}
exec {shlex.quote(sys.executable)} -m l0yaki.generate --backend {backend} --namespace {lay.ns} {' '.join(shlex.quote(a) for a in (extra_args or []))}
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
