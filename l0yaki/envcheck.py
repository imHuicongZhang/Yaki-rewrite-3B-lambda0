"""Host diagnostics.  STDLIB ONLY: runs under any python3 >= 3.8 before the environment exists.

Records OS/arch, CPU/RAM/disk, GPUs (nvidia-smi), driver/CUDA compatibility, build tools, and --
when the `rewrite` environment exists -- the Python/torch/vLLM/tokenizer stack inside it.
Writes <WORK_ROOT>/reports/envcheck.json and prints a PASS/WARN/FAIL table.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

NEED_DISK_GB = 400          # inputs ~70 GB + model 15 GB + run tree ~250 GB peak (see README)
NEED_RAM_GB = 128           # shuffle buckets (~8 GB Arrow each) + 32 post-processing workers
MIN_DRIVER = 580            # CUDA 13.x (torch 2.11.0+cu130, vLLM 0.22.0 built for CUDA 13.0)


def _run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except Exception as e:  # noqa: BLE001
        return 127, "", str(e)


def gpus() -> dict:
    rc, out, err = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version,compute_cap,uuid",
                         "--format=csv,noheader,nounits"])
    if rc != 0:
        return dict(ok=False, error=err or "nvidia-smi not found")
    rows = []
    for ln in out.splitlines():
        f = [x.strip() for x in ln.split(",")]
        rows.append(dict(index=f[0], name=f[1], memory_mib=int(float(f[2])), driver=f[3], compute_cap=f[4], uuid=f[5]))
    rc2, out2, _ = _run(["nvidia-smi"])
    cuda = None
    for ln in out2.splitlines():
        if "CUDA Version" in ln:
            cuda = ln.split("CUDA Version:")[1].split()[0]
    return dict(ok=True, gpus=rows, driver_cuda_version=cuda,
                visible=os.environ.get("CUDA_VISIBLE_DEVICES"))


ESSENTIAL_IMPORTS = ("torch", "vllm", "transformers", "tokenizers", "pyarrow", "numpy", "pandas", "datatrove",
                     "huggingface_hub", "yaml", "safetensors", "sentencepiece")


def env_stack(py: Path) -> dict:
    if not py.exists():
        return dict(exists=False)
    lock = Path(__file__).resolve().parents[1] / "requirements" / "runtime.lock.txt"
    code = ("import json,sys,platform,re,importlib.metadata as md;d={'python':sys.version.split()[0],'machine':platform.machine()}\n"
            f"for m in {ESSENTIAL_IMPORTS!r}:\n"
            "  try:\n    mod=__import__(m);d[m]=getattr(mod,'__version__','?')\n  except Exception as e:\n    d[m]='MISSING: '+type(e).__name__\n"
            "want={}\n"
            f"for ln in open({str(lock)!r}):\n"
            "  ln=ln.strip()\n"
            "  if ln and not ln.startswith('#') and '==' in ln:\n    n,v=ln.split('==');want[re.sub(r'[-_.]+','-',n).lower()]=v\n"
            "have={re.sub(r'[-_.]+','-',x.metadata['Name']).lower():x.version for x in md.distributions()}\n"
            "d['lock_mismatch']=sorted(f'{n}: want {v} have {have.get(n)}' for n,v in want.items() if have.get(n)!=v)\n"
            "d['lock_entries']=len(want)\n"
            "try:\n  import torch;d['torch_cuda']=torch.version.cuda;d['cuda_available']=torch.cuda.is_available();"
            "d['devices']=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())];"
            "d['capabilities']=[list(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())];"
            "d['arch_list']=torch.cuda.get_arch_list()\nexcept Exception as e:\n  d['torch_cuda_error']=repr(e)\n"
            "print(json.dumps(d))")
    rc, out, err = _run([str(py), "-c", code], timeout=600)
    try:
        return dict(exists=True, **json.loads(out.splitlines()[-1]))
    except Exception:  # noqa: BLE001
        return dict(exists=True, error=(err or out)[-2000:])


def collect(work_root: Path | None) -> dict:
    d = dict(os=platform.platform(), machine=platform.machine(), python_launcher=sys.version.split()[0],
             hostname=platform.node())
    try:
        d["usable_cpus"] = len(os.sched_getaffinity(0))
    except AttributeError:
        d["usable_cpus"] = os.cpu_count()
    try:
        mem = {l.split(":")[0]: int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines()}
        d["ram_total_gb"] = round(mem["MemTotal"] / 2**20, 1)
        d["ram_available_gb"] = round(mem["MemAvailable"] / 2**20, 1)
    except Exception:  # noqa: BLE001
        pass
    rc, out, _ = _run(["bash", "-lc", "ulimit -n"])
    d["open_files_limit"] = out
    if work_root:
        p = work_root
        while not p.exists() and p != p.parent:
            p = p.parent
        du = shutil.disk_usage(p)
        d["work_root"] = str(work_root)
        d["disk_free_gb"] = round(du.free / 2**30, 1)
    d["tools"] = {t: shutil.which(t) for t in ("git", "conda", "mamba", "micromamba", "python3.11", "python3", "gcc", "nvcc", "sbatch", "srun")}
    rc, out, _ = _run(["gcc", "--version"])
    d["gcc"] = out.splitlines()[0] if out else None
    rc, out, _ = _run(["ldd", "--version"])
    d["glibc"] = out.splitlines()[0] if out else None
    d["gpu"] = gpus()
    if work_root:
        d["rewrite_env"] = env_stack(work_root / "envs" / "rewrite" / "bin" / "python")
    return d


def verdicts(d: dict, n_gpus_requested: int | None = None, launcher: str = "local") -> list[tuple[str, str, str]]:
    """launcher=local: THIS host runs the GPU workers, so GPU/driver/CUDA problems are FAIL.
    launcher=slurm: this may be a login node without GPUs; GPU items are INFO here and every worker
    re-checks its own device (exactly one visible, CUDA available) before loading the model."""
    gpu_lvl = "FAIL" if launcher == "local" else "INFO"
    v = []
    add = lambda lvl, k, msg: v.append((lvl, k, msg))  # noqa: E731
    add("PASS" if d["machine"] in ("aarch64", "x86_64") else "FAIL", "arch", d["machine"])
    gl = d.get("glibc") or ""
    try:
        maj, mnr = (int(x) for x in gl.split()[-1].split(".")[:2])
        need = (2, 34) if d["machine"] == "aarch64" else (2, 31)
        add("PASS" if (maj, mnr) >= need else "FAIL", "glibc",
            f"{gl} (the pinned wheels need glibc >= {need[0]}.{need[1]} on {d['machine']})")
    except Exception:  # noqa: BLE001
        add("WARN", "glibc", gl or "unknown")
    g = d["gpu"]
    if not g.get("ok"):
        add(gpu_lvl, "gpu", g.get("error", "no GPUs") + ("" if launcher == "local" else
                                                          " (launcher slurm: checked on the worker nodes)"))
    else:
        names = sorted({x["name"] for x in g["gpus"]})
        add("PASS", "gpu", f"{len(g['gpus'])} visible: {names}; compute_cap {sorted({x['compute_cap'] for x in g['gpus']})}")
        drv = int(g["gpus"][0]["driver"].split(".")[0])
        add("PASS" if drv >= MIN_DRIVER else gpu_lvl, "driver", f"{g['gpus'][0]['driver']} (need >= {MIN_DRIVER} for CUDA 13.x)")
        mem = min(x["memory_mib"] for x in g["gpus"]) / 1024
        add("PASS" if mem >= 70 else gpu_lvl, "gpu_memory", f"min {mem:.0f} GiB per GPU (0.85 x memory for a 7B bf16 model + KV cache at 32k)")
        vis = g.get("visible")
        n_alloc = len([x for x in vis.split(",") if x.strip()]) if vis is not None else len(g["gpus"])
        if n_gpus_requested and launcher == "local":
            add("PASS" if n_gpus_requested <= n_alloc else "FAIL", "gpu_count",
                f"operator requests {n_gpus_requested} ordinal(s); this allocation has {n_alloc} "
                f"(CUDA_VISIBLE_DEVICES={vis!r})")
    if "disk_free_gb" in d:
        add("PASS" if d["disk_free_gb"] >= NEED_DISK_GB else "FAIL", "disk", f"{d['disk_free_gb']} GB free at WORK_ROOT (need {NEED_DISK_GB})")
    if "ram_total_gb" in d:
        add("PASS" if d["ram_total_gb"] >= NEED_RAM_GB else "WARN", "ram", f"{d['ram_total_gb']} GB (recommend {NEED_RAM_GB})")
    t = d["tools"]
    have_py = bool(t.get("conda") or t.get("mamba") or t.get("micromamba") or t.get("python3.11"))
    add("PASS" if have_py else "FAIL", "python3.11_source",
        "conda/mamba/micromamba or python3.11 found" if have_py else "need conda/mamba/micromamba or python3.11 to build the env")
    add("PASS" if t.get("git") else "WARN", "git", t.get("git") or "missing")
    add("PASS" if t.get("gcc") else "WARN", "gcc", (d.get("gcc") or "missing") + " (Triton/torch.compile JIT needs a C compiler)")
    e = d.get("rewrite_env", {})
    if e.get("exists"):
        if e.get("error"):
            add("FAIL", "rewrite_env", f"could not inspect the environment: {e['error'][-300:]}")
            return v
        ok = (e.get("python", "").startswith("3.11.") and e.get("vllm") == "0.22.0"
              and str(e.get("torch", "")).startswith("2.11.0") and e.get("torch_cuda") == "13.0"
              and e.get("transformers") == "4.57.6")
        add("PASS" if ok else "FAIL", "rewrite_env",
            f"python {e.get('python')} vllm {e.get('vllm')} torch {e.get('torch')} cuda {e.get('torch_cuda')} "
            f"transformers {e.get('transformers')} datatrove {e.get('datatrove')} pandas {e.get('pandas')}")
        missing = [m for m in ESSENTIAL_IMPORTS if str(e.get(m, "MISSING")).startswith("MISSING")]
        add("FAIL" if missing else "PASS", "imports", f"cannot import {missing}" if missing else
            f"{len(ESSENTIAL_IMPORTS)} essential modules import")
        mm = e.get("lock_mismatch")
        add("FAIL" if mm or mm is None else "PASS", "lock",
            f"{len(mm)} package(s) differ from requirements/runtime.lock.txt: {mm[:5]}" if mm else
            ("lock not checked" if mm is None else f"{e.get('lock_entries')} pins match"))
        ca = e.get("cuda_available")
        if ca is True:
            add("PASS", "cuda", f"torch sees {len(e.get('devices') or [])} device(s): {sorted(set(e.get('devices') or []))}")
        else:
            add(gpu_lvl, "cuda", f"torch.cuda.is_available()={ca} {e.get('torch_cuda_error', '')}".strip()
                + ("" if launcher == "local" else " (launcher slurm: each worker re-checks on its node)"))
        caps = e.get("capabilities") or []
        archs = e.get("arch_list") or []
        if caps:
            need = {f"sm_{a}{b}" for a, b in caps}
            add("PASS" if need <= set(archs) else "FAIL", "torch_arch", f"device {sorted(need)} in torch arch list {archs}")
    else:
        add("INFO", "rewrite_env", "not created yet (./setup.sh creates it)")
    return v


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--gpus", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--launcher", choices=["local", "slurm"], default="local")
    a = ap.parse_args(argv)
    wr = Path(a.work_root) if a.work_root else None
    d = collect(wr)
    n = len([x for x in (a.gpus or "").split(",") if x.strip()]) or None
    v = verdicts(d, n, a.launcher)
    d["verdicts"] = v
    for lvl, k, msg in v:
        print(f"{lvl:5s} {k:18s} {msg}")
    out = Path(a.json) if a.json else (wr / "reports" / "envcheck.json" if wr else None)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(d, indent=1))
        print(f"wrote {out}")
    return 1 if any(l == "FAIL" for l, _, _ in v) else 0


if __name__ == "__main__":
    raise SystemExit(main())
