"""STATUS.md / state.json / HANDOFF.md / RUNBOOK.md under <WORK_ROOT>, rebuilt from disk at every stage.

Everything is derived from on-disk records (stage JSONs, generation sidecars, worker registries),
so an interrupted job or a fresh agent session resumes without any conversation history.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import traceback
from pathlib import Path

from .config import REPO, Config
from .runlayout import Layout

STAGES = ["inputs_verified", "smoke_passed", "generation_validated", "merged", "stripped", "retained",
          "assembled", "base", "shuffled", "tokenized", "validated", "export_built", "uploaded"]
NEXT = {
    None: "./run.sh   (fetch+verify inputs, then smoke test, then production)",
    "inputs_verified": "./run.sh smoke   (on-device smoke test of both prompts)",
    "smoke_passed": "./run.sh   (starts one worker per GPU; resumable)",
    "generation_validated": "./run.sh   (post-processing continues automatically)",
    "uploaded": "nothing: the final corpus is READY on the Hub",
}


def _git(*a):
    try:
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def collect(cfg: Config) -> dict:
    from .launch import live_workers

    run = Layout(cfg, "run")
    smoke = Layout(cfg, "smoke")
    st = {}
    problems = {}
    for s in STAGES:
        lay = smoke if s == "smoke_passed" else run
        pr = lay.stage_problems(s)
        rec = lay.raw_record(s) if not pr else None
        st[s] = rec.get("finished") if rec else None
        if pr and pr != ["missing"]:
            problems[s] = pr[:3]
    att = smoke.stage_dir / "smoke_attempt.json"
    smoke_attempt = json.loads(att.read_text()) if att.exists() else None
    if smoke_attempt and smoke_attempt.get("status") != "passed":
        st["smoke_passed"] = None
    gen = {}
    shards = run.source_shards() if run.source_dir.exists() else []
    for p in ("p1", "distill"):
        done = sum(1 for s in shards if run.gen_sidecar(p, s).exists())
        gen[p] = dict(units_done=done, units_total=len(shards))
    claims = sorted(x.name for x in run.claims_dir.glob("*.claim")) if run.claims_dir.exists() else []
    last = next((s for s in reversed(STAGES) if st[s]), None)
    err = run.root / "_stages" / "LAST_ERROR.txt"
    return dict(
        updated=time.strftime("%Y-%m-%dT%H:%M:%S"), work_root=str(cfg.paths.work),
        code_commit=_git("rev-parse", "HEAD"), code_dirty=bool(_git("status", "--porcelain")),
        release_sha256=cfg.release_sha256, input_repo=cfg.release["inputs"]["hf_repo"],
        input_revision=cfg.release["inputs"]["revision"], model=cfg.release["model"]["hf_repo"],
        model_revision=cfg.release["model"]["revision"],
        prompts={p: cfg.gen["prompts"][p]["sha256"] for p in ("p1", "distill")}, lam=cfg.lam,
        stages=st, current_stage=last, generation=gen, active_claims=claims, untrusted_records=problems,
        smoke_attempt={k: smoke_attempt.get(k) for k in ("attempt_id", "status", "started", "ended")} if smoke_attempt else None,
        live_workers=live_workers(run) if run.workers_dir.exists() else [],
        last_error=err.read_text()[-3000:] if err.exists() else None,
        next_action=NEXT.get(last, "./run.sh   (resumes at the first unfinished stage)"),
        final=run.stage_done("validated"), uploaded=run.stage_done("uploaded"),
    )


def write(cfg: Config) -> dict:
    s = collect(cfg)
    w = cfg.paths.work
    w.mkdir(parents=True, exist_ok=True)

    def put(name, text):
        tmp = w / (name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, w / name)

    put("state.json", json.dumps(s, indent=1, default=str))
    rows = "\n".join(f"| {k} | {'done ' + v if v else 'pending'} |" for k, v in s["stages"].items())
    g = s["generation"]
    put("STATUS.md", f"""# λ=0 completion run — STATUS
Updated {s['updated']} · code {s['code_commit'][:12]}{' (dirty)' if s['code_dirty'] else ''} · inputs {s['input_repo']}@{str(s['input_revision'])[:12]}

**Current stage:** {s['current_stage'] or 'not started'}
**Next action:** `{s['next_action']}`

| stage | state |
|---|---|
{rows}

Generation units (10,000-row shards): p1 {g['p1']['units_done']}/{g['p1']['units_total']}, distill {g['distill']['units_done']}/{g['distill']['units_total']}
Live workers: {len(s['live_workers'])} · active claims: {len(s['active_claims'])}
Latest smoke attempt: {(s['smoke_attempt'] or {}).get('status', 'none')}
Untrusted stage records (recomputed by ./run.sh): {', '.join(s['untrusted_records']) or 'none'}
Last error: {('see state.json') if s['last_error'] else 'none'}

READY on the Hub: {'YES ' + json.dumps({k: s['uploaded'][k] for k in ('repo', 'verified_commit')}) if s['uploaded'] else 'no'}
""")
    put("HANDOFF.md", f"""# HANDOFF — λ=0 completion run (self-contained)

Goal: complete the λ=0 DISAGREEMENT-AWARE corpus of the KYS 3B/600M experiment: rewrite the never-rewritten
λ=0 documents with BOTH production prompts (Wikipedia-style grounded, distill; both on the ORIGINAL text), merge
with the reused production outputs, strip, retain GLOBALLY at λ=0 to 10B train tokens, add the identical 10B
shared base, shuffle (seed 42), tokenize (llama-2, '</s>' per doc), validate and upload to `{cfg.operator.get('output_repo')}`.
No training happens here.

Read first: STATUS.md, state.json (this directory), then `{REPO}/README.md`.
Before starting anything check for live workers: `python -m l0yaki.cli status`.
Resume: `cd {REPO} && ./run.sh` — every stage verifies finished outputs and redoes only missing/invalid work.
Never edit configs/release.yaml; operator values are only in configs/operator.yaml.
Outputs under `run/` are production; `smoke/` and `mock_run/` are never merged or uploaded.
""")
    put("RUNBOOK.md", f"""# RUNBOOK
```bash
cd {REPO}
./setup.sh                      # check host, create/verify env {cfg.paths.env}, download+verify inputs and model
./run.sh smoke                  # bounded on-device smoke test of both prompts (required once per runtime)
./run.sh                        # resumable: generation (one worker per GPU) -> post-processing -> upload
./run.sh status                 # this summary, live workers, claims
./run.sh stop                   # stop this host's workers (claims become reclaimable)
```
Interrupted? Re-run `./run.sh`. Changing `gpus` between runs is safe (work is claimed per shard).
A stale claim (worker died) is reclaimed automatically: immediately on the same host, else after 30 min.
""")
    return s


def record_error(cfg: Config, exc: BaseException):
    run = Layout(cfg, "run")
    p = run.stage_dir / "LAST_ERROR.txt"
    p.write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n" + "".join(traceback.format_exception(exc)))
