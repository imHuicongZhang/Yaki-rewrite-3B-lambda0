"""`python -m l0yaki.cli <command>` (wrapped by ./setup.sh and ./run.sh).

  check        host diagnostics + operator placeholder validation (no downloads)
  fetch        download + sha256-verify the pinned inputs and model (resumable)
  smoke        on-device smoke test of both prompts (namespace `smoke`)
  run          resumable production pipeline: generation -> post-processing -> upload
  status       rebuild and print STATUS.md (live workers, claims, stage records)
  stop         stop this host's generation workers (their claims become reclaimable)
Test-only:  run --mock --work-root DIR    CPU orchestration with the mock backend (never uploadable)
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys

from .config import OPERATOR_YAML, Config, ConfigError, placeholder_problems


def _cfg(a) -> Config:
    if getattr(a, "mock", False):
        return Config(work_root_override=a.work_root, mock=True)
    return Config()


def cmd_check(a) -> int:
    from . import envcheck

    probs = placeholder_problems(OPERATOR_YAML)
    for p in probs:
        print(f"FAIL  operator          {p}")
    wr = gpus = None
    launcher = "local"
    if not probs:
        cfg = Config()
        wr, gpus = str(cfg.paths.work), ",".join(cfg.gpu_list())
        launcher = cfg.operator.get("launcher", "local")
    rc = envcheck.main((["--work-root", wr] if wr else []) + (["--gpus", gpus] if gpus else [])
                       + ["--launcher", launcher])
    return 1 if probs else rc


def cmd_fetch(a) -> int:
    from .fetch import fetch_all
    from .runlayout import Layout

    cfg = _cfg(a)
    res = fetch_all(cfg, verify_only=a.verify_only)
    _mark_inputs(Layout(cfg, "run"), res)
    print(json.dumps(res, indent=1))
    return 0


def _mark_inputs(lay, res: dict) -> None:
    """(Re)write inputs_verified only when its content changes, so downstream records stay bound to it."""
    from .runlayout import record_digest

    new = {k: v for k, v in res.items()}
    old = lay.raw_record("inputs_verified")
    if old and not lay.stage_problems("inputs_verified"):
        probe = dict(old)
        for k in list(probe):
            if k not in new:
                probe.pop(k)
        if record_digest(probe) == record_digest(new):
            return
    lay.mark_stage("inputs_verified", new)


def cmd_smoke(a) -> int:
    from .smoke import run_smoke

    if a.mock:
        print("the smoke test is on-device only (vLLM on a GPU); there is no mock smoke", file=sys.stderr)
        return 2
    cfg = _cfg(a)
    res = run_smoke(cfg, backend="vllm")
    for c in res["checks"]:
        print(f"{'PASS' if c['ok'] else 'FAIL'}  {c['check']:32s} {c['detail']}")
    print(json.dumps(res["info"], indent=1, default=str))
    print("SMOKE", "PASSED" if res["passed"] else "FAILED")
    return 0 if res["passed"] else 1


def cmd_run(a) -> int:
    from . import post, state
    from .generate import run_worker
    from .launch import start_workers, wait_workers
    from .runlayout import Layout

    cfg = _cfg(a)
    ns = "mock" if a.mock else "run"
    lay = Layout(cfg, ns)

    def need(name):
        """True if `name` must be (re)computed.  The check is DEEP (sha256 of every artifact) because a later stage
        may consume these files; an untrusted record is moved aside and its changed artifacts quarantined first."""
        probs = lay.stage_problems(name, deep=True)
        if not probs:
            return False
        if probs != ["missing"]:
            lay.invalidate(name, probs)
        return True

    if not a.mock and cfg.operator.get("allow_production") is not True:
        print("PRODUCTION IS NOT ENABLED: configs/operator.yaml has allow_production: false.\n"
              "  1. ./run.sh smoke   on one GPU of the production type, and review <WORK_ROOT>/smoke/reports/SMOKE_REPORT.json\n"
              "  2. only then set allow_production: true and run ./run.sh", file=sys.stderr)
        return 3
    try:
        with lay.controller():
            if not a.mock and not a.no_upload and not a.until:
                from . import upload as _up

                pf = _up.preflight(cfg)   # read-only: login, namespace, confirmed write grant, visibility, foreign data
                lay.log(f"upload destination checked (read-only): {pf}")
            if not a.mock:
                from .fetch import fetch_all

                first = need("inputs_verified")
                res = fetch_all(cfg, verify_only=not first)   # every run: manifest digest, READY, extras, hashes
                _mark_inputs(lay, res)
                state.write(cfg)
            elif need("inputs_verified"):
                lay.mark_stage("inputs_verified", dict(mock=True))
            if need("generation_validated"):
                if not a.mock:
                    from .smoke import smoke_gate

                    smoke_gate(cfg)        # before any GPU work; each worker re-checks with its own device
                if a.mock and a.inline_workers:
                    for _ in range(a.inline_workers):
                        run_worker(cfg, lay, "mock", max_units=a.max_units)
                else:
                    start_workers(cfg, lay, backend="mock" if a.mock else "vllm")
                    wait_workers(lay, poll=10 if a.mock else 120)
                post.validate_generation(cfg, lay)
            steps = [("merged", post.merge), ("stripped", post.strip), ("retained", post.retain),
                     ("assembled", post.assemble), ("base", post.base), ("shuffled", post.shuffle),
                     ("tokenized", post.tokenize), ("validated", post.validate_final)]

            def run_steps():
                for name, fn in steps:
                    if a.until and STOP_ORDER.index(name) > STOP_ORDER.index(a.until):
                        break
                    if need(name):
                        lay.log(f"== stage {name}")
                        fn(cfg, lay)
                    if not a.mock:
                        state.write(cfg)

            try:
                run_steps()
            except post.CorpusMismatch as e:       # self-consistent records over wrong rows: rebuild them ONCE
                lay.log(f"final validation refused the corpus: {e}; rebuilding from assemble on (once)")
                post.distrust_corpus(lay, f"final validation refused the corpus: {e}")
                run_steps()                        # a second mismatch is raised: nothing is validated or published
            if not a.mock and not a.no_upload and not a.until:
                from .upload import upload

                upload(cfg, lay)          # idempotent: verifies the remote and resumes at the right step
            if not a.mock:
                state.write(cfg)
        return 0
    except Exception as e:
        if not a.mock:
            state.record_error(cfg, e)
            state.write(cfg)
        raise


STOP_ORDER = ["merged", "stripped", "retained", "assembled", "base", "shuffled", "tokenized", "validated"]


def cmd_status(a) -> int:
    from . import state

    cfg = _cfg(a)
    state.write(cfg)
    print((cfg.paths.work / "STATUS.md").read_text())
    return 0


def cmd_stop(a) -> int:
    from .launch import live_workers
    from .runlayout import Layout

    cfg = _cfg(a)
    for ns in ("run", "smoke"):
        for w in live_workers(Layout(cfg, ns)):
            if w.get("pid"):
                os.killpg(os.getpgid(int(w["pid"])), signal.SIGTERM)
                print(f"stopped pid {w['pid']} (gpu {w.get('gpu')})")
            elif w.get("slurm_job"):
                os.system(f"scancel {w['slurm_job']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="l0")
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "fetch", "smoke", "run", "status", "stop"):
        p = sp.add_parser(name)
        p.add_argument("--mock", action="store_true", help="TEST ONLY: CPU mock backend in <work-root>/mock_run")
        p.add_argument("--work-root", default=None)
        if name == "fetch":
            p.add_argument("--verify-only", action="store_true")
        if name == "run":
            p.add_argument("--no-upload", action="store_true",
                           help="build and validate the corpus without publishing (no HF write token needed)")
            p.add_argument("--until", choices=STOP_ORDER, default=None)
            p.add_argument("--inline-workers", type=int, default=0, help="mock only: run N workers in-process")
            p.add_argument("--max-units", type=int, default=None, help="mock only: units per inline worker")
    a = ap.parse_args(argv)
    if a.mock and not a.work_root:
        ap.error("--mock requires --work-root")
    try:
        return {"check": cmd_check, "fetch": cmd_fetch, "smoke": cmd_smoke, "run": cmd_run,
                "status": cmd_status, "stop": cmd_stop}[a.cmd](a)
    except ConfigError as e:
        print(f"CONFIG ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
