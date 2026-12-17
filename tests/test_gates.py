"""Smoke-gate and namespace tests (CPU): smoke/mock results can never stand in for a real on-device smoke run,
and production generation refuses to start without one."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from l0yaki.config import Config  # noqa: E402
from l0yaki.runlayout import Layout  # noqa: E402
from l0yaki.smoke import run_smoke, smoke_gate  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    return Config(work_root_override=str(tmp_path), mock=True)


def test_gate_refuses_without_smoke(cfg):
    with pytest.raises(RuntimeError, match="no passing on-device smoke"):
        smoke_gate(cfg)


def test_gate_refuses_mock_record(cfg):
    lay = Layout(cfg, "smoke")
    lay.mark_stage("smoke_passed", dict(passed=True, backend="mock", runtime=dict(backend="mock")))
    with pytest.raises(RuntimeError, match="no passing on-device smoke"):
        smoke_gate(cfg)


def test_gate_refuses_other_release(cfg):
    from l0yaki.smoke import begin_attempt, end_attempt

    lay = Layout(cfg, "smoke")
    a = begin_attempt(lay)
    lay.mark_stage("smoke_passed", dict(passed=True, backend="vllm", runtime={}, attempt_id=a))
    end_attempt(lay, a, "passed", None)
    rec = json.loads((lay.root / "_stages/smoke_passed.json").read_text())
    rec["release_sha256"] = "0" * 64
    (lay.root / "_stages/smoke_passed.json").write_text(json.dumps(rec))
    with pytest.raises(RuntimeError, match="release_sha256 changed"):
        smoke_gate(cfg, runtime={})


def test_no_mock_smoke(cfg):
    with pytest.raises(RuntimeError, match="on-device only"):
        run_smoke(cfg, backend="mock")


def test_mock_backend_cannot_write_production_namespace(cfg):
    from l0yaki.generate import run_worker

    with pytest.raises(RuntimeError, match="mock backend"):
        run_worker(cfg, Layout(cfg, "run"), "mock")


def test_fetch_retries_rate_limits_but_not_real_errors(monkeypatch):
    import l0yaki.fetch as f

    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("429 Client Error: Too Many Requests for url: https://huggingface.co/api/...")
        return "ok"

    assert f._download_with_retry("t", flaky) == "ok" and calls["n"] == 3
    with pytest.raises(RuntimeError, match="401"):
        f._download_with_retry("t", lambda: (_ for _ in ()).throw(RuntimeError("401 Unauthorized")))


def test_fetch_treats_silent_partial_snapshot_as_transient(monkeypatch, tmp_path):
    """huggingface_hub returns a partial local_dir on 429 without raising; fetch must retry, not verify garbage."""
    import huggingface_hub
    import l0yaki.fetch as f
    from l0yaki.config import Config

    import hashlib

    monkeypatch.setattr("time.sleep", lambda s: None)
    cfg = Config(work_root_override=str(tmp_path), mock=True)
    dest = cfg.paths.inputs
    n = {"calls": 0}
    sums = hashlib.sha256(b"x").hexdigest() + "  lambda0/a.bin\n"
    dig = hashlib.sha256(sums.encode()).hexdigest()
    cfg.release["inputs"].update(sha256sums_sha256=dig, files=1, bytes=1, data_revision="d" * 40)

    def fake_snapshot(**kw):
        n["calls"] += 1
        (dest / "manifests").mkdir(parents=True, exist_ok=True)
        (dest / "lambda0").mkdir(parents=True, exist_ok=True)
        if n["calls"] >= 2:
            (dest / "lambda0/a.bin").write_bytes(b"x")
            (dest / "INPUTS_READY.json").write_text(json.dumps(dict(inputs_ready=True, sha256sums_sha256=dig,
                                                                    data_revision="d" * 40)))
        (dest / "manifests/SHA256SUMS").write_text(sums)
        return str(dest)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    r = f.fetch_inputs(cfg)
    assert n["calls"] == 2 and r["files"] == 1
