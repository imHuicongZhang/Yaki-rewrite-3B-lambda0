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
    lay = Layout(cfg, "smoke")
    lay.mark_stage("smoke_passed", dict(passed=True, backend="vllm", runtime={}))
    rec = json.loads((lay.root / "_stages/smoke_passed.json").read_text())
    rec["release_sha256"] = "0" * 64
    (lay.root / "_stages/smoke_passed.json").write_text(json.dumps(rec))
    with pytest.raises(RuntimeError, match="different release"):
        smoke_gate(cfg)


def test_no_mock_smoke(cfg):
    with pytest.raises(RuntimeError, match="on-device only"):
        run_smoke(cfg, backend="mock")


def test_mock_backend_cannot_write_production_namespace(cfg):
    from l0yaki.generate import run_worker

    with pytest.raises(RuntimeError, match="mock backend"):
        run_worker(cfg, Layout(cfg, "run"), "mock")
