"""Regression tests for the 2026-12-16 audit (issues 1-9).  CPU only; no network; no real Hub writes."""
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import fakes  # noqa: E402
from l0yaki.config import Config, ConfigError, operator_scalar, resolve_gpus  # noqa: E402
from l0yaki.runlayout import Layout, StageRecordError, inventory  # noqa: E402


# =============================================================== 1. pandas / environment
def test_pandas_pinned_in_all_locks_and_hash_locks_match_lock():
    key = lambda s: re.sub(r"[-_.]+", "-", s.split("==")[0]).lower()  # noqa: E731
    lock = {key(l): l.split("==")[1].strip() for l in (REPO / "requirements/runtime.lock.txt").read_text().splitlines()
            if l and not l.startswith("#")}
    for dep in ("pandas", "python-dateutil", "six", "pytz", "tzdata", "numpy", "pyarrow"):
        assert dep in lock, dep
    for arch in ("aarch64", "x86_64"):
        txt = (REPO / f"requirements/runtime.{arch}.hashes.txt").read_text()
        pins = dict(re.findall(r"^([A-Za-z0-9_.\-]+)==(\S+) \\$", txt, re.M))
        assert {key(k): v for k, v in pins.items()} == lock, arch
        assert len(re.findall(r"--hash=sha256:[0-9a-f]{64}", txt)) == len(lock)


def test_vendored_strip_works_on_int32_parquet_in_this_env(tmp_path):
    """The failure mode of issue 1: strip_shard's no-change path calls DataType.to_pandas_dtype()."""
    import pandas  # noqa: F401  -- must be importable in the runtime env

    from kys3b.post.strip import strip_shard

    src = tmp_path / "raw.parquet"
    pq.write_table(pa.table({"doc_id": pa.array([1], pa.int64()), "rewritten": pa.array(["x."], pa.large_string()),
                             "rewritten_tokens": pa.array([2], pa.int32()), "status": pa.array([2], pa.int8()),
                             "finish_reason": pa.array(["stop"], pa.large_string()),
                             "input_tokens_qwen": pa.array([9], pa.int32())}), src)
    r = strip_shard(src, tmp_path / "out.parquet", "disagreement-aware", "p1", None)
    assert r["rows"] == 1 and pq.read_schema(tmp_path / "out.parquet").field("rewritten_tokens").type == pa.int32()


def test_env_selftest_script_runs():
    r = subprocess.run([sys.executable, "-I", str(REPO / "scripts/env_selftest.py"), str(REPO)],
                       capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    if "foreign site-packages" in r.stdout or "user site-packages" in r.stdout:
        pytest.skip("test interpreter is not an isolated rewrite env: " + r.stdout[-300:])
    assert r.returncode == 0, r.stdout + r.stderr


def test_create_env_never_modifies_existing_env_and_pip_check_is_fatal():
    s = (REPO / "scripts/create_env.sh").read_text()
    assert "pip check || true" not in s and "WARNING: pip check" not in s
    assert "It is NOT modified or removed" in s and "PYTHONNOUSERSITE=1" in s and "env_selftest.py" in s
    assert "rm -rf" not in s


# =============================================================== 2 + 7. export / upload with a fake Hub
@pytest.fixture
def run_state(tmp_path, monkeypatch):
    cfg, lay = fakes.fake_validated_run(tmp_path / "wr")
    hub = fakes.FakeHub()
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub.download)
    return cfg, lay, hub


def _sums(ex):
    return dict(reversed(l.split("  ", 1)) for l in (ex / "manifests/SHA256SUMS").read_text().splitlines())


def test_export_is_explicit_and_excludes_cache_ready_and_stale(run_state):
    from l0yaki.upload import build_export

    cfg, lay, _ = run_state
    ex = lay.root / "export"
    for rel in (".cache/huggingface/upload/data/x.metadata", "READY.json", "data/shuffled/part_99999.parquet",
                "orphan.txt"):
        (ex / rel).parent.mkdir(parents=True, exist_ok=True)
        (ex / rel).write_text("stale")
    ex2, rec = build_export(cfg, lay)
    sums = _sums(ex2)
    assert not any(k.startswith(".cache/") or k == "READY.json" or "99999" in k or k == "orphan.txt" for k in sums)
    assert (ex / ".cache/huggingface/upload/data/x.metadata").exists()          # Hub cache untouched
    stale = list((lay.root / "export_stale").rglob("*"))
    assert {p.name for p in stale if p.is_file()} == {"READY.json", "part_99999.parquet", "orphan.txt"}
    assert set(sums) == {k[len("export/"):] for k in rec["artifacts"]} - {"manifests/SHA256SUMS"}
    # engine record's absolute log path is sanitised
    eng = (ex / "manifests/engines/engine_host_1.json").read_text()
    assert "<WORK_ROOT>" in eng and str(cfg.paths.work) not in eng
    # a rebuild after the Hub wrote more cache files is a no-op (same record, same SHA256SUMS bytes)
    (ex / ".cache/huggingface/upload/more.metadata").write_text("x")
    before = (ex / "manifests/SHA256SUMS").read_bytes()
    _, rec2 = build_export(cfg, lay)
    assert rec2["sums_sha256"] == rec["sums_sha256"] and (ex / "manifests/SHA256SUMS").read_bytes() == before


def test_export_refuses_credentials(run_state):
    from l0yaki.upload import PublishError, build_export

    cfg, lay, _ = run_state
    (lay.workers_dir / "engine_host_2.json").write_text(json.dumps({"note": "hf_" + "A" * 34}))
    with pytest.raises(PublishError, match="credential"):
        build_export(cfg, lay)


def test_upload_happy_path_and_remote_set_exact(run_state):
    from l0yaki.upload import upload

    cfg, lay, hub = run_state
    rec = upload(cfg, lay, api=hub)
    files = hub.head("yaki/kys-l0-final")["files"]
    sums = _sums(lay.root / "export")
    assert set(files) == set(sums) | {"manifests/SHA256SUMS", ".gitattributes", "READY.json"}
    ready = json.loads(files["READY.json"])
    assert ready["sums_sha256"] == rec["sums_sha256"] and rec["ready_commit"] == hub.head("yaki/kys-l0-final")["sha"]
    assert ("create_repo", "yaki/kys-l0-final", True) in hub.calls
    up = [c for c in hub.calls if c[0] == "upload_file"]
    assert len(up) == 1 and up[0][2] == ready["verified_commit"]                   # parent-commit guard used
    assert upload(cfg, lay, api=hub) == lay.raw_record("uploaded")                  # idempotent


def test_upload_interrupted_mid_upload_resumes(run_state):
    from l0yaki.upload import upload

    cfg, lay, hub = run_state
    hub.fail["mid_upload"] = fakes.Injected("connection reset")
    with pytest.raises(fakes.Injected):
        upload(cfg, lay, api=hub)
    built = lay.raw_record("export_built")
    upload(cfg, lay, api=hub)
    assert lay.raw_record("export_built") == built                                  # payload reused unchanged
    assert "READY.json" in hub.head("yaki/kys-l0-final")["files"]


def test_upload_interrupted_after_verification_before_ready(run_state):
    from l0yaki.upload import upload

    cfg, lay, hub = run_state
    hub.fail["before_upload_file"] = fakes.Injected("killed")
    with pytest.raises(fakes.Injected):
        upload(cfg, lay, api=hub)
    assert "READY.json" not in hub.head("yaki/kys-l0-final")["files"] and not lay.raw_record("uploaded")
    upload(cfg, lay, api=hub)
    assert "READY.json" in hub.head("yaki/kys-l0-final")["files"]


def test_upload_interrupted_after_remote_ready_before_local_record(run_state, monkeypatch):
    import l0yaki.runlayout as rl
    from l0yaki.upload import upload

    cfg, lay, hub = run_state
    orig = rl.Layout.mark_stage

    def boom(self, name, *a, **k):
        if name == "uploaded":
            raise fakes.Injected("killed before the local record")
        return orig(self, name, *a, **k)

    monkeypatch.setattr(rl.Layout, "mark_stage", boom)
    with pytest.raises(fakes.Injected):
        upload(cfg, lay, api=hub)
    monkeypatch.setattr(rl.Layout, "mark_stage", orig)
    n_commits = len(hub.repos["yaki/kys-l0-final"]["commits"])
    rec = upload(cfg, lay, api=hub)
    assert len(hub.repos["yaki/kys-l0-final"]["commits"]) == n_commits             # nothing re-uploaded
    assert rec["ready_commit"] == hub.head("yaki/kys-l0-final")["sha"]


def test_ready_parent_guard_refuses_concurrent_push(run_state):
    from l0yaki.upload import upload

    cfg, lay, hub = run_state
    hub.fail["before_upload_file"] = lambda repo: hub.push_foreign(repo)
    with pytest.raises(fakes.Injected, match="412"):
        upload(cfg, lay, api=hub)
    assert "READY.json" not in hub.head("yaki/kys-l0-final")["files"]


@pytest.mark.parametrize("mutate,match", [
    (lambda hub, cfg: setattr(hub, "user", "someone-else") or hub.orgs.clear(), "neither the logged-in user"),
    (lambda hub, cfg: setattr(hub, "role", "read"), "read-only"),
    (lambda hub, cfg: (setattr(hub, "role", "fineGrained"), setattr(hub, "scoped", [])), "no repo.write"),
    (lambda hub, cfg: (hub.create_repo("yaki/kys-l0-final", private=False)), "private=False"),
    (lambda hub, cfg: (hub.create_repo("yaki/kys-l0-final", private=True),
                       hub.push_foreign("yaki/kys-l0-final", "data/shuffled/part_77777.parquet")), "not part of this export"),
    (lambda hub, cfg: (hub.create_repo("yaki/kys-l0-final", private=True),
                       hub.push_foreign("yaki/kys-l0-final", "READY.json", b'{"sums_sha256": "other"}')), "different export"),
])
def test_upload_identity_scope_visibility_and_foreign_data_refused(run_state, mutate, match):
    from l0yaki.upload import PublishError, upload

    cfg, lay, hub = run_state
    mutate(hub, cfg)
    n = {k: len(v["commits"]) for k, v in hub.repos.items()}
    with pytest.raises(PublishError, match=match):
        upload(cfg, lay, api=hub)
    assert {k: len(v["commits"]) for k, v in hub.repos.items()} == n                # nothing written


def test_upload_to_org_namespace_allowed(tmp_path, monkeypatch):
    from l0yaki.upload import check_identity

    hub = fakes.FakeHub(user="yaki", orgs=("yaki-lab",))
    assert check_identity(hub, "yaki-lab/x")["namespace"] == "yaki-lab"
    with pytest.raises(Exception, match="input repository"):
        check_identity(hub, "wytro/3B-rewrite")


def test_operator_types_are_strict(tmp_path):
    base = 'work_root: /data/y\ngpus: "0"\noutput_repo: yaki/x\noutput_private: {}\n'
    for bad in ('"true"', "yes please", "1"):
        p = tmp_path / "op.yaml"
        p.write_text(base.format(bad))
        with pytest.raises(ConfigError):
            Config(operator_path=p)
    p.write_text(base.format("false"))
    assert Config(operator_path=p).operator["output_private"] is False


# =============================================================== 3. stage binding
def test_markers_alone_cannot_publish(tmp_path):
    """The offline simulation of issue 3: hand-written validated + vllm generation records, no files."""
    from l0yaki.upload import build_export

    cfg = Config(work_root_override=str(tmp_path), mock=True)
    lay = Layout(cfg, "run")
    (lay.stage_dir / "validated.json").write_text(json.dumps(dict(rows=1, release_sha256=cfg.release_sha256)))
    (lay.stage_dir / "generation_validated.json").write_text(json.dumps(dict(backend="vllm")))
    with pytest.raises(StageRecordError):
        build_export(cfg, lay)
    assert not (lay.root / "export/manifests/SHA256SUMS").exists()


def test_stage_record_binding(run_state):
    cfg, lay, _ = run_state
    assert lay.stage_problems("validated") == []
    # same-size corruption: quick check passes, deep check refuses
    part = lay.root / "final/shuffled/part_00000.parquet"
    b = bytearray(part.read_bytes())
    b[len(b) // 2] ^= 0xFF
    os.chmod(part, 0o644)
    part.write_bytes(bytes(b))
    assert lay.stage_problems("shuffled") == []
    assert any("content changed" in p for p in lay.stage_problems("shuffled", deep=True))
    # a missing artifact and an upstream change are both detected
    (lay.root / "tokenized/00001_text.ds").unlink()
    assert any("missing" in p for p in lay.stage_problems("tokenized"))
    lay.mark_stage("base", dict(docs=5, train_tokens=21), lay.raw_record("base")["artifacts"])
    assert any("upstream base" in p for p in lay.stage_problems("shuffled"))
    # release / input identity changes invalidate
    cfg.release_sha256 = "0" * 64
    assert any("release_sha256" in p for p in lay.stage_problems("retained"))


def test_controller_lock_excludes_second_controller_and_reclaims_dead_one(tmp_path):
    cfg = Config(work_root_override=str(tmp_path), mock=True)
    lay = Layout(cfg, "mock")
    with lay.controller():
        with pytest.raises(RuntimeError, match="another controller"):
            with lay.controller():
                pass
    code = (f"import sys,time; sys.path.insert(0,{str(REPO)!r}); from l0yaki.config import Config; "
            f"from l0yaki.runlayout import Layout; c=Config(work_root_override={str(tmp_path)!r}, mock=True); "
            "l=Layout(c,'mock'); cm=l.controller(); cm.__enter__(); print('held', flush=True); time.sleep(600)")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "held"
    with pytest.raises(RuntimeError, match="another controller"):
        with lay.controller():
            pass
    p.kill()
    p.wait()
    with lay.controller():          # dead same-host owner (pid gone) is reclaimed immediately
        pass


# =============================================================== 4. smoke attempts
def _pass_smoke(cfg, eff, runtime):
    from l0yaki.smoke import _device_class, _engine_binding, begin_attempt, end_attempt

    lay = Layout(cfg, "smoke")
    a = begin_attempt(lay)
    f = lay.root / "reports/SMOKE_REPORT.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("{}")
    lay.mark_stage("smoke_passed", dict(passed=True, backend="vllm", attempt_id=a, runtime=runtime,
                                        device_class=_device_class(eff), engine_binding=_engine_binding(eff)),
                   inventory([f], lay.root))
    end_attempt(lay, a, "passed", None)
    return lay


EFF = dict(tensor_parallel_size=1, max_model_len=32768, gpu_memory_utilization=0.85, max_num_batched_tokens=16384,
           enable_prefix_caching=True, enable_chunked_prefill=True, kv_cache_dtype="auto", quantization=None,
           dtype="torch.bfloat16", cudagraph_mode="FULL_AND_PIECEWISE", attention_backend="FLASHINFER",
           device="NVIDIA GB200", capability=[10, 0])
RT = dict(vllm="0.22.0", torch="2.11.0+cu130", torch_cuda="13.0", transformers="4.57.6")


def test_smoke_gate_pass_then_new_attempt_then_failure(tmp_path):
    from l0yaki.smoke import SmokeGateError, begin_attempt, end_attempt, smoke_gate

    cfg = Config(work_root_override=str(tmp_path), mock=True)
    lay = _pass_smoke(cfg, EFF, RT)
    assert smoke_gate(cfg, runtime=RT)["attempt_id"]
    assert smoke_gate(cfg, engine=dict(EFF, device_uuid="GPU-other"), runtime=RT)   # another GPU of the same class
    a = begin_attempt(lay)                                     # a new attempt invalidates the old pass at once
    with pytest.raises(SmokeGateError, match="'running'"):
        smoke_gate(cfg, runtime=RT)
    end_attempt(lay, a, "failed", ["x"])
    with pytest.raises(SmokeGateError, match="'failed'"):
        smoke_gate(cfg, runtime=RT)
    assert list((lay.stage_dir / "history").glob("smoke_passed.*.json"))             # kept, not deleted


@pytest.mark.parametrize("engine,runtime,match", [
    (dict(EFF, capability=[9, 0], device="NVIDIA H100"), RT, "differs from the smoke-tested"),
    (dict(EFF, attention_backend="FLASH_ATTN"), RT, "attention backend"),
    (dict(EFF, max_num_batched_tokens=8192), RT, "effective engine"),
    (None, dict(RT, vllm="0.23.0"), "runtime changed"),
])
def test_smoke_gate_binds_device_engine_runtime(tmp_path, engine, runtime, match):
    from l0yaki.smoke import SmokeGateError, smoke_gate

    cfg = Config(work_root_override=str(tmp_path), mock=True)
    _pass_smoke(cfg, EFF, RT)
    with pytest.raises(SmokeGateError, match=match):
        smoke_gate(cfg, engine=engine, runtime=runtime)


def test_smoke_gate_refuses_tampered_or_stale_record(tmp_path):
    from l0yaki.smoke import SmokeGateError, smoke_gate

    cfg = Config(work_root_override=str(tmp_path), mock=True)
    lay = _pass_smoke(cfg, EFF, RT)
    (lay.root / "reports/SMOKE_REPORT.json").write_text('{"passed": true, "tampered": 1}')
    with pytest.raises(SmokeGateError, match="not trusted"):
        smoke_gate(cfg, runtime=RT)
    cfg2 = Config(work_root_override=str(tmp_path / "b"), mock=True)
    _pass_smoke(cfg2, EFF, RT)
    cfg2.release_sha256 = "f" * 64
    with pytest.raises(SmokeGateError, match="release_sha256"):
        smoke_gate(cfg2, runtime=RT)


def test_production_worker_checks_smoke_before_loading_model(tmp_path):
    from l0yaki.generate import run_worker
    from l0yaki.smoke import SmokeGateError

    cfg = Config(work_root_override=str(tmp_path), mock=True)
    with pytest.raises(SmokeGateError):
        run_worker(cfg, Layout(cfg, "run"), "vllm")


# =============================================================== 5. fetch / input verification
def test_fetch_verify_only_accepts_a_complete_tree(tmp_path):
    from l0yaki.fetch import fetch_inputs

    cfg, dig = fakes.fake_inputs(tmp_path)
    r = fetch_inputs(cfg, verify_only=True)
    assert r["files"] == 3 and r["sha256sums_sha256"] == dig
    assert (cfg.paths.inputs / "_REVISION").exists()


@pytest.mark.parametrize("damage,match", [
    ("empty", "sha256"), ("truncated", "sha256"), ("no_ready", "INPUTS_READY"), ("ready_other", "not the pinned"),
    ("corrupt_same_size", "sha256 mismatches"), ("partial", "missing"), ("stale_extra", "not in the pinned manifest"),
    ("other_revision", "fetched at revision"), ("no_sums", "missing"),
])
def test_fetch_refuses_bad_caches(tmp_path, damage, match):
    from l0yaki.fetch import InputError, fetch_inputs

    cfg, dig = fakes.fake_inputs(tmp_path)
    d = cfg.paths.inputs
    sums = d / "manifests/SHA256SUMS"
    if damage == "empty":
        sums.write_text("")
        (d / "INPUTS_READY.json").unlink()
    elif damage == "truncated":
        sums.write_text("\n".join(sums.read_text().splitlines()[:-1]) + "\n")
    elif damage == "no_ready":
        (d / "INPUTS_READY.json").unlink()
    elif damage == "ready_other":
        (d / "INPUTS_READY.json").write_text(json.dumps(dict(inputs_ready=True, sha256sums_sha256="0" * 64,
                                                             data_revision="d" * 40)))
    elif damage == "corrupt_same_size":
        (d / "shared_base/b.parquet").write_bytes(b"BBBBBB")
    elif damage == "partial":
        (d / "lambda0/a.parquet").unlink()
    elif damage == "stale_extra":
        (d / "lambda0/shard_00099.parquet").write_bytes(b"old")
    elif damage == "other_revision":
        (d / "_REVISION").write_text("0" * 40 + "\n")
    elif damage == "no_sums":
        sums.unlink()
    with pytest.raises(InputError, match=match):
        fetch_inputs(cfg, verify_only=True)
    assert not (d / "_REVISION").exists() or damage == "other_revision"


@pytest.mark.parametrize("line", ["0" * 64 + "  /etc/passwd", "0" * 64 + "  a/../b", "0" * 64 + " a",
                                  "xyz  a", "0" * 64 + "  a\\b"])
def test_sums_parser_rejects_unsafe_lines(tmp_path, line):
    from l0yaki.fetch import InputError, read_sums

    p = tmp_path / "S"
    p.write_text(line + "\n")
    with pytest.raises(InputError):
        read_sums(p)
    p.write_text("0" * 64 + "  a\n" + "1" * 64 + "  a\n")
    with pytest.raises(InputError, match="duplicate"):
        read_sums(p)


def test_release_pins_the_published_manifest():
    import yaml

    r = yaml.safe_load((REPO / "configs/release.yaml").read_text())["inputs"]
    assert r["sha256sums_sha256"] == "93b87be3741c5e8d316a8ca95bc37df95d25c51e37fc94533bbb01142df9affa"
    assert r["revision"] == "81af93f545b43fcb869ede2535c6821adf3f5552"
    assert r["data_revision"] == "59901dc7be1b95100b9a5daf2e6d1fd57f7249c6"
    assert r["files"] == 3207 and r["bytes"] == 39392439839


# =============================================================== 6. GPU ordinals
def test_gpu_ordinals_map_into_the_allocation():
    assert resolve_gpus(["0", "1"], "4,6", None) == ["4", "6"]
    assert resolve_gpus(["1"], "GPU-aaa,GPU-bbb", None) == ["GPU-bbb"]
    assert resolve_gpus(["0", "3"], None, 4) == ["0", "3"]
    for req, vis, n, m in ((["2"], "4,6", None, "outside this allocation"), (["0", "0"], "4,6", None, "duplicate"),
                           (["0"], "", None, "no usable GPU"), (["0"], "-1", None, "no usable GPU"),
                           (["0"], "4,4", None, "twice"), (["4"], None, 4, "do not exist"),
                           (["0"], None, None, "no GPU is visible"), ([], "0", None, "no GPUs")):
        with pytest.raises(ConfigError, match=m):
            resolve_gpus(req, vis, n)


def test_local_launcher_gives_children_allocation_devices(tmp_path, monkeypatch):
    import l0yaki.launch as L

    (tmp_path / "MOCK_CONFIG.json").write_text(json.dumps(dict(gpus="0,1")))
    cfg = Config(work_root_override=str(tmp_path), mock=True)
    lay = Layout(cfg, "run")
    seen = []

    class P:
        def __init__(self, cmd, env, **kw):
            seen.append(env["CUDA_VISIBLE_DEVICES"])
            self.pid = os.getpid()

    monkeypatch.setattr(L.subprocess, "Popen", P)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,6")
    L.start_workers(cfg, lay, backend="vllm")
    assert seen == ["4", "6"]
    reg = json.loads(L.registry(lay).read_text())
    assert [w["cuda_visible_devices"] for w in reg["workers"]] == ["4", "6"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    L.registry(lay).unlink()
    with pytest.raises(ConfigError, match="outside this allocation"):
        L.start_workers(cfg, lay, backend="vllm")


def test_slurm_launcher_respects_scheduler_isolation(tmp_path, monkeypatch):
    import l0yaki.launch as L

    (tmp_path / "MOCK_CONFIG.json").write_text(json.dumps(dict(gpus="0,1,2", launcher="slurm")))
    cfg = Config(work_root_override=str(tmp_path), mock=True)
    lay = Layout(cfg, "run")

    class R:
        stdout = "12345\n"

    monkeypatch.setattr(L.subprocess, "run", lambda *a, **k: R())
    L.start_workers(cfg, lay, backend="vllm")
    s = (lay.workers_dir / "worker.sbatch").read_text()
    assert "--array=0-2" in s and "--gres=gpu:1" in s and "export CUDA_VISIBLE_DEVICES" not in s
    assert "L0_WORKER_LOG" in s and "worker_slurm_run_%A_%a.log" in s


def test_worker_requires_exactly_one_visible_cuda_device(monkeypatch):
    import torch

    from l0yaki.generate import device_identity

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        device_identity()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(RuntimeError, match="exactly one GPU"):
        device_identity()


# =============================================================== 8. effective engine + envcheck
def test_check_effective_fails_closed():
    from l0yaki.generate import UNAVAILABLE, check_effective

    cfg = Config(work_root_override="/tmp/l0-unused", mock=True)
    assert check_effective(cfg, EFF) == []
    bad = check_effective(cfg, dict(EFF, tensor_parallel_size=UNAVAILABLE, kv_cache_dtype=UNAVAILABLE,
                                    max_model_len=1024, gpu_memory_utilization=0.5))
    joined = " ".join(bad)
    for k in ("tensor_parallel_size", "kv_cache_dtype", "max_model_len", "gpu_memory_utilization"):
        assert k in joined, k
    assert check_effective(cfg, {k: v for k, v in EFF.items() if k != "quantization"})   # missing != None
    assert check_effective(cfg, dict(EFF, quantization="fp8"))


def test_attention_backend_parsed_from_worker_log(tmp_path):
    from l0yaki.generate import attention_backend_from_log

    log = tmp_path / "w.log"
    log.write_text("(EngineCore pid=1) INFO [cuda.py:378] Using FLASH_ATTN attention backend out of potential\n")
    off = log.stat().st_size
    with open(log, "a") as f:
        f.write("(EngineCore pid=2) INFO [cuda.py:378] Using FLASHINFER attention backend out of potential backends\n")
    assert attention_backend_from_log(str(log), off) == "FLASHINFER"
    assert attention_backend_from_log(str(log), log.stat().st_size) is None
    assert attention_backend_from_log(None, 0) is None


def _envd(**rw):
    d = dict(machine="aarch64", glibc="ldd (GNU libc) 2.39", gpu=dict(ok=True, gpus=[dict(
        name="NVIDIA GB200", memory_mib=189471, driver="580.95", compute_cap="10.0")] * 4, visible=None),
        tools=dict(conda="/x", git="/x", gcc="/x"), disk_free_gb=900, ram_total_gb=800)
    e = dict(exists=True, python="3.11.9", vllm="0.22.0", torch="2.11.0+cu130", torch_cuda="13.0",
             transformers="4.57.6", cuda_available=True, devices=["NVIDIA GB200"], capabilities=[[10, 0]],
             arch_list=["sm_100"], lock_mismatch=[], lock_entries=201)
    from l0yaki.envcheck import ESSENTIAL_IMPORTS

    e.update({m: "1" for m in ESSENTIAL_IMPORTS if m not in e})
    e.update(rw)
    d["rewrite_env"] = e
    return d


def test_envcheck_fails_closed_on_env_problems():
    from l0yaki.envcheck import verdicts

    ok = verdicts(_envd(), 4)
    assert not [x for x in ok if x[0] == "FAIL"], ok
    for rw, key in ((dict(cuda_available=False), "cuda"), (dict(pandas="MISSING: ModuleNotFoundError"), "imports"),
                    (dict(lock_mismatch=["pandas: want 2.3.3 have None"]), "lock"), (dict(transformers="4.58.0"), "rewrite_env")):
        v = verdicts(_envd(**rw), 4)
        assert ("FAIL", key) in [(a, b) for a, b, _ in v], (rw, v)
    # a Slurm login node without GPUs is not a failure; the workers re-check
    d = _envd(cuda_available=False)
    d["gpu"] = dict(ok=False, error="nvidia-smi not found")
    assert not [x for x in verdicts(d, 4, "slurm") if x[0] == "FAIL"]
    assert [x for x in verdicts(d, 4, "local") if x[0] == "FAIL"]


# =============================================================== 9. liveness, claims, scripts
def test_liveness_rejects_zombies_and_reused_pids(tmp_path):
    from l0yaki.liveness import alive, make_claims, proc_start

    z = subprocess.Popen(["true"])
    for _ in range(100):
        st = proc_start(z.pid)
        if st and st[0] == "Z":
            break
        time.sleep(0.05)
    assert alive(z.pid) is False                               # zombie (and it gets reaped)
    s = subprocess.Popen(["sleep", "60"])
    try:
        ticks = proc_start(s.pid)[1]
        assert alive(s.pid, ticks) is True
        assert alive(s.pid, str(int(ticks) - 1)) is False      # same pid, different process start: dead
        cl = make_claims(tmp_path / "c", 1800)
        import socket

        from l0yaki.liveness import boot_id

        def claim(start):
            (tmp_path / "c/shard_00007.claim").write_text(json.dumps(dict(
                host=socket.gethostname(), boot_id=boot_id(), pid=s.pid, start_ticks=start, heartbeat=time.time(),
                worker="local", array_job="local", jobid="")))

        claim(ticks)
        assert cl.try_claim(7) is False                        # live owner keeps it
        claim(str(int(ticks) - 1))
        assert cl.try_claim(7) is True                         # reused pid: reclaimed
    finally:
        s.kill()
        s.wait()


def test_operator_scalar_parser(tmp_path):
    p = tmp_path / "o.yaml"
    p.write_text('work_root: "/data/my dir"   # comment\ngpus: \'0,1\'\nslurm:\n  time: "1:00"\noutput_private: true\n')
    assert operator_scalar("work_root", p) == "/data/my dir"
    assert operator_scalar("gpus", p) == "0,1"
    with pytest.raises(ConfigError):
        operator_scalar("time", p)                             # nested keys are not top-level scalars
    p.write_text("work_root: /a\nwork_root: /b\n")
    with pytest.raises(ConfigError, match="exactly one"):
        operator_scalar("work_root", p)


def test_no_brittle_parsing_left():
    for f in ("setup.sh", "run.sh", "scripts/run_tests.sh"):
        s = (REPO / f).read_text()
        assert "re.search(r'^work_root" not in s and "re.search(r'^gpus" not in s, f
        assert "operator_scalar" in s, f
    g = (REPO / "l0yaki/generate.py").read_text()
    assert '"generation" not in str(src)' not in g
