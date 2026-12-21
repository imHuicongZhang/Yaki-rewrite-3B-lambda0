"""Follow-up regressions (independent re-audit of 96924e6): OBS1-OBS7.  CPU only, in-memory Hub, no network.

Written red-first: every test here failed (or could not run) on 96924e6.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "vendor/kys3b_c593e44/src"))

import fakes  # noqa: E402
import mockdata  # noqa: E402
from l0yaki.config import Config  # noqa: E402
from l0yaki.runlayout import Layout, inventory  # noqa: E402

BINDING = ("stage", "namespace", "release_sha256", "inputs", "upstream", "post_runtime", "artifacts", "finished")
needs_tok = pytest.mark.skipif(mockdata.tok_dirs() is None, reason="set L0_TEST_QWEN_DIR / L0_TEST_LLAMA2_DIR")


def _env():
    return dict(os.environ, PYTHONPATH=str(REPO), TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1")


def _cli(work, *extra):
    return subprocess.run([sys.executable, "-m", "l0yaki.cli", "run", "--mock", "--inline-workers", "1", "--work-root",
                           str(work), "--no-upload", *extra], cwd=REPO, env=_env(), capture_output=True, text=True)


def _remark(lay, name, payload_update=None):
    """Simulate a buggy stage that recorded exactly what it wrote: re-record `name` over its current files."""
    rec = lay.raw_record(name)
    payload = {k: v for k, v in rec.items() if k not in BINDING}
    payload.update(payload_update or {})
    lay.mark_stage(name, payload, inventory([lay.root / r for r in rec["artifacts"]], lay.root))


def _rewrite(path, table):
    os.chmod(path, 0o644)
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def _same_size_swap(f, col, victim, candidates):
    """Replace value `victim` in column `col` by the first candidate that keeps the file byte size."""
    t = pq.read_table(f)
    size = f.stat().st_size
    vals = t.column(col).to_pylist()
    i = t.schema.get_field_index(col)
    for new in candidates:
        t2 = t.set_column(i, t.schema.field(col), pa.array([new if v == victim else v for v in vals], t.schema.field(col).type))
        tmp = f.with_suffix(".try")
        pq.write_table(t2, tmp, compression="zstd")
        if tmp.stat().st_size == size:
            os.chmod(f, 0o644)
            os.replace(tmp, f)
            return new
        tmp.unlink()
    raise AssertionError("no same-size substitution found")


def _final_ids(work, label):
    out = []
    for p in sorted((Path(work) / "mock_run/final/shuffled").glob("part_*.parquet")):
        t = pq.read_table(p, columns=["orig_doc_id", "source_prompt"])
        out += [d for d, s in zip(t.column(0).to_pylist(), t.column(1).to_pylist()) if s == label]
    return sorted(out)


def _expected_ids(work, p):
    sel = pq.read_table(Path(work) / "inputs/lambda0/selection/selection.parquet", columns=["doc_id"]).column(0).to_numpy()
    mask = np.load(Path(work) / f"mock_run/retention/keep_{p}.npy")
    return sorted(sel[mask].tolist())


# ================================================================== OBS7: corpus integrity
@pytest.fixture(scope="module")
def golden(tmp_path_factory):
    if mockdata.tok_dirs() is None:
        pytest.skip("set L0_TEST_QWEN_DIR / L0_TEST_LLAMA2_DIR")
    root = tmp_path_factory.mktemp("golden")
    mockdata.build(root / "G")
    r = _cli(root / "G")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return root / "G"


def _copy(golden, tmp_path):
    dst = tmp_path / "W"
    shutil.copytree(golden, dst, symlinks=True)
    for p in dst.rglob("*"):
        if p.is_file():
            os.chmod(p, 0o644)
    return dst


@needs_tok
def test_obs7_same_size_doc_id_substitution_in_stripped_never_reaches_the_corpus(tmp_path):
    W = tmp_path / "W"
    mockdata.build(W)
    r = _cli(W, "--until", "retained")
    assert r.returncode == 0, r.stderr[-2000:]
    f = W / "mock_run/stripped/p1/shard_00000.parquet"
    t = pq.read_table(f, columns=["doc_id", "status"])
    assert dict(zip(t.column(0).to_pylist(), t.column(1).to_pylist()))[1000] == 2
    sel = set(pq.read_table(W / "inputs/lambda0/selection/selection.parquet", columns=["doc_id"]).column(0).to_pylist())
    new = _same_size_swap(f, "doc_id", 1000, [x for x in range(1001, 1007) if x not in sel])
    lay = Layout(Config(work_root_override=str(W), mock=True), "mock")
    assert lay.stage_problems("stripped") == []                      # the shallow check cannot see it
    assert lay.stage_problems("stripped", deep=True)                 # the deep check does
    r = _cli(W)                                                     # resume without --until
    assert new not in _final_ids(W, "wikipedia")
    if r.returncode == 0:                                            # repaired: tampered file quarantined, recomputed
        assert _final_ids(W, "wikipedia") == _expected_ids(W, "p1")
        assert not lay.stage_problems("validated", deep=True)
        q = [p for p in (W / "mock_run/_quarantine").rglob("shard_00000.parquet") if "stripped" in p.as_posix()]
        assert q and new in pq.read_table(q[0], columns=["doc_id"]).column(0).to_pylist()
        r2 = _cli(W)                                                  # and a clean restart is a no-op success
        assert r2.returncode == 0, r2.stderr[-2000:]
    else:                                                            # or a safe, precise refusal
        assert lay.stage_problems("validated")
        assert "stripped/p1/shard_00000.parquet" in r.stderr


@needs_tok
def test_obs7_same_size_change_in_merged_is_repaired(tmp_path):
    W = tmp_path / "W"
    mockdata.build(W)
    assert _cli(W, "--until", "merged").returncode == 0          # strip has not consumed it yet
    f = W / "mock_run/merged/distill/shard_00001.parquet"
    ids = pq.read_table(f, columns=["doc_id"]).column(0).to_pylist()
    sel = set(pq.read_table(W / "inputs/lambda0/selection/selection.parquet", columns=["doc_id"]).column(0).to_pylist())
    victim = ids[3]
    new = _same_size_swap(f, "doc_id", victim, [x for x in range(victim + 1, victim + 7) if x not in sel])
    r = _cli(W)
    assert r.returncode == 0, r.stderr[-3000:]
    assert new not in _final_ids(W, "distill") and _final_ids(W, "distill") == _expected_ids(W, "distill")


@needs_tok
def test_obs7_consistently_recorded_id_swap_in_stripped_fails_safely(tmp_path):
    """A buggy strip that records what it wrote (hashes agree): positional masks must not be applied."""
    W = tmp_path / "W"
    mockdata.build(W)
    assert _cli(W, "--until", "retained").returncode == 0
    lay = Layout(Config(work_root_override=str(W), mock=True), "mock")
    f = W / "mock_run/stripped/p1/shard_00002.parquet"
    t = pq.read_table(f)
    ids = t.column("doc_id").to_pylist()
    ids[0], ids[1] = ids[1], ids[0]
    _rewrite(f, t.set_column(0, t.schema.field("doc_id"), pa.array(ids, t.schema.field("doc_id").type)))
    _remark(lay, "stripped")
    _remark(lay, "retained")                 # even if retention were (wrongly) re-recorded over it
    r = _cli(W)
    assert r.returncode != 0
    assert "doc_id" in (r.stdout + r.stderr) and "shard_00002" in (r.stdout + r.stderr)
    assert lay.stage_problems("validated")


def _tamper_shuffled(W, fn):
    """Apply fn(table)->table to the first shuffled part, re-record shuffled+tokenized consistently (simulates
    a buggy shuffle), then run validate_final directly.  Returns the exception (or None)."""
    from l0yaki import post

    cfg = Config(work_root_override=str(W), mock=True)
    lay = Layout(cfg, "mock")
    (lay.stage_dir / "validated.json").unlink()
    part = sorted((W / "mock_run/final/shuffled").glob("part_*.parquet"))[0]
    _rewrite(part, fn(pq.read_table(part)))
    inv = inventory(sorted((W / "mock_run/final/shuffled").glob("part_*.parquet")), lay.root)
    _remark(lay, "shuffled", dict(part_sha256={Path(k).name: v[1] for k, v in inv.items()}))
    _remark(lay, "tokenized")
    try:
        post.validate_final(cfg, lay)
    except Exception as e:  # noqa: BLE001
        assert lay.raw_record("validated") is None, "a failed validation must not leave a validated record"
        return e
    return None


def _col(t, name, values):
    i = t.schema.get_field_index(name)
    return t.set_column(i, t.schema.field(name), pa.array(values, t.schema.field(name).type))


def _rows(t, label):
    return [i for i, s in enumerate(t.column("source_prompt").to_pylist()) if s == label]


@needs_tok
@pytest.mark.parametrize("case", ["text_same_size", "swap_ids", "omit_and_repeat", "label_flip", "tokens",
                                  "base_repeat", "foreign_id"])
def test_obs7_final_validation_compares_the_actual_corpus(golden, tmp_path, case):
    W = _copy(golden, tmp_path)

    def fn(t):
        w = _rows(t, "wikipedia")
        b = _rows(t, "original")
        if case == "text_same_size":
            x = t.column("text").to_pylist()
            i = w[0]
            x[i] = x[i][:-1] + ("X" if x[i][-1] != "X" else "Y")
            return _col(t, "text", x)
        if case == "swap_ids":
            x = t.column("orig_doc_id").to_pylist()
            x[w[0]], x[w[1]] = x[w[1]], x[w[0]]
            return _col(t, "orig_doc_id", x)
        if case == "omit_and_repeat":            # same row count, one doc twice, one missing
            idx = list(range(t.num_rows))
            idx[w[1]] = w[0]
            return t.take(pa.array(idx))
        if case == "label_flip":
            x = t.column("source_prompt").to_pylist()
            x[w[0]] = "distill"
            return _col(t, "source_prompt", x)
        if case == "tokens":
            x = t.column("tokens_llama2").to_pylist()
            x[w[0]] += 1
            x[w[1]] -= 1                         # totals preserved
            return _col(t, "tokens_llama2", x)
        if case == "base_repeat":
            idx = list(range(t.num_rows))
            idx[b[1]] = b[0]
            return t.take(pa.array(idx))
        if case == "foreign_id":
            x = t.column("orig_doc_id").to_pylist()
            x[w[0]] = 10**12
            return _col(t, "orig_doc_id", x)
        raise AssertionError(case)

    e = _tamper_shuffled(W, fn)
    assert e is not None, f"{case}: validate_final accepted a corrupted corpus"


@needs_tok
def test_obs7_clean_corpus_with_dual_prompt_ids_validates(golden, tmp_path):
    W = _copy(golden, tmp_path)
    assert set(_final_ids(W, "wikipedia")) & set(_final_ids(W, "distill")), "fixture must contain dual-prompt docs"
    e = _tamper_shuffled(W, lambda t: t)       # rewritten byte-for-byte equivalent content
    assert e is None, e


# ================================================================== OBS6: smoke evidence
EFF = dict(tensor_parallel_size=1, max_model_len=32768, gpu_memory_utilization=0.85, max_num_batched_tokens=16384,
           enable_prefix_caching=True, enable_chunked_prefill=True, kv_cache_dtype="auto", quantization=None,
           dtype="torch.bfloat16", cudagraph_mode="FULL_AND_PIECEWISE", attention_backend="FLASHINFER",
           device="NVIDIA GB200", capability=[10, 0])
RT = dict(vllm="0.22.0", torch="2.11.0+cu130", torch_cuda="13.0", transformers="4.57.6")


def _smoke_pass(tmp_path, omit=None):
    cfg = Config(work_root_override=str(tmp_path), mock=True)
    return cfg, fakes.fake_smoke_pass(cfg, EFF, RT, omit=omit)


def _same_size_edit(path, old: bytes, new: bytes):
    b = path.read_bytes()
    assert len(old) == len(new) and old in b
    os.chmod(path, 0o644)
    path.write_bytes(b.replace(old, new, 1))


def test_obs6_clean_pass_accepted_and_gpu_count_free(tmp_path):
    from l0yaki.smoke import smoke_gate

    cfg, _ = _smoke_pass(tmp_path)
    assert smoke_gate(cfg, runtime=RT)
    assert smoke_gate(cfg, engine=dict(EFF, device_uuid="GPU-other"), runtime=RT)


@pytest.mark.parametrize("target,old,new", [
    ("reports/SMOKE_REPORT.json", b'"passed": true,', b'"passed":false,'),
    ("generation/p1/shard_00000.json", b'"rows": 3', b'"rows": 4'),
    ("generation/distill/shard_00000.json", b'"backend": "vllm"', b'"backend": "VLLM"'),
])
def test_obs6_same_size_edits_refused(tmp_path, target, old, new):
    from l0yaki.smoke import SmokeGateError, smoke_gate

    cfg, lay = _smoke_pass(tmp_path)
    _same_size_edit(lay.root / target, old, new)
    with pytest.raises(SmokeGateError):
        smoke_gate(cfg, runtime=RT)


def test_obs6_same_size_output_change_refused(tmp_path):
    from l0yaki.smoke import SmokeGateError, smoke_gate

    cfg, lay = _smoke_pass(tmp_path)
    o = lay.gen_out("p1", 0)
    b = bytearray(o.read_bytes())
    b[len(b) // 2] ^= 0xFF
    os.chmod(o, 0o644)
    o.write_bytes(bytes(b))
    with pytest.raises(SmokeGateError):
        smoke_gate(cfg, runtime=RT)


@pytest.mark.parametrize("omit", ["SMOKE_REPORT.json", "p1/shard_00000.json", "distill/shard_00000.parquet"])
def test_obs6_required_artifact_missing_from_record_refused(tmp_path, omit):
    from l0yaki.smoke import SmokeGateError, smoke_gate

    cfg, _ = _smoke_pass(tmp_path, omit=omit)
    with pytest.raises(SmokeGateError):
        smoke_gate(cfg, runtime=RT)


def test_obs6_report_with_a_failed_check_refused_even_if_recorded(tmp_path):
    from l0yaki.smoke import SmokeGateError, smoke_gate

    cfg, lay = _smoke_pass(tmp_path)
    rep = lay.root / "reports/SMOKE_REPORT.json"
    r = json.loads(rep.read_text())
    r["checks"][0]["ok"] = False
    rep.write_text(json.dumps(r, indent=1))
    _remark(lay, "smoke_passed", dict(checks=r["checks"]))
    with pytest.raises(SmokeGateError):
        smoke_gate(cfg, runtime=RT)


def test_obs6_interrupted_attempt_refused(tmp_path):
    from l0yaki import smoke

    cfg, lay = _smoke_pass(tmp_path)
    smoke.begin_attempt(lay)           # a new attempt that never finishes
    with pytest.raises(smoke.SmokeGateError, match="running"):
        smoke.smoke_gate(cfg, runtime=RT)


def test_obs6_worker_enforces_the_intact_evidence(tmp_path):
    from l0yaki.generate import run_worker
    from l0yaki.smoke import SmokeGateError

    cfg, lay = _smoke_pass(tmp_path)
    _same_size_edit(lay.root / "reports/SMOKE_REPORT.json", b'"passed": true,', b'"passed":false,')
    cfg.operator["allow_production"] = True  # reach the evidence check being tested
    with pytest.raises(SmokeGateError):
        run_worker(cfg, Layout(cfg, "run"), "vllm")


# ================================================================== OBS1-5: the operator's HF destination
REPO_ID = "yaki/kys-l0-final"


@pytest.fixture
def run_state(tmp_path, monkeypatch):
    cfg, lay = fakes.fake_validated_run(tmp_path / "wr")
    hub = fakes.FakeHub()
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub.download)
    monkeypatch.setattr("l0yaki.upload.BATCH_FILES", 5, raising=False)          # several guarded commits even for a tiny export
    return cfg, lay, hub


def _ncommits(hub, repo=REPO_ID):
    return len(hub.repos[repo]["commits"]) if repo in hub.repos else 0


def test_obs1_conflicting_readme_is_never_overwritten(run_state):
    from l0yaki.upload import PublishError, upload

    cfg, lay, hub = run_state
    hub.create_repo(REPO_ID, private=True)
    hub._commit(REPO_ID, {"README.md": b"# someone's own card\n"}, "user README")
    n = _ncommits(hub)
    with pytest.raises(PublishError, match="README.md"):
        upload(cfg, lay, api=hub)
    assert _ncommits(hub) == n and hub.head(REPO_ID)["files"]["README.md"] == b"# someone's own card\n"


def test_obs1_mismatched_same_name_lfs_file_refused(run_state):
    from l0yaki.upload import PublishError, upload

    cfg, lay, hub = run_state
    hub.create_repo(REPO_ID, private=True)
    hub._commit(REPO_ID, {"data/shuffled/part_00000.parquet": b"not ours"}, "other data")
    n = _ncommits(hub)
    with pytest.raises(PublishError, match="part_00000"):
        upload(cfg, lay, api=hub)
    assert _ncommits(hub) == n


def test_obs1_exact_partial_upload_resumes_without_rewriting(run_state):
    from l0yaki.upload import build_export, upload

    cfg, lay, hub = run_state
    ex, _ = build_export(cfg, lay)
    hub.create_repo(REPO_ID, private=True)
    pre = {"data/shuffled/part_00000.parquet": (ex / "data/shuffled/part_00000.parquet").read_bytes()}
    hub._commit(REPO_ID, pre, "earlier partial upload")
    upload(cfg, lay, api=hub)
    assert all("data/shuffled/part_00000.parquet" not in u for u in hub.uploaded_paths)
    assert "READY.json" in hub.head(REPO_ID)["files"]


def test_obs2_changed_output_repo_is_not_answered_with_the_old_receipt(run_state):
    from l0yaki.upload import PublishError, upload

    cfg, lay, hub = run_state
    upload(cfg, lay, api=hub)
    cfg.operator["output_repo"] = "yaki/another-target"
    with pytest.raises(PublishError, match="another-target"):
        upload(cfg, lay, api=hub)
    assert "yaki/another-target" not in hub.repos            # nothing silently published either


def test_obs2_changed_visibility_setting_is_not_answered_with_the_old_receipt(run_state):
    from l0yaki.upload import PublishError, upload

    cfg, lay, hub = run_state
    upload(cfg, lay, api=hub)
    cfg.operator["output_private"] = False
    with pytest.raises(PublishError, match="private"):
        upload(cfg, lay, api=hub)
    assert hub.repos[REPO_ID]["private"] is True              # never changed


def test_obs2_transfer_cache_is_bound_to_the_destination(run_state):
    from l0yaki.upload import upload

    cfg, lay, hub = run_state
    upload(cfg, lay, api=hub)
    # the operator deliberately retires the old receipt and publishes to a second repo
    hist = lay.d("_stages", "history")
    os.replace(lay.stage_dir / "uploaded.json", hist / "uploaded.manual.json")
    cfg.operator["output_repo"] = "yaki/second-copy"
    # state of an older version's transfer cache, claiming everything is already committed (to the first repo)
    for r in lay.raw_record("export_built")["artifacts"]:
        m = lay.root / "export/.cache/huggingface/upload" / (r[len("export/"):] + ".metadata")
        m.parent.mkdir(parents=True, exist_ok=True)
        m.write_text("committed")
    upload(cfg, lay, api=hub)
    assert hub.skipped_by_cache == []                         # a cache made for repo A never skips files for B
    assert "READY.json" in hub.head("yaki/second-copy")["files"]


@pytest.mark.parametrize("drift", ["foreign_file", "visibility", "ready_removed"])
def test_obs5_drift_after_success_is_detected(run_state, drift):
    from l0yaki.upload import PublishError, upload

    cfg, lay, hub = run_state
    upload(cfg, lay, api=hub)
    if drift == "foreign_file":
        hub.push_foreign(REPO_ID, "notes.txt")
    elif drift == "visibility":
        hub.set_private(REPO_ID, False)
    else:
        files = dict(hub.head(REPO_ID)["files"])
        files.pop("READY.json")
        hub.repos[REPO_ID]["commits"].append(dict(sha="f" * 40, files=files, msg="delete READY"))
    n = _ncommits(hub)
    with pytest.raises(PublishError):
        upload(cfg, lay, api=hub)
    assert _ncommits(hub) == n
    assert hub.repos[REPO_ID]["private"] is (drift != "visibility")


def _interrupt_before_record(cfg, lay, hub, monkeypatch):
    import l0yaki.runlayout as rl
    from l0yaki.upload import upload

    orig = rl.Layout.mark_stage

    def boom(self, name, *a, **k):
        if name == "uploaded":
            raise fakes.Injected("killed before the local record")
        return orig(self, name, *a, **k)

    monkeypatch.setattr(rl.Layout, "mark_stage", boom)
    with pytest.raises(fakes.Injected):
        upload(cfg, lay, api=hub)
    monkeypatch.setattr(rl.Layout, "mark_stage", orig)


@pytest.mark.parametrize("bad", ["ready_false", "wrong_repo", "zero_counts", "fake_commit", "not_json"])
def test_obs3_forged_ready_after_interruption_is_refused(run_state, monkeypatch, bad):
    from l0yaki.upload import PublishError, upload

    cfg, lay, hub = run_state
    _interrupt_before_record(cfg, lay, hub, monkeypatch)
    good = json.loads(hub.head(REPO_ID)["files"]["READY.json"])
    body = dict(good)
    if bad == "ready_false":
        body["ready"] = False
    elif bad == "wrong_repo":
        body["repo"] = "someone/else"
    elif bad == "zero_counts":
        body.update(files=0, bytes=0)
    elif bad == "fake_commit":
        body["verified_commit"] = "0" * 40
    data = b"{ not json" if bad == "not_json" else (json.dumps(body, indent=1, sort_keys=True) + "\n").encode()
    if bad == "not_json":
        data = data + b'"sums_sha256": "' + good["sums_sha256"].encode() + b'"'
    hub._commit(REPO_ID, {"READY.json": data}, "replace READY")
    with pytest.raises(PublishError):
        upload(cfg, lay, api=hub)
    assert lay.raw_record("uploaded") is None


def test_obs3_valid_interrupted_upload_resumes_without_extra_writes(run_state, monkeypatch):
    from l0yaki.upload import upload

    cfg, lay, hub = run_state
    _interrupt_before_record(cfg, lay, hub, monkeypatch)
    n = _ncommits(hub)
    rec = upload(cfg, lay, api=hub)
    assert _ncommits(hub) == n and rec["ready_commit"] == hub.head(REPO_ID)["sha"]


def test_obs4_ready_replaced_right_after_upload_file_is_refused(run_state):
    from l0yaki.upload import PublishError, upload

    cfg, lay, hub = run_state
    hub.fail["after_upload_file"] = lambda repo: hub._commit(repo, {"READY.json": b"garbage"}, "race")
    with pytest.raises(PublishError):
        upload(cfg, lay, api=hub)
    assert lay.raw_record("uploaded") is None


# ----------------------------------------------------------------- read-only preflight before expensive work
def test_publish_preflight_is_read_only_and_distinguishes_unverified(run_state):
    from l0yaki.upload import PublishError, preflight

    cfg, lay, hub = run_state
    r = preflight(cfg, api=hub)
    assert r["grant"] == "confirmed" and r["repo_exists"] is False
    assert not [c for c in hub.calls if c[0] in ("create_repo", "create_commit", "upload_file", "upload_large_folder")]
    hub.role = None                      # token role not reported: unverified is not a grant
    with pytest.raises(PublishError, match="could not be verified"):
        preflight(cfg, api=hub)
    hub.role = "read"
    with pytest.raises(PublishError, match="read-only"):
        preflight(cfg, api=hub)
    hub.role = "write"
    hub.create_repo(REPO_ID, private=False)
    with pytest.raises(PublishError, match="private"):
        preflight(cfg, api=hub)


def test_run_checks_destination_before_work_but_not_for_no_upload_or_smoke(tmp_path, monkeypatch):
    import l0yaki.cli as cli
    import l0yaki.fetch as fetch
    import l0yaki.upload as up

    calls = []
    (tmp_path / "MOCK_CONFIG.json").write_text(json.dumps(dict(allow_production=True)))
    monkeypatch.setattr(cli, "_cfg", lambda a: Config(work_root_override=str(tmp_path), mock=True))
    monkeypatch.setattr(up, "preflight", lambda cfg, api=None: calls.append("preflight") or {"grant": "confirmed"})

    def fetch_reached(*a, **k):
        calls.append("fetch")
        raise RuntimeError("stop here")

    monkeypatch.setattr(fetch, "fetch_all", fetch_reached)
    with pytest.raises(RuntimeError, match="stop here"):
        cli.main(["run"])
    assert calls == ["preflight", "fetch"]
    calls.clear()
    with pytest.raises(RuntimeError, match="stop here"):
        cli.main(["run", "--no-upload"])
    assert calls == ["fetch"]


def test_production_needs_explicit_enable_after_smoke(tmp_path, monkeypatch, capsys):
    import l0yaki.cli as cli
    import l0yaki.fetch as fetch
    import l0yaki.upload as up

    calls = []
    monkeypatch.setattr(cli, "_cfg", lambda a: Config(work_root_override=str(tmp_path), mock=True))
    monkeypatch.setattr(up, "preflight", lambda cfg, api=None: calls.append("preflight"))
    monkeypatch.setattr(fetch, "fetch_all", lambda *a, **k: calls.append("fetch"))
    assert cli.main(["run"]) == 3 and calls == []
    assert "allow_production" in capsys.readouterr().err
    tpl = (REPO / "configs/operator.template.yaml").read_text()
    assert "\nallow_production: false" in tpl


@pytest.mark.parametrize("enabled", [False, None])
def test_worker_production_switch_before_model_even_with_valid_smoke(tmp_path, monkeypatch, enabled):
    from l0yaki import generate, smoke

    cfg, _ = _smoke_pass(tmp_path)
    if enabled is None:
        cfg.operator.pop("allow_production", None)
    else:
        cfg.operator["allow_production"] = enabled
    assert smoke.smoke_gate(cfg, runtime=RT)["passed"] is True
    monkeypatch.setattr(generate, "Config", lambda: cfg)
    monkeypatch.setattr(smoke, "smoke_gate", lambda *a, **kw: pytest.fail("worker did not check the switch first"))
    with pytest.raises(RuntimeError, match="allow_production"):
        generate.main([])  # direct worker defaults to vllm + run
    with pytest.raises(RuntimeError, match="allow_production"):
        generate.main(["--namespace", "run", "--backend", "vllm"])  # local / Slurm
    assert not (cfg.paths.run / "generation").exists()


def test_worker_smoke_namespace_works_with_production_disabled(tmp_path, monkeypatch):
    from l0yaki import generate
    from kys3b import prompts

    cfg = Config(work_root_override=str(tmp_path), mock=True)
    cfg.operator["allow_production"] = False

    class ReachedPromptCheck(Exception):
        pass

    def reached():
        raise ReachedPromptCheck()

    monkeypatch.setattr(prompts, "check_md5", reached)
    with pytest.raises(ReachedPromptCheck):
        generate.run_worker(cfg, Layout(cfg, "smoke"), "vllm")
