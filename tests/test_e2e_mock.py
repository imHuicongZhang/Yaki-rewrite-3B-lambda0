"""CPU end-to-end orchestration tests with the MOCK generation backend.

These validate orchestration (claims, resume, worker counts, merge, strip, global retention, assembly,
base, shuffle, tokenization, validation, export refusal).  They say NOTHING about GPU inference.
"""
import json
import os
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
import mockdata  # noqa: E402

pytestmark = pytest.mark.skipif(mockdata.tok_dirs() is None, reason="set L0_TEST_QWEN_DIR / L0_TEST_LLAMA2_DIR")


def _env():
    return dict(os.environ, PYTHONPATH=str(REPO), TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1")


def _worker(work, max_units=None, bg=False):
    cmd = [sys.executable, "-m", "l0yaki.generate", "--backend", "mock", "--namespace", "mock", "--work-root", str(work)]
    if max_units:
        cmd += ["--max-units", str(max_units)]
    if bg:
        return subprocess.Popen(cmd, cwd=REPO, env=_env(), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    subprocess.run(cmd, cwd=REPO, env=_env(), check=True, capture_output=True)


def _outputs(work):
    g = Path(work) / "mock_run/generation"
    return {p.relative_to(g).as_posix(): json.loads(p.with_suffix(".json").read_text())["sha256"]
            for p in sorted(g.glob("*/shard_*.parquet"))}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("l0")
    info = mockdata.build(root / "A")
    mockdata.build(root / "B")
    return root, info


def test_resume_and_worker_counts_give_identical_task_sets(built):
    root, info = built
    A, B = root / "A", root / "B"
    # A: one worker interrupted after 2 units, a second killed mid-run, then a resume
    _worker(A, max_units=2)
    assert len(_outputs(A)) == 2
    p = _worker(A, bg=True)
    time.sleep(8)
    p.send_signal(signal.SIGKILL)
    p.wait()
    _worker(A)                       # dead same-host claim is reclaimed immediately; partial .tmp ignored
    # B: three concurrent workers
    ps = [_worker(B, bg=True) for _ in range(3)]
    for x in ps:
        assert x.wait() == 0
    a, b = _outputs(A), _outputs(B)
    n_shards = len(list((A / "inputs/lambda0/to_rewrite/source").glob("shard_*.parquet")))
    assert sorted(a) == sorted(b) and len(a) == 2 * n_shards
    assert a == b                    # mock is deterministic: identical bytes regardless of worker count
    # no duplicates or lost rows
    for k in a:
        t = pq.read_table(A / "mock_run/generation" / k)
        assert t.column("doc_id").to_numpy().size == len(set(t.column("doc_id").to_pylist()))
    assert not list((A / "mock_run/generation").rglob("*.tmp*"))


def test_post_processing_end_to_end(built):
    root, info = built
    A = root / "A"
    r = subprocess.run([sys.executable, "-m", "l0yaki.cli", "run", "--mock", "--work-root", str(A), "--no-upload"],
                       cwd=REPO, env=_env(), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    st = A / "mock_run/_stages"
    for s in ("generation_validated", "merged", "stripped", "retained", "assembled", "base", "shuffled", "tokenized", "validated"):
        assert (st / f"{s}.json").exists(), s
    gv = json.loads((st / "generation_validated.json").read_text())
    assert gv["backend"] == "mock"
    # independent re-implementation of the global λ=0 retention
    sel = pq.read_table(A / "inputs/lambda0/selection/selection.parquet").to_pandas()
    rows = {}
    for p in ("p1", "distill"):
        t = pa.concat_tables([pq.read_table(f) for f in sorted((A / "mock_run/stripped" / p).glob("shard_*.parquet"))]).to_pandas()
        assert (t.doc_id.values == sel.doc_id.values).all()
        rows[p] = t
    target = json.loads((A / "MOCK_CONFIG.json").read_text())["mock_target"]
    p1 = rows["p1"]
    keep_p1 = p1.status.values == 2
    gap = target - int((p1.rewritten_tokens.values[keep_p1] + 1).sum())
    d = rows["distill"]
    cand = [i for i in range(len(d)) if d.status.values[i] == 2]
    cand.sort(key=lambda i: (-float(sel.q.values[i]), i))      # q DESC, ties by row (= doc_id) order
    keep_d, acc = [], 0
    for i in cand:
        if acc >= gap:
            break
        keep_d.append(i)
        acc += int(d.rewritten_tokens.values[i]) + 1
    ret = json.loads((A / "mock_run/retention/retention_report.json").read_text())
    got_d = np.load(A / "mock_run/retention/retained_distill_doc_ids.npy")
    assert sorted(got_d.tolist()) == sorted(d.doc_id.values[keep_d].tolist())
    assert 0 < len(keep_d) < len(cand)                         # the fixture exercises a PARTIAL distill top-up
    assert ret["overshoot"] == acc - gap and ret["shortfall"] == 0
    assert ret["retention"]["p1"]["retained"] == int(keep_p1.sum())
    assert ret["lam"] == 0.0 and ret["used_distill"]
    # both passes kept for the same doc are two rows (no cross-prompt dedup)
    assert ret["cross_pass"]["retained_both_passes"] > 0
    v = json.loads((st / "validated.json").read_text())
    assert v["rows"] == v["base"]["docs"] + v["strategy"]["p1"]["rows"] + v["strategy"]["distill"]["rows"]
    tk = json.loads((st / "tokenized.json").read_text())
    assert tk["tokens"] == v["corpus_train_tokens"] - tk["empty_text_documents_skipped"]
    assert tk["docs_starting_with_bos_id1"] == 0 and tk["sampled_docs_exact"] > 0


def test_resume_after_post_processing_is_noop(built):
    root, _ = built
    A = root / "A"
    before = {p.name: p.stat().st_mtime_ns for p in (A / "mock_run/final/shuffled").glob("*.parquet")}
    r = subprocess.run([sys.executable, "-m", "l0yaki.cli", "run", "--mock", "--work-root", str(A), "--no-upload"],
                       cwd=REPO, env=_env(), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    after = {p.name: p.stat().st_mtime_ns for p in (A / "mock_run/final/shuffled").glob("*.parquet")}
    assert before == after


def test_mock_output_can_never_be_exported(built):
    root, _ = built
    from l0yaki.config import Config
    from l0yaki.runlayout import Layout
    from l0yaki.upload import build_export

    cfg = Config(work_root_override=str(root / "A"), mock=True)
    with pytest.raises(RuntimeError, match="production namespace"):
        build_export(cfg, Layout(cfg, "mock"))


def test_namespace_markers_prevent_confusion(built, tmp_path):
    from l0yaki.config import Config
    from l0yaki.runlayout import Layout

    cfg = Config(work_root_override=str(tmp_path), mock=True)
    Layout(cfg, "smoke")
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "NAMESPACE").write_text("smoke\n")
    with pytest.raises(RuntimeError):
        Layout(cfg, "run")


# ------------------------------------------------------------------ audit 2026-12-16: issues 3 and 9
def test_interrupted_claim_at_sync_point_then_other_worker_counts(built, tmp_path):
    root, _ = built
    C = tmp_path / "C"
    mockdata.build(C)
    hook = tmp_path / "claimed.txt"
    p = subprocess.Popen([sys.executable, "-m", "l0yaki.generate", "--backend", "mock", "--namespace", "mock",
                          "--work-root", str(C)], cwd=REPO, env=dict(_env(), L0_TEST_PAUSE_AFTER_CLAIM=str(hook)),
                         stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    for _ in range(600):
        if hook.exists():
            break
        time.sleep(0.1)
    assert hook.exists(), "worker never reached the synchronisation point"
    pname, shard, _pid = hook.read_text().split()
    claim_files = list((C / "mock_run/generation/_claims").glob("*.claim"))
    assert len(claim_files) == 1                       # the claim is held, nothing written for that unit yet
    assert not (C / f"mock_run/generation/{pname}/shard_{int(shard):05d}.parquet").exists()
    p.send_signal(signal.SIGKILL)
    p.wait()
    assert claim_files[0].exists()                     # a dead worker's claim stays behind ...
    ps = [_worker(C, bg=True) for _ in range(2)]       # ... and is reclaimed at once by a different worker count
    for x in ps:
        assert x.wait() == 0
    ref = _outputs(root / "B") or (_worker(root / "B"), _outputs(root / "B"))[1]
    assert _outputs(C) == ref                          # identical unit set and bytes
    # a changed task hash is refused, never silently regenerated or reused
    side = sorted((C / "mock_run/generation/p1").glob("shard_*.json"))[0]
    m = json.loads(side.read_text())
    m["task_hash"] = "0" * 64
    side.write_text(json.dumps(m))
    r = subprocess.run([sys.executable, "-m", "l0yaki.generate", "--backend", "mock", "--namespace", "mock",
                        "--work-root", str(C)], cwd=REPO, env=_env(), capture_output=True, text=True)
    assert r.returncode != 0 and "different task configuration" in r.stderr


def test_corrupted_generation_unit_is_quarantined_and_regenerated(tmp_path):
    D = tmp_path / "D"
    mockdata.build(D)
    _worker(D)
    before = _outputs(D)
    out = sorted((D / "mock_run/generation/distill").glob("shard_*.parquet"))[0]
    b = bytearray(out.read_bytes())
    b[len(b) // 2] ^= 0xFF                            # same-size corruption
    out.write_bytes(bytes(b))
    _worker(D)
    assert _outputs(D) == before                       # regenerated (mock is deterministic)
    q = list((D / "mock_run/generation/_quarantine").rglob("*.parquet"))
    assert len(q) == 1 and q[0].read_bytes() == bytes(b)   # the corrupt file is kept, not deleted


def test_targeted_recovery_preserves_valid_results(built):
    root, _ = built
    A = root / "A"
    st = A / "mock_run/_stages"
    shuffled = {p.name: p.stat().st_mtime_ns for p in (A / "mock_run/final/shuffled").glob("*.parquet")}
    # a deleted intermediate shard: only `merged` is recomputed; identical content keeps downstream valid
    (A / "mock_run/merged/p1/shard_00001.parquet").unlink()
    r = subprocess.run([sys.executable, "-m", "l0yaki.cli", "run", "--mock", "--work-root", str(A), "--no-upload"],
                       cwd=REPO, env=_env(), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    inv = [p.name for p in (st / "invalid").glob("*.json")]
    assert any(n.startswith("merged.") for n in inv) and not any(n.startswith("shuffled.") for n in inv)
    assert {p.name: p.stat().st_mtime_ns for p in (A / "mock_run/final/shuffled").glob("*.parquet")} == shuffled
    # a deleted tokenized shard: tokenization is redone (old outputs kept aside), the shuffle is not
    ds = sorted((A / "mock_run/tokenized").glob("*.ds"))[0]
    ds.unlink()
    r = subprocess.run([sys.executable, "-m", "l0yaki.cli", "run", "--mock", "--work-root", str(A), "--no-upload"],
                       cwd=REPO, env=_env(), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert ds.exists() and list((A / "mock_run").glob("tokenized.stale.*"))
    assert {p.name: p.stat().st_mtime_ns for p in (A / "mock_run/final/shuffled").glob("*.parquet")} == shuffled
    v = json.loads((st / "validated.json").read_text())
    assert v["tokenized_tokens"] == json.loads((st / "tokenized.json").read_text())["tokens"]
