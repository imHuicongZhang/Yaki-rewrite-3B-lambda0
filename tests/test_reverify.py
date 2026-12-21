"""Re-verification regressions (2026-12-21) on top of the OBS1-OBS7 fixes.  CPU only, in-memory Hub, no network.

Each test failed on 21cd0a6: trusted-but-poisoned downstream stages, a permanently failing resume, a receipt that
could not be re-checked after a local export file changed, a non-READY change inside the READY commit, and a
transfer that could overwrite a file committed by someone else while it was running.
"""
import json
import os
import shutil

import pyarrow.parquet as pq
import pytest

import fakes
import mockdata
from l0yaki.config import Config
from l0yaki.runlayout import Layout, inventory
from test_followup import (REPO_ID, _cli, _expected_ids, _final_ids, _interrupt_before_record, _ncommits, _remark,
                           _rewrite, _same_size_swap, golden, needs_tok, run_state)  # noqa: F401  (fixtures)


def _lay(W):
    return Layout(Config(work_root_override=str(W), mock=True), "mock")


def _clone(golden, tmp_path):  # noqa: F811
    W = tmp_path / "W"
    shutil.copytree(golden, W, symlinks=True)
    for p in W.rglob("*"):
        if p.is_file() and not p.is_symlink():
            os.chmod(p, 0o644)
    return W


def _foreign(W, start):
    sel = set(pq.read_table(W / "inputs/lambda0/selection/selection.parquet", columns=["doc_id"]).column(0).to_pylist())
    return [x for x in range(start + 1, start + 7) if x not in sel]


def _poison(W, upto_validated: bool):
    """The state the reviewed code (96924e6) left behind: `stripped` is intact again, but assembled/shuffled/tokenized
    were built from a tampered copy and recorded consistently; optionally `validated` too, without a corpus check."""
    lay = _lay(W)
    t = lay.raw_record("validated")
    shutil.rmtree(W / "mock_run/tokenized")
    shutil.rmtree(W / "mock_run/reports/tokenize")          # datatrove's completion markers
    victim = _final_ids(W, "wikipedia")[0]
    new = None
    for f in sorted((W / "mock_run/final").rglob("*.parquet")):
        if "shared" in f.parent.name:
            continue
        ids = pq.read_table(f, columns=["orig_doc_id", "source_prompt"])
        if not any(d == victim and s == "wikipedia" for d, s in zip(*(ids.column(i).to_pylist() for i in (0, 1)))):
            continue
        tb = pq.read_table(f)
        new = new or _foreign(W, victim)[0]
        i = tb.schema.get_field_index("orig_doc_id")
        import pyarrow as pa

        vals = [new if (d == victim and s == "wikipedia") else d for d, s in
                zip(tb.column("orig_doc_id").to_pylist(), tb.column("source_prompt").to_pylist())]
        _rewrite(f, tb.set_column(i, tb.schema.field(i), pa.array(vals, tb.schema.field(i).type)))
    (lay.stage_dir / "tokenized.json").unlink()
    _remark(lay, "assembled")
    inv = inventory(sorted((W / "mock_run/final/shuffled").glob("part_*.parquet")), lay.root)
    _remark(lay, "shuffled", dict(part_sha256={k.rsplit("/", 1)[1]: v[1] for k, v in inv.items()}))
    (lay.stage_dir / "validated.json").unlink()
    if upto_validated:
        from l0yaki import post

        cfg = Config(work_root_override=str(W), mock=True)
        post.tokenize(cfg, lay)
        old = {k: v for k, v in t.items() if k not in ("stage", "namespace", "release_sha256", "inputs", "upstream",
                                                       "post_runtime", "artifacts", "finished", "corpus_check")}
        fv = lay.root / "reports/FINAL_VALIDATION.json"
        fv.write_text(json.dumps(old))
        lay.mark_stage("validated", old, inventory([fv], lay.root))
        assert lay.stage_problems("validated", deep=True) == [] or "corpus" in str(lay.stage_problems("validated"))
    assert new in _final_ids(W, "wikipedia")
    return new


@needs_tok
@pytest.mark.parametrize("validated", [True, False])
def test_poisoned_downstream_stages_are_rebuilt_not_trusted(golden, tmp_path, validated):  # noqa: F811
    W = _clone(golden, tmp_path)
    new = _poison(W, validated)
    r = _cli(W)
    assert new not in _final_ids(W, "wikipedia"), "a validated corpus still holds a document outside the selection"
    assert r.returncode == 0, r.stderr[-1500:]                         # repaired in one run, not an endless retry
    assert _final_ids(W, "wikipedia") == _expected_ids(W, "p1")
    assert not _lay(W).stage_problems("validated", deep=True)
    assert _cli(W).returncode == 0


@needs_tok
def test_validation_without_corpus_check_is_not_trusted_for_export(golden, tmp_path):  # noqa: F811
    lay = _lay(_clone(golden, tmp_path))
    rec = lay.raw_record("validated")
    rec.pop("corpus_check")
    (lay.stage_dir / "validated.json").write_text(json.dumps(rec))
    assert lay.stage_problems("validated")


# ------------------------------------------------------------------ published destination
def test_receipt_recheck_survives_a_changed_local_export_file(run_state):  # noqa: F811
    from l0yaki.upload import upload

    cfg, lay, hub = run_state
    rec = upload(cfg, lay, api=hub)
    n = _ncommits(hub)
    f = lay.root / "export/README.md"
    b = f.read_bytes()
    os.chmod(f, 0o644)
    f.write_bytes(b[:-2] + b"X\n")                                      # same size
    assert upload(cfg, lay, api=hub)["ready_commit"] == rec["ready_commit"]
    assert f.read_bytes() == b and _ncommits(hub) == n


def test_ready_commit_that_changes_anything_else_is_refused(run_state, monkeypatch):  # noqa: F811
    from l0yaki.upload import PublishError, upload

    cfg, lay, hub = run_state
    _interrupt_before_record(cfg, lay, hub, monkeypatch)
    c = hub.head(REPO_ID)
    c["files"] = dict(c["files"], **{".gitattributes": b"* -text\n"})    # the READY commit itself also edits metadata
    with pytest.raises(PublishError, match="gitattributes"):
        upload(cfg, lay, api=hub)
    assert lay.raw_record("uploaded") is None


def test_transfer_never_overwrites_a_concurrent_commit(run_state):  # noqa: F811
    """Someone commits their own README/data under our paths between our checks and our commits."""
    from l0yaki.upload import upload

    cfg, lay, hub = run_state
    theirs = {"README.md": b"# theirs\n", "tokenized/00001_text.ds": b"theirs"}
    hub.fail["before_transfer"] = lambda repo: hub._commit(repo, theirs, "someone else")
    with pytest.raises(Exception):
        upload(cfg, lay, api=hub)
    files = hub.head(REPO_ID)["files"]
    assert {k: files[k] for k in theirs} == theirs
    assert "READY.json" not in files and lay.raw_record("uploaded") is None
    n = _ncommits(hub)
    with pytest.raises(Exception, match="DIFFERENT"):                   # and the retry stops, writing nothing
        upload(cfg, lay, api=hub)
    assert _ncommits(hub) == n


def test_every_write_names_its_parent_commit(run_state):  # noqa: F811
    from l0yaki.upload import upload

    cfg, lay, hub = run_state
    upload(cfg, lay, api=hub)
    commits = [c["sha"] for c in hub.repos[REPO_ID]["commits"]]
    writes = [c for c in hub.calls if c[0] in ("create_commit", "upload_file", "upload_large_folder")]
    assert writes and all(len(c) == 3 and c[2] in commits for c in writes), writes


def test_a_landed_commit_whose_reply_was_lost_is_recognised(run_state):  # noqa: F811
    from l0yaki.upload import upload

    cfg, lay, hub = run_state

    def lost(repo):
        raise fakes.Injected("Connection reset after the commit")

    hub.fail["after_commit"] = lost
    upload(cfg, lay, api=hub)
    sent = [p for u in hub.uploaded_paths for p in u]
    assert len(sent) == len(set(sent)) and "READY.json" in hub.head(REPO_ID)["files"]


def test_transient_errors_are_retried_and_others_are_not(run_state, monkeypatch):  # noqa: F811
    from l0yaki.upload import upload

    cfg, lay, hub = run_state
    waits = []
    monkeypatch.setattr("l0yaki.upload.time.sleep", waits.append)
    hub.fail["before_transfer"] = fakes.Injected("503 Service Unavailable")
    hub.fail["mid_upload"] = fakes.Injected("403 Forbidden")
    with pytest.raises(fakes.Injected, match="403"):
        upload(cfg, lay, api=hub)
    assert waits == [10] and lay.raw_record("uploaded") is None
    upload(cfg, lay, api=hub)
    assert "READY.json" in hub.head(REPO_ID)["files"]


def test_identical_foreign_commit_does_not_become_our_parent(run_state):  # noqa: F811
    """Someone commits the same bytes as our batch plus a change of their own: the Hub drops our no-op commit and
    answers with THEIR head, which must not be taken for ours."""
    from l0yaki.upload import PublishError, upload

    cfg, lay, hub = run_state

    def same_plus(repo):
        ex = lay.root / "export"
        files = {p.relative_to(ex).as_posix(): p.read_bytes() for p in ex.rglob("*") if p.is_file()}
        hub._commit(repo, dict(files, **{"tokenized/00001_text.ds": b"theirs"}), "someone else")

    hub.fail["before_transfer"] = same_plus
    with pytest.raises(PublishError, match="someone else"):
        upload(cfg, lay, api=hub)
    assert hub.head(REPO_ID)["files"]["tokenized/00001_text.ds"] == b"theirs"
    assert lay.raw_record("uploaded") is None


def test_visibility_change_during_the_transfer_stops_it(run_state):  # noqa: F811
    from l0yaki.upload import PublishError, upload

    cfg, lay, hub = run_state
    hub.fail["after_commit"] = lambda repo: hub.set_private(repo, False)
    with pytest.raises(PublishError, match="visibility"):
        upload(cfg, lay, api=hub)
    assert sum(c[0] == "create_commit" for c in hub.calls) == 1 and lay.raw_record("uploaded") is None
