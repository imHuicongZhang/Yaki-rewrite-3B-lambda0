"""Test doubles: an in-memory Hugging Face Hub, a fabricated production-namespace run, a fabricated input tree.

Nothing here touches the network.  The fake Hub mimics what the publisher relies on: whoami (user, orgs,
token role), repo visibility, commits with parent guards, recursive trees with LFS sha256 / git blob ids,
and upload_large_folder's habit of writing resumable state into <folder>/.cache/huggingface/.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

TEXT_SUFFIXES = (".json", ".md", ".yaml", ".txt", "SHA256SUMS")


class Injected(RuntimeError):
    pass


class FakeHub:
    def __init__(self, user="yaki", orgs=("yaki-lab",), role="write", scoped=None):
        self.user, self.orgs, self.role, self.scoped = user, list(orgs), role, scoped
        self.repos: dict[str, dict] = {}
        self.fail = {}            # hook name -> callable or exception to raise once
        self.calls = []
        self.uploaded_paths = []  # one list per upload_large_folder call
        self.skipped_by_cache = []

    # ---- helpers
    def _hook(self, name, *a):
        h = self.fail.pop(name, None)
        if h is None:
            return
        if isinstance(h, BaseException):
            raise h
        h(*a)

    def _commit(self, repo, files: dict, msg: str, parent=None):
        r = self.repos[repo]
        head = r["commits"][-1]["sha"] if r["commits"] else None
        if parent is not None and parent != head:
            raise Injected(f"412 Precondition Failed: parent {parent[:8]} is not head {str(head)[:8]}")
        base = dict(r["commits"][-1]["files"]) if r["commits"] else {}
        base.update(files)
        sha = hashlib.sha1(f"{repo}{len(r['commits'])}{msg}".encode()).hexdigest()
        r["commits"].append(dict(sha=sha, files=base, msg=msg))
        return sha

    def head(self, repo):
        return self.repos[repo]["commits"][-1]

    def push_foreign(self, repo, path="foreign.txt", data=b"x"):
        self._commit(repo, {path: data}, "someone else")

    # ---- HfApi surface
    def whoami(self, token=None):
        tok = {"role": self.role}
        if self.scoped is not None:
            tok["fineGrained"] = {"scoped": self.scoped}
        return {"name": self.user, "orgs": [{"name": o} for o in self.orgs], "auth": {"accessToken": tok}}

    def repo_info(self, repo_id, repo_type=None, revision=None, **kw):
        if repo_id not in self.repos:
            raise Injected(f"404 Client Error: Repository Not Found for {repo_id}")
        r = self.repos[repo_id]
        return SimpleNamespace(sha=r["commits"][-1]["sha"] if r["commits"] else None, private=r["private"])

    def create_repo(self, repo_id, repo_type=None, private=None, exist_ok=False, **kw):
        self.calls.append(("create_repo", repo_id, private))
        if repo_id in self.repos:
            if not exist_ok:
                raise Injected("409 exists")
            return
        self.repos[repo_id] = dict(private=bool(private), commits=[])
        self._commit(repo_id, {".gitattributes": b"*.parquet filter=lfs\n"}, "init")

    def upload_large_folder(self, repo_id, folder_path, repo_type=None, allow_patterns=None, ignore_patterns=None, **kw):
        self.calls.append(("upload_large_folder", repo_id))
        self._hook("before_transfer", repo_id)
        root = Path(folder_path)
        cache = root / ".cache" / "huggingface" / "upload"
        files = {}
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if allow_patterns is not None and not any(fnmatch.fnmatch(rel, a) for a in allow_patterns):
                continue
            if ignore_patterns and any(fnmatch.fnmatch(rel, i) for i in ignore_patterns):
                continue
            meta = cache / (rel + ".metadata")
            # like the real one: a file the local cache says is already committed is NOT uploaded again,
            # whatever repo it was committed to
            if meta.exists() and meta.read_text() == "committed":
                self.skipped_by_cache.append(rel)
                continue
            files[rel] = p.read_bytes()
        self.uploaded_paths.append(sorted(files))
        keys = sorted(files)
        half = {k: files[k] for k in keys[: len(keys) // 2]}
        self._commit(repo_id, half, "upload part 1")
        self._hook("mid_upload", repo_id)
        self._commit(repo_id, {k: files[k] for k in keys[len(keys) // 2:]}, "upload part 2")
        for rel in keys:
            (cache / (rel + ".metadata")).parent.mkdir(parents=True, exist_ok=True)
            (cache / (rel + ".metadata")).write_text("committed")

    def create_commit(self, repo_id, operations, commit_message, parent_commit=None, repo_type=None, **kw):
        """Like the real one: a stale parent is refused, and unchanged files are dropped (no empty commit)."""
        self.calls.append(("create_commit", repo_id, parent_commit))
        first = sum(c[0] == "create_commit" for c in self.calls) == 1
        if first:
            self._hook("before_transfer", repo_id)
        else:
            self._hook("mid_upload", repo_id)
        files = {op.path_in_repo: Path(op.path_or_fileobj).read_bytes() for op in operations}
        self.uploaded_paths.append(sorted(files))
        now = self.head(repo_id)["files"]
        files = {k: v for k, v in files.items() if now.get(k) != v}
        if not files:
            return SimpleNamespace(oid=self.head(repo_id)["sha"])
        # the Hub itself may add LFS rules for large files to .gitattributes within the same commit
        rules = b"".join(f"{k} filter=lfs diff=lfs merge=lfs -text\n".encode() for k in files if k.endswith(".ds"))
        meta = {".gitattributes": now[".gitattributes"] + rules} if rules else {}
        sha = self._commit(repo_id, dict(files, **meta), commit_message, parent=parent_commit)
        self._hook("after_commit", repo_id)
        return SimpleNamespace(oid=sha)

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type=None, parent_commit=None,
                    commit_message=None, **kw):
        self.calls.append(("upload_file", path_in_repo, parent_commit))
        self._hook("before_upload_file", repo_id)
        data = path_or_fileobj if isinstance(path_or_fileobj, bytes) else Path(path_or_fileobj).read_bytes()
        sha = self._commit(repo_id, {path_in_repo: data}, commit_message or "", parent=parent_commit)
        self._hook("after_upload_file", repo_id)
        return SimpleNamespace(oid=sha)

    def list_repo_commits(self, repo_id, repo_type=None, revision=None, **kw):
        cs = self.repos[repo_id]["commits"]
        if revision:
            cs = cs[: next(i for i, c in enumerate(cs) if c["sha"] == revision) + 1]
        return [SimpleNamespace(commit_id=c["sha"], title=c["msg"]) for c in reversed(cs)]

    def hf_hub_download(self, repo_id, filename, repo_type=None, revision=None, **kw):
        return self.download(repo_id, filename, repo_type=repo_type, revision=revision)

    def set_private(self, repo_id, private):          # someone changes visibility on the website
        self.repos[repo_id]["private"] = bool(private)

    def list_repo_tree(self, repo_id, repo_type=None, recursive=True, expand=True, revision=None, **kw):
        r = self.repos[repo_id]
        c = next(c for c in r["commits"] if c["sha"] == revision) if revision else r["commits"][-1]
        out = []
        for path, data in sorted(c["files"].items()):
            text = path.endswith(TEXT_SUFFIXES) or path == ".gitattributes"
            blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            lfs = None if text else SimpleNamespace(sha256=hashlib.sha256(data).hexdigest(), size=len(data))
            out.append(SimpleNamespace(path=path, size=len(data), lfs=lfs, blob_id=blob))
        return out

    def download(self, repo_id, filename, repo_type=None, revision=None, **kw):
        import tempfile

        r = self.repos[repo_id]
        c = next(c for c in r["commits"] if c["sha"] == revision) if revision else r["commits"][-1]
        d = Path(tempfile.mkdtemp())
        (d / Path(filename).name).write_bytes(c["files"][filename])
        return str(d / Path(filename).name)


# ============================================================================ fabricated run namespace
def _pq(path: Path, n: int, seed: int):
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"orig_doc_id": pa.array(rng.integers(0, 10**9, n)), "text": pa.array(
        [f"doc {i} {seed}" for i in range(n)], pa.large_string()), "source_prompt": pa.array(["original"] * n,
        pa.large_string()), "tokens_llama2": pa.array(rng.integers(1, 50, n).astype(np.int32))}), path)


def fake_validated_run(work: Path, operator: dict | None = None):
    """A production-namespace ('run') state whose stage records are all consistent, built through the real
    mark_stage/inventory code, with tiny files.  Returns (cfg, lay)."""
    from l0yaki.config import Config
    from l0yaki.runlayout import Layout, inventory

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "MOCK_CONFIG.json").write_text(json.dumps(dict(
        output_repo="yaki/kys-l0-final", output_private=True, **(operator or {}))))
    cfg = Config(work_root_override=str(work), mock=True)
    # tokenizer files with fabricated pins (in-memory release override, release.yaml untouched)
    tk = cfg.paths.llama2
    tk.mkdir(parents=True, exist_ok=True)
    pins = {}
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (tk / name).write_text(json.dumps({"name": name}))
        pins[name] = hashlib.sha256((tk / name).read_bytes()).hexdigest()
    cfg.release["llama2_tokenizer"]["sha256"] = pins
    lay = Layout(cfg, "run")
    r = lay.root
    src = lay.source_dir
    src.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"doc_id": pa.array([1, 2], pa.int64()), "text": pa.array(["a", "b"], pa.large_string())}),
                   src / "shard_00000.parquet")
    lay.mark_stage("inputs_verified", dict(mock=True))
    gen = []
    for p in ("p1", "distill"):
        _pq(r / f"generation/{p}/shard_00000.parquet", 2, 1)
        (r / f"generation/{p}/shard_00000.json").write_text(json.dumps(dict(task_hash="t", backend="vllm")))
        gen += [r / f"generation/{p}/shard_00000.parquet", r / f"generation/{p}/shard_00000.json"]
    lay.mark_stage("generation_validated", dict(backend="vllm", work_units=2, runtime={}), inventory(gen, r))
    for st in ("merged", "stripped"):
        lay.mark_stage(st, {}, {})
    ret = [r / "retention/keep_p1.npy", r / "retention/retention_report.json"]
    ret[0].parent.mkdir(parents=True, exist_ok=True)
    np.save(ret[0], np.ones(2, bool))
    ret[1].write_text("{}")
    lay.mark_stage("retained", dict(retention={}), inventory(ret, r))
    _pq(r / "final/strategy/p1_00000.parquet", 3, 2)
    lay.mark_stage("assembled", dict(p1=dict(rows=3, train_tokens=10), distill=dict(rows=0, train_tokens=0),
                                     total_train_tokens=10), inventory([r / "final/strategy/p1_00000.parquet"], r))
    _pq(r / "final/shared-base-10B/part_00000.parquet", 4, 3)
    lay.mark_stage("base", dict(docs=4, train_tokens=20), inventory([r / "final/shared-base-10B/part_00000.parquet"], r))
    parts = [r / f"final/shuffled/part_{i:05d}.parquet" for i in range(2)]
    for i, p in enumerate(parts):
        _pq(p, 5, 10 + i)
    inv = inventory(parts, r)
    lay.mark_stage("shuffled", dict(out_shards=2, part_sha256={Path(k).name: v[1] for k, v in inv.items()}), inv)
    tok = []
    for i in range(2):
        for suf in (".ds", ".ds.index", ".ds.metadata"):
            f = r / f"tokenized/{i:05d}_text{suf}"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(bytes([i]) * (64 + i))
            tok.append(f)
    lay.mark_stage("tokenized", dict(tokens=100, ds_sha256={}), inventory(tok, r))
    fv = r / "reports/FINAL_VALIDATION.json"
    fv.parent.mkdir(parents=True, exist_ok=True)
    v = dict(rows=10, corpus_train_tokens=100, base=dict(docs=4, train_tokens=20),
             strategy=dict(p1=dict(rows=3, train_tokens=10), distill=dict(rows=0, train_tokens=0)),
             strategy_overshoot=0, tokenized_tokens=100, corpus_check=dict(rows=10, train_tokens=100))
    fv.write_text(json.dumps(v))
    lay.mark_stage("validated", v, inventory([fv], r))
    eng = lay.workers_dir / "engine_host_1.json"
    eng.parent.mkdir(parents=True, exist_ok=True)
    eng.write_text(json.dumps(dict(log=str(work / "logs/worker.log"), effective_engine={})))
    return cfg, lay


# ============================================================================ fabricated input tree
def fake_inputs(work: Path, files: dict[str, bytes] | None = None):
    """An input tree with SHA256SUMS + INPUTS_READY.json; returns (cfg, sums_digest)."""
    from l0yaki.config import Config

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    cfg = Config(work_root_override=str(work), mock=True)
    dest = cfg.paths.inputs
    files = files or {"lambda0/a.parquet": b"aaaa", "shared_base/b.parquet": b"bbbbbb", "manifests/x.json": b"{}"}
    for rel, data in files.items():
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_bytes(data)
    sums = "".join(f"{hashlib.sha256(d).hexdigest()}  {r}\n" for r, d in sorted(files.items()))
    (dest / "manifests").mkdir(parents=True, exist_ok=True)
    (dest / "manifests/SHA256SUMS").write_text(sums)
    dig = hashlib.sha256(sums.encode()).hexdigest()
    (dest / "INPUTS_READY.json").write_text(json.dumps(dict(inputs_ready=True, sha256sums_sha256=dig,
                                                            data_revision="d" * 40)))
    inp = cfg.release["inputs"]
    inp.update(sha256sums_sha256=dig, files=len(files), bytes=sum(len(d) for d in files.values()),
               data_revision="d" * 40)
    return cfg, dig


# ============================================================================ a complete smoke pass
def fake_smoke_pass(cfg, eff: dict, runtime: dict, omit: str | None = None):
    """A complete, valid smoke pass written the way the smoke test writes it: both passes' outputs and sidecars
    (bound to the attempt), the report, and the record over all of them.  `omit`: leave one file out of the record."""
    from l0yaki import smoke
    from l0yaki.config import sha256_file
    from l0yaki.generate import OUT_SCHEMA
    from l0yaki.runlayout import Layout, inventory

    lay = Layout(cfg, "smoke")
    a = smoke.begin_attempt(lay)
    files = []
    for p in ("p1", "distill"):
        o, s = lay.gen_out(p, 0), lay.gen_sidecar(p, 0)
        o.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({f.name: pa.array([v] * 3, f.type) for f, v in zip(OUT_SCHEMA, (
            1, "text", 2, 2, "stop", 100))}, schema=OUT_SCHEMA), o)
        s.write_text(json.dumps(dict(pass_name=p, shard=0, rows=3, sha256=sha256_file(o), backend="vllm",
                                     runtime=runtime, smoke_attempt=a, status_counts=[0, 0, 3]), indent=1))
        files += [o, s]
    checks = [dict(check=c, ok=True, detail="") for c in getattr(smoke, "REQUIRED_CHECKS", (
        "worker_started_engine", "effective_engine_matches_production", "attention_backend_recorded", "single_runtime"))]
    out = dict(passed=True, backend="vllm", namespace="smoke", checks=checks, info={}, attempt_id=a, fixtures=3,
               runtime=runtime, device_class=smoke._device_class(eff), engine_binding=smoke._engine_binding(eff),
               host="h", note="")
    rep = lay.d("reports") / "SMOKE_REPORT.json"
    rep.write_text(json.dumps(out, indent=1))
    files.append(rep)
    if omit:
        files = [x for x in files if not x.as_posix().endswith(omit)]
    lay.mark_stage("smoke_passed", out, inventory(files, lay.root))
    smoke.end_attempt(lay, a, "passed", None)
    return lay
