"""Where a run's files live, and the checked stage records that make a run resumable.

Three namespaces that can never be confused:
  run    <WORK_ROOT>/run       production: the only namespace post-processing and upload accept
  smoke  <WORK_ROOT>/smoke     on-device smoke test on pinned fixtures; never read by `run`
  mock   <WORK_ROOT>/mock_run  CPU orchestration tests with the mock backend; never uploaded

A stage record (<ns>/_stages/<stage>.json) is trusted only if ALL of these still hold:
  * namespace, stage name, release.yaml sha256 and input identity (repo, revision, manifest digest) match
  * every upstream stage record it was built from still has the same content digest
  * the post-processing runtime (pyarrow/numpy/tokenizers/datatrove/... versions) is unchanged
  * every artifact it lists exists with the recorded size (quick) -- and sha256 (deep, before publishing)
An untrusted record is moved to _stages/invalid/ (never deleted), artifacts that no longer match it are moved to
_quarantine/<time>/ (never deleted, never resumed from), and only that stage is recomputed; if the recomputation
reproduces identical content, downstream records stay valid and are not redone.  `./run.sh` checks every record
DEEPLY (sha256 of every artifact) before anything consumes it.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from .config import Config, sha256_file

ROOT_NAME = {"run": "run", "smoke": "smoke", "mock": "mock_run"}
VOLATILE = ("finished",)
DEPENDS = {
    "inputs_verified": (),
    "generation_validated": ("inputs_verified",),
    "merged": ("generation_validated", "inputs_verified"),
    "stripped": ("merged",),
    "retained": ("stripped",),
    "assembled": ("retained", "stripped"),
    "base": ("inputs_verified",),
    "shuffled": ("assembled", "base"),
    "tokenized": ("shuffled",),
    "validated": ("tokenized", "shuffled", "assembled", "base", "retained", "generation_validated"),
    "export_built": ("validated",),
    "uploaded": ("export_built",),
    "smoke_passed": (),
}
# evidence a record must carry to be trusted: a `validated` record without the independent corpus check was written by
# code that never compared the published rows with the selection, and can vouch for nothing
REQUIRED_PAYLOAD = {"validated": ("corpus_check",)}
POST_RUNTIME_MODULES = ("pyarrow", "numpy", "tokenizers", "transformers", "datatrove", "pandas")


class StageRecordError(RuntimeError):
    pass


def record_digest(rec: dict) -> str:
    body = {k: v for k, v in rec.items() if k not in VOLATILE}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


@lru_cache(maxsize=1)
def post_runtime() -> dict:
    import importlib.metadata as md
    import sys

    out = {"python": sys.version.split()[0]}
    for m in POST_RUNTIME_MODULES:
        try:
            out[m] = md.version(m)
        except md.PackageNotFoundError:
            out[m] = None
    return out


def file_entry(p: Path, root: Path) -> tuple[str, list]:
    st = p.stat()
    return p.relative_to(root).as_posix(), [st.st_size, sha256_file(p)]


def inventory(paths, root: Path, threads: int = 8) -> dict:
    paths = sorted(Path(p) for p in paths)
    with ThreadPoolExecutor(threads) as ex:
        return dict(ex.map(lambda p: file_entry(p, root), paths))


class Layout:
    def __init__(self, cfg: Config, namespace: str = "run"):
        if namespace not in ROOT_NAME:
            raise ValueError(namespace)
        self.cfg = cfg
        self.ns = namespace
        self.root = cfg.paths.work / ROOT_NAME[namespace]
        self.root.mkdir(parents=True, exist_ok=True)
        marker = self.root / "NAMESPACE"
        if marker.exists():
            if marker.read_text().strip() != namespace:
                raise RuntimeError(f"{self.root} belongs to namespace {marker.read_text().strip()!r}")
        else:
            marker.write_text(namespace + "\n")

    @property
    def is_mock(self) -> bool:
        return self.ns == "mock"

    # ------------------------------------------------------------------ inputs
    @property
    def inputs(self) -> Path:
        return self.cfg.paths.inputs

    @property
    def source_dir(self) -> Path:
        if self.ns == "smoke":
            return self.root / "fixtures" / "source"
        return self.inputs / "lambda0" / "to_rewrite" / "source"

    def source_shard(self, s: int) -> Path:
        return self.source_dir / f"shard_{s:05d}.parquet"

    def source_shards(self) -> list[int]:
        return sorted(int(p.stem.split("_")[1]) for p in self.source_dir.glob("shard_*.parquet"))

    def source_sha256(self, s: int) -> str:
        p = self.source_shard(s)
        st = p.stat()
        return _sha_cached(str(p), st.st_mtime_ns, st.st_size, st.st_ino)

    # ------------------------------------------------------------------ generation
    @property
    def gen_dir(self) -> Path:
        return self.root / "generation"

    def gen_out(self, p: str, s: int) -> Path:
        return self.gen_dir / p / f"shard_{s:05d}.parquet"

    def gen_sidecar(self, p: str, s: int) -> Path:
        return self.gen_dir / p / f"shard_{s:05d}.json"

    @property
    def claims_dir(self) -> Path:
        return self.gen_dir / "_claims"

    @property
    def workers_dir(self) -> Path:
        return self.gen_dir / "_workers"

    # ------------------------------------------------------------------ stage records
    def d(self, *parts) -> Path:
        p = self.root.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def stage_dir(self) -> Path:
        return self.d("_stages")

    def _record_path(self, name: str) -> Path:
        return self.stage_dir / f"{name}.json"

    def raw_record(self, name: str) -> dict | None:
        p = self._record_path(name)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text())
        except ValueError:
            return {"_unreadable": True}

    def binding(self, name: str) -> dict:
        from .fetch import identity

        up = {}
        for dep in DEPENDS.get(name, ()):
            r = self.raw_record(dep)
            up[dep] = record_digest(r) if r else None
        return dict(stage=name, namespace=self.ns, release_sha256=self.cfg.release_sha256,
                    inputs=identity(self.cfg), upstream=up,
                    post_runtime=post_runtime() if name not in ("inputs_verified", "smoke_passed") else None)

    def mark_stage(self, name: str, payload: dict, artifacts: dict | None = None) -> dict:
        from kys3b.io import atomic_write_json

        b = self.binding(name)
        missing = [k for k, v in b["upstream"].items() if v is None]
        if missing:
            raise StageRecordError(f"cannot record {name}: upstream record(s) {missing} missing")
        rec = dict(payload, **b, artifacts=artifacts or {}, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
        atomic_write_json(rec, self._record_path(name))
        return rec

    def stage_problems(self, name: str, deep: bool = False) -> list[str]:
        """Why the record of `name` cannot be trusted (empty list = trusted). Missing record -> ['missing']."""
        rec = self.raw_record(name)
        if rec is None:
            return ["missing"]
        if rec.get("_unreadable"):
            return ["record is not valid JSON"]
        probs = []
        b = self.binding(name)
        for k in ("stage", "namespace", "release_sha256", "inputs"):
            if rec.get(k) != b[k]:
                probs.append(f"{k} changed: recorded {str(rec.get(k))[:120]} != now {str(b[k])[:120]}")
        if b["post_runtime"] is not None and rec.get("post_runtime") != b["post_runtime"]:
            probs.append(f"post-processing runtime changed: {rec.get('post_runtime')} -> {b['post_runtime']}")
        for dep, dig in b["upstream"].items():
            if dig is None or rec.get("upstream", {}).get(dep) != dig:
                probs.append(f"upstream {dep} changed or missing since this stage was recorded")
        if not isinstance(rec.get("artifacts"), dict):
            probs.append("no artifact inventory")
        for k in REQUIRED_PAYLOAD.get(name, ()):
            if not rec.get(k):
                probs.append(f"the record carries no {k} (written by an older version)")
        bad = self.artifact_problems(name, deep=deep)
        if bad:
            probs.append(f"{len(bad)} artifact problem(s), e.g. {[f'{k} {r}' for r, k in bad[:5]]}")
        return probs

    def artifact_problems(self, name: str, deep: bool = False) -> list[tuple[str, str]]:
        """[(rel, 'missing'|'size changed'|'content changed')] for the artifacts the record of `name` lists."""
        rec = self.raw_record(name) or {}
        arts = rec.get("artifacts")
        if not isinstance(arts, dict):
            return []

        def one(item):
            rel, (size, sha) = item
            p = self.root / rel
            if not p.is_file():
                return rel, "missing"
            if p.stat().st_size != size:
                return rel, "size changed"
            if deep and sha256_file(p) != sha:      # never cached: a same-size edit with a restored mtime is caught
                return rel, "content changed"
            return None

        with ThreadPoolExecutor(16 if deep else 4) as ex:
            return sorted(x for x in ex.map(one, arts.items()) if x)

    def quarantine(self, rels, why: str) -> Path | None:
        """Move files (relative to the namespace root) to _quarantine/<time>/ -- kept for inspection, never
        deleted, and never again found where a stage would resume from them."""
        rels = [r for r in rels if (self.root / r).exists()]
        if not rels:
            return None
        q = self.d("_quarantine", f"{time.strftime('%Y%m%dT%H%M%S')}.{os.getpid()}")
        for r in rels:
            dst = q / r
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(self.root / r, dst)
        (q / "WHY.txt").write_text(why + "\n" + "\n".join(rels) + "\n")
        self.log(f"quarantined {len(rels)} file(s) to {q.relative_to(self.root)}: {why}")
        return q

    def stage_done(self, name: str, deep: bool = False) -> dict | None:
        """The record if it is trusted, else None (callers that need the reason use stage_problems)."""
        return self.raw_record(name) if not self.stage_problems(name, deep=deep) else None

    def invalidate(self, name: str, why: list[str], quarantine_changed: bool = True) -> Path | None:
        """Move an untrusted record aside (kept for forensics) so only this stage is recomputed.  Artifacts whose
        size or content no longer match it are quarantined first, so the recomputation can neither resume from
        them nor be trapped by them (e.g. a resumable step that refuses an existing, inconsistent output)."""
        p = self._record_path(name)
        if not p.exists():
            return None
        if quarantine_changed:
            changed = [r for r, k in self.artifact_problems(name, deep=True) if k != "missing"]
            self.quarantine(changed, f"stage {name}: artifacts no longer match their record")
        dst = self.d("_stages", "invalid") / f"{name}.{time.strftime('%Y%m%dT%H%M%S')}.{os.getpid()}.json"
        os.replace(p, dst)
        dst.with_suffix(".why.txt").write_text("\n".join(why) + "\n")
        self.log(f"stage {name}: record not trusted ({'; '.join(why)[:400]}); moved to {dst.name}; recomputing")
        return dst

    def require(self, name: str, deep: bool = False) -> dict:
        probs = self.stage_problems(name, deep=deep)
        if probs:
            raise StageRecordError(f"stage {name} is not complete/valid: {'; '.join(probs)[:800]}. "
                                   f"Re-run ./run.sh: it recomputes only invalid stages.")
        return self.raw_record(name)

    # ------------------------------------------------------------------ one controller at a time
    @contextmanager
    def controller(self):
        """Exclusive controller for this namespace (atomic claim + heartbeat; dead/zombie owners are reclaimed)."""
        from kys3b.claims import Heartbeat

        from .liveness import make_claims

        cl = make_claims(self.root / "_controller", self.cfg.gen["claim_stale_seconds"])
        if not cl.try_claim(0):
            meta = cl._read(cl._path(0)) or {}
            raise RuntimeError(f"another controller is running on {self.ns}: host {meta.get('host')} pid "
                               f"{meta.get('pid')} (heartbeat {meta.get('heartbeat')}). Check `./run.sh status`; "
                               "if that process is gone on another host the claim expires after "
                               f"{self.cfg.gen['claim_stale_seconds']}s.")
        try:
            with Heartbeat(cl, 0, min(60, self.cfg.gen["heartbeat_seconds"])):
                yield
        finally:
            cl.release(0)

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        ld = self.cfg.paths.logs
        ld.mkdir(parents=True, exist_ok=True)
        with open(ld / f"{self.ns}_{socket.gethostname()}_{os.getpid()}.log", "a") as f:
            f.write(line + "\n")


@lru_cache(maxsize=4096)
def _sha_cached(path: str, mtime_ns: int, size: int, ino: int) -> str:
    return sha256_file(path)
