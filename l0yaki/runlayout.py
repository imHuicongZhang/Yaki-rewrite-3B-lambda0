"""Where a run's files live.  Three namespaces that can never be confused:

  run    <WORK_ROOT>/run       production: the only namespace post-processing and upload accept
  smoke  <WORK_ROOT>/smoke     on-device smoke test on pinned fixtures; never read by `run`
  mock   <WORK_ROOT>/mock_run  CPU orchestration tests with the mock backend; never uploaded
"""
from __future__ import annotations

import json
import os
import socket
import time
from functools import lru_cache
from pathlib import Path

from .config import Config, sha256_file

ROOT_NAME = {"run": "run", "smoke": "smoke", "mock": "mock_run"}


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
        return _sha_cached(str(self.source_shard(s)), self.source_shard(s).stat().st_mtime_ns)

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

    # ------------------------------------------------------------------ post-processing
    def d(self, *parts) -> Path:
        p = self.root.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def stage_dir(self) -> Path:
        return self.d("_stages")

    def stage_done(self, name: str) -> dict | None:
        p = self.stage_dir / f"{name}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def mark_stage(self, name: str, payload: dict) -> None:
        from kys3b.io import atomic_write_json

        payload = dict(payload, stage=name, namespace=self.ns, release_sha256=self.cfg.release_sha256,
                       finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
        atomic_write_json(payload, self.stage_dir / f"{name}.json")

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        ld = self.cfg.paths.logs
        ld.mkdir(parents=True, exist_ok=True)
        with open(ld / f"{self.ns}_{socket.gethostname()}_{os.getpid()}.log", "a") as f:
            f.write(line + "\n")


@lru_cache(maxsize=4096)
def _sha_cached(path: str, mtime_ns: int) -> str:
    return sha256_file(path)
