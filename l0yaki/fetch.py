"""Download and verify the pinned inputs (wytro/3B-rewrite @ release revision) and the pinned model.

Nothing is trusted until ALL of these hold (checked on every run, `--verify-only` included):
  * manifests/SHA256SUMS has the sha256 pinned in release.yaml (inputs.sha256sums_sha256), parses strictly
    (64-hex digest, two spaces, a relative POSIX path; no duplicates, no absolute/`..`/backslash paths) and
    lists exactly inputs.files entries totalling inputs.bytes
  * INPUTS_READY.json says inputs_ready: true for that manifest digest and the pinned data_revision
  * every listed file exists with its sha256 (re-hashed when size/mtime/inode changed since the last record)
  * no unlisted file exists under the consumed directories (a stale shard would otherwise be globbed)
  * the local tree was never fetched from another revision (_REVISION), and the schemas the runtime reads match
Resumable: huggingface_hub skips complete files; <WORK_ROOT>/inputs/_VERIFIED.json caches per-file hashes.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .config import Config, sha256_file

SUMS_LINE = re.compile(r"([0-9a-f]{64})  ([^\n]+)")
OWN_FILES = {"_VERIFIED.json", "_VERIFIED_llama2.json", "_REVISION"}


class InputError(RuntimeError):
    pass


def read_sums(path: Path) -> dict[str, str]:
    """Strict SHA256SUMS parser: refuses malformed lines, duplicates and unsafe paths."""
    out = {}
    for i, ln in enumerate(Path(path).read_text().split("\n"), 1):
        if ln == "":
            continue
        m = SUMS_LINE.fullmatch(ln)
        if not m:
            raise InputError(f"{path}:{i}: malformed line {ln[:120]!r}")
        h, rel = m.groups()
        parts = rel.split("/")
        if rel.startswith("/") or "\\" in rel or any(p in ("", ".", "..") for p in parts):
            raise InputError(f"{path}:{i}: unsafe path {rel!r}")
        if rel in out:
            raise InputError(f"{path}:{i}: duplicate entry {rel!r}")
        out[rel] = h
    if not out:
        raise InputError(f"{path}: empty manifest")
    return out


def _verify_tree(root: Path, expected: dict[str, str], record: Path, label: str) -> dict:
    old = json.loads(record.read_text()) if record.exists() else {}
    new, bad, missing = {}, [], []
    for rel, want in sorted(expected.items()):
        p = root / rel
        if not p.is_file():
            missing.append(rel)
            continue
        st = p.stat()
        o = old.get(rel)
        if (o and o["size"] == st.st_size and o["mtime_ns"] == st.st_mtime_ns and o.get("ino") == st.st_ino
                and o["sha256"] == want):
            new[rel] = o
            continue
        got = sha256_file(p)
        if got != want:
            bad.append(rel)
            continue
        new[rel] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns, ino=st.st_ino, sha256=got)
    tmp = record.with_name(record.name + ".tmp")
    tmp.write_text(json.dumps(new, indent=0))
    os.replace(tmp, record)
    if missing or bad:
        raise InputError(f"{label}: {len(missing)} missing, {len(bad)} sha256 mismatches "
                         f"(e.g. {(missing + bad)[:5]}). Re-run `./setup.sh` (partial downloads resume; a corrupt "
                         f"file must be removed by you first: rm <WORK_ROOT>/inputs/<file>).")
    return dict(files=len(new), bytes=sum(v["size"] for v in new.values()))


def _download_with_retry(label: str, fn, attempts: int = 30) -> None:
    """The Hub rate-limits large snapshot downloads (HTTP 429) and occasionally drops connections.
    snapshot_download resumes (complete files are skipped), so retry with capped exponential backoff."""
    import time

    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 -- only retry transient HTTP/network errors
            msg = str(e)
            transient = any(t in msg for t in ("429", "Too Many Requests", "502", "503", "504", "timed out",
                                               "Connection", "IncompleteRead", "ChunkedEncodingError"))
            if not transient or i == attempts - 1:
                raise
            wait = min(600, 30 * 2 ** min(i, 5))
            print(f"[fetch] {label}: transient error ({msg.splitlines()[0][:160]}); retry {i + 1}/{attempts} in {wait}s",
                  flush=True)
            time.sleep(wait)


def check_manifest(cfg: Config, dest: Path) -> dict[str, str]:
    """Manifest digest, INPUTS_READY and declared totals; returns the parsed manifest."""
    inp = cfg.release["inputs"]
    sums_p = dest / inp["sha256sums"]
    if not sums_p.is_file():
        raise InputError(f"{sums_p} is missing: run `./setup.sh` (or `l0 fetch`) to download the inputs")
    pinned = inp.get("sha256sums_sha256")
    got = sha256_file(sums_p)
    if pinned and got != pinned:
        raise InputError(f"{sums_p} sha256 {got[:16]}... != pinned {pinned[:16]}... (truncated, stale or from "
                         "another revision). Move <WORK_ROOT>/inputs aside and re-run ./setup.sh.")
    sums = read_sums(sums_p)
    if "files" in inp and len(sums) != int(inp["files"]):
        raise InputError(f"{sums_p}: {len(sums)} entries, release.yaml pins {inp['files']}")
    rp = dest / inp.get("ready_file", "INPUTS_READY.json")
    if not rp.is_file():
        raise InputError(f"{rp} missing: the input snapshot is incomplete or not the pinned revision")
    try:
        ready = json.loads(rp.read_text())
    except ValueError as e:
        raise InputError(f"{rp} is not valid JSON: {e}") from e
    if ready.get("inputs_ready") is not True:
        raise InputError(f"{rp}: inputs_ready is not true")
    if pinned and ready.get("sha256sums_sha256") != pinned:
        raise InputError(f"{rp}: describes manifest {str(ready.get('sha256sums_sha256'))[:16]}..., not the pinned one")
    if inp.get("data_revision") and ready.get("data_revision") != inp["data_revision"]:
        raise InputError(f"{rp}: data_revision {ready.get('data_revision')} != pinned {inp['data_revision']}")
    return sums


def stale_extras(cfg: Config, dest: Path, sums: dict[str, str]) -> list[str]:
    inp = cfg.release["inputs"]
    allowed = set(sums) | {inp["sha256sums"], inp.get("ready_file", "INPUTS_READY.json")}
    extras = []
    for d in inp.get("consumed_dirs", []):
        for p in (dest / d).rglob("*"):
            if p.is_file() or p.is_symlink():
                rel = p.relative_to(dest).as_posix()
                if rel not in allowed and p.name not in OWN_FILES:
                    extras.append(rel)
    return sorted(extras)


def check_schemas(cfg: Config, dest: Path) -> int:
    import pyarrow.parquet as pq

    from .inputs_schema import REQUIRED_GLOBS, expected_schemas

    n = 0
    for pat, want in expected_schemas().items():
        files = sorted(dest.glob(pat))
        if not files:
            raise InputError(f"no input file matches {pat}")
        for f in files:
            got = pq.read_schema(f).remove_metadata()
            if not got.equals(want):
                raise InputError(f"{f}: schema differs from what the pipeline reads:\n{got}\nexpected:\n{want}")
            n += 1
    for pat, cnt in REQUIRED_GLOBS.items():
        have = sorted(dest.glob(pat))
        if len(have) != cnt or [int(p.stem.split("_")[1]) for p in have] != list(range(cnt)):
            raise InputError(f"{pat}: {len(have)} files (need {cnt}, numbered 0..{cnt - 1})")
    return n


def fetch_inputs(cfg: Config, verify_only: bool = False, workers: int = 4) -> dict:
    rev = cfg.input_revision
    inp = cfg.release["inputs"]
    dest = cfg.paths.inputs
    dest.mkdir(parents=True, exist_ok=True)
    rev_file = dest / "_REVISION"
    if rev_file.exists() and rev_file.read_text().strip() != rev:
        raise InputError(f"{dest} was fetched at revision {rev_file.read_text().strip()}, release pins {rev}. "
                         "Use a fresh WORK_ROOT/inputs (move the old one aside); it is never mixed.")
    if not verify_only:
        from huggingface_hub import snapshot_download

        def attempt():
            # snapshot_download silently returns the existing (partial) local_dir when the Hub API answers
            # 429, so completeness is checked here and an incomplete tree counts as a transient failure.
            snapshot_download(repo_id=inp["hf_repo"], repo_type="dataset", revision=rev,
                              local_dir=str(dest), max_workers=workers)
            sums_p = dest / inp["sha256sums"]
            if not sums_p.exists():
                raise RuntimeError("Too Many Requests / incomplete snapshot: manifests/SHA256SUMS not downloaded yet")
            missing = [r for r in read_sums(sums_p) if not (dest / r).exists()]
            if missing:
                raise RuntimeError(f"Too Many Requests / incomplete snapshot: {len(missing)} files still missing")

        _download_with_retry("inputs", attempt)
    sums = check_manifest(cfg, dest)
    extras = stale_extras(cfg, dest, sums)
    if extras:
        raise InputError(f"{len(extras)} file(s) under {dest} are not in the pinned manifest and would be read by the "
                         f"pipeline, e.g. {extras[:5]}. Remove them yourself (they are not part of the inputs).")
    res = _verify_tree(dest, sums, dest / "_VERIFIED.json", "inputs")
    if "bytes" in inp and res["bytes"] != int(inp["bytes"]):
        raise InputError(f"inputs total {res['bytes']} bytes != pinned {inp['bytes']}")
    n_schema = check_schemas(cfg, dest) if not cfg.mock else 0
    for rel in sums:     # read-only after verification: guards against accidental edits of the inputs
        try:
            os.chmod(dest / rel, 0o444)
        except PermissionError:
            pass
    rev_file.write_text(rev + "\n")
    return dict(revision=rev, data_revision=inp.get("data_revision"), sha256sums_sha256=inp.get("sha256sums_sha256"),
                schema_checked_files=n_schema, **res)


def fetch_model(cfg: Config, verify_only: bool = False, workers: int = 4) -> dict:
    m = cfg.release["model"]
    dest = cfg.paths.qwen
    dest.mkdir(parents=True, exist_ok=True)
    if not verify_only:
        from huggingface_hub import snapshot_download

        _download_with_retry("model", lambda: snapshot_download(
            repo_id=m["hf_repo"], revision=m["revision"], local_dir=str(dest),
            allow_patterns=list(m["sha256"].keys()), max_workers=workers))
    # vLLM/transformers read every weight/config file in the directory: refuse unpinned ones
    extra = sorted(p.name for p in dest.iterdir() if p.is_file() and p.name not in m["sha256"]
                   and p.name not in OWN_FILES and re.search(r"\.(safetensors|bin|pt|pth|json|txt|model|py)$", p.name))
    if extra:
        raise InputError(f"{dest}: unpinned model files {extra} would be loaded; remove them yourself")
    res = _verify_tree(dest, m["sha256"], dest / "_VERIFIED.json", "model")
    (dest / "_REVISION").write_text(m["revision"] + "\n")
    return dict(repo=m["hf_repo"], revision=m["revision"], **res)


def fetch_all(cfg: Config, verify_only: bool = False) -> dict:
    res = dict(inputs=fetch_inputs(cfg, verify_only), model=fetch_model(cfg, verify_only))
    lt = cfg.release["llama2_tokenizer"]["sha256"]
    res["llama2_tokenizer"] = _verify_tree(cfg.paths.llama2, lt, cfg.paths.llama2.parent / "_VERIFIED_llama2.json",
                                           "llama2 tokenizer")
    return res


def identity(cfg: Config) -> dict:
    """What every stage record binds to on the input side."""
    inp = cfg.release["inputs"]
    return dict(input_repo=inp["hf_repo"], input_revision=str(inp["revision"]),
                input_sha256sums_sha256=inp.get("sha256sums_sha256"), model_revision=cfg.release["model"]["revision"])
