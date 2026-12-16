"""Download and verify the pinned inputs (wytro/3B-rewrite @ release revision) and the pinned model.

Resumable: huggingface_hub skips complete files; verification records (size, mtime_ns, sha256) per
file in <WORK_ROOT>/inputs/_VERIFIED.json so a restart re-hashes only changed files.  Nothing is
trusted until its sha256 matches manifests/SHA256SUMS (inputs) or release.yaml (model).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .config import Config, sha256_file


def _verify_tree(root: Path, expected: dict[str, str], record: Path, label: str) -> dict:
    old = json.loads(record.read_text()) if record.exists() else {}
    new, bad, missing = {}, [], []
    for rel, want in sorted(expected.items()):
        p = root / rel
        if not p.exists():
            missing.append(rel)
            continue
        st = p.stat()
        o = old.get(rel)
        if o and o["size"] == st.st_size and o["mtime_ns"] == st.st_mtime_ns and o["sha256"] == want:
            new[rel] = o
            continue
        got = sha256_file(p)
        if got != want:
            bad.append(rel)
            continue
        new[rel] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=got)
    tmp = record.with_name(record.name + ".tmp")
    tmp.write_text(json.dumps(new, indent=0))
    os.replace(tmp, record)
    if missing or bad:
        raise RuntimeError(f"{label}: {len(missing)} missing, {len(bad)} sha256 mismatches "
                           f"(e.g. {(missing + bad)[:5]}). Re-run `l0 fetch` (partial downloads resume).")
    return dict(files=len(new), bytes=sum(v["size"] for v in new.values()))


def read_sums(path: Path) -> dict[str, str]:
    out = {}
    for ln in path.read_text().splitlines():
        if ln.strip():
            h, rel = ln.split(None, 1)
            out[rel.strip()] = h
    return out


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


def fetch_inputs(cfg: Config, verify_only: bool = False, workers: int = 4) -> dict:
    from huggingface_hub import snapshot_download

    rev = cfg.input_revision
    dest = cfg.paths.inputs
    dest.mkdir(parents=True, exist_ok=True)
    if not verify_only:
        def attempt():
            # snapshot_download silently returns the existing (partial) local_dir when the Hub API answers
            # 429, so completeness is checked here and an incomplete tree counts as a transient failure.
            snapshot_download(repo_id=cfg.release["inputs"]["hf_repo"], repo_type="dataset", revision=rev,
                              local_dir=str(dest), max_workers=workers)
            sums_p = dest / cfg.release["inputs"]["sha256sums"]
            if not sums_p.exists():
                raise RuntimeError("Too Many Requests / incomplete snapshot: manifests/SHA256SUMS not downloaded yet")
            missing = [r for r in read_sums(sums_p) if not (dest / r).exists()]
            if missing:
                raise RuntimeError(f"Too Many Requests / incomplete snapshot: {len(missing)} files still missing")

        _download_with_retry("inputs", attempt)
    sums = read_sums(dest / cfg.release["inputs"]["sha256sums"])
    res = _verify_tree(dest, sums, dest / "_VERIFIED.json", "inputs")
    # read-only after verification: guards against accidental edits of the inputs
    for rel in sums:
        try:
            os.chmod(dest / rel, 0o444)
        except PermissionError:
            pass
    (dest / "_REVISION").write_text(rev + "\n")
    return dict(revision=rev, **res)


def fetch_model(cfg: Config, verify_only: bool = False, workers: int = 4) -> dict:
    from huggingface_hub import snapshot_download

    m = cfg.release["model"]
    dest = cfg.paths.qwen
    dest.mkdir(parents=True, exist_ok=True)
    if not verify_only:
        _download_with_retry("model", lambda: snapshot_download(
            repo_id=m["hf_repo"], revision=m["revision"], local_dir=str(dest),
            allow_patterns=list(m["sha256"].keys()), max_workers=workers))
    res = _verify_tree(dest, m["sha256"], dest / "_VERIFIED.json", "model")
    (dest / "_REVISION").write_text(m["revision"] + "\n")
    return dict(repo=m["hf_repo"], revision=m["revision"], **res)


def fetch_all(cfg: Config, verify_only: bool = False) -> dict:
    return dict(inputs=fetch_inputs(cfg, verify_only), model=fetch_model(cfg, verify_only),
                llama2_tokenizer=_verify_tree(cfg.paths.llama2, cfg.release["llama2_tokenizer"]["sha256"],
                                              cfg.paths.llama2.parent / "_VERIFIED_llama2.json", "llama2 tokenizer"))
