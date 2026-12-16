"""PREPARER-SIDE: publish the staged input package to the HF dataset repo and verify it remotely.

  python prep/publish_inputs.py --stage <dir> --repo wytro/3B-rewrite [--private] [--verify-only]

* Credentials: the normal `hf auth login` token or HF_TOKEN in the environment. Nothing is written anywhere.
* Creates the repo only if it does not exist and never deletes remote files (existing unrelated
  content is preserved). The preparer's `work/` folder is never uploaded.
* Remote verification: every file in manifests/SHA256SUMS must exist at the uploaded revision with the
  same size, and its LFS sha256 (or, for non-LFS files, a download-and-hash) must equal the local sha256.
* Then INPUTS_READY.json (counts, the data revision, the SHA256SUMS hash) is committed last; the commit that
  adds it is the immutable revision the pipeline pins.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

IGNORE = ["work/**", ".cache/**", "**/*.tmp", "INPUTS_READY.json"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def read_sums(p: Path) -> dict[str, str]:
    return {ln.split(None, 1)[1].strip(): ln.split(None, 1)[0] for ln in p.read_text().splitlines() if ln.strip()}


def verify_remote(api, repo: str, rev: str, stage: Path, sums: dict[str, str]) -> dict:
    from huggingface_hub import hf_hub_download

    remote = {}
    for e in api.list_repo_tree(repo, repo_type="dataset", revision=rev, recursive=True, expand=True):
        if getattr(e, "size", None) is not None and not hasattr(e, "tree_id"):
            remote[e.path] = e
    missing, bad, checked_lfs, checked_dl = [], [], 0, 0
    for rel, want in sums.items():
        e = remote.get(rel)
        if e is None:
            missing.append(rel)
            continue
        if e.size != (stage / rel).stat().st_size:
            bad.append((rel, "size"))
            continue
        if e.lfs is not None:
            checked_lfs += 1
            if e.lfs.sha256 != want:
                bad.append((rel, "lfs sha256"))
        else:
            with tempfile.TemporaryDirectory() as td:
                p = hf_hub_download(repo, rel, repo_type="dataset", revision=rev, local_dir=td)
                checked_dl += 1
                if sha(Path(p)) != want:
                    bad.append((rel, "sha256"))
    for extra in ("README.md", "manifests/SHA256SUMS"):
        if extra not in remote:
            missing.append(extra)
    return dict(files=len(sums), lfs_checked=checked_lfs, downloaded_and_hashed=checked_dl, missing=missing, bad=bad,
                remote_files=len(remote))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    from huggingface_hub import HfApi

    stage = Path(a.stage)
    sums = read_sums(stage / "manifests/SHA256SUMS")
    api = HfApi()
    who = api.whoami()["name"]
    print(f"authenticated as {who}", flush=True)
    if not a.verify_only:
        if not api.repo_exists(a.repo, repo_type="dataset"):
            api.create_repo(a.repo, repo_type="dataset", private=a.private)
            print(f"created dataset repo {a.repo} (private={a.private})", flush=True)
        api.upload_large_folder(repo_id=a.repo, repo_type="dataset", folder_path=str(stage),
                                ignore_patterns=IGNORE, num_workers=a.workers)
    rev = api.dataset_info(a.repo).sha
    print(f"data revision {rev}; verifying remotely", flush=True)
    v = verify_remote(api, a.repo, rev, stage, sums)
    print(json.dumps({k: (val if not isinstance(val, list) else val[:10]) for k, val in v.items()}, indent=1), flush=True)
    if v["missing"] or v["bad"]:
        sys.exit("remote verification FAILED; INPUTS_READY.json not written")
    rec = json.loads((stage / "manifests/reconciliation.json").read_text())
    ready = dict(
        inputs_ready=True, final_corpus_ready=False,
        note="INPUTS only. The final λ=0 corpus is produced by github.com/imHuicongZhang/Yaki-rewrite-3B-lambda0 into a separate repo.",
        data_revision=rev, sha256sums_sha256=sha(stage / "manifests/SHA256SUMS"), files=len(sums),
        bytes=sum((stage / r).stat().st_size for r in sums),
        lambda0_docs=rec["lambda0_docs"], lambda0_train_tokens=rec["lambda0_train_tokens"],
        pass_tasks_to_generate=rec["pass_tasks_to_generate"], verified=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        remote_verification=dict(lfs_checked=v["lfs_checked"], downloaded_and_hashed=v["downloaded_and_hashed"]))
    (stage / "INPUTS_READY.json").write_text(json.dumps(ready, indent=1) + "\n")
    ci = api.upload_file(path_or_fileobj=str(stage / "INPUTS_READY.json"), path_in_repo="INPUTS_READY.json",
                         repo_id=a.repo, repo_type="dataset",
                         commit_message=f"INPUTS_READY: verified data revision {rev[:12]}")
    final = api.dataset_info(a.repo).sha
    info = api.dataset_info(a.repo)
    print(json.dumps(dict(pinned_revision=final, data_revision=rev, private=info.private,
                          gated=getattr(info, "gated", None), commit_url=ci.commit_url), indent=1))


if __name__ == "__main__":
    main()
