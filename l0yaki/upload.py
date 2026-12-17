"""Publish the FINAL λ=0 corpus + audit artifacts to the operator's HF dataset repo, verify, mark READY.

Export payload = an EXPLICIT list derived from trusted stage records (never a directory glob):
  data/shuffled/part_*.parquet            final training corpus             <- shuffled record
  tokenized/*.ds|.ds.index|.ds.metadata   Nanotron/datatrove shards         <- tokenized record
  tokenizer/llama2/*                      the pinned tokenizer              <- release.yaml sha256 pins
  generation/{p1,distill}/shard_*         NEW raw per-pass outputs          <- generation_validated record
  retention/*                             keep masks, retained ids, report  <- retained record
  manifests/stages|engines|*.json         sanitised copies (no local paths, no credentials)
  manifests/release.yaml, manifests/provenance.json, README.md, manifests/SHA256SUMS
Built into <run>/export/.  Anything else found there (an earlier READY.json, orphaned or stale files) is
moved to <run>/export_stale/<time>/ -- never hashed, never uploaded, never deleted.  The resumable Hub cache
that upload_large_folder keeps in export/.cache/ is outside the payload and outside SHA256SUMS.  The built
export is recorded (stage export_built: every file's size and sha256) and reused unchanged by retries.

Upload is idempotent and resumable:
  1. identity: output_repo's namespace must be the logged-in user or one of their orgs, the token must be able
     to write there, the repo is never the input repo; an existing repo must have the configured visibility
     (never changed automatically) and hold nothing but this export's files (+ .gitattributes)
  2. upload_large_folder(allow_patterns = the payload list)
  3. verify: the tree at commit C == payload ∪ {.gitattributes}; every file's size and LFS sha256 / git blob id
  4. READY.json uploaded with parent_commit=C (fails if anything was pushed in between)
  5. the final revision is listed again: payload ∪ {.gitattributes, READY.json}, READY bytes == ours
A READY.json already on the Hub for THIS export (interrupted before the local record) is re-verified and
recorded; one for a different export is refused.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from .config import INPUT_REPO, REPO, Config, sha256_file
from .runlayout import Layout, inventory, record_digest

HUB_META = {".gitattributes"}
TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{30,}")
SCAN_SUFFIXES = (".json", ".md", ".yaml", ".yml", ".txt", "")


class PublishError(RuntimeError):
    pass


def _link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if os.path.samefile(src, dst):
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def git_blob_sha1(p: Path) -> str:
    h = hashlib.sha1()
    h.update(b"blob %d\0" % p.stat().st_size)
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


# ============================================================================ payload
def _sanitize(obj, subs):
    if isinstance(obj, dict):
        return {k: _sanitize(v, subs) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v, subs) for v in obj]
    if isinstance(obj, str):
        for a, b in subs:
            obj = obj.replace(a, b)
        return obj
    return obj


def _subs(cfg: Config):
    pairs = [(str(cfg.paths.work), "<WORK_ROOT>"), (str(REPO), "<REPO>"), (os.path.expanduser("~"), "<HOME>")]
    return sorted([(a, b) for a, b in pairs if a and a != "/"], key=lambda x: -len(x[0]))


def payload_plan(cfg: Config, lay: Layout) -> tuple[dict[str, Path], dict[str, bytes]]:
    """(linked files: export rel -> source path, generated files: export rel -> bytes)."""
    v = lay.require("validated")
    sh, tk, gv, rt = (lay.require(x) for x in ("shuffled", "tokenized", "generation_validated", "retained"))
    if gv.get("backend") != "vllm":
        raise PublishError("generation backend is not vllm; refusing to publish")
    links: dict[str, Path] = {}
    for rel in sh["artifacts"]:
        links[f"data/shuffled/{Path(rel).name}"] = lay.root / rel
    for rel in tk["artifacts"]:
        links[f"tokenized/{Path(rel).name}"] = lay.root / rel
    for name in cfg.release["llama2_tokenizer"]["sha256"]:
        links[f"tokenizer/llama2/{name}"] = cfg.paths.llama2 / name
    for rel in gv["artifacts"]:
        links[rel] = lay.root / rel          # generation/<pass>/shard_*.parquet|json
    for rel in rt["artifacts"]:
        links[rel] = lay.root / rel          # retention/*
    subs = _subs(cfg)
    gen: dict[str, bytes] = {}

    def js(obj):
        return (json.dumps(_sanitize(obj, subs), indent=1, sort_keys=True, default=str) + "\n").encode()

    for name in ("inputs_verified", "generation_validated", "merged", "stripped", "retained", "assembled", "base",
                 "shuffled", "tokenized", "validated"):
        gen[f"manifests/stages/{name}.json"] = js(lay.raw_record(name))
    for e in sorted(lay.workers_dir.glob("engine_*.json")):
        gen[f"manifests/engines/{e.name}"] = js(json.loads(e.read_text()))
    gen["manifests/FINAL_VALIDATION.json"] = js(json.loads((lay.root / "reports/FINAL_VALIDATION.json").read_text()))
    smoke = cfg.paths.smoke / "reports/SMOKE_REPORT.json"
    if smoke.exists():
        gen["manifests/SMOKE_REPORT.json"] = js(json.loads(smoke.read_text()))
    env = cfg.paths.work / "reports/envcheck.json"
    if env.exists():
        gen["manifests/envcheck.json"] = js(json.loads(env.read_text()))
    gen["manifests/release.yaml"] = (REPO / "configs/release.yaml").read_bytes()
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True,
                                    text=True).stdout.strip())
    except Exception:  # noqa: BLE001
        commit, dirty = "unknown", True
    prov = dict(input_repo=INPUT_REPO, input_revision=cfg.input_revision,
                input_sha256sums_sha256=cfg.release["inputs"].get("sha256sums_sha256"), code_commit=commit,
                code_dirty=dirty, release_sha256=cfg.release_sha256, model=cfg.release["model"]["hf_repo"],
                model_revision=cfg.release["model"]["revision"], lam=cfg.lam,
                validated_record=record_digest(v), validated_at=v.get("finished"),
                reused_outputs=f"hf://datasets/{INPUT_REPO}@{cfg.input_revision}/lambda0/reusable")
    gen["manifests/provenance.json"] = js(prov)
    gen["README.md"] = _card(cfg, v, prov).encode()
    clash = set(links) & set(gen)
    if clash or any(k == "READY.json" or k.startswith(".cache/") or k in HUB_META for k in [*links, *gen]):
        raise PublishError(f"payload plan has reserved or duplicate paths: {sorted(clash)[:5]}")
    return links, gen


def _scan_secrets(cfg: Config, ex: Path, rels) -> list[str]:
    bad = []
    tok = os.environ.get("HF_TOKEN") or ""
    forbidden = [s for s, _ in _subs(cfg)]
    for rel in rels:
        p = ex / rel
        if p.suffix not in SCAN_SUFFIXES or p.stat().st_size > 64 << 20:
            continue
        t = p.read_text(errors="replace")
        if TOKEN_RE.search(t) or (tok and tok in t):
            bad.append(f"{rel}: looks like a credential")
        for s in forbidden:
            if s in t:
                bad.append(f"{rel}: contains local path {s!r}")
    return bad


def build_export(cfg: Config, lay: Layout) -> tuple[Path, dict]:
    if lay.ns != "run":
        raise PublishError(f"only the production namespace can be exported (this is {lay.ns!r})")
    ex = lay.root / "export"
    rec = lay.stage_done("export_built")
    if rec is not None:
        return ex, rec                       # immutable once built; retries reuse it (deep-checked before upload)
    if lay.raw_record("export_built"):
        lay.invalidate("export_built", lay.stage_problems("export_built"))
    links, gen = payload_plan(cfg, lay)
    allowed = set(links) | set(gen) | {"manifests/SHA256SUMS"}
    ex.mkdir(parents=True, exist_ok=True)
    stale_root = None
    for p in sorted(ex.rglob("*")):
        rel = p.relative_to(ex).as_posix()
        if rel.startswith(".cache/") or rel == ".cache" or not (p.is_file() or p.is_symlink()):
            continue
        if rel not in allowed:
            stale_root = stale_root or lay.d("export_stale", time.strftime("%Y%m%dT%H%M%S"))
            dst = stale_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(p, dst)
    if stale_root:
        lay.log(f"export: moved files not in the payload (stale/orphaned/READY) to {stale_root}")
    for rel, src in links.items():
        _link(src, ex / rel)
    from kys3b.io import atomic_write_text

    for rel, data in gen.items():
        dst = ex / rel
        if not (dst.exists() and dst.read_bytes() == data):
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, dst)
    bad = _scan_secrets(cfg, ex, sorted(gen) + [r for r in links if r.endswith(".json")])
    if bad:
        raise PublishError(f"export would publish local paths or credentials: {bad[:5]}")
    inv = inventory([ex / r for r in sorted(allowed - {"manifests/SHA256SUMS"})], ex, threads=16)
    # every linked payload file must equal what its source record says (independent of the export itself)
    src_sha = {}
    for name in ("shuffled", "tokenized", "generation_validated", "retained"):
        for rel, (size, sha) in lay.raw_record(name)["artifacts"].items():
            src_sha[str(lay.root / rel)] = (size, sha)
    for rel, src in links.items():
        want = src_sha.get(str(src))
        if want is None and rel.startswith("tokenizer/"):
            want = (None, cfg.release["llama2_tokenizer"]["sha256"][Path(rel).name])
        if want is None or inv[rel][1] != want[1]:
            raise PublishError(f"export file {rel} does not match its source record; re-run ./run.sh")
    sums = "".join(f"{inv[r][1]}  {r}\n" for r in sorted(inv))
    atomic_write_text(sums, ex / "manifests/SHA256SUMS")
    arts = {f"export/{r}": v for r, v in inv.items()}
    arts["export/manifests/SHA256SUMS"] = [len(sums.encode()), hashlib.sha256(sums.encode()).hexdigest()]
    rec = lay.mark_stage("export_built", dict(files=len(arts), bytes=sum(v[0] for v in arts.values()),
                                              sums_sha256=arts["export/manifests/SHA256SUMS"][1]), arts)
    return ex, rec


def _card(cfg, v, prov) -> str:
    return f"""---
license: other
tags: [pretraining, rewriting, data-selection]
---
# KYS 3B / 600M — DISAGREEMENT-AWARE source selection at λ = 0 (final corpus)

Final training corpus of the λ=0 ablation: identical 10B shared raw base + rewritten strategy block retained
GLOBALLY at λ=0 (all status-2 Wikipedia-style rewrites, then distill rewrites ordered by consensus quality q
until 10B train tokens). Inputs: `{prov['input_repo']}` @ `{prov['input_revision']}`; code commit `{prov['code_commit']}`.

| | value |
|---|---:|
| rows | {v['rows']:,} |
| corpus train tokens (tokens_llama2 + 1 per doc) | {v['corpus_train_tokens']:,} |
| shared base | {v['base']['docs']:,} docs / {v['base']['train_tokens']:,} tok |
| retained wikipedia (p1) | {v['strategy']['p1']['rows']:,} / {v['strategy']['p1']['train_tokens']:,} tok |
| retained distill | {v['strategy']['distill']['rows']:,} / {v['strategy']['distill']['train_tokens']:,} tok |
| strategy overshoot vs 10B | {v['strategy_overshoot']:,} |
| tokenized tokens (no BOS, one `</s>` per non-empty doc) | {v['tokenized_tokens']:,} |

`data/shuffled/` is the training input (columns orig_doc_id, text, source_prompt, tokens_llama2).
`tokenized/` holds datatrove/Nanotron shards; run `fix_ds_metadata.py --tokenizer-dir <path to tokenizer/llama2>`
after download. See `manifests/` for every stage record, the smoke report and checksums.
READY.json is written last, only after every file listed in manifests/SHA256SUMS was verified on the Hub.
"""


# ============================================================================ Hub side
def _who(api) -> dict:
    w = api.whoami()
    if not isinstance(w, dict) or not w.get("name"):
        raise PublishError("not logged in to Hugging Face: run `hf auth login` (or export HF_TOKEN) as yourself")
    return w


def check_identity(api, repo: str) -> dict:
    """The output namespace must be the logged-in account or one of its orgs, with write access."""
    if repo.lower() == INPUT_REPO.lower():
        raise PublishError("refusing to write to the input repository")
    w = _who(api)
    ns = repo.split("/")[0]
    orgs = {o.get("name") for o in w.get("orgs", []) if isinstance(o, dict)}
    if ns != w["name"] and ns not in orgs:
        raise PublishError(f"output_repo namespace {ns!r} is neither the logged-in user {w['name']!r} nor one of "
                           f"their organisations {sorted(x for x in orgs if x)}; log in as the right account")
    tok = (w.get("auth") or {}).get("accessToken") or {}
    role = tok.get("role")
    if role == "read":
        raise PublishError("the Hugging Face token is read-only; log in with a write token")
    if role == "fineGrained":
        scoped = (tok.get("fineGrained") or {}).get("scoped") or []
        ok = any("repo.write" in (s.get("permissions") or []) and (s.get("entity") or {}).get("name") == ns
                 for s in scoped)
        if not ok:
            raise PublishError(f"the fine-grained token has no repo.write permission for {ns!r}")
    elif role not in ("write", "admin", None):
        raise PublishError(f"unexpected token role {role!r}")
    return dict(user=w["name"], namespace=ns, role=role)


def _tree(api, repo: str, rev: str) -> dict:
    return {f.path: f for f in api.list_repo_tree(repo, repo_type="dataset", recursive=True, expand=True,
                                                  revision=rev) if hasattr(f, "size")}


def _remote_problems(ex: Path, expected: dict, tree: dict, allow_extra: set) -> list[str]:
    bad = []
    for rel in sorted(set(tree) - set(expected) - HUB_META - allow_extra):
        bad.append(f"unexpected remote file {rel}")
    for rel, (size, sha) in expected.items():
        f = tree.get(rel)
        if f is None:
            bad.append(f"missing {rel}")
            continue
        if f.size != size:
            bad.append(f"size {rel}")
        elif getattr(f, "lfs", None):
            if f.lfs.sha256 != sha:
                bad.append(f"sha256 {rel}")
        elif getattr(f, "blob_id", None) != git_blob_sha1(ex / rel):
            bad.append(f"git blob {rel}")
    return bad


def upload(cfg: Config, lay: Layout, api=None) -> dict:
    if lay.stage_done("uploaded"):
        return lay.raw_record("uploaded")
    if lay.raw_record("uploaded"):
        lay.invalidate("uploaded", lay.stage_problems("uploaded"))
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    repo = cfg.output_repo()
    private = cfg.operator.get("output_private")
    if not isinstance(private, bool):
        raise PublishError("output_private must be true or false in operator.yaml")
    ident = check_identity(api, repo)                 # before building anything expensive
    ex, built = build_export(cfg, lay)
    probs = lay.stage_problems("export_built", deep=True)
    if probs:                                          # a payload file changed since it was built: rebuild once
        lay.invalidate("export_built", probs)
        ex, built = build_export(cfg, lay)
        lay.require("export_built", deep=True)
    expected = {r[len("export/"):]: tuple(v) for r, v in built["artifacts"].items()}
    allowed = sorted(expected)
    ready_body = None
    try:
        info = api.repo_info(repo, repo_type="dataset")
        exists = True
    except Exception as e:  # noqa: BLE001
        if "404" not in str(e) and "RepositoryNotFound" not in type(e).__name__ and "not found" not in str(e).lower():
            raise
        exists = False
    if exists:
        if bool(info.private) != private:
            raise PublishError(f"{repo} exists with private={info.private}, operator.yaml says output_private={private}. "
                               "Visibility is never changed automatically: fix operator.yaml or the repo yourself.")
        tree = _tree(api, repo, info.sha)
        foreign = sorted(set(tree) - set(expected) - HUB_META - {"READY.json"})
        if foreign:
            raise PublishError(f"{repo} already holds {len(foreign)} file(s) that are not part of this export "
                               f"(e.g. {foreign[:5]}): pre-existing or stale data. Use a new repo or remove them yourself.")
        if "READY.json" in tree:
            from huggingface_hub import hf_hub_download

            old = json.loads(Path(hf_hub_download(repo, "READY.json", repo_type="dataset", revision=info.sha)).read_text())
            if old.get("sums_sha256") != built["sums_sha256"]:
                raise PublishError(f"{repo} is already READY for a different export (sums {str(old.get('sums_sha256'))[:12]}); "
                                   "refusing to overwrite it. Use a new repo.")
            ready_body = old                            # interrupted after READY: re-verify, then record
    else:
        api.create_repo(repo, repo_type="dataset", private=private, exist_ok=False)
        info = api.repo_info(repo, repo_type="dataset")
        if bool(info.private) != private:
            raise PublishError(f"{repo} was created with private={info.private}, expected {private}")
    lay.log(f"publishing {len(expected)} files to {repo} as {ident['user']} (private={private})")
    if ready_body is None:
        api.upload_large_folder(repo_id=repo, repo_type="dataset", folder_path=str(ex),
                                allow_patterns=allowed, ignore_patterns=[".cache/**", "READY.json"])
        commit = api.repo_info(repo, repo_type="dataset").sha
        bad = _remote_problems(ex, expected, _tree(api, repo, commit), set())
        if bad:
            raise PublishError(f"remote verification failed for {len(bad)} files, e.g. {bad[:5]}; re-run ./run.sh "
                               "to resume the upload")
        ready_body = dict(ready=True, repo=repo, verified_commit=commit, sums_sha256=built["sums_sha256"],
                          files=len(expected), bytes=sum(v[0] for v in expected.values()),
                          meaning="every file listed in manifests/SHA256SUMS matched size and hash on the Hub at "
                                  "verified_commit; nothing else is in the repo except .gitattributes")
        data = (json.dumps(ready_body, indent=1, sort_keys=True) + "\n").encode()
        api.upload_file(path_or_fileobj=data, path_in_repo="READY.json", repo_id=repo, repo_type="dataset",
                        parent_commit=commit, commit_message="READY: final λ=0 corpus verified")
    final = api.repo_info(repo, repo_type="dataset")
    tree = _tree(api, repo, final.sha)
    bad = _remote_problems(ex, expected, tree, {"READY.json"})
    if "READY.json" not in tree:
        bad.append("READY.json missing at the final revision")
    if bad:
        raise PublishError(f"final revision {final.sha[:12]} failed verification: {bad[:5]}")
    if bool(final.private) != private:
        raise PublishError(f"{repo} visibility changed to private={final.private} during the upload")
    rec = dict(repo=repo, user=ident["user"], private=private, verified_commit=ready_body["verified_commit"],
               ready_commit=final.sha, files=len(expected), sums_sha256=built["sums_sha256"])
    lay.mark_stage("uploaded", rec)
    return rec
