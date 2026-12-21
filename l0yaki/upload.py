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
that older versions kept in export/.cache/ is outside the payload and outside SHA256SUMS.  The built
export is recorded (stage export_built: every file's size and sha256) and reused unchanged by retries.

Upload is idempotent and resumable:
  0. preflight() (read-only, before any expensive production work): login, namespace, CONFIRMED write grant,
     visibility of an existing repo, no foreign data
  1. identity again; an existing repo must have the configured visibility (never changed automatically), hold no
     path outside this export, and every occupied path of this export must already have EXACTLY our size and hash
     (a conflicting README.md or data file is never overwritten); exact earlier partial uploads are not re-sent
  2. the payload paths still missing are committed in batches, each with parent_commit = the head verified before it:
     the Hub refuses a batch if anyone committed in between, so nothing of theirs is ever overwritten.  No local
     transfer cache is used; what is already there is read from the live tree
  3. after each batch the new head must be exactly our commit on that parent (also after a lost reply)
  4. at the head C after the last batch: tree(C) must be the payload, every file by size and hash
  5. READY.json (exact canonical bytes) uploaded with parent_commit=C (fails if anything was pushed in between)
  6. verify_published() at the final head F: F is the READY commit, its parent is C, tree(C) and tree(F) are the
     payload (+READY at F only), READY bytes at F are exactly ours; only then is `uploaded` recorded
A receipt is answered only for the same destination and only after verify_published() on the live repo; a
changed target or drift (foreign file, visibility, READY, new commits) stops with an explanation.  A READY.json
on the Hub that is not exactly ours (forged, edited, wrong repo/counts/commit, invalid JSON) is refused.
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
PAYLOAD_PREFIXES = ("data/shuffled/", "tokenized/", "tokenizer/llama2/", "generation/", "retention/", "manifests/")
PAYLOAD_TOP = {"README.md", "READY.json"}


def _who(api) -> dict:
    try:
        w = api.whoami()
    except Exception as e:  # noqa: BLE001
        raise PublishError(f"the Hugging Face login could not be verified (Hub unreachable or token invalid: "
                           f"{type(e).__name__}: {str(e)[:160]}). This is not a confirmed grant: fix the login or "
                           "the network, or run with --no-upload.") from e
    if not isinstance(w, dict) or not w.get("name"):
        raise PublishError("not logged in to Hugging Face: run `hf auth login` (or export HF_TOKEN) as yourself")
    return w


def check_identity(api, repo: str) -> dict:
    """The output namespace must be the logged-in account or one of its orgs, and write access must be CONFIRMED by
    the token's reported role/scope (a role the Hub does not report is 'unverified', which is refused)."""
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
    elif role not in ("write", "admin"):
        raise PublishError(f"write access to {ns!r} could not be verified: the Hub reported token role {role!r}. "
                           "Log in with a write token (or a fine-grained token with repo.write on that namespace).")
    return dict(user=w["name"], namespace=ns, role=role, grant="confirmed")


def _destination(cfg: Config) -> tuple[str, bool]:
    repo = cfg.output_repo()
    private = cfg.operator.get("output_private")
    if not isinstance(private, bool):
        raise PublishError("output_private must be true or false in operator.yaml")
    return repo, private


def _repo_info(api, repo):
    try:
        return api.repo_info(repo, repo_type="dataset")
    except Exception as e:  # noqa: BLE001
        if "404" in str(e) or "RepositoryNotFound" in type(e).__name__ or "not found" in str(e).lower():
            return None
        raise PublishError(f"could not read {repo} on the Hub ({type(e).__name__}: {str(e)[:160]}); nothing was "
                           "written. Re-run when the Hub is reachable.") from e


def preflight(cfg: Config, api=None) -> dict:
    """READ-ONLY destination check, run before any expensive production work when an upload is requested:
    login, namespace, confirmed write grant, an existing repo's visibility, and no foreign data in it.
    Never creates, writes or changes anything; smoke tests and --no-upload runs do not call it."""
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    repo, private = _destination(cfg)
    ident = check_identity(api, repo)
    info = _repo_info(api, repo)
    out = dict(repo=repo, private=private, user=ident["user"], grant=ident["grant"], repo_exists=info is not None)
    if info is not None:
        if bool(info.private) != private:
            raise PublishError(f"{repo} exists with private={info.private}, operator.yaml says output_private={private}. "
                               "Visibility is never changed automatically: fix operator.yaml or the repo yourself.")
        tree = _tree(api, repo, info.sha)
        foreign = sorted(r for r in tree if r not in HUB_META and r not in PAYLOAD_TOP
                         and not r.startswith(PAYLOAD_PREFIXES))
        if foreign:
            raise PublishError(f"{repo} holds {len(foreign)} file(s) this export would never write (e.g. {foreign[:5]}); "
                               "use an empty or new repo.")
        out.update(revision=info.sha, existing_files=len(tree),
                   note="existing files will be compared by size and hash before any write")
    return out


def _tree(api, repo: str, rev: str) -> dict:
    return {f.path: f for f in api.list_repo_tree(repo, repo_type="dataset", recursive=True, expand=True,
                                                  revision=rev) if hasattr(f, "size")}


def _same(ex: Path, rel: str, size: int, sha: str, f) -> bool:
    if f.size != size:
        return False
    if getattr(f, "lfs", None):
        return f.lfs.sha256 == sha
    return getattr(f, "blob_id", None) == git_blob_sha1(ex / rel)


def _remote_problems(ex: Path, expected: dict, tree: dict, allow_extra: set) -> list[str]:
    bad = []
    for rel in sorted(set(tree) - set(expected) - HUB_META - allow_extra):
        bad.append(f"unexpected remote file {rel}")
    for rel, (size, sha) in expected.items():
        f = tree.get(rel)
        if f is None:
            bad.append(f"missing {rel}")
        elif not _same(ex, rel, size, sha, f):
            bad.append(f"content differs {rel}")
    return bad


def _download(api, repo, path, rev) -> bytes:
    if hasattr(api, "hf_hub_download"):
        return Path(api.hf_hub_download(repo_id=repo, filename=path, repo_type="dataset", revision=rev)).read_bytes()
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, path, repo_type="dataset", revision=rev)).read_bytes()


def ready_bytes(repo: str, verified_commit: str, built: dict, expected: dict) -> bytes:
    """The exact READY.json this tool writes; anything else at that path is not our READY."""
    body = dict(ready=True, repo=repo, verified_commit=verified_commit, sums_sha256=built["sums_sha256"],
                files=len(expected), bytes=sum(v[0] for v in expected.values()),
                meaning="every file listed in manifests/SHA256SUMS matched size and hash on the Hub at "
                        "verified_commit; nothing else is in the repo except .gitattributes")
    return (json.dumps(body, indent=1, sort_keys=True) + "\n").encode()


def verify_published(api, repo: str, private: bool, ex: Path, expected: dict, built: dict) -> dict:
    """The live state of the destination, pinned to its current head F:
      * visibility == configured; tree(F) == payload + READY.json (+ .gitattributes), every file by size and hash
      * READY.json bytes at F are exactly ready_bytes(repo, V, export) where V is F's parent commit
      * tree(V) == payload (+ .gitattributes), every file by size and hash, and no READY: the READY commit changed
        nothing but READY.json
    Returns {final, verified_commit}; raises PublishError naming the first problems."""
    info = _repo_info(api, repo)
    if info is None:
        raise PublishError(f"{repo} does not exist (any more)")
    if bool(info.private) != private:
        raise PublishError(f"{repo} visibility is private={info.private}, expected private={private}; it is never "
                           "changed automatically")
    final = info.sha
    tree = _tree(api, repo, final)
    if "READY.json" not in tree:
        raise PublishError(f"{repo}@{final[:12]} has no READY.json")
    bad = _remote_problems(ex, expected, tree, {"READY.json"})
    if bad:
        raise PublishError(f"{repo}@{final[:12]} does not hold exactly this export: {bad[:5]}")
    commits = [c.commit_id for c in api.list_repo_commits(repo, repo_type="dataset", revision=final)]
    if len(commits) < 2 or commits[0] != final:
        raise PublishError(f"{repo}: cannot establish the commit lineage of {final[:12]}")
    v = commits[1]
    got = _download(api, repo, "READY.json", final)
    if got != ready_bytes(repo, v, built, expected):
        try:
            why = f"it says {json.loads(got)}"[:300]
        except ValueError:
            why = "it is not valid JSON"
        raise PublishError(f"{repo}@{final[:12]}: READY.json is not the one this tool writes for this export on parent "
                           f"{v[:12]} ({why}). It was changed by someone else; inspect the repo -- it is not overwritten.")
    vt = _tree(api, repo, v)
    bad = _remote_problems(ex, expected, vt, set())
    if bad:
        raise PublishError(f"{repo}@{v[:12]} (the commit READY.json vouches for) does not hold exactly this export: "
                           f"{bad[:5]}")
    meta = [r for r in sorted(HUB_META) if (tree.get(r) and tree[r].blob_id) != (vt.get(r) and vt[r].blob_id)]
    if meta:
        raise PublishError(f"{repo}@{final[:12]}: the READY commit also changed {meta}; it must change READY.json only")
    return dict(final=final, verified_commit=v)


BATCH_FILES, BATCH_BYTES = 50, 20 * 2**30          # one commit each; an interrupted batch is re-sent, LFS data deduplicated
TRANSIENT = ("429", "Too Many Requests", "500 ", "502", "503", "504", "timed out", "Connection", "IncompleteRead")


def _batches(rels, expected):
    out, size = [[]], 0
    for r in rels:
        if out[-1] and (len(out[-1]) >= BATCH_FILES or size + expected[r][0] > BATCH_BYTES):
            out.append([])
            size = 0
        out[-1].append(r)
        size += expected[r][0]
    return [b for b in out if b]


def _transfer(api, lay: Layout, repo: str, ex: Path, expected: dict, missing: list, parent: str, private: bool,
              attempts: int = 6) -> str:
    """Commit the missing files in batches, every commit guarded by the head we verified (parent_commit): the Hub
    refuses it if anyone committed in between, so nobody else's file can be overwritten.  No local transfer cache is
    consulted -- what is already there is read from the live tree.  Returns the new head."""
    from huggingface_hub import CommitOperationAdd

    todo = _batches(missing, expected)
    for n, batch in enumerate(todo, 1):
        for attempt in range(1, attempts + 1):
            err = None
            try:
                api.create_commit(repo_id=repo, repo_type="dataset", parent_commit=parent,
                                  operations=[CommitOperationAdd(path_in_repo=r, path_or_fileobj=str(ex / r)) for r in batch],
                                  commit_message=f"λ=0 corpus: files {n}/{len(todo)}")
            except Exception as e:  # noqa: BLE001 -- the live head decides what happened
                err = e
            info = _repo_info(api, repo)
            if info is None:
                raise PublishError(f"{repo} disappeared during the upload") from err
            if bool(info.private) != private:
                raise PublishError(f"{repo} visibility changed to private={info.private} during the upload, expected "
                                   f"private={private}; stopped") from err
            if info.sha == parent:                       # nothing landed
                if err is None:
                    raise PublishError(f"{repo}: the Hub accepted a commit but the head did not move; re-run ./run.sh")
                if attempt == attempts or not any(t in f"{type(err).__name__}: {err}" for t in TRANSIENT):
                    raise err
                wait = min(300, 10 * 2 ** (attempt - 1))
                lay.log(f"upload: batch {n}/{len(todo)} failed ({str(err)[:160]}); retry {attempt} in {wait}s")
                time.sleep(wait)
                continue
            # the head moved: it must be exactly our commit on top of `parent` (also when only the reply was lost)
            commits = [c.commit_id for c in api.list_repo_commits(repo, repo_type="dataset", revision=info.sha)]
            before, after = _tree(api, repo, parent), _tree(api, repo, info.sha)
            ours = (commits[:2] == [info.sha, parent] and set(after) - HUB_META == (set(before) | set(batch)) - HUB_META
                    and all(_same(ex, r, *expected[r], after[r]) for r in batch)
                    and all((after[r].size, after[r].blob_id) == (f.size, f.blob_id) for r, f in before.items()
                            if r not in HUB_META))      # the Hub adds LFS rules to .gitattributes in our own commit
            if not ours:
                raise PublishError(f"{repo} was changed by someone else during the upload (head {info.sha[:12]} is not "
                                   f"our commit on {parent[:12]}). Nothing of theirs was overwritten and nothing more "
                                   "is written; inspect the repo, then re-run or use a new repo.") from err
            parent = info.sha
            break
    return parent


def _write_check(lay: Layout, res: dict) -> None:
    from kys3b.io import atomic_write_json

    atomic_write_json(dict(res, checked=time.strftime("%Y-%m-%dT%H:%M:%S")), lay.d("reports") / "UPLOAD_CHECK.json")


def upload(cfg: Config, lay: Layout, api=None) -> dict:
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    repo, private = _destination(cfg)
    old = lay.raw_record("uploaded")
    if old and not old.get("_unreadable"):
        # a receipt exists: it is answered only for the SAME destination, and only after the live repo was verified
        if (old.get("repo"), old.get("private")) != (repo, private):
            raise PublishError(
                f"this corpus was already published to {old.get('repo')} (private={old.get('private')}); operator.yaml "
                f"now names {repo} (private={private}). Nothing was published. To keep the old destination, restore "
                "operator.yaml. To ALSO publish to the new one, move run/_stages/uploaded.json to run/_stages/history/ "
                "(it stays as evidence) and re-run.")
        damaged = lay.stage_problems("export_built", deep=True)
        if damaged and damaged != ["missing"]:     # a local export file changed: restore it from its verified sources
            lay.invalidate("export_built", damaged)
            build_export(cfg, lay)
        probs = lay.stage_problems("uploaded", deep=True)
        if not probs:
            built = lay.require("export_built", deep=True)
            expected = {r[len("export/"):]: tuple(v) for r, v in built["artifacts"].items()}
            try:
                live = verify_published(api, repo, private, lay.root / "export", expected, built)
            except PublishError as e:
                _write_check(lay, dict(ok=False, repo=repo, problem=str(e)))
                raise PublishError(f"the published corpus has DRIFTED since the receipt: {e} The receipt "
                                   "run/_stages/uploaded.json is kept as historical evidence; nothing was written.") from e
            if live["final"] != old.get("ready_commit"):
                _write_check(lay, dict(ok=False, repo=repo, problem="head moved", live=live))
                raise PublishError(f"{repo} head is {live['final'][:12]}, the receipt says {str(old.get('ready_commit'))[:12]}: "
                                   "something was committed after READY. Nothing was written.")
            _write_check(lay, dict(ok=True, repo=repo, **live))
            return old
        lay.invalidate("uploaded", probs)          # the export it vouched for changed: re-verify from scratch
    ident = check_identity(api, repo)                 # before building anything expensive
    ex, built = build_export(cfg, lay)
    probs = lay.stage_problems("export_built", deep=True)
    if probs:                                          # a payload file changed since it was built: rebuild once
        lay.invalidate("export_built", probs)
        ex, built = build_export(cfg, lay)
        lay.require("export_built", deep=True)
    expected = {r[len("export/"):]: tuple(v) for r, v in built["artifacts"].items()}
    info = _repo_info(api, repo)
    if info is None:
        api.create_repo(repo, repo_type="dataset", private=private, exist_ok=False)
        info = _repo_info(api, repo)
        if info is None:
            raise PublishError(f"{repo} was created but cannot be read; re-run ./run.sh")
    if bool(info.private) != private:
        raise PublishError(f"{repo} exists with private={info.private}, operator.yaml says output_private={private}. "
                           "Visibility is never changed automatically: fix operator.yaml or the repo yourself.")
    tree = _tree(api, repo, info.sha)
    foreign = sorted(set(tree) - set(expected) - HUB_META - {"READY.json"})
    if foreign:
        raise PublishError(f"{repo} already holds {len(foreign)} file(s) that are not part of this export "
                           f"(e.g. {foreign[:5]}): pre-existing or stale data. Use a new repo or remove them yourself.")
    conflict = sorted(r for r in set(tree) & set(expected) if not _same(ex, r, *expected[r], tree[r]))
    if conflict:
        raise PublishError(f"{repo} already holds {len(conflict)} file(s) under this export's paths with DIFFERENT "
                           f"content (e.g. {conflict[:5]}); nothing was overwritten. Use a new repo or remove them "
                           "yourself.")
    if "READY.json" in tree:                       # interrupted after READY, before the local record
        live = verify_published(api, repo, private, ex, expected, built)    # refuses any READY that is not ours
        rec = dict(repo=repo, user=ident["user"], private=private, verified_commit=live["verified_commit"],
                   ready_commit=live["final"], files=len(expected), sums_sha256=built["sums_sha256"])
        lay.mark_stage("uploaded", rec)
        _write_check(lay, dict(ok=True, repo=repo, **live))
        return rec
    missing = sorted(set(expected) - set(tree))    # exact earlier partial upload: not sent again
    lay.log(f"publishing {len(missing)} of {len(expected)} files to {repo} as {ident['user']} (private={private})")
    commit = _transfer(api, lay, repo, ex, expected, missing, info.sha, private)
    bad = _remote_problems(ex, expected, _tree(api, repo, commit), set())
    if bad:
        raise PublishError(f"remote verification failed for {len(bad)} files, e.g. {bad[:5]}; re-run ./run.sh "
                           "to resume the upload")
    res = api.upload_file(path_or_fileobj=ready_bytes(repo, commit, built, expected), path_in_repo="READY.json",
                          repo_id=repo, repo_type="dataset", parent_commit=commit,
                          commit_message="READY: final λ=0 corpus verified")
    ready_commit = getattr(res, "oid", None)
    live = verify_published(api, repo, private, ex, expected, built)
    if live["verified_commit"] != commit or (ready_commit and live["final"] != ready_commit):
        raise PublishError(f"{repo}: the head after READY is {live['final'][:12]} on {live['verified_commit'][:12]}, "
                           f"expected the READY commit {str(ready_commit)[:12]} on {commit[:12]}; something else was "
                           "committed. Nothing is recorded as uploaded.")
    rec = dict(repo=repo, user=ident["user"], private=private, verified_commit=commit, ready_commit=live["final"],
               files=len(expected), sums_sha256=built["sums_sha256"])
    lay.mark_stage("uploaded", rec)
    _write_check(lay, dict(ok=True, repo=repo, **live))
    return rec
