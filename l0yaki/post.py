"""Post-processing: merge -> strip -> GLOBAL λ=0 retention -> assemble -> base -> shuffle -> tokenize -> validate.

Design: the λ=0 run is post-processed exactly like a production setting whose 03_rewritten tree
were the 1,024 λ=0 shards (sorted doc_id, 10,000 rows; the same geometry stage 02 would produce).
`merge` builds that virtual tree from the reused production records (inputs/lambda0/reusable, one
record per doc and pass, chosen by the provenance rule in the inventory) plus the newly generated
records.  Everything after that is the vendored production code (kys3b @ c593e44):

  strip     kys3b.post.strip.strip_shard          (p1: wiki prefix + instruction leak; distill: preamble)
  retain    kys3b.post.collect.collect_pass       (len = rewritten_tokens + 1)
            kys3b.post.assemble.sort_key_values("u", ft, fw, mb, lam=cfg.lam)  (cfg.lam == 0.0) -> float32 q
            kys3b.post.assemble.assemble_flat(..., "pass1_then_key")        GLOBAL, over all 10.24M docs
  assemble  FINAL_SCHEMA rows, source_prompt wikipedia|distill (no cross-prompt dedup: production rule)
  shuffle   kys3b.post.mix.check_no_overlap + kys3b.io.bucketed_shuffle(seed 42, 16 buckets, 500k rows)
  tokenize  vendor/nanotron_f9dee35d/tools/preprocess_data_parquet.py (datatrove, llama-2, '</s>' EOS)

Every stage writes its outputs atomically and a CHECKED stage record under <ns>/_stages/ (bound to release,
inputs, upstream record digests, post-processing runtime, and the sha256 of every artifact it wrote; see
runlayout.py).  Downstream stages consume exactly the artifacts listed in their upstream records (never a
directory glob), per-shard caches are bound to the upstream record they were built from, and a rerun redoes
only what is missing or invalid.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .config import NANOTRON_TOOLS, Config, sha256_file
from .generate import OUT_SCHEMA, PASSES, runtime_versions, task_hash
from .runlayout import Layout, inventory, record_digest

MERGED_EXTRA = [("origin", pa.large_string()), ("stripped_tokens_ref", pa.int32())]
MERGED_SCHEMA = pa.schema(list(OUT_SCHEMA) + [pa.field(n, t) for n, t in MERGED_EXTRA])
LABEL = {"p1": "wikipedia", "distill": "distill"}


class StageError(RuntimeError):
    pass


class CorpusMismatch(StageError):
    """final/shuffled does not hold the rows it must hold although every stage record is self-consistent."""


def check(cond, msg):
    if not cond:
        raise StageError(msg)


def _pool(n):
    import multiprocessing as mp

    return ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"))


def selection(lay: Layout):
    t = pq.read_table(lay.inputs / "lambda0/selection/selection.parquet")
    return {c: t.column(c).to_numpy() for c in
            ("doc_id", "train_tokens", "ft", "fw", "mb", "u_lambda0", "group", "text_shard")}


def selection_slices(lay, sel=None) -> list:
    """The AUTHORITATIVE per-shard doc_id order: λ0 shard k = the selection rows with text_shard == k, in
    selection (sorted doc_id) order.  Every positional mask is applied only after a shard's doc_ids were
    compared with this, element by element."""
    sel = sel if sel is not None else selection(lay)
    ts = sel["text_shard"].astype(np.int64)
    K = n_text_shards(lay)
    check(ts.size == sel["doc_id"].size and bool((np.diff(ts) >= 0).all()), "selection text_shard is not contiguous")
    check(int(ts.min()) == 0 and int(ts.max()) == K - 1, f"selection covers shards {ts.min()}..{ts.max()}, expected 0..{K - 1}")
    check(np.unique(sel["doc_id"]).size == sel["doc_id"].size, "selection has duplicate doc_ids")
    bounds = np.searchsorted(ts, np.arange(K + 1))
    return [sel["doc_id"][bounds[k]: bounds[k + 1]].astype(np.int64) for k in range(K)]


def check_ids(got, want, what: str) -> None:
    """Exact per-row doc_id equality (catches substitutions, swaps, omissions, duplicates, count-preserving edits)."""
    got = np.asarray(got, dtype=np.int64)
    if got.size == want.size and bool(np.array_equal(got, want)):
        return
    n = min(got.size, want.size)
    diff = np.flatnonzero(got[:n] != want[:n])
    first = int(diff[0]) if diff.size else n
    raise StageError(f"{what}: doc_id order differs from the selection ({got.size} rows, expected {want.size}; "
                     f"first difference at row {first}: got {got[first] if first < got.size else None}, "
                     f"expected {want[first] if first < want.size else None}). The file is not trusted. Repair: move it "
                     "and the record _stages/<its directory: merged|stripped>.json out of the run directory, then re-run; "
                     "only that stage and what depends on it is recomputed.")


def n_text_shards(lay):
    return int(lay.cfg.release["expected"]["lambda0_text_shards"]) if not lay.is_mock else \
        len(list((lay.inputs / "lambda0/reusable/p1").glob("part_*.parquet")))


# =========================================================================== 1. generation complete
def validate_generation(cfg: Config, lay: Layout) -> dict:
    shards = lay.source_shards()
    check(shards and shards == list(range(len(shards))), f"to_rewrite shards missing or not contiguous: {shards[:5]}...")
    if not lay.is_mock:
        exp = int(lay.cfg.release["expected"]["to_rewrite_shards"])
        check(len(shards) == exp, f"{len(shards)} to_rewrite shards, release expects {exp}")
    out = {}
    runtimes, backends = set(), set()
    for p in PASSES:
        rows = 0
        sc = np.zeros(3, np.int64)
        for s in shards:
            o, side = lay.gen_out(p, s), lay.gen_sidecar(p, s)
            check(o.exists() and side.exists(), f"pass {p} shard {s} not generated -- both passes must finish")
            m = json.loads(side.read_text())
            check(m["sha256"] == sha256_file(o), f"{o}: sha256 != sidecar")
            backends.add(m["backend"])
            runtimes.add(json.dumps(m["runtime"], sort_keys=True))
            th = task_hash(cfg, p, lay.source_sha256(s), m["backend"], m["runtime"])
            check(m["task_hash"] == th, f"{o}: task hash mismatch (config/input changed)")
            t = pq.read_table(o, columns=["doc_id", "status", "finish_reason", "rewritten_tokens", "input_tokens_qwen"])
            src = pq.read_table(lay.source_shard(s), columns=["doc_id"]).column(0)
            check(t.column("doc_id").equals(src), f"{o}: doc_ids differ from the source shard")
            st = t.column("status").to_numpy()
            fr = t.column("finish_reason").to_pylist()
            nin = t.column("input_tokens_qwen").to_numpy()
            drop = int(cfg.gen["input_drop"][p])
            check(bool(np.isin(st, [0, 1, 2]).all()), f"{o}: status outside 0/1/2")
            check(all((x == 0) == (f == "") for x, f in zip(st, fr)), f"{o}: status 0 <-> empty finish mismatch")
            check(bool(((st == 0) == (nin > drop)).all()), f"{o}: status 0 <-> drop threshold mismatch")
            check(all(f == "stop" for x, f in zip(st, fr) if x == 2), f"{o}: status 2 without finish 'stop'")
            rows += t.num_rows
            sc += np.bincount(st, minlength=3)
        out[p] = dict(rows=int(rows), status_0_1_2=sc.tolist())
    check(len(backends) == 1, f"mixed backends {backends}")
    (backend,) = backends
    check((backend == "mock") == lay.is_mock, f"backend {backend} in namespace {lay.ns}")
    check(len(runtimes) == 1, f"outputs were produced under {len(runtimes)} different runtimes: {runtimes}")
    n_src = sum(pq.ParquetFile(lay.source_shard(s)).metadata.num_rows for s in shards)
    for p in PASSES:
        check(out[p]["rows"] == n_src, f"{p}: {out[p]['rows']} rows != {n_src} source docs")
    units = {f"{p}/{s:05d}": json.loads(lay.gen_sidecar(p, s).read_text())["task_hash"] for p in PASSES for s in shards}
    arts = inventory([lay.gen_out(p, s) for p in PASSES for s in shards]
                     + [lay.gen_sidecar(p, s) for p in PASSES for s in shards], lay.root)
    check(len(arts) == 4 * len(shards) and len(shards) > 0, "generation artifact inventory incomplete")
    payload = dict(passes=out, source_docs=int(n_src), backend=backend, runtime=json.loads(runtimes.pop()),
                   work_units=len(units), unit_task_hashes=units)
    lay.mark_stage("generation_validated", payload, arts)
    return payload


# =========================================================================== 2. merge
def _gen_index(lay):
    idx = {}
    for s in lay.source_shards():
        ids = pq.read_table(lay.source_shard(s), columns=["doc_id"]).column(0).to_numpy()
        for r, d in enumerate(ids.tolist()):
            idx[d] = (s, r)
    return idx


def _merge_one(args):
    work, ns, k, mock, up, want = args
    cfg = Config(work_root_override=work, mock=mock) if mock else Config()
    lay = Layout(cfg, ns)
    from kys3b.io import atomic_write_json, atomic_write_table

    inv = pq.read_table(lay.inputs / f"manifests/inventory/part_{k:05d}.parquet")
    ids = inv.column("doc_id").to_numpy()
    check_ids(ids, want, f"inventory part {k}")
    res = {}
    for p in PASSES:
        dest = lay.d("merged", p) / f"shard_{k:05d}.parquet"
        side = dest.with_suffix(".json")
        if dest.exists() and side.exists():
            try:
                old = json.loads(side.read_text())
            except ValueError:
                old = {}
            if old.get("upstream") == up and old.get("sha256") == sha256_file(dest) and np.array_equal(
                    pq.read_table(dest, columns=["doc_id"]).column(0).to_numpy(), ids):
                res[p] = old
                continue      # built from the SAME generation record and still exactly right: reuse
        # stale, torn or inconsistent: quarantined (never deleted, never resumed from) and rebuilt below
        lay.quarantine([f.relative_to(lay.root).as_posix() for f in (dest, side) if f.exists()],
                       f"merged {p}/{k}: not reusable (built from another generation record, torn, or altered)")
        task = np.array(inv.column(f"{p}_task").to_pylist())
        reu = pq.read_table(lay.inputs / f"lambda0/reusable/{p}/part_{k:05d}.parquet")
        rid = reu.column("doc_id").to_numpy()
        check(np.array_equal(rid, ids[task == "reuse_ok"]), f"reusable {p}/{k}: doc_ids != inventory reuse_ok rows")
        need = ids[task == "generate"]
        pieces = {}
        for col in [f.name for f in OUT_SCHEMA]:
            pieces[col] = [None] * ids.size
        origin = [None] * ids.size
        sref = np.full(ids.size, -1, np.int32)
        pos = {d: i for i, d in enumerate(ids.tolist())}
        rt = {c: reu.column(c).to_pylist() for c in [f.name for f in OUT_SCHEMA] + ["source_setting", "stripped_tokens_ref"]}
        for j, d in enumerate(rid.tolist()):
            i = pos[d]
            for c in pieces:
                pieces[c][i] = rt[c][j]
            origin[i] = "reused:" + rt["source_setting"][j]
            sref[i] = rt["stripped_tokens_ref"][j]
        if need.size:
            gi = _GEN_INDEX[0] if _GEN_INDEX else None
            if gi is None:
                _GEN_INDEX.append(_gen_index(lay))
                gi = _GEN_INDEX[0]
            by_shard = {}
            for d in need.tolist():
                check(d in gi, f"doc {d} ({p}) has no generated record")
                by_shard.setdefault(gi[d][0], []).append(d)
            for s, ds in by_shard.items():
                g = pq.read_table(lay.gen_out(p, s))
                gc = {c: g.column(c).to_pylist() for c in pieces}
                for d in ds:
                    r = gi[d][1]
                    check(gc["doc_id"][r] == d, f"generated row mismatch for {d}")
                    i = pos[d]
                    for c in pieces:
                        pieces[c][i] = gc[c][r]
                    origin[i] = "generated"
        check(all(o is not None for o in origin), f"merged {p}/{k}: missing records")
        tbl = pa.table({**{f.name: pa.array(pieces[f.name], f.type) for f in OUT_SCHEMA},
                        "origin": pa.array(origin, pa.large_string()), "stripped_tokens_ref": pa.array(sref)},
                       schema=MERGED_SCHEMA)
        check(np.array_equal(tbl.column("doc_id").to_numpy(), ids), "merged order != λ0 shard order")
        atomic_write_table(tbl, dest)
        st = tbl.column("status").to_numpy()
        res[p] = dict(rows=int(ids.size), reused=int(rid.size), generated=int(need.size),
                      status_0_1_2=np.bincount(st, minlength=3).tolist(), sha256=sha256_file(dest), upstream=up)
        atomic_write_json(res[p], side)
    return k, res


_GEN_INDEX: list = []


def merge(cfg: Config, lay: Layout) -> dict:
    up = record_digest(lay.require("generation_validated", deep=True))
    K = n_text_shards(lay)
    want = selection_slices(lay)
    agg = {p: dict(rows=0, reused=0, generated=0, status_0_1_2=[0, 0, 0]) for p in PASSES}
    with _pool(cfg.cpu_workers()) as ex:
        for k, r in ex.map(_merge_one, [(str(cfg.paths.work), lay.ns, k, lay.is_mock, up, want[k]) for k in range(K)],
                                    chunksize=4):
            for p in PASSES:
                for key in ("rows", "reused", "generated"):
                    agg[p][key] += r[p][key]
                agg[p]["status_0_1_2"] = [a + b for a, b in zip(agg[p]["status_0_1_2"], r[p]["status_0_1_2"])]
    sel = selection(lay)
    for p in PASSES:
        check(agg[p]["rows"] == sel["doc_id"].size, f"{p}: merged {agg[p]['rows']} != selection {sel['doc_id'].size}")
        check(agg[p]["generated"] == int((sel["group"] == 2).sum()), f"{p}: generated count != group C")
    files = [lay.root / "merged" / p / f"shard_{k:05d}.{e}" for p in PASSES for k in range(K) for e in ("parquet", "json")]
    lay.mark_stage("merged", agg, inventory(files, lay.root))
    return agg


# =========================================================================== 3. strip
def _strip_one(args):
    work, ns, k, mock, want = args
    cfg = Config(work_root_override=work, mock=mock) if mock else Config()
    lay = Layout(cfg, ns)
    from kys3b.post.strip import strip_shard
    from kys3b.tokens import load_llama2

    ltok = load_llama2(str(cfg.paths.llama2), int(cfg.release["llama2_tokenizer"]["vocab_size"]))
    out = {}
    for p in PASSES:
        src = lay.root / "merged" / p / f"shard_{k:05d}.parquet"
        dest = lay.d("stripped", p) / f"shard_{k:05d}.parquet"
        # an existing output is re-verified by strip_shard itself (doc_id, status, text == rule(raw), counts)
        # setting name only selects the rule: any non-WRAP arm -> wiki rule for p1, distill rule for distill
        check_ids(pq.read_table(src, columns=["doc_id"]).column(0).to_numpy(), want, f"merged/{p}/shard_{k:05d}")
        try:
            r = strip_shard(src, dest, "disagreement-aware", p, ltok)
        except Exception as e:  # noqa: BLE001  -- an existing output that does not match its input
            if not dest.exists():
                raise
            lay.quarantine([dest.relative_to(lay.root).as_posix()], f"stripped/{p}/{k}: existing output refused ({e})")
            r = strip_shard(src, dest, "disagreement-aware", p, ltok)       # rebuilt from its (verified) input
        check_ids(pq.read_table(dest, columns=["doc_id"]).column(0).to_numpy(), want, f"stripped/{p}/shard_{k:05d}")
        t = pq.read_table(dest, columns=["rewritten_tokens", "origin", "stripped_tokens_ref"])
        tok = t.column("rewritten_tokens").to_numpy()
        ref = t.column("stripped_tokens_ref").to_numpy()
        reused = np.array([o.startswith("reused:") for o in t.column("origin").to_pylist()])
        bad = int((reused & (tok != ref)).sum())
        check(bad == 0, f"strip {p}/{k}: {bad} reused rows differ from the production stripped count")
        r["reused_rows_matching_production_strip"] = int(reused.sum())
        out[p] = r
    return k, out


def strip(cfg: Config, lay: Layout) -> dict:
    lay.require("merged", deep=True)
    K = n_text_shards(lay)
    want = selection_slices(lay)
    agg = {p: {} for p in PASSES}
    with _pool(cfg.cpu_workers()) as ex:
        for k, r in ex.map(_strip_one, [(str(cfg.paths.work), lay.ns, k, lay.is_mock, want[k]) for k in range(K)],
                                    chunksize=4):
            for p in PASSES:
                for key, v in r[p].items():
                    if isinstance(v, dict):
                        d = agg[p].setdefault(key, {})
                        for a, b in v.items():
                            d[a] = d.get(a, 0) + b
                    else:
                        agg[p][key] = agg[p].get(key, 0) + int(v)
    files = [lay.root / "stripped" / p / f"shard_{k:05d}.parquet" for p in PASSES for k in range(K)]
    lay.mark_stage("stripped", agg, inventory(files, lay.root))
    return agg


# =========================================================================== 4. GLOBAL retention
def retain(cfg: Config, lay: Layout) -> dict:
    from kys3b.io import atomic_save_npy
    from kys3b.manifest import sha256_ids
    from kys3b.post.assemble import assemble_flat, sort_key_values
    from kys3b.post.collect import collect_pass

    lay.require("stripped", deep=True)
    check(cfg.lam == 0.0, "λ must be 0")
    K = n_text_shards(lay)
    sel = selection(lay)
    want = selection_slices(lay, sel)
    want_offs = np.concatenate([[0], np.cumsum([w.size for w in want])]).astype(np.int64)
    # λ enters ONLY here, explicitly.  Vendored budgets.yaml (lambda_da: 0.5) is never read.
    key = sort_key_values("u", sel["ft"], sel["fw"], sel["mb"], lam=cfg.lam)
    check(key.dtype == np.float32, "key must be float32")
    from kys3b.disagreement import qv_from_columns

    q, _v = qv_from_columns(sel["ft"], sel["fw"], sel["mb"])
    check(bool(np.array_equal(key, q)), "λ=0 key is not bit-identical to q")
    check(bool(np.array_equal(key, sel["u_lambda0"].astype(np.float32))), "key != the selection's u at λ=0")
    passes = {}
    for p in PASSES:
        d = collect_pass(lay.root / "stripped" / p, K)
        for k in range(K):
            check_ids(d["doc_id"][d["offs"][k]: d["offs"][k + 1]], want[k], f"stripped/{p}/shard_{k:05d}")
        check(bool(np.array_equal(d["offs"], want_offs)), f"{p}: per-shard row counts != selection")
        check(bool(np.array_equal(d["doc_id"], sel["doc_id"])), f"{p}: collected rows != λ0 selection order")
        d["key"] = key
        passes[p] = d
    keep = assemble_flat(passes["p1"], passes["distill"], cfg.target, cfg.release["experiment"]["retention_mode"],
                         seed=cfg.seed)
    check(bool(keep["used_distill"]), "pass-1 alone filled the budget (production branch preserved, but unexpected)")
    rd = lay.d("retention")
    report = {k: v for k, v in keep.items() if not k.startswith("keep_")}
    report["retention"] = {}
    for p, mask in (("p1", keep["keep_p1"]), ("distill", keep["keep_distill"])):
        st, ln = passes[p]["status"], passes[p]["len"]
        s2 = st == 2
        check(not bool((mask & ~s2).any()), f"{p}: non-status-2 row retained")
        ids = passes[p]["doc_id"][mask].astype(np.int64)
        atomic_save_npy(mask, rd / f"keep_{p}.npy")
        atomic_save_npy(ids, rd / f"retained_{p}_doc_ids.npy")
        r = dict(input_rows=int(st.size), excluded_status0=int((st == 0).sum()), excluded_status1=int((st == 1).sum()),
                 status2=int(s2.sum()), excluded_status2_beyond_budget=int((s2 & ~mask).sum()),
                 retained=int(mask.sum()), retained_zero_token_rows=int((mask & (ln == 1)).sum()),
                 retained_train_tokens=int(ln[mask].sum()), status2_train_tokens_available=int(ln[s2].sum()),
                 retained_doc_ids_sha256=sha256_ids(ids))
        check(r["input_rows"] == r["excluded_status0"] + r["excluded_status1"] + r["excluded_status2_beyond_budget"]
              + r["retained"], f"{p}: retention does not reconcile")
        report["retention"][p] = r
    gw = passes["p1"]["status"]
    gd = passes["distill"]["status"]
    report["cross_pass"] = dict(both_status2=int(((gw == 2) & (gd == 2)).sum()),
                                recovered_by_distill=int(((gw != 2) & (gd == 2)).sum()),
                                retained_both_passes=int((keep["keep_p1"] & keep["keep_distill"]).sum()))
    if keep["used_distill"]:
        dk = keep["keep_distill"]
        report["distill_key_cutoff"] = float(key[dk].min())
        report["distill_key_ties_at_cutoff_status2"] = int(((gd == 2) & (key == key[dk].min())).sum())
    report.update(lam=cfg.lam, sort_key="u = q + λ·sqrt(v) at λ=0 (= q, float32)", tie_break="stable sort over sorted-doc_id order",
                  budget_rule="whole documents; stop at first cumulative sum >= target", target=cfg.target)
    from kys3b.io import atomic_write_json

    atomic_write_json(report, rd / "retention_report.json")
    files = [rd / f"{n}_{p}{e}" for p in PASSES for n, e in (("keep", ".npy"), ("retained", "_doc_ids.npy"))]
    lay.mark_stage("retained", report, inventory(files + [rd / "retention_report.json"], lay.root))
    return report


# =========================================================================== 5. assemble
def _assemble_one(args):
    work, ns, k, mock, offs, want = args
    cfg = Config(work_root_override=work, mock=mock) if mock else Config()
    lay = Layout(cfg, ns)
    from kys3b.io import atomic_write_table
    from kys3b.post.mix import FINAL_SCHEMA

    rd = lay.root / "retention"
    out = {}
    for p in PASSES:
        mask = np.load(rd / f"keep_{p}.npy", mmap_mode="r")
        t = pq.read_table(lay.root / "stripped" / p / f"shard_{k:05d}.parquet")
        # the mask is positional: it may be applied only to exactly the selection's rows, in order
        check_ids(t.column("doc_id").to_numpy(), want, f"stripped/{p}/shard_{k:05d}")
        check(offs[k + 1] - offs[k] == t.num_rows, f"stripped/{p}/shard_{k:05d}: row count != selection")
        sel = np.asarray(mask[offs[k]: offs[k] + t.num_rows])
        st = t.column("status").to_numpy()
        check(not bool((sel & (st != 2)).any()), f"stripped/{p}/shard_{k:05d}: a retained row is not status 2")
        dest = lay.d("final", cfg.release["final"]["strategy_dir_name"]) / f"{p}_{k:05d}.parquet"
        cnt = int(sel.sum())
        if cnt == 0:
            if dest.exists():
                dest.unlink()
            out[p] = (0, 0)
            continue
        sub = t.filter(pa.array(sel))
        tbl = pa.table({"orig_doc_id": sub.column("doc_id"), "text": sub.column("rewritten"),
                        "source_prompt": pa.array([LABEL[p]] * cnt, pa.large_string()),
                        "tokens_llama2": sub.column("rewritten_tokens")}, schema=FINAL_SCHEMA)
        if not (dest.exists() and pq.read_table(dest).equals(tbl)):
            atomic_write_table(tbl, dest)
        out[p] = (cnt, int(sub.column("rewritten_tokens").to_numpy().astype(np.int64).sum() + cnt))
    return k, out


def assemble(cfg: Config, lay: Layout) -> dict:
    lay.require("retained", deep=True)
    lay.require("stripped", deep=True)
    K = n_text_shards(lay)
    sel = selection(lay)
    want = selection_slices(lay, sel)
    offs = np.concatenate([[0], np.cumsum([w.size for w in want])]).astype(np.int64).tolist()   # from the selection
    for p in PASSES:
        m = np.load(lay.root / "retention" / f"keep_{p}.npy", mmap_mode="r")
        check(m.dtype == np.bool_ and m.size == sel["doc_id"].size, f"keep_{p}.npy does not cover the selection")
        rid = np.load(lay.root / "retention" / f"retained_{p}_doc_ids.npy")
        check(bool(np.array_equal(rid, sel["doc_id"][np.asarray(m)])), f"retained_{p}_doc_ids != selection[keep_{p}]")
    agg = {p: dict(rows=0, train_tokens=0) for p in PASSES}
    with _pool(cfg.cpu_workers()) as ex:
        for k, r in ex.map(_assemble_one, [(str(cfg.paths.work), lay.ns, k, lay.is_mock, offs, want[k]) for k in range(K)],
                                    chunksize=8):
            for p in PASSES:
                agg[p]["rows"] += r[p][0]
                agg[p]["train_tokens"] += r[p][1]
    ret = lay.require("retained")["retention"]
    for p in PASSES:
        check(agg[p]["rows"] == ret[p]["retained"], f"{p}: wrote {agg[p]['rows']} != retained {ret[p]['retained']}")
        check(agg[p]["train_tokens"] == ret[p]["retained_train_tokens"], f"{p}: token mismatch")
    agg["total_train_tokens"] = agg["p1"]["train_tokens"] + agg["distill"]["train_tokens"]
    sdir = lay.root / "final" / cfg.release["final"]["strategy_dir_name"]
    files = [sdir / f"{p}_{k:05d}.parquet" for k in range(K) for p in PASSES if (sdir / f"{p}_{k:05d}.parquet").exists()]
    extra = sorted(set(sdir.glob("*")) - set(files))
    check(not extra, f"unexpected files in {sdir}: {[x.name for x in extra[:5]]} (not written by this assemble)")
    check(sum(pq.ParquetFile(f).metadata.num_rows for f in files) == agg["p1"]["rows"] + agg["distill"]["rows"],
          "strategy files row count != retained rows")
    lay.mark_stage("assembled", agg, inventory(files, lay.root))
    return agg


# =========================================================================== 6. shared base
def base(cfg: Config, lay: Layout) -> dict:
    lay.require("inputs_verified") if not lay.is_mock else None
    src = lay.inputs / "shared_base"
    man = json.loads((src / "shared_base_manifest.json").read_text())
    dest = lay.d("final", cfg.release["final"]["base_dir_name"])
    docs = toks = 0
    for name, meta in sorted(man["parts"].items()):
        s, d = src / name, dest / name
        if not (d.exists() and d.stat().st_size == meta["bytes"] and sha256_file(d) == meta["sha256"]):
            tmp = d.with_name(d.name + ".tmp")
            shutil.copyfile(s, tmp)
            check(sha256_file(tmp) == meta["sha256"], f"{name}: sha256 mismatch after copy")
            os.replace(tmp, d)
        t = pq.read_table(d, columns=["orig_doc_id", "tokens_llama2", "source_prompt"])
        check(set(t.column("source_prompt").to_pylist()) == {"original"}, f"{name}: non-original rows in base")
        docs += t.num_rows
        toks += int(t.column("tokens_llama2").to_numpy().astype(np.int64).sum()) + t.num_rows
    check(docs == man["docs"] and toks == man["train_tokens"], f"base totals {docs}/{toks} != manifest")
    if not lay.is_mock:
        check(docs == int(cfg.release["expected"]["shared_base_docs"]), f"base docs {docs} != release")
        check(toks == int(cfg.release["experiment"]["shared_base_train_tokens"]), f"base tokens {toks} != release")
    files = [dest / name for name in sorted(man["parts"])]
    extra = sorted(set(dest.glob("*")) - set(files))
    check(not extra, f"unexpected files in {dest}: {[x.name for x in extra[:5]]}")
    out = dict(docs=docs, train_tokens=toks, parts=len(man["parts"]))
    lay.mark_stage("base", out, inventory(files, lay.root))
    return out


# =========================================================================== 7. shuffle
def shuffle(cfg: Config, lay: Layout) -> dict:
    from kys3b.io import bucketed_shuffle
    from kys3b.post.mix import check_no_overlap

    a_rec, b_rec = lay.require("assembled", deep=True), lay.require("base", deep=True)
    fin = lay.root / "final"
    base_paths = [lay.root / r for r in sorted(b_rec["artifacts"])]
    strat_paths = [lay.root / r for r in sorted(a_rec["artifacts"])]
    check(base_paths and strat_paths, "no base or strategy files recorded")
    base_ids = np.concatenate([pq.read_table(p, columns=["orig_doc_id"]).column(0).to_numpy() for p in base_paths])
    strat_ids = np.concatenate([pq.read_table(p, columns=["orig_doc_id"]).column(0).to_numpy() for p in strat_paths])
    check_no_overlap(base_ids, strat_ids)   # the production Step-3 gate (raises on overlap)
    sp = cfg.release["final"]["shuffle"]
    on_disk = sum(p.stat().st_size for p in base_paths + strat_paths)
    prod_rule = max(16, int(np.ceil(2.0 * on_disk * 4 / (0.55 * 240.0 * 2**30))))
    check(prod_rule == int(sp["n_buckets"]),
          f"production bucket rule gives {prod_rule} for this corpus, release pins {sp['n_buckets']}")
    out_dir, tmp_out, tmp = fin / "shuffled", fin / "shuffled.partial", fin / "_shuffle_tmp"
    for d in (tmp_out, tmp):           # the shuffle is one checkpoint: a partial attempt is redone
        shutil.rmtree(d, ignore_errors=True)
    res = bucketed_shuffle(base_paths + strat_paths, tmp_out, tmp, seed=int(sp["seed"]),
                           rows_per_out_shard=int(sp["rows_per_out_shard"]), n_buckets=int(sp["n_buckets"]))
    shutil.rmtree(tmp, ignore_errors=True)
    if out_dir.exists():          # an earlier (now untrusted) shuffle: derived data, kept aside not deleted
        os.replace(out_dir, fin / f"shuffled.stale.{time.strftime('%Y%m%dT%H%M%S')}")
    os.replace(tmp_out, out_dir)
    parts = sorted(out_dir.glob("part_*.parquet"))
    check(len(parts) == int(res["out_shards"]) and parts, f"shuffle wrote {len(parts)} parts, reported {res['out_shards']}")
    arts = inventory(parts, lay.root)
    res["part_sha256"] = {Path(r).name: v[1] for r, v in arts.items()}
    res["inputs"] = dict(base_parts=len(base_paths), strategy_parts=len(strat_paths), base_docs=int(base_ids.size),
                         strategy_rows=int(strat_ids.size))
    lay.mark_stage("shuffled", res, arts)
    return res


# =========================================================================== 8. tokenize
def tokenize(cfg: Config, lay: Layout) -> dict:
    sh = lay.require("shuffled", deep=True)
    fin = lay.root / "final" / "shuffled"
    up = record_digest(sh)
    out, logd = lay.root / "tokenized", lay.root / "reports" / "tokenize" / "datatrove"
    nparts = len(sh["part_sha256"])

    def set_aside(why):
        ts = time.strftime("%Y%m%dT%H%M%S")      # never resumed into, never deleted
        lay.log(f"tokenize: setting earlier outputs aside ({why})")
        if out.exists():
            os.replace(out, lay.root / f"tokenized.stale.{ts}")
        if logd.exists():
            os.replace(logd, logd.parent / f"datatrove.stale.{ts}")

    src_rec = out / "_SOURCE.json"
    if out.exists() and (not src_rec.exists() or json.loads(src_rec.read_text()).get("shuffled") != up):
        set_aside("they belong to a different shuffle")
    from kys3b.io import atomic_write_json

    for attempt in (1, 2):
        out.mkdir(parents=True, exist_ok=True)
        logd.mkdir(parents=True, exist_ok=True)
        atomic_write_json(dict(shuffled=up), src_rec)
        tokjson = cfg.paths.llama2 / "tokenizer.json"
        cmd = [sys.executable, str(NANOTRON_TOOLS / "preprocess_data_parquet.py"),
               "--tokenizer-name-or-path", str(tokjson), "--eos-token", "</s>",
               "--output-folder", str(out), "--logging-dir", str(logd), "--n-tasks", str(nparts),
               "--workers", str(cfg.cpu_workers()),
               "parquet", "--dataset", str(fin), "--column", "text", "--glob-pattern", "part_*.parquet"]
        lay.log("tokenize: " + " ".join(cmd))
        subprocess.run(cmd, check=True)       # datatrove skip_completed=True -> resumable per task
        ncomp = len(list((logd / "completions").glob("*")))
        check(ncomp == nparts, f"datatrove completed {ncomp}/{nparts} tasks")
        subprocess.run([sys.executable, str(NANOTRON_TOOLS / "fix_ds_metadata.py"), "--output-folder", str(out),
                        "--tokenizer-dir", str(cfg.paths.llama2)], check=True)
        try:
            res = verify_tokenized(cfg, lay)
            break
        except (StageError, OSError, ValueError, IndexError) as e:
            if attempt == 2:
                raise
            # datatrove trusts its completion markers: a finished-then-damaged output is never rebuilt by
            # resuming, so the whole tokenization is redone once from scratch
            set_aside(f"outputs do not verify: {e}")
    files = [p for p in out.iterdir() if p.is_file() and p.name != "_SOURCE.json"]
    names = {p.name for p in files}
    for d in res["ds_sha256"]:
        for suf in ("", ".index", ".metadata"):
            check(d + suf in names, f"tokenized output {d + suf} missing")
    check(len(res["ds_sha256"]) == nparts, "one .ds per shuffled part expected")
    lay.mark_stage("tokenized", res, inventory(files, lay.root))
    return res


def verify_tokenized(cfg: Config, lay: Layout, sample_docs: int = 2000) -> dict:
    """Exact totals and the special-token convention, from the .ds files themselves."""
    from tokenizers import Tokenizer

    fin = lay.root / "final" / "shuffled"
    out = lay.root / "tokenized"
    parts = sorted(fin.glob("part_*.parquet"))
    ds = sorted(out.glob("*.ds"))
    check(len(ds) == len(parts), f"{len(ds)} .ds files for {len(parts)} parts")
    tok = Tokenizer.from_file(str(cfg.paths.llama2 / "tokenizer.json"))
    exp_tokens = nonempty = empty = 0
    total = 0
    eos_bad = bos_first = checked = 0
    rng = np.random.default_rng(12345)
    for part, dsf in zip(parts, ds):
        t = pq.read_table(part, columns=["text", "tokens_llama2"])
        tk = t.column("tokens_llama2").to_numpy().astype(np.int64)
        texts = t.column("text").to_pylist()
        ne = np.array([bool(x) for x in texts])
        exp_here = int(tk[ne].sum() + ne.sum())
        arr = np.memmap(dsf, dtype=np.uint16, mode="r")
        check(arr.size == exp_here, f"{dsf.name}: {arr.size} tokens != expected {exp_here} (Σ tokens_llama2+1 over non-empty docs)")
        ends = np.fromfile(str(dsf) + ".index", dtype=np.uint64)
        check(ends.size == int(ne.sum()) and int(ends[-1]) == arr.size, f"{dsf.name}: index has {ends.size} docs")
        check(bool((arr[ends.astype(np.int64) - 1] == 2).all()), f"{dsf.name}: a document does not end with </s> (2)")
        starts = np.concatenate([[0], ends[:-1]]).astype(np.int64)
        bos_first += int((arr[starts] == 1).sum())
        nz = np.flatnonzero(ne)
        for i in rng.choice(nz.size, size=min(max(1, sample_docs // len(parts)), nz.size), replace=False):
            ids = tok.encode(texts[nz[i]], add_special_tokens=False).ids + [2]
            got = arr[starts[i]: int(ends[i])].tolist()
            checked += 1
            eos_bad += got != ids
        exp_tokens += exp_here
        nonempty += int(ne.sum())
        empty += int((~ne).sum())
        total += arr.size
    check(eos_bad == 0, f"{eos_bad}/{checked} sampled documents differ from tokenize(text)+[</s>]")
    return dict(tokens=int(total), expected_tokens=int(exp_tokens), docs_tokenized=nonempty,
                empty_text_documents_skipped=empty, sampled_docs_exact=checked,
                docs_starting_with_bos_id1=bos_first, convention="no BOS; one </s> (id 2) appended per non-empty document",
                ds_sha256={p.name: sha256_file(p) for p in ds})


# =========================================================================== 9. final validation
def validate_final(cfg: Config, lay: Layout) -> dict:
    # deep: every artifact of every stage that feeds the published corpus is re-hashed against its record
    deep = {x: lay.require(x, deep=True) for x in ("generation_validated", "merged", "stripped", "retained",
                                                    "assembled", "base", "shuffled", "tokenized")}
    a, b, s, t = (deep[x] for x in ("assembled", "base", "shuffled", "tokenized"))
    fin = lay.root / "final" / "shuffled"
    check(sorted(p.name for p in fin.glob("part_*.parquet")) == sorted(s["part_sha256"]),
          "final/shuffled holds files the shuffle record does not list (or misses some)")
    check(len(s["part_sha256"]) == int(s["out_shards"]) > 0, "shuffle record part count inconsistent")
    cc = corpus_check(cfg, lay)          # independent of every record above: the actual rows vs the selection
    gv = deep["generation_validated"]
    check(gv["work_units"] == 2 * len(lay.source_shards()) and len(gv["artifacts"]) == 2 * gv["work_units"],
          "generation record does not cover every work unit")
    rows = tok = 0
    sp = {}
    h_in = np.zeros(2, np.uint64)
    for p in sorted(fin.glob("part_*.parquet")):
        tb = pq.read_table(p, columns=["orig_doc_id", "source_prompt", "tokens_llama2"])
        rows += tb.num_rows
        tok += int(tb.column("tokens_llama2").to_numpy().astype(np.int64).sum()) + tb.num_rows
        for x in tb.column("source_prompt").to_pylist():
            sp[x] = sp.get(x, 0) + 1
    exp_rows = b["docs"] + a["p1"]["rows"] + a["distill"]["rows"]
    exp_tok = b["train_tokens"] + a["total_train_tokens"]
    check(rows == exp_rows, f"shuffled rows {rows} != base+strategy {exp_rows}")
    check(tok == exp_tok, f"shuffled train tokens {tok} != {exp_tok}")
    check(sp.get("original", 0) == b["docs"], "base rows changed in the shuffle")
    check(t["tokens"] == exp_tok - t["empty_text_documents_skipped"],
          "tokenized total != train tokens - empty documents")
    ret = deep["retained"]
    check(cc["rows"] == rows and cc["train_tokens"] == tok, "corpus check and record totals disagree")
    out = dict(rows=rows, corpus_train_tokens=tok, by_source_prompt=sp, base=b, strategy=a, corpus_check=cc,
               strategy_overshoot=int(a["total_train_tokens"] - cfg.target),
               strategy_shortfall=int(max(0, cfg.target - a["total_train_tokens"])),
               epoch_tokens=int(cfg.release["experiment"]["epoch_tokens"]),
               tokenized_tokens=t["tokens"], empty_text_documents=t["empty_text_documents_skipped"],
               retention=ret["retention"], lam=cfg.lam, release_sha256=cfg.release_sha256)
    from kys3b.io import atomic_write_json

    atomic_write_json(out, lay.d("reports") / "FINAL_VALIDATION.json")
    lay.mark_stage("validated", out, inventory([lay.root / "reports" / "FINAL_VALIDATION.json"], lay.root))
    return out


def distrust_corpus(lay: Layout, why: str) -> None:
    """After a CorpusMismatch: the records from `assembled` on agree with files that hold the wrong rows (e.g. they were
    built from a since-repaired input).  Set those records aside so the stages are rebuilt from the verified
    selection, masks and stripped shards.  assemble rewrites every file that differs; shuffle and tokenize keep the
    old outputs aside as *.stale.*"""
    for name in ("validated", "tokenized", "shuffled", "assembled"):
        lay.invalidate(name, [why])


# =========================================================================== 10. independent corpus check
_MASK64 = (1 << 64) - 1


def _rows_digest(label: str, ids, toks, texts) -> tuple[int, int, int]:
    """Order-independent multiset digest of (label, doc_id, tokens, text) rows: (count, lane1, lane2)."""
    import hashlib

    a = b = 0
    lb = label.encode() + b"\0"
    for d, t, x in zip(ids, toks, texts):
        h = hashlib.blake2b(lb + int(d).to_bytes(8, "little", signed=True) + int(t).to_bytes(8, "little", signed=True)
                            + (x or "").encode("utf-8", "surrogatepass"), digest_size=16).digest()
        a = (a + int.from_bytes(h[:8], "little")) & _MASK64
        b = (b + int.from_bytes(h[8:], "little")) & _MASK64
    return len(ids), a, b


def _cc_expected_strategy(args):
    work, ns, mock, k, p, want, mask = args
    cfg = Config(work_root_override=work, mock=mock) if mock else Config()
    lay = Layout(cfg, ns)
    f = lay.root / "stripped" / p / f"shard_{k:05d}.parquet"
    pf = pq.ParquetFile(f)
    pos, n, a, b, toks, kept = 0, 0, 0, 0, 0, []
    for batch in pf.iter_batches(batch_size=8192, columns=["doc_id", "rewritten", "rewritten_tokens", "status"]):
        ids = batch.column(0).to_numpy()
        check_ids(ids, want[pos: pos + ids.size], f"stripped/{p}/shard_{k:05d} rows {pos}..")
        m = mask[pos: pos + ids.size]
        pos += ids.size
        idx = np.flatnonzero(m)
        if not idx.size:
            continue
        st = batch.column(3).to_numpy()[idx]
        check(bool((st == 2).all()), f"stripped/{p}/shard_{k:05d}: retained row with status != 2")
        tk = batch.column(2).to_numpy()[idx].astype(np.int64)
        tx = batch.column(1).take(pa.array(idx)).to_pylist()
        c, x, y = _rows_digest(LABEL[p], ids[idx].tolist(), tk.tolist(), tx)
        n, a, b, toks = n + c, (a + x) & _MASK64, (b + y) & _MASK64, toks + int(tk.sum()) + c
        kept.append(ids[idx].astype(np.int64))
    check(pos == want.size, f"stripped/{p}/shard_{k:05d}: {pos} rows != selection {want.size}")
    return LABEL[p], (np.concatenate(kept) if kept else np.zeros(0, np.int64)), n, a, b, toks


def _cc_parquet(args):
    """Digest of one parquet file in FINAL_SCHEMA, split by source_prompt label."""
    path, = args
    out = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192,
                                                   columns=["orig_doc_id", "text", "source_prompt", "tokens_llama2"]):
        ids = batch.column(0).to_numpy()
        tx = batch.column(1).to_pylist()
        lab = batch.column(2).to_pylist()
        tk = batch.column(3).to_numpy().astype(np.int64)
        for L in set(lab):
            idx = [i for i, x in enumerate(lab) if x == L]
            c, x, y = _rows_digest(L, ids[idx].tolist(), tk[idx].tolist(), [tx[i] for i in idx])
            o = out.setdefault(L, [[], 0, 0, 0, 0])
            o[0].append(ids[idx].astype(np.int64))
            o[1] += c
            o[2] = (o[2] + x) & _MASK64
            o[3] = (o[3] + y) & _MASK64
            o[4] += int(tk[idx].sum()) + c
    return {L: (np.concatenate(v[0]), v[1], v[2], v[3], v[4]) for L, v in out.items()}


def corpus_check(cfg: Config, lay: Layout) -> dict:
    """The published rows, compared with what they must be -- independently of every stage record:
      * wikipedia / distill rows: exactly selection[keep_p1] / selection[keep_distill] (each doc at most once per
        prompt; the same doc may appear under both prompts -- no cross-prompt dedup), with the stripped text and
        token count of THAT doc's row, after an exact per-shard doc_id check of every stripped shard
      * original rows: exactly the pinned shared base (every part sha256 == the input manifest), each doc once
      * nothing else.  Compared as exact sorted doc_id arrays per label plus an order-independent digest of
        (label, doc_id, tokens, text) per label, so substitutions, swaps, omissions, repeats, label changes and
        same-size text or token edits are all caught.  Memory: doc_id arrays + one 8192-row batch per worker."""
    sel = selection(lay)
    want = selection_slices(lay, sel)
    offs = np.concatenate([[0], np.cumsum([w.size for w in want])]).astype(np.int64)
    masks = {}
    for p in PASSES:
        m = np.load(lay.root / "retention" / f"keep_{p}.npy")
        check(m.dtype == np.bool_ and m.size == sel["doc_id"].size, f"keep_{p}.npy does not cover the selection")
        masks[p] = m
    man = json.loads((lay.inputs / "shared_base" / "shared_base_manifest.json").read_text())
    bdir = lay.root / "final" / cfg.release["final"]["base_dir_name"]
    brec = lay.require("base", deep=True)
    for name, meta in man["parts"].items():
        got = brec["artifacts"].get(f"final/{cfg.release['final']['base_dir_name']}/{name}")
        check(got is not None and got[1] == meta["sha256"], f"base part {name} is not the pinned input part")
    exp: dict = {}

    def add(L, ids, n, a, b, toks):
        e = exp.setdefault(L, [[], 0, 0, 0, 0])
        e[0].append(ids)
        e[1] += n
        e[2] = (e[2] + a) & _MASK64
        e[3] = (e[3] + b) & _MASK64
        e[4] += toks

    shuffled = sorted((lay.root / "final" / "shuffled").glob("part_*.parquet"))
    check(shuffled, "no shuffled parts")
    jobs = [(str(cfg.paths.work), lay.ns, lay.is_mock, k, p, want[k], masks[p][offs[k]: offs[k + 1]])
            for k in range(len(want)) for p in PASSES]
    act: dict = {}
    with _pool(cfg.cpu_workers()) as ex:
        for r in ex.map(_cc_expected_strategy, jobs, chunksize=8):
            add(*r)
        for d in ex.map(_cc_parquet, [(bdir / n,) for n in sorted(man["parts"])]):
            check(set(d) <= {"original"}, f"base parts carry labels {sorted(d)}")
            for L, v in d.items():
                add(L, *v)
        for d in ex.map(_cc_parquet, [(p,) for p in shuffled]):
            for L, v in d.items():
                o = act.setdefault(L, [[], 0, 0, 0, 0])
                o[0].append(v[0])
                o[1] += v[1]
                o[2] = (o[2] + v[2]) & _MASK64
                o[3] = (o[3] + v[3]) & _MASK64
                o[4] += v[4]
    if not set(act) <= {"wikipedia", "distill", "original"}:
        raise CorpusMismatch(f"unexpected source_prompt labels {sorted(act)}")
    res = {}
    for L in ("wikipedia", "distill", "original"):
        e, a = exp.get(L, [[], 0, 0, 0, 0]), act.get(L, [[], 0, 0, 0, 0])
        ei = np.sort(np.concatenate(e[0])) if e[0] else np.zeros(0, np.int64)
        ai = np.sort(np.concatenate(a[0])) if a[0] else np.zeros(0, np.int64)
        check(np.unique(ei).size == ei.size, f"{L}: the expected rows contain a doc twice")
        if not np.array_equal(ei, ai):
            miss = np.setdiff1d(ei, ai)[:5].tolist()
            extra = np.setdiff1d(ai, ei)[:5].tolist()
            dup = int(ai.size - np.unique(ai).size)
            raise CorpusMismatch(f"final corpus, {L} rows: doc_ids differ from the expected set ({ai.size} rows, expected "
                             f"{ei.size}; missing e.g. {miss}; unexpected e.g. {extra}; repeated {dup})")
        if a[1:4] != e[1:4]:
            raise CorpusMismatch(f"final corpus, {L} rows: content differs from the trusted rows (same doc_ids, but "
                                 "text or token counts changed)")
        res[L] = dict(rows=int(ai.size), train_tokens=int(a[4]), digest=f"{a[2]:016x}{a[3]:016x}")
    base_ids = np.sort(np.concatenate(exp["original"][0])) if exp.get("original") else np.zeros(0, np.int64)
    for L in ("wikipedia", "distill"):
        check(not np.intersect1d(base_ids, np.concatenate(exp[L][0]) if exp.get(L) else np.zeros(0, np.int64)).size,
              f"base and {L} rows overlap")
    both = np.intersect1d(np.concatenate(exp["wikipedia"][0]), np.concatenate(exp["distill"][0])).size \
        if exp.get("wikipedia") and exp.get("distill") else 0
    return dict(by_label=res, rows=sum(v["rows"] for v in res.values()),
                train_tokens=sum(v["train_tokens"] for v in res.values()), docs_under_both_prompts=int(both),
                method="exact sorted doc_ids per label + blake2b multiset digest of (label, doc_id, tokens, text)")
