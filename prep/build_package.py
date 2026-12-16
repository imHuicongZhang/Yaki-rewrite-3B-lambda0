#!/usr/bin/env python
"""PREPARATION ONLY (Skipjack). Assemble the rest of the wytro/3B-rewrite input package under --out.

Requires build_inventory.py to have completed all 1,024 parts.  Steps (each idempotent):
  selection   lambda0/selection/selection.parquet  (+ copies of the verified preflight arrays)
  to_rewrite  lambda0/to_rewrite/source/shard_<j>.parquet (10,000 rows, sorted doc_id) + tasks.parquet
  base        shared_base/part_<i>.parquet (byte copies of 05_final/<setting>/shared-base-10B) + manifest
  tokenizer   tokenizer/llama2/*  (the exact counting + training tokenizer)
  fixtures    lambda0/smoke/fixtures.parquet (originals + production reference outputs)
  reconcile   manifests/reconciliation.json
  sums        manifests/SHA256SUMS over every file
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_inventory import DS, EXP, L0, LLAMA2, PF, REUSE_PRIORITY, ROWS, TEXT, atomic_json, atomic_table, sha_file  # noqa: E402

POOL = DS / "04_filtered/_pool600"
SETTINGS_WITH_BASE = ("disagreement-aware", "quality-first", "diversity-oriented", "quality-base")


def load_inventory(out: Path) -> pa.Table:
    parts = sorted((out / "manifests/inventory").glob("part_*.parquet"))
    assert len(parts) == 1024, f"inventory incomplete: {len(parts)} parts"
    ts = []
    for k, p in enumerate(parts):
        t = pq.read_table(p, columns=["doc_id", "group", "reuse_setting", "p1_status", "distill_status",
                                      "p1_task", "distill_task", "orig_tokens_llama2", "p1_tokens_stripped_ref",
                                      "distill_tokens_stripped_ref"])
        ts.append(t.append_column("text_shard", pa.array(np.full(t.num_rows, k, np.int32))))
    return pa.concat_tables(ts)


def step_selection(out: Path, inv: pa.Table):
    dest = out / "lambda0/selection/selection.parquet"
    ids = np.load(L0 / "doc_ids.npy")
    assert np.array_equal(ids, inv.column("doc_id").to_numpy()), "inventory order != selection"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor/kys3b_c593e44/src"))
    from kys3b.disagreement import qv_from_columns

    ft = np.load(POOL / "ft.npy", mmap_mode="r")[ids].astype(np.float32)
    fw = np.load(POOL / "fw.npy", mmap_mode="r")[ids].astype(np.float32)
    mb = np.load(POOL / "mb.npy", mmap_mode="r")[ids].astype(np.float32)
    topic = np.load(POOL / "topic.npy", mmap_mode="r")[ids]
    tok = np.load(POOL / "tok.npy", mmap_mode="r")[ids].astype(np.int64)
    q, v = qv_from_columns(ft, fw, mb)
    u = np.load(L0 / "u.npy")
    tt = np.load(L0 / "train_tokens.npy")
    assert np.array_equal(u.astype(np.float32), q), "preflight u(λ=0) != q"
    assert np.array_equal(tt, tok), "train_tokens != pool600 tok (already tokens_llama2 + 1)"
    order = np.load(L0 / "selection_order.npy")
    rank = np.empty(ids.size, np.int64)
    rank[np.searchsorted(ids, order)] = np.arange(ids.size)
    vocab = json.loads((POOL / "pool600.json").read_text())["vocab"] if (POOL / "pool600.json").exists() else None
    tbl = pa.table({
        "doc_id": pa.array(ids, pa.int64()), "train_tokens": pa.array(tt.astype(np.int64)),
        "ft": pa.array(ft), "fw": pa.array(fw), "mb": pa.array(mb), "q": pa.array(q), "v": pa.array(v),
        "u_lambda0": pa.array(u.astype(np.float32)), "selection_rank": pa.array(rank),
        "topic": pa.array(topic.astype(np.int8)), "group": inv.column("group"),
        "reuse_setting": inv.column("reuse_setting"), "text_shard": inv.column("text_shard"),
    })
    atomic_table(tbl, dest)
    sd = out / "lambda0/selection"
    for f in ("doc_ids.npy", "selection_order.npy", "train_tokens.npy", "u.npy", "selection.json"):
        shutil.copyfile(L0 / f, sd / f)
    shutil.copyfile(PF / "selection/MANIFEST.json", sd / "SELECTION_MANIFEST.json")
    atomic_json(dict(vocab=vocab, columns={
        "ft/fw/mb": "v2 percentile scores of the ORIGINAL document (fastText, FineWeb-Edu, ModernBERT), float32",
        "q,v": "kys3b.disagreement.qv_from_columns (float32, ddof=0)",
        "u_lambda0": "q + 0*sqrt(v) = q; the λ=0 selection AND distill top-up key",
        "selection_rank": "0-based position in the λ=0 source-selection fill order",
        "group": "0=A shared with λ=0.5 (DA outputs), 1=B λ=0-only reused from QF/DIV, 2=C never rewritten",
        "text_shard": "λ=0 text/merged shard index (10,000 rows, sorted doc_id)"}), sd / "selection_columns.json")


def step_to_rewrite(out: Path, inv: pa.Table):
    parts = sorted((out / "work/to_rewrite_parts").glob("part_*.parquet"))
    t = pa.concat_tables([pq.read_table(p) for p in parts])
    ids = t.column("doc_id").to_numpy()
    assert np.all(np.diff(ids) > 0)
    g = inv.column("group").to_numpy()
    expect = inv.column("doc_id").to_numpy()[g == 2]
    assert np.array_equal(ids, expect), "to_rewrite != group C"
    ks = inv.column("text_shard").to_numpy()[g == 2]
    t = t.append_column("lambda0_shard", pa.array(ks.astype(np.int32)))
    sd = out / "lambda0/to_rewrite/source"
    n = (t.num_rows + ROWS - 1) // ROWS
    shards = []
    for j in range(n):
        sub = t.slice(j * ROWS, ROWS)
        atomic_table(sub, sd / f"shard_{j:05d}.parquet")
        shards.append(dict(shard=j, rows=sub.num_rows, doc_id_min=int(sub.column(0)[0].as_py()),
                           doc_id_max=int(sub.column(0)[-1].as_py()),
                           source_tokens_llama2=int(sub.column("tokens_llama2").to_numpy().astype(np.int64).sum())))
    tasks = pa.table({
        "doc_id": pa.array(np.concatenate([ids, ids])),
        "pass_name": pa.array(["p1"] * ids.size + ["distill"] * ids.size, pa.large_string()),
        "shard": pa.array(np.tile(np.arange(ids.size) // ROWS, 2).astype(np.int32)),
        "row": pa.array(np.tile(np.arange(ids.size) % ROWS, 2).astype(np.int32)),
    })
    atomic_table(tasks, out / "lambda0/to_rewrite/tasks.parquet")
    atomic_json(dict(docs=int(ids.size), pass_tasks=int(2 * ids.size), shards=n, rows_per_shard=ROWS,
                     work_units=2 * n, source_tokens_llama2=int(t.column("tokens_llama2").to_numpy().astype(np.int64).sum()),
                     source_train_tokens=int(t.column("tokens_llama2").to_numpy().astype(np.int64).sum() + ids.size),
                     passes=["p1", "distill"], shard_table=shards,
                     note="Every document here was never rewritten: BOTH passes are required for every row. "
                          "Partially complete records do not exist in the λ=0 selection (see reconciliation.json)."),
                out / "lambda0/to_rewrite/to_rewrite_manifest.json")


def step_base(out: Path):
    ref = DS / "05_final/disagreement-aware/shared-base-10B"
    names = sorted(p.name for p in ref.glob("part_*.parquet"))
    shas = {n: sha_file(ref / n) for n in names}
    for s in SETTINGS_WITH_BASE[1:]:
        d = DS / "05_final" / s / "shared-base-10B"
        if d.exists():
            assert sorted(p.name for p in d.glob("part_*.parquet")) == names
            for n in names:
                assert sha_file(d / n) == shas[n], f"{s}/{n} differs from the DA shared base"
    base_ids = np.load(DS / "01_selection/shared-base-10B/doc_ids.npy")
    sd = out / "shared_base"
    sd.mkdir(parents=True, exist_ok=True)
    parts, docs, toks, seen = {}, 0, 0, []
    for n in names:
        if not ((sd / n).exists() and sha_file(sd / n) == shas[n]):
            shutil.copyfile(ref / n, sd / (n + ".tmp"))
            os.replace(sd / (n + ".tmp"), sd / n)
        t = pq.read_table(sd / n, columns=["orig_doc_id", "tokens_llama2"])
        tk = int(t.column(1).to_numpy().astype(np.int64).sum()) + t.num_rows
        parts[n] = dict(sha256=shas[n], bytes=(sd / n).stat().st_size, rows=t.num_rows, train_tokens=tk)
        seen.append(t.column(0).to_numpy())
        docs += t.num_rows
        toks += tk
    allids = np.sort(np.concatenate(seen))
    assert np.array_equal(allids, np.sort(base_ids)), "base parts != 01_selection/shared-base-10B"
    l0 = np.load(L0 / "doc_ids.npy")
    assert np.intersect1d(allids, l0).size == 0, "base overlaps the λ=0 selection"
    atomic_json(dict(docs=docs, train_tokens=toks, parts=parts,
                     identical_in_settings=[s for s in SETTINGS_WITH_BASE if (DS / "05_final" / s / "shared-base-10B").exists()],
                     doc_ids_sha256=hashlib.sha256(np.sort(base_ids).astype(np.int64).tobytes()).hexdigest(),
                     overlap_with_lambda0_selection=0), sd / "shared_base_manifest.json")


def step_tokenizer(out: Path):
    d = out / "tokenizer/llama2"
    d.mkdir(parents=True, exist_ok=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "tokenizer_report.json"):
        shutil.copyfile(Path(LLAMA2) / f, d / f)
    (d / "NOTICE.md").write_text(
        "Llama-2 tokenizer files as obtained from the Hugging Face repository `unsloth/llama-2-7b` "
        "(see tokenizer_report.json). Used to count tokens and to tokenize the corpus exactly as the 3B/600M "
        "production pipeline did (tokenizer.json sha256 81bb383c...). The Llama 2 tokenizer is distributed "
        "under the Llama 2 Community License Agreement (https://ai.meta.com/llama/license/).\n")


def step_fixtures(out: Path, inv: pa.Table, n_per_bin=4, seed=20261215):
    """Smoke fixtures: group-A docs with production reference outputs for BOTH passes."""
    rng = np.random.default_rng(seed)
    g = inv.column("group").to_numpy()
    tok = inv.column("orig_tokens_llama2").to_numpy()
    s1 = inv.column("p1_status").to_numpy()
    s2 = inv.column("distill_status").to_numpy()
    pick = []
    for lo, hi in ((0, 300), (300, 800), (800, 1600), (1600, 4000), (4000, 12000)):
        cand = np.flatnonzero((g == 0) & (tok >= lo) & (tok < hi) & (s1 == 2) & (s2 == 2))
        pick += rng.choice(cand, n_per_bin, replace=False).tolist()
    for st_arr in (s1, s2):
        for want in (0, 1):
            cand = np.flatnonzero((g == 0) & (st_arr == want) & (tok < 60000))
            pick += rng.choice(cand, 1, replace=False).tolist()
    pick = sorted(set(pick))
    ids = inv.column("doc_id").to_numpy()[pick]
    ks = inv.column("text_shard").to_numpy()[pick]
    rows = []
    for d, k in zip(ids.tolist(), ks.tolist()):
        tt = pq.read_table(TEXT / f"shard_{k:05d}.parquet")
        i = int(np.searchsorted(tt.column("doc_id").to_numpy(), d))
        rec = dict(doc_id=d, text=tt.column("text")[i].as_py(), tokens_llama2=tt.column("tokens_llama2")[i].as_py())
        for p in ("p1", "distill"):
            r = pq.read_table(out / f"lambda0/reusable/{p}/part_{k:05d}.parquet")
            j = int(np.searchsorted(r.column("doc_id").to_numpy(), d))
            for c in ("rewritten", "rewritten_tokens", "status", "finish_reason", "input_tokens_qwen", "source_setting"):
                rec[f"ref_{p}_{c}"] = r.column(c)[j].as_py()
        rows.append(rec)
    tbl = pa.Table.from_pylist(rows)
    atomic_table(tbl, out / "lambda0/smoke/fixtures.parquet")
    src = tbl.select(["doc_id", "text", "tokens_llama2"])
    atomic_table(src, out / "lambda0/smoke/source/shard_00000.parquet")


def step_reconcile(out: Path, inv: pa.Table):
    g = inv.column("group").to_numpy()
    rs = np.array(inv.column("reuse_setting").to_pylist())
    tt = inv.column("orig_tokens_llama2").to_numpy().astype(np.int64) + 1
    res = dict(lambda0_docs=int(g.size), lambda0_train_tokens=int(tt.sum()), groups={}, by_pass={})
    names = {0: "A_shared_with_lambda05_reuse_DA", 1: "B_lambda0_only_reuse_QF_or_DIV", 2: "C_never_rewritten"}
    for gi, nm in names.items():
        m = g == gi
        r = dict(docs=int(m.sum()), source_train_tokens=int(tt[m].sum()))
        if gi == 1:
            r["reuse_quality_first"] = int((m & (rs == "quality-first")).sum())
            r["reuse_diversity_oriented"] = int((m & (rs == "diversity-oriented")).sum())
        if gi == 0:
            r["reuse_disagreement_aware"] = int((m & (rs == "disagreement-aware")).sum())
        res["groups"][nm] = r
    for p in ("p1", "distill"):
        st = inv.column(f"{p}_status").to_numpy()
        task = np.array(inv.column(f"{p}_task").to_pylist())
        sref = inv.column(f"{p}_tokens_stripped_ref").to_numpy().astype(np.int64)
        res["by_pass"][p] = dict(
            reuse_output_present=int((task == "reuse_ok").sum()),
            reuse_retainable_status2=int((st == 2).sum()),
            reuse_completed_excluded_status0_input_over_drop=int((st == 0).sum()),
            reuse_completed_excluded_status1_length_cap=int((st == 1).sum()),
            reuse_corrupt_or_incompatible=0,
            missing_generate=int((task == "generate").sum()),
            status2_stripped_train_tokens=int((sref[st == 2] + 1).sum()),
            total=int(st.size))
        b = res["by_pass"][p]
        assert b["reuse_output_present"] + b["missing_generate"] == b["total"]
        assert b["reuse_retainable_status2"] + b["reuse_completed_excluded_status0_input_over_drop"] + \
            b["reuse_completed_excluded_status1_length_cap"] == b["reuse_output_present"]
    res["partially_complete_docs"] = int(((np.array(inv.column("p1_task").to_pylist()) == "generate") !=
                                         (np.array(inv.column("distill_task").to_pylist()) == "generate")).sum())
    res["pass_tasks_to_generate"] = res["by_pass"]["p1"]["missing_generate"] + res["by_pass"]["distill"]["missing_generate"]
    res["reuse_rule"] = ("first of " + " > ".join(REUSE_PRIORITY) + " whose 01_selection contains the doc; both passes "
                         "from that setting's production 03_rewritten; never chosen by output content")
    res["status_policy"] = ("status 0 (templated input > drop) and status 1 (length cap) are completed attempts under the "
                            "production policy: never regenerated, never retained (production assemble keeps status 2 only)")
    done = sorted((out / "work/inventory_done").glob("part_*.json"))
    agg = dict(qwen_checked=0, qwen_bad=0, recount_bad=0, n_problems=0)
    for f in done:
        r = json.loads(f.read_text())
        for k in agg:
            agg[k] += r[k]
    res["validation"] = dict(parts=len(done), **agg, llama2_full_recount="every reused record",
                             original_text_byte_compare="every reused doc vs the source setting's 02_sources",
                             qwen_templated_length_recount="every doc with doc_id % 97 == 0, both passes")
    atomic_json(res, out / "manifests/reconciliation.json")
    return res


SUMS_EXCLUDE = ("work/", ".cache/", "manifests/SHA256SUMS", "README.md", "INPUTS_READY.json", ".gitattributes")


def step_sums(out: Path):
    """sha256 of every data file (the card, the ready marker and the preparer's work/ are excluded)."""
    from concurrent.futures import ThreadPoolExecutor

    files = [p for p in sorted(out.rglob("*")) if p.is_file()
             and not any(p.relative_to(out).as_posix().startswith(x) for x in SUMS_EXCLUDE) and ".tmp" not in p.name]
    with ThreadPoolExecutor(12) as ex:
        hs = list(ex.map(sha_file, files))
    lines = [f"{h}  {p.relative_to(out).as_posix()}" for h, p in zip(hs, files)]
    tmp = out / "manifests/SHA256SUMS.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(out / "manifests/SHA256SUMS")
    return len(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", default="selection,to_rewrite,base,tokenizer,fixtures,reconcile,sums")
    a = ap.parse_args()
    out = Path(a.out)
    steps = a.steps.split(",")
    inv = load_inventory(out) if set(steps) - {"base", "tokenizer", "sums"} else None
    for s in steps:
        print(f"== {s}", flush=True)
        r = {"selection": lambda: step_selection(out, inv), "to_rewrite": lambda: step_to_rewrite(out, inv),
             "base": lambda: step_base(out), "tokenizer": lambda: step_tokenizer(out),
             "fixtures": lambda: step_fixtures(out, inv), "reconcile": lambda: step_reconcile(out, inv),
             "sums": lambda: step_sums(out)}[s]()
        if r is not None:
            print(json.dumps(r, indent=1)[:3000], flush=True)


if __name__ == "__main__":
    main()
