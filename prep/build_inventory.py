#!/usr/bin/env python
"""PREPARATION ONLY (Skipjack). Build the λ=0 (doc_id, pass) inventory and the portable input package.

Not part of Yaki's runtime: this script reads Skipjack paths. It never writes outside --out.

For each of the 1,024 λ=0 text shards (sorted doc_id, 10,000 rows; lambda0_preflight/text_shards):
  * reuse source per document = FIRST setting in REUSE_PRIORITY whose 01_selection contains it
    (disagreement-aware > quality-first > diversity-oriented).  Both passes come from that one
    setting.  This is a provenance rule; output text/length/status never influence it.
  * the λ=0 original text must be byte-identical to that setting's 02_sources text (the exact
    input the production worker consumed), else the record is INCOMPATIBLE.
  * each pass record (03_rewritten/<setting>/<pass>, production path only; _pilot/_smoke ignored)
    is checked: doc_id/row alignment, status in {0,1,2}, status<->finish_reason<->empty text,
    status 0 <=> input_tokens_qwen > drop threshold, FULL llama-2 recount == rewritten_tokens, and
    the production-stripped token count (04_filtered/<setting>/stripped) is carried as a reference.
  * every QWEN_SAMPLE_EVERY-th document: the templated Qwen input length is recomputed from the
    vendored prompt bytes + local Qwen chat template and must equal input_tokens_qwen.
Outputs (under --out, atomically per file):
  lambda0/reusable/{p1,distill}/part_<k>.parquet   raw production outputs for reused docs in shard k
  manifests/inventory/part_<k>.parquet              one row per (doc_id): group, source, both passes
  work/to_rewrite_parts/part_<k>.parquet            original text of never-rewritten docs (repacked later)
  work/inventory_done/part_<k>.json                 per-shard completion record (sha256 of outputs)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "vendor/kys3b_c593e44/src"))

EXP = Path("/weka/projects/bvandur1/zhuicon1/rewrite-3b-600m")
PF = EXP / "lambda0_preflight"
DS = EXP / "dataset"
L0 = PF / "selection/lambda0"
TEXT = PF / "text_shards"
QWEN = "/weka/scratch/jhu/bvandur1/zhuicon1/models/Qwen2.5-7B-Instruct"
LLAMA2 = "/weka/scratch/jhu/bvandur1/zhuicon1/tokenizers/llama2-unsloth-tokenizer"
REUSE_PRIORITY = ("disagreement-aware", "quality-first", "diversity-oriented")
PASSES = ("p1", "distill")
DROP = {"p1": 30720, "distill": 28672}
ROWS = 10_000
QWEN_SAMPLE_EVERY = 97
GROUP = {"A": 0, "B": 1, "C": 2}  # A shared with λ=0.5 (DA), B λ=0-only reused from QF/DIV, C never rewritten

REUSABLE_SCHEMA = pa.schema([
    ("doc_id", pa.int64()),
    ("rewritten", pa.large_string()),          # RAW production text (not stripped)
    ("rewritten_tokens", pa.int32()),          # production llama-2 count of the raw text (recount-verified)
    ("status", pa.int8()),
    ("finish_reason", pa.large_string()),
    ("input_tokens_qwen", pa.int32()),
    ("stripped_tokens_ref", pa.int32()),       # production 04_filtered/stripped count (reference for Yaki's strip)
    ("source_setting", pa.large_string()),
    ("source_shard", pa.int32()),
    ("source_row", pa.int32()),
])

INV_SCHEMA = pa.schema([
    ("doc_id", pa.int64()),
    ("group", pa.int8()),
    ("reuse_setting", pa.large_string()),      # '' for group C
    ("source_shard", pa.int32()),
    ("source_row", pa.int32()),
    ("orig_text_sha256", pa.binary(32)),
    ("orig_tokens_llama2", pa.int32()),
    ("p1_task", pa.large_string()),            # reuse_ok | generate
    ("p1_status", pa.int8()),                  # -1 when generate
    ("p1_tokens_raw", pa.int32()),
    ("p1_tokens_stripped_ref", pa.int32()),
    ("distill_task", pa.large_string()),
    ("distill_status", pa.int8()),
    ("distill_tokens_raw", pa.int32()),
    ("distill_tokens_stripped_ref", pa.int32()),
])

_G: dict = {}


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def atomic_table(t: pa.Table, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".tmp.{os.getpid()}")
    pq.write_table(t, tmp, compression="zstd")
    os.replace(tmp, dest)


def atomic_json(obj, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, dest)


def _init():
    from transformers import AutoTokenizer

    from kys3b.prompts import build_content, check_md5, load_text
    from kys3b.tokens import load_llama2

    check_md5()
    _G["sel"] = {s: np.load(DS / "01_selection" / s / "doc_ids.npy", mmap_mode="r") for s in REUSE_PRIORITY}
    _G["ltok"] = load_llama2(LLAMA2, 32000)
    _G["qtok"] = AutoTokenizer.from_pretrained(QWEN, use_fast=True)
    _G["tmpl"] = {"p1": load_text("p1_wiki"), "distill": load_text("p2_distill")}
    _G["build"] = build_content


def _qwen_len(text: str, pass_name: str) -> int:
    content = _G["build"]("grounded", text, _G["tmpl"][pass_name], None, None)
    final = _G["qtok"].apply_chat_template([{"role": "user", "content": content}],
                                          add_generation_prompt=True, tokenize=False)
    return len(_G["qtok"](final, add_special_tokens=False).input_ids)


def process(args):
    k, out = args
    out = Path(out)
    done = out / "work/inventory_done" / f"part_{k:05d}.json"
    if done.exists():
        rec = json.loads(done.read_text())
        if all(Path(out / p).exists() and sha_file(out / p) == h for p, h in rec["files"].items()):
            return rec
    from kys3b.tokens import count_batch

    t = pq.read_table(TEXT / f"shard_{k:05d}.parquet", use_threads=False)
    ids = t.column("doc_id").to_numpy()
    texts = t.column("text").to_pylist()
    otok = t.column("tokens_llama2").to_numpy().astype(np.int32)
    n = ids.size
    src_set = np.full(n, -1, np.int8)
    pos = np.full(n, -1, np.int64)
    for si, s in enumerate(REUSE_PRIORITY):
        sel = _G["sel"][s]
        p = np.searchsorted(sel, ids)
        hit = (p < sel.size) & (np.asarray(sel[np.minimum(p, sel.size - 1)]) == ids) & (src_set < 0)
        src_set[hit] = si
        pos[hit] = p[hit]
    group = np.where(src_set == 0, 0, np.where(src_set > 0, 1, 2)).astype(np.int8)
    sha = [hashlib.sha256((x or "").encode("utf-8")).digest() for x in texts]

    problems = []
    inv = {c: [] for c in ("p1_task", "distill_task")}
    st = {p: np.full(n, -1, np.int8) for p in PASSES}
    raw_tok = {p: np.zeros(n, np.int32) for p in PASSES}
    strip_tok = {p: np.zeros(n, np.int32) for p in PASSES}
    reus = {p: {f.name: [] for f in REUSABLE_SCHEMA} for p in PASSES}
    qwen_checked = qwen_bad = recount_bad = 0
    stats = {p: dict(s0=0, s1=0, s2=0) for p in PASSES}

    reused_idx = np.flatnonzero(src_set >= 0)
    # group by (setting, source shard)
    keys = sorted({(int(src_set[i]), int(pos[i] // ROWS)) for i in reused_idx})
    for si, sh in keys:
        s = REUSE_PRIORITY[si]
        members = [i for i in reused_idx if src_set[i] == si and pos[i] // ROWS == sh]
        rows = np.array([pos[i] % ROWS for i in members])
        src = pq.read_table(DS / "02_sources" / s / f"shard_{sh:05d}.parquet", use_threads=False)
        sid = src.column("doc_id").to_numpy()
        stext = src.column("text").to_pylist()
        expect = np.asarray(_G["sel"][s][sh * ROWS: sh * ROWS + sid.size])
        if not np.array_equal(sid, expect):
            problems.append(f"{s}/02_sources/{sh}: doc_id order != selection")
        for i, r in zip(members, rows):
            if sid[r] != ids[i] or stext[r] != texts[i]:
                problems.append(f"doc {ids[i]}: λ0 text != {s}/02_sources/{sh}[{r}] (INCOMPATIBLE)")
        for pn in PASSES:
            rt = pq.read_table(DS / "03_rewritten" / s / pn / f"shard_{sh:05d}.parquet", use_threads=False)
            stt = pq.read_table(DS / "04_filtered" / s / "stripped" / pn / f"shard_{sh:05d}.parquet",
                                columns=["doc_id", "rewritten_tokens", "status"], use_threads=False)
            if rt.num_rows != sid.size or not np.array_equal(rt.column("doc_id").to_numpy(), sid):
                problems.append(f"{s}/{pn}/{sh}: rows/doc_ids != 02_sources")
                continue
            if not np.array_equal(stt.column("doc_id").to_numpy(), sid) or not np.array_equal(
                    stt.column("status").to_numpy(), rt.column("status").to_numpy()):
                problems.append(f"{s}/{pn}/{sh}: stripped shard misaligned")
            sub = rt.take(pa.array(rows))
            rtext = sub.column("rewritten").to_pylist()
            rtok = sub.column("rewritten_tokens").to_numpy().astype(np.int32)
            rst = sub.column("status").to_numpy().astype(np.int8)
            rfin = sub.column("finish_reason").to_pylist()
            rin = sub.column("input_tokens_qwen").to_numpy().astype(np.int32)
            stok = stt.column("rewritten_tokens").to_numpy()[rows].astype(np.int32)
            rec = count_batch(_G["ltok"], rtext)
            for j, i in enumerate(members):
                bad = []
                if rst[j] not in (0, 1, 2):
                    bad.append(f"status {rst[j]}")
                elif rst[j] == 0 and not (rfin[j] == "" and rtext[j] == "" and rtok[j] == 0 and rin[j] > DROP[pn]):
                    bad.append("status0 inconsistent")
                elif rst[j] == 1 and not (rfin[j] == "length" and rin[j] <= DROP[pn]):
                    bad.append("status1 inconsistent")
                elif rst[j] == 2 and not (rfin[j] == "stop" and rin[j] <= DROP[pn]):
                    bad.append("status2 inconsistent")
                if rec[j] != rtok[j]:
                    bad.append(f"llama2 recount {rec[j]} != {rtok[j]}")
                    recount_bad += 1
                if rst[j] != 2 and stok[j] != rtok[j]:
                    bad.append("non-s2 stripped count changed")
                if int(ids[i]) % QWEN_SAMPLE_EVERY == 0:
                    qwen_checked += 1
                    q = _qwen_len(texts[i], pn)
                    if q != rin[j]:
                        qwen_bad += 1
                        bad.append(f"qwen input len {q} != {rin[j]}")
                if bad:
                    problems.append(f"doc {ids[i]} {pn}: " + "; ".join(bad))
                st[pn][i] = rst[j]
                raw_tok[pn][i] = rtok[j]
                strip_tok[pn][i] = stok[j]
                stats[pn][f"s{int(rst[j])}"] += 1 if rst[j] in (0, 1, 2) else 0
                R = reus[pn]
                R["doc_id"].append(int(ids[i])); R["rewritten"].append(rtext[j]); R["rewritten_tokens"].append(int(rtok[j]))
                R["status"].append(int(rst[j])); R["finish_reason"].append(rfin[j]); R["input_tokens_qwen"].append(int(rin[j]))
                R["stripped_tokens_ref"].append(int(stok[j])); R["source_setting"].append(s)
                R["source_shard"].append(int(sh)); R["source_row"].append(int(pos[i] % ROWS))

    files = {}
    for pn in PASSES:
        R = reus[pn]
        order = np.argsort(np.array(R["doc_id"], np.int64), kind="stable")
        tbl = pa.table({f.name: pa.array([R[f.name][o] for o in order], type=f.type) for f in REUSABLE_SCHEMA},
                       schema=REUSABLE_SCHEMA)
        rel = f"lambda0/reusable/{pn}/part_{k:05d}.parquet"
        atomic_table(tbl, out / rel)
        files[rel] = sha_file(out / rel)
    ci = np.flatnonzero(group == 2)
    rel = f"work/to_rewrite_parts/part_{k:05d}.parquet"
    atomic_table(pa.table({"doc_id": pa.array(ids[ci], pa.int64()),
                           "text": pa.array([texts[i] for i in ci], pa.large_string()),
                           "tokens_llama2": pa.array(otok[ci], pa.int32())}), out / rel)
    files[rel] = sha_file(out / rel)
    task = {pn: np.where(src_set >= 0, "reuse_ok", "generate") for pn in PASSES}
    inv_t = pa.table({
        "doc_id": pa.array(ids, pa.int64()), "group": pa.array(group, pa.int8()),
        "reuse_setting": pa.array([REUSE_PRIORITY[x] if x >= 0 else "" for x in src_set], pa.large_string()),
        "source_shard": pa.array(np.where(pos >= 0, pos // ROWS, -1).astype(np.int32)),
        "source_row": pa.array(np.where(pos >= 0, pos % ROWS, -1).astype(np.int32)),
        "orig_text_sha256": pa.array(sha, pa.binary(32)),
        "orig_tokens_llama2": pa.array(otok, pa.int32()),
        "p1_task": pa.array(task["p1"].tolist(), pa.large_string()), "p1_status": pa.array(st["p1"]),
        "p1_tokens_raw": pa.array(raw_tok["p1"]), "p1_tokens_stripped_ref": pa.array(strip_tok["p1"]),
        "distill_task": pa.array(task["distill"].tolist(), pa.large_string()), "distill_status": pa.array(st["distill"]),
        "distill_tokens_raw": pa.array(raw_tok["distill"]), "distill_tokens_stripped_ref": pa.array(strip_tok["distill"]),
    }, schema=INV_SCHEMA)
    rel = f"manifests/inventory/part_{k:05d}.parquet"
    atomic_table(inv_t, out / rel)
    files[rel] = sha_file(out / rel)
    rec = dict(part=k, rows=int(n), groups=np.bincount(group, minlength=3).tolist(), stats=stats,
               qwen_checked=qwen_checked, qwen_bad=qwen_bad, recount_bad=recount_bad,
               problems=problems[:200], n_problems=len(problems), files=files)
    atomic_json(rec, done)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--parts", type=str, default=None, help="e.g. 0-9 for a trial")
    a = ap.parse_args()
    n_parts = json.loads((TEXT / "_shards.json").read_text())["n_shards"]
    parts = range(n_parts)
    if a.parts:
        lo, hi = map(int, a.parts.split("-"))
        parts = range(lo, hi + 1)
    t0 = time.time()
    agg = dict(rows=0, groups=[0, 0, 0], qwen_checked=0, qwen_bad=0, recount_bad=0, n_problems=0,
               stats={p: dict(s0=0, s1=0, s2=0) for p in PASSES})
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        for i, r in enumerate(ex.map(process, [(k, a.out) for k in parts])):
            agg["rows"] += r["rows"]
            agg["groups"] = [x + y for x, y in zip(agg["groups"], r["groups"])]
            for key in ("qwen_checked", "qwen_bad", "recount_bad", "n_problems"):
                agg[key] += r[key]
            for p in PASSES:
                for s in ("s0", "s1", "s2"):
                    agg["stats"][p][s] += r["stats"][p][s]
            if r["n_problems"]:
                print(f"part {r['part']}: {r['n_problems']} problems, e.g. {r['problems'][:3]}", flush=True)
            if i % 32 == 0:
                print(f"[{time.time()-t0:.0f}s] {i+1} parts done; {json.dumps(agg)}", flush=True)
    print("FINAL", json.dumps(agg), flush=True)


if __name__ == "__main__":
    main()
