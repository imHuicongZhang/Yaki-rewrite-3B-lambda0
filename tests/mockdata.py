"""Build a tiny, self-consistent input tree with the SAME layout as wytro/3B-rewrite, for CPU tests.

Real tokenizers are required (counts and prompt gates are real):
  L0_TEST_QWEN_DIR    directory with the Qwen2.5-7B-Instruct tokenizer files (tokenizer.json, tokenizer_config.json, vocab.json, merges.txt)
  L0_TEST_LLAMA2_DIR  directory with the llama-2 tokenizer files (tokenizer.json, tokenizer_config.json)
After `./setup.sh` both exist under <WORK_ROOT>/models/Qwen2.5-7B-Instruct and <WORK_ROOT>/inputs/tokenizer/llama2.
Texts are synthetic; outputs of "reused" docs are synthetic; NOTHING here says anything about the model.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "vendor/kys3b_c593e44/src"))

WORDS = ("alpha beta gamma delta epsilon river mountain library theorem protein market harbor engine "
         "garden history signal network climate archive lantern orbit coral meadow velvet quartz").split()


def tok_dirs():
    q, l = os.environ.get("L0_TEST_QWEN_DIR"), os.environ.get("L0_TEST_LLAMA2_DIR")
    if not (q and l and Path(q, "tokenizer.json").exists() and Path(l, "tokenizer.json").exists()):
        return None
    return Path(q), Path(l)


def _text(rng, n):
    return " ".join(rng.choice(WORDS, n).tolist()) + "."


def build(work: Path, K=3, per=20, rows_per_gen_shard=8, seed=7) -> dict:
    from kys3b.post.strip import rule_for
    from kys3b.tokens import count_batch, load_llama2

    qdir, ldir = tok_dirs()
    rng = np.random.default_rng(seed)
    work = Path(work)
    inp = work / "inputs"
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        (work / "models/Qwen2.5-7B-Instruct").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(qdir / f, work / "models/Qwen2.5-7B-Instruct" / f)
    (inp / "tokenizer/llama2").mkdir(parents=True, exist_ok=True)
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(ldir / f, inp / "tokenizer/llama2" / f)
    ltok = load_llama2(str(inp / "tokenizer/llama2"), 32000)
    n = K * per
    ids = np.arange(n, dtype=np.int64) * 7 + 1000
    texts = [_text(rng, int(x)) for x in rng.integers(20, 400, n)]
    texts[5] = _text(rng, 40000)                       # templated input > drop threshold -> status 0 when generated
    group = np.array([2 if i % 3 == 0 else (0 if i % 3 == 1 else 1) for i in range(n)], np.int8)
    group[5] = 2
    ft = rng.uniform(0.5, 1, n).astype(np.float32)
    fw = rng.uniform(0.5, 1, n).astype(np.float32)
    mb = rng.uniform(0.5, 1, n).astype(np.float32)
    for i in range(10, 22, 3):                         # deliberate exact q ties across several docs
        ft[i], fw[i], mb[i] = ft[10], fw[10], mb[10]
    from kys3b.disagreement import qv_from_columns

    q, v = qv_from_columns(ft, fw, mb)
    otok = np.array(count_batch(ltok, texts), np.int32)
    shard = np.arange(n) // per
    sel = pa.table({"doc_id": ids, "train_tokens": otok.astype(np.int64) + 1, "ft": ft, "fw": fw, "mb": mb, "q": q,
                    "v": v, "u_lambda0": q, "selection_rank": np.argsort(np.argsort(-q, kind="stable")),
                    "topic": np.zeros(n, np.int8), "group": group,
                    "reuse_setting": ["" if g == 2 else ("disagreement-aware" if g == 0 else "quality-first") for g in group],
                    "text_shard": shard.astype(np.int32)})
    (inp / "lambda0/selection").mkdir(parents=True, exist_ok=True)
    pq.write_table(sel, inp / "lambda0/selection/selection.parquet")
    # reused production-like records
    for k in range(K):
        rows = [i for i in range(k * per, (k + 1) * per)]
        inv = {c: [] for c in ("doc_id", "group", "p1_task", "distill_task")}
        for i in rows:
            inv["doc_id"].append(int(ids[i]))
            inv["group"].append(int(group[i]))
            t = "generate" if group[i] == 2 else "reuse_ok"
            inv["p1_task"].append(t)
            inv["distill_task"].append(t)
        (inp / "manifests/inventory").mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(inv), inp / f"manifests/inventory/part_{k:05d}.parquet")
        for p in ("p1", "distill"):
            R = {c: [] for c in ("doc_id", "rewritten", "rewritten_tokens", "status", "finish_reason",
                                 "input_tokens_qwen", "stripped_tokens_ref", "source_setting", "source_shard", "source_row")}
            for i in rows:
                if group[i] == 2:
                    continue
                st = 2 if i % 11 else (1 if p == "p1" else 0)
                body = " ".join(texts[i].split()[: max(3, len(texts[i].split()) // 2)])
                if st == 0:
                    out, fr = "", ""
                elif p == "p1":
                    out, fr = ("Here is a paraphrased version:\n\n" + body), ("stop" if st == 2 else "length")
                else:
                    out, fr = (("Here is a condensed version:\n\n" if i % 2 else "") + body), ("stop" if st == 2 else "length")
                rt = count_batch(ltok, [out])[0]
                s_out, _ = rule_for("disagreement-aware", p)(out) if st == 2 else (out, False)
                sref = count_batch(ltok, [s_out])[0] if st == 2 else rt
                for c, val in (("doc_id", int(ids[i])), ("rewritten", out), ("rewritten_tokens", rt), ("status", st),
                               ("finish_reason", fr), ("input_tokens_qwen", 30721 if st == 0 else 200),
                               ("stripped_tokens_ref", sref), ("source_setting", sel.column("reuse_setting")[i].as_py()),
                               ("source_shard", 0), ("source_row", i)):
                    R[c].append(val)
            (inp / f"lambda0/reusable/{p}").mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({
                "doc_id": pa.array(R["doc_id"], pa.int64()), "rewritten": pa.array(R["rewritten"], pa.large_string()),
                "rewritten_tokens": pa.array(R["rewritten_tokens"], pa.int32()), "status": pa.array(R["status"], pa.int8()),
                "finish_reason": pa.array(R["finish_reason"], pa.large_string()),
                "input_tokens_qwen": pa.array(R["input_tokens_qwen"], pa.int32()),
                "stripped_tokens_ref": pa.array(R["stripped_tokens_ref"], pa.int32()),
                "source_setting": pa.array(R["source_setting"], pa.large_string()),
                "source_shard": pa.array(R["source_shard"], pa.int32()), "source_row": pa.array(R["source_row"], pa.int32())}),
                inp / f"lambda0/reusable/{p}/part_{k:05d}.parquet")
    # to_rewrite (group C), small generation shards
    c = np.flatnonzero(group == 2)
    sd = inp / "lambda0/to_rewrite/source"
    sd.mkdir(parents=True, exist_ok=True)
    for j in range(0, c.size, rows_per_gen_shard):
        cc = c[j: j + rows_per_gen_shard]
        pq.write_table(pa.table({"doc_id": pa.array(ids[cc]), "text": pa.array([texts[i] for i in cc], pa.large_string()),
                                 "tokens_llama2": pa.array(otok[cc]), "lambda0_shard": pa.array(shard[cc].astype(np.int32))}),
                       sd / f"shard_{j // rows_per_gen_shard:05d}.parquet")
    # shared base (disjoint doc_ids)
    bd = inp / "shared_base"
    bd.mkdir(parents=True, exist_ok=True)
    from kys3b.post.mix import base_table

    parts, docs, tt = {}, 0, 0
    for b in range(2):
        bids = np.arange(15, dtype=np.int64) + 10 * b * 15
        btx = [_text(rng, 30) for _ in bids]
        btk = count_batch(ltok, btx)
        name = f"part_{b:05d}.parquet"
        pq.write_table(base_table(bids, btx, btk), bd / name)
        from l0yaki.config import sha256_file

        parts[name] = dict(sha256=sha256_file(bd / name), bytes=(bd / name).stat().st_size, rows=15,
                           train_tokens=int(sum(btk) + 15))
        docs += 15
        tt += int(sum(btk) + 15)
    (bd / "shared_base_manifest.json").write_text(json.dumps(dict(docs=docs, train_tokens=tt, parts=parts)))
    # budget: all status-2 p1 (reused + mock-generated, ~1.8x the reused) + part of the distill
    p1_tok = sum(int(x) + 1 for k in range(K) for x, s in zip(
        *[pq.read_table(inp / f"lambda0/reusable/p1/part_{k:05d}.parquet").column(cn).to_pylist()
          for cn in ("stripped_tokens_ref", "status")]) if s == 2)
    (work / "MOCK_CONFIG.json").write_text(json.dumps(dict(mock_target=int(p1_tok * 2.6), cpu_workers=2)))
    return dict(n=n, ids=ids, group=group, q=q, K=K)
