"""The 600M scored pool for Stage 04 -- rebuilt exactly as the 600M selection built it, then PROVEN.

`kys3b.pool.load` reads the score columns out of the 100M pool shards; the 600M source files carry
text only.  The 600M selection (selection_v1_20261006/scripts/select_3b_on_600m.py, job 1052372)
built its `Pool` in memory from the read-only 600M score arrays and saved only doc_ids, so Stage 04
rebuilds that `Pool` with the same inputs and the same arithmetic:

  tok    = 6_merged_clean_flat/tokens_llama2.npy + 1                    (TRAIN length)
  topic  = 02_topic/file_*.npy remapped through validation/topic_code_map.json, sorted vocab
  ft, fw = 01_scores/{fasttext,fineweb}/file_*.npy        -> percentile(avg_rank/N, pool population)
  mb     = scores/modernbert_original_head_600m.npy (head A) -> percentile(avg_rank/N, pool population)
  pool population = 600M minus (tail rows absent from the published 100M  U  is_50k_contam)

Every input path and the rank formula come from the committed 01_selection manifest.  Before the
arrays may be used, `build_and_verify` RE-RUNS the selection with the committed kys3b selection
primitives and requires every block digest (shared base, QF, DIV, DA), every train-token total and
the recorded DA cutoffs to equal the selection manifests.  Only then are the arrays cached under
04_filtered/_pool600/ with sha256s; `load_cached` refuses anything unverified or altered.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import manifest
from .io import atomic_save_npy, atomic_write_json, check, log
from .pool import Pool

CACHE = "_pool600"
ARRAYS = ("tok", "ft", "fw", "mb", "topic")


def percentile(raw, pop_mask, formula):
    """Verbatim from select_3b_on_600m.py (the 600M selection)."""
    x = raw[pop_mask]
    s = np.sort(x, kind="stable")
    N = s.size
    if formula == "max_rank/N":
        r = np.searchsorted(s, x, side="right") / N
    elif formula == "avg_rank/N":
        r = (np.searchsorted(s, x, side="left") + 1 + np.searchsorted(s, x, side="right")) / 2.0 / N
    else:
        raise ValueError(formula)
    out = np.zeros(raw.size, np.float32)
    out[pop_mask] = r.astype(np.float32)
    return out


def _inputs(cfg) -> dict:
    sel = manifest.read(cfg.stage("selection"), "01_selection")
    sc = sel["scoring"]
    check(sc["ranks"] == "recomputed" and sc["rank_formula"] == "avg_rank/N",
          f"unexpected selection scoring {sc}")
    check("modernbert_original_head_600m.npy" in str(sc["modernbert_raw"]),
          f"selection did not use the original ModernBERT head: {sc['modernbert_raw']}")
    vdir = Path(cfg.paths["pool_layout"]["selection_validation_dir"])
    check((vdir / "validation.json").exists(), f"missing 600M validation dir {vdir}")
    return dict(selection=sel, vdir=vdir, mb_raw=Path(sc["modernbert_raw"]),
                rank_formula=sc["rank_formula"], p6=cfg.root("pool"))


def build(cfg) -> tuple[Pool, np.ndarray, dict]:
    """(pool, population mask, info) -- the selection's in-memory Pool, rebuilt."""
    import pyarrow.parquet as pq

    inp = _inputs(cfg)
    p6, vdir = inp["p6"], inp["vdir"]
    V = json.loads((vdir / "validation.json").read_text())
    check(not V["A_600m_full_column"]["errors"], "600M validation reported errors")
    check(V["A_600m_full_column"]["topic_code_label_one_to_one"], "topic code map not one-to-one")
    MAN = pq.read_table(p6 / "00_manifest" / "shard_manifest.parquet").to_pandas()
    n = int(MAN.num_rows.sum())
    code_map = {int(k): v for k, v in json.loads((vdir / "topic_code_map.json").read_text()).items()}
    vocab = sorted(code_map.values())
    check(len(vocab) == int(cfg.pool["topic_n"]), "topic count")
    remap = np.zeros(max(code_map) + 1, np.int8)
    for c, lab in code_map.items():
        remap[c] = vocab.index(lab)
    log("pool600: topics")
    topic = remap[np.concatenate([np.load(p6 / "02_topic" / f"file_{i:05d}.npy") for i in range(len(MAN))])]
    log("pool600: tokens")
    tok = np.load(cfg.paths["pool_layout"]["tokens_flat"]).astype(np.int64) + 1

    excluded = np.zeros(n, bool)
    excluded[np.load(vdir / "tail_unmapped_600m_doc_ids.npy")] = True
    c50 = np.concatenate([np.load(p6 / "03_contam" / f"file_{i:05d}.npz")["is_50k_contam"]
                          for i in range(len(MAN))])
    excluded |= c50
    pop = ~excluded
    check(int(pop.sum()) == int(inp["selection"]["pool_docs"]),
          f"pool population {int(pop.sum())} != selection pool_docs {inp['selection']['pool_docs']}")

    rk = {}
    for k, d in (("ft", "fasttext"), ("fw", "fineweb"), ("mb", "modernbert")):
        log(f"pool600: percentile {k}")
        if k == "mb":
            raw = np.load(inp["mb_raw"])
            check(not np.isnan(raw[pop]).any(), "NaN ModernBERT score inside the pool population")
        else:
            raw = np.concatenate([np.load(p6 / "01_scores" / d / f"file_{i:05d}.npy") for i in range(len(MAN))])
        rk[k] = percentile(raw, pop, inp["rank_formula"])
        del raw
    pool = Pool(n=n, tok=tok, ft=rk["ft"], fw=rk["fw"], mb=rk["mb"], topic=topic, vocab=vocab)
    info = dict(n=n, pool_docs=int(pop.sum()), excluded=int(excluded.sum()),
                rank_formula=inp["rank_formula"], modernbert_raw=str(inp["mb_raw"]),
                validation_dir=str(vdir), pool_root=str(p6))
    return pool, pop, info


def reproduce_selection(cfg, pool: Pool, pop: np.ndarray) -> dict:
    """Re-run the 600M selection (same primitives, same order as select_3b_on_600m.py) and compare."""
    from .disagreement import select_disagreement
    from .select import CHILD_TIE, _select_diversity, fill_to_strict, order_desc, rng_children

    sel_dir = cfg.stage("selection")
    n, tok = pool.n, pool.tok
    q, v = pool.qv()
    tie = rng_children(cfg.seed)[CHILD_TIE].permutation(n).astype(np.int64)
    val = np.load(sel_dir / "val" / "val_doc_ids.npy").astype(np.int64)
    alive = pop.copy()
    alive[val] = False
    alive_idx = np.flatnonzero(alive)
    avail_order = order_desc(alive_idx, pool.ft, tie)
    base_idx, base_tok, _ = fill_to_strict(avail_order, tok, cfg.budget("shared_base"), "shared base")
    base_mask = np.zeros(n, bool)
    base_mask[base_idx] = True
    residual_idx = np.flatnonzero(alive & ~base_mask)
    residual_tok = int(tok[residual_idx].sum())
    qf_idx, qf_tok, _ = fill_to_strict(avail_order[base_idx.size:], tok, cfg.Bs, "quality-first")
    del avail_order
    div = _select_diversity(pool, cfg, residual_idx, residual_tok, q, tie, tok)
    da = select_disagreement(pool, cfg, residual_idx, q, v, tie, tok)

    got = {"shared-base-10B": (base_idx, base_tok), "quality-first": (qf_idx, qf_tok),
           "diversity-oriented": (div.idx, div.tokens), "disagreement-aware": (da.idx, da.tokens)}
    out = {}
    for b, (idx, t) in got.items():
        m = manifest.read(sel_dir / b, "01_selection")
        dig = manifest.sha256_ids(idx)
        ok = dig == m["doc_ids_sha256"] and int(t) == int(m["train_tokens"]) and idx.size == int(m["docs"])
        out[b] = dict(docs=int(idx.size), train_tokens=int(t), sha256=dig,
                      expected_sha256=m["doc_ids_sha256"], match=bool(ok))
        check(ok, f"pool600: re-run selection of {b} does not reproduce the committed selection "
                  f"({idx.size} docs {t} tok {dig} vs {m['docs']} / {m['train_tokens']} / {m['doc_ids_sha256']})")
    m = manifest.read(sel_dir / "disagreement-aware", "01_selection")
    for k in ("tau_q", "tau_v", "u_at_cutoff"):
        check(float(da.extra[k]) == float(m[k]), f"pool600: DA {k} {da.extra[k]} != selection {m[k]}")
        out["disagreement-aware"][k] = float(da.extra[k])
    out["residual"] = dict(docs=int(residual_idx.size), train_tokens=residual_tok)
    return out


def build_and_verify(cfg) -> dict:
    t0 = time.time()
    pool, pop, info = build(cfg)
    rep = reproduce_selection(cfg, pool, pop)
    log("pool600: the rebuilt pool reproduces all four committed selection blocks exactly")
    d = cfg.stage("filtered") / CACHE
    d.mkdir(parents=True, exist_ok=True)
    files = {}
    for k in ARRAYS:
        p = d / f"{k}.npy"
        atomic_save_npy(getattr(pool, k), p)
        files[k] = dict(file=p.name, sha256=manifest.sha256_file(p), dtype=str(getattr(pool, k).dtype))
    payload = dict(verified=True, info=info, vocab=pool.vocab, files=files,
                   reproduction=rep, runtime_s=round(time.time() - t0, 1))
    atomic_write_json(payload, d / "pool600.json")
    manifest.write(d, "04_pool600", payload)
    return payload


def load_cached(cfg) -> Pool:
    d = cfg.stage("filtered") / CACHE
    p = d / "pool600.json"
    check(p.exists(), f"{p} missing -- run 04_postprocess.py --step pool600 first")
    m = json.loads(p.read_text())
    check(m.get("verified") is True and all(r.get("match", True) for r in m["reproduction"].values()),
          "pool600 cache is not verified against the selection")
    arr = {}
    for k in ARRAYS:
        f = d / m["files"][k]["file"]
        check(manifest.sha256_file(f) == m["files"][k]["sha256"], f"pool600 cache {f} altered")
        arr[k] = np.load(f)
    log(f"pool600: loaded verified cache ({arr['tok'].size:,} docs)")
    return Pool(n=int(arr["tok"].size), vocab=list(m["vocab"]), **arr)
