"""REFERENCE test (preparer site only; skipped elsewhere): the retention path used by l0yaki.post.retain
reproduces the PRODUCTION disagreement-aware (λ=0.5) retention bit-for-bit, and λ enters only explicitly.

Uses the production stripped shards (04_filtered/disagreement-aware/stripped) and the verified 600M
score arrays; compares retained doc_ids (per pass, in row order) with the production manifests.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "vendor/kys3b_c593e44/src"))
EXP = Path(os.environ.get("L0_REFERENCE_EXP", "/weka/projects/bvandur1/zhuicon1/rewrite-3b-600m"))
DA = EXP / "dataset/04_filtered/disagreement-aware"
pytestmark = pytest.mark.skipif(not DA.exists(), reason="production reference data not available here")


def _run(lam):
    from kys3b.manifest import sha256_ids
    from kys3b.post.assemble import assemble_flat, sort_key_values
    from kys3b.post.collect import collect_pass

    pool = EXP / "dataset/04_filtered/_pool600"
    n = len(list((DA / "stripped/p1").glob("shard_*.parquet")))
    passes = {p: collect_pass(DA / "stripped" / p, n) for p in ("p1", "distill")}
    ids = passes["p1"]["doc_id"]
    ft, fw, mb = (np.load(pool / f"{c}.npy", mmap_mode="r")[ids] for c in ("ft", "fw", "mb"))
    key = sort_key_values("u", ft, fw, mb, lam=lam)
    for p in passes:
        assert np.array_equal(passes[p]["doc_id"], ids)
        passes[p]["key"] = key
    keep = assemble_flat(passes["p1"], passes["distill"], 10_000_000_000, "pass1_then_key", seed=42)
    return keep, {p: sha256_ids(passes[p]["doc_id"][keep[f"keep_{p}"]].astype(np.int64)) for p in ("p1", "distill")}, key


def test_reproduces_production_da_lambda05():
    man = json.loads((DA / "_manifest.json").read_text())
    keep, shas, _ = _run(0.5)
    assert keep["total_tokens"] == man["total_tokens"]
    assert keep["distill_docs"] == man["distill_docs"]
    for p in ("p1", "distill"):
        assert shas[p] == man["retention"][p]["retained_doc_ids_sha256"], p
        prod = np.load(DA / f"retained_{p}_doc_ids.npy")
        assert prod.size == man["retention"][p]["retained"]


def test_lambda_changes_only_the_distill_topup():
    k05, s05, _ = _run(0.5)
    k0, s0, key0 = _run(0.0)
    assert s05["p1"] == s0["p1"]                     # all status-2 pass-1 retained either way
    assert s05["distill"] != s0["distill"]           # λ changes the distill top-up order
    from kys3b.disagreement import qv_from_columns  # noqa: F401  (λ=0 key == q, checked in post.retain)
