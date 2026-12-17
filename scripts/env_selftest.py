"""Self-test of the `rewrite` environment, run by create_env.sh / setup.sh BEFORE any GPU time is spent.

  python -I scripts/env_selftest.py <REPO> [--llama2 DIR]

1. every essential module imports (pandas included: the vendored strip needs it via pyarrow)
2. isolation: no user site-packages, no site-packages outside this environment
3. a REAL vendored strip_shard on a one-row int32 Parquet (the no-change path that calls
   DataType.to_pandas_dtype), and -- with --llama2 -- the changed-text path that recounts tokens
Exit 0 only if everything passes.
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

ESSENTIAL = ("torch", "vllm", "transformers", "tokenizers", "pyarrow", "numpy", "pandas", "datatrove",
             "huggingface_hub", "yaml", "safetensors", "sentencepiece")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--llama2", default=None)
    a = ap.parse_args()
    fails = []
    for m in ESSENTIAL:
        try:
            __import__(m)
        except Exception as e:  # noqa: BLE001
            fails.append(f"import {m}: {type(e).__name__}: {e}")
    prefix = Path(sys.prefix).resolve()
    base = Path(sys.base_prefix).resolve()
    import site

    if site.ENABLE_USER_SITE:
        fails.append("user site-packages is enabled (set PYTHONNOUSERSITE=1)")
    for p in sys.path:
        if "site-packages" in p or "dist-packages" in p:
            rp = Path(p).resolve()
            if prefix not in rp.parents and rp != prefix:
                fails.append(f"foreign site-packages on sys.path: {p}")
    if os.environ.get("PYTHONPATH"):
        fails.append(f"PYTHONPATH is set ({os.environ['PYTHONPATH']}); the environment must not inherit packages")
    sys.path.insert(0, str(Path(a.repo) / "vendor/kys3b_c593e44/src"))
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        from kys3b.post.strip import strip_shard

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "raw.parquet"
            t = pa.table({"doc_id": pa.array([1], pa.int64()), "rewritten": pa.array(["A plain paragraph."], pa.large_string()),
                          "rewritten_tokens": pa.array([4], pa.int32()), "status": pa.array([2], pa.int8()),
                          "finish_reason": pa.array(["stop"], pa.large_string()),
                          "input_tokens_qwen": pa.array([200], pa.int32())})
            pq.write_table(t, src)
            r = strip_shard(src, Path(td) / "out.parquet", "disagreement-aware", "p1", None)
            assert r["rows"] == 1 and r["n_stripped"] == 0, r
            if a.llama2:
                from kys3b.tokens import load_llama2

                ltok = load_llama2(a.llama2, 32000)
                t2 = t.set_column(1, "rewritten", pa.array(["Here is a paraphrased version:\n\nA plain paragraph."],
                                                           pa.large_string()))
                pq.write_table(t2, Path(td) / "raw2.parquet")
                r2 = strip_shard(Path(td) / "raw2.parquet", Path(td) / "out2.parquet", "disagreement-aware", "p1", ltok)
                o = pq.read_table(Path(td) / "out2.parquet")
                assert r2["n_stripped"] == 1 and o.column("rewritten")[0].as_py() == "A plain paragraph.", r2
                assert o.schema.field("rewritten_tokens").type == pa.int32()
    except Exception as e:  # noqa: BLE001
        fails.append(f"strip_shard self-test: {type(e).__name__}: {e}")
    for f in fails:
        print(f"[selftest] FAIL {f}")
    print(f"[selftest] {'PASSED' if not fails else 'FAILED'} (python {sys.version.split()[0]} at {prefix}; base {base})")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
