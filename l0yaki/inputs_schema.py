"""The exact Arrow schemas of the input files the runtime consumes (fetch verifies them; post/generate rely on them).

One place, so a schema drift in the input package fails at `fetch`, before any GPU time, instead of
deep inside merge or generation.
"""
from __future__ import annotations

import pyarrow as pa


def expected_schemas() -> dict[str, pa.Schema]:
    from kys3b.post.mix import FINAL_SCHEMA

    reusable = pa.schema([
        ("doc_id", pa.int64()), ("rewritten", pa.large_string()), ("rewritten_tokens", pa.int32()),
        ("status", pa.int8()), ("finish_reason", pa.large_string()), ("input_tokens_qwen", pa.int32()),
        ("stripped_tokens_ref", pa.int32()), ("source_setting", pa.large_string()), ("source_shard", pa.int32()),
        ("source_row", pa.int32()),
    ])
    return {
        "lambda0/selection/selection.parquet": pa.schema([
            ("doc_id", pa.int64()), ("train_tokens", pa.int64()), ("ft", pa.float32()), ("fw", pa.float32()),
            ("mb", pa.float32()), ("q", pa.float32()), ("v", pa.float32()), ("u_lambda0", pa.float32()),
            ("selection_rank", pa.int64()), ("topic", pa.int8()), ("group", pa.int8()),
            ("reuse_setting", pa.large_string()), ("text_shard", pa.int32()),
        ]),
        "lambda0/to_rewrite/source/shard_*.parquet": pa.schema([
            ("doc_id", pa.int64()), ("text", pa.large_string()), ("tokens_llama2", pa.int32()),
            ("lambda0_shard", pa.int32()),
        ]),
        "lambda0/to_rewrite/tasks.parquet": pa.schema([
            ("doc_id", pa.int64()), ("pass_name", pa.large_string()), ("shard", pa.int32()), ("row", pa.int32()),
        ]),
        "lambda0/reusable/p1/part_*.parquet": reusable,
        "lambda0/reusable/distill/part_*.parquet": reusable,
        "manifests/inventory/part_*.parquet": pa.schema([
            ("doc_id", pa.int64()), ("group", pa.int8()), ("reuse_setting", pa.large_string()),
            ("source_shard", pa.int32()), ("source_row", pa.int32()), ("orig_text_sha256", pa.binary(32)),
            ("orig_tokens_llama2", pa.int32()), ("p1_task", pa.large_string()), ("p1_status", pa.int8()),
            ("p1_tokens_raw", pa.int32()), ("p1_tokens_stripped_ref", pa.int32()),
            ("distill_task", pa.large_string()), ("distill_status", pa.int8()), ("distill_tokens_raw", pa.int32()),
            ("distill_tokens_stripped_ref", pa.int32()),
        ]),
        "shared_base/part_*.parquet": FINAL_SCHEMA.remove_metadata(),
        "lambda0/smoke/source/shard_00000.parquet": pa.schema([
            ("doc_id", pa.int64()), ("text", pa.string()), ("tokens_llama2", pa.int64()),
        ]),
        "lambda0/smoke/fixtures.parquet": pa.schema(
            [("doc_id", pa.int64()), ("text", pa.string()), ("tokens_llama2", pa.int64())]
            + [(f"ref_{p}_{c}", t) for p in ("p1", "distill") for c, t in (
                ("rewritten", pa.string()), ("rewritten_tokens", pa.int64()), ("status", pa.int64()),
                ("finish_reason", pa.string()), ("input_tokens_qwen", pa.int64()), ("source_setting", pa.string()))]),
    }


# files every fetch must find (besides the SHA256SUMS-listed set); counts are release-level facts
REQUIRED_GLOBS = {
    "lambda0/reusable/p1/part_*.parquet": 1024,
    "lambda0/reusable/distill/part_*.parquet": 1024,
    "manifests/inventory/part_*.parquet": 1024,
    "lambda0/to_rewrite/source/shard_*.parquet": 55,
}
