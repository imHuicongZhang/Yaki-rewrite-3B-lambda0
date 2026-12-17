"""Config, placeholder, portability, λ-audit and prompt/chat-template tests (CPU)."""
import hashlib
import os
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from l0yaki.config import (FORBIDDEN_RUNTIME_STRINGS, OPERATOR_TEMPLATE, Config, ConfigError,  # noqa: E402
                           placeholder_problems)

RUNTIME_FILES = [p for p in list((REPO / "l0yaki").glob("*.py")) + [REPO / "setup.sh", REPO / "run.sh",
                 REPO / "scripts/create_env.sh", REPO / "configs/release.yaml", OPERATOR_TEMPLATE]]


def _write(tmp_path, text):
    p = tmp_path / "operator.yaml"
    p.write_text(text)
    return p


GOOD = """work_root: /data/yaki/l0
gpus: "0,1,2,3"
output_repo: someone/kys-l0-final
output_private: true
launcher: local
cpu_workers: auto
"""


def test_template_is_rejected_until_filled():
    probs = placeholder_problems(OPERATOR_TEMPLATE)
    joined = " ".join(probs)
    for ph in ("<WORK_ROOT>", "<GPU_IDS>", "<YAKI_HF_NAMESPACE>", "<OUTPUT_DATASET_NAME>", "<true_or_false>"):
        assert ph in joined, ph


def test_filled_operator_is_accepted(tmp_path):
    assert placeholder_problems(_write(tmp_path, GOOD)) == []
    cfg = Config(operator_path=_write(tmp_path, GOOD))
    assert cfg.gpu_list() == ["0", "1", "2", "3"] and cfg.output_repo() == "someone/kys-l0-final"
    assert str(cfg.paths.env).endswith("envs/rewrite")


@pytest.mark.parametrize("bad,why", [
    (GOOD.replace("someone/kys-l0-final", "wytro/3B-rewrite"), "INPUT"),
    (GOOD.replace("/data/yaki/l0", "/weka/projects/x"), "preparer-site"),
    (GOOD + "token: hf_abcdefghijklmnopqrstuvwxyz\n", "credential"),
    (GOOD.replace('"0,1,2,3"', '"<GPU_IDS>"'), "placeholder"),
])
def test_bad_operator_values_rejected(tmp_path, bad, why):
    probs = placeholder_problems(_write(tmp_path, bad))
    assert probs and any(why.lower() in p.lower() for p in probs), probs
    with pytest.raises(ConfigError):
        Config(operator_path=_write(tmp_path, bad))


def test_no_preparer_site_values_in_runtime_files():
    for f in RUNTIME_FILES:
        low = f.read_text().lower()
        for bad in FORBIDDEN_RUNTIME_STRINGS:
            if f.name == "config.py" and bad in ('/weka/', '/scratch/jhu', 'zhuicon1', 'bvandur1', 'skipjack'):
                continue  # the forbidden-list itself
            assert bad not in low, f"{f}: contains {bad!r}"


def test_runtime_never_uses_vendored_site_config():
    for f in (REPO / "l0yaki").glob("*.py"):
        s = f.read_text()
        assert "Config.load(" not in s, f
        assert "from kys3b.config import Config" not in s, f
    assert not (REPO / "vendor/kys3b_c593e44/configs/paths.yaml").exists()
    assert not (REPO / "vendor/kys3b_c593e44/configs/cluster.yaml").exists()


def test_lambda_audit():
    """λ enters the λ=0 pipeline in exactly one place, explicitly, and the hidden 0.5 default is never used."""
    post = (REPO / "l0yaki/post.py").read_text()
    calls = re.findall(r"sort_key_values\(([^)]*)\)", post)
    assert calls and all("lam=cfg.lam" in c for c in calls), calls
    assert "assemble_flat(" in post and "lam" not in re.search(r"assemble_flat\(([^)]*)\)", post).group(1)
    v = (REPO / "vendor/kys3b_c593e44/src/kys3b/post/assemble.py").read_text()
    assert "lam: float = 0.5" in v          # the hidden default exists in production code -> must be passed
    import numpy as np

    sys.path.insert(0, str(REPO / "vendor/kys3b_c593e44/src"))
    from kys3b.disagreement import qv_from_columns
    from kys3b.post.assemble import sort_key_values

    rng = np.random.default_rng(0)
    ft, fw, mb = (rng.uniform(0, 1, 100000).astype(np.float32) for _ in range(3))
    q, v_ = qv_from_columns(ft, fw, mb)
    assert np.array_equal(sort_key_values("u", ft, fw, mb, lam=0.0), q)
    assert not np.array_equal(sort_key_values("u", ft, fw, mb), q)      # the default would be λ=0.5
    assert Config.__dict__["lam"] is not None


def test_prompt_bytes_match_release_and_paper_text():
    import yaml

    rel = yaml.safe_load((REPO / "configs/release.yaml").read_text())
    for p in ("p1", "distill"):
        f = REPO / rel["generation"]["prompts"][p]["file"]
        b = f.read_bytes()
        assert hashlib.sha256(b).hexdigest() == rel["generation"]["prompts"][p]["sha256"]
        assert hashlib.md5(b).hexdigest() == rel["generation"]["prompts"][p]["md5"]
        assert b.count(b"[TEXT]") == 1
    p1 = (REPO / rel["generation"]["prompts"]["p1"]["file"]).read_text()
    assert "Important: Do not add any information" in p1 and 'Here is a paraphrased version:' in p1
    assert "condensed but accurate" in (REPO / rel["generation"]["prompts"]["distill"]["file"]).read_text()


@pytest.mark.skipif(not os.environ.get("L0_TEST_QWEN_DIR"), reason="set L0_TEST_QWEN_DIR")
def test_chat_template_overheads_and_original_text():
    from transformers import AutoTokenizer

    sys.path.insert(0, str(REPO / "vendor/kys3b_c593e44/src"))
    import yaml
    from kys3b.prompts import build_content, check_md5, check_overheads, load_text

    check_md5()
    tok = AutoTokenizer.from_pretrained(os.environ["L0_TEST_QWEN_DIR"], use_fast=True)

    class Shim:
        vllm = yaml.safe_load((REPO / "vendor/kys3b_c593e44/configs/vllm.yaml").read_text())

    assert check_overheads(tok, Shim, modes=("grounded_p1", "distill")) == {"p1_wiki": 150, "p2_distill": 185}
    doc = "The river runs north.\n\nIt floods in spring."
    for key in ("p1_wiki", "p2_distill"):
        c = build_content("grounded", doc, load_text(key), None, None)
        assert doc in c and "[TEXT]" not in c
        s = tok.apply_chat_template([{"role": "user", "content": c}], add_generation_prompt=True, tokenize=False)
        assert s.startswith("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n")
        assert s.endswith("<|im_end|>\n<|im_start|>assistant\n")


def test_worker_never_reads_pass1_output_for_distill(tmp_path):
    g = (REPO / "l0yaki/generate.py").read_text()
    assert 'src = lay.source_shard(shard)' in g and "both passes read the ORIGINAL source shard" in g
    # behaviour, not wording: a source shard that resolves into generation/ (e.g. a symlink to p1 output) is refused
    import pyarrow as pa
    import pyarrow.parquet as pq

    from l0yaki.config import Config
    from l0yaki.generate import process_unit
    from l0yaki.runlayout import Layout

    cfg = Config(work_root_override=str(tmp_path), mock=True)
    lay = Layout(cfg, "mock")
    out = lay.gen_dir / "p1" / "shard_00000.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"doc_id": [1], "text": ["rewritten"]}), out)
    lay.source_dir.mkdir(parents=True, exist_ok=True)
    lay.source_shard(0).symlink_to(out)
    with pytest.raises(RuntimeError, match="not the original-text shard"):
        process_unit(lay=lay, cfg=cfg, pass_name="distill", shard=0, backend="mock", llm=None, qtok=None,
                     ltok=None, template="", claims=None, runtime={}, thash="")
    # both passes take the same source shard; there is no code path from generation/p1 into a prompt
    assert "gen_out(\"p1\"" not in g and "gen_out('p1'" not in g


def test_wrap_prompts_are_not_on_the_execution_path():
    """WRAP prompt files are vendored only because production's check_md5 hashes them; nothing loads them."""
    for f in (REPO / "l0yaki").glob("*.py"):
        s = f.read_text()
        assert "wrap_" not in s and "WRAP_STYLES" not in s, f
    g = (REPO / "l0yaki/generate.py").read_text()
    assert re.findall(r"load_text\(\"(\w+)\"\)", g) == ["p1_wiki", "p2_distill"]
    assert re.findall(r"build_content\(\"(\w+)\"", g) == ["grounded"]
