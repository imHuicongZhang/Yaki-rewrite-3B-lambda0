"""Release (fixed) + operator (site) configuration, and every path derived from WORK_ROOT.

`placeholder_problems()` is stdlib-only so it can run before the `rewrite` environment exists.
Everything else needs PyYAML (present in the environment).
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VENDOR = REPO / "vendor" / "kys3b_c593e44"
NANOTRON_TOOLS = REPO / "vendor" / "nanotron_f9dee35d" / "tools"
RELEASE_YAML = REPO / "configs" / "release.yaml"
OPERATOR_YAML = REPO / "configs" / "operator.yaml"
OPERATOR_TEMPLATE = REPO / "configs" / "operator.template.yaml"
INPUT_REPO = "wytro/3B-rewrite"

# vendored production code: imported, never modified (see vendor/PROVENANCE.json)
if str(VENDOR / "src") not in sys.path:
    sys.path.insert(0, str(VENDOR / "src"))

PLACEHOLDER_RE = re.compile(r"<[A-Za-z][A-Za-z0-9_]*>")
FORBIDDEN_RUNTIME_STRINGS = ("/weka/", "/scratch/jhu", "zhuicon1", "bvandur1", "skipjack")


class ConfigError(RuntimeError):
    pass


def sha256_file(p, chunk=1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _strip_comment(line: str) -> str:
    out, q = [], None
    for ch in line:
        if q:
            out.append(ch)
            if ch == q:
                q = None
        elif ch in "\"'":
            q = ch
            out.append(ch)
        elif ch == "#":
            break
        else:
            out.append(ch)
    return "".join(out)


def placeholder_problems(path: Path = OPERATOR_YAML) -> list[str]:
    """Unresolved <PLACEHOLDER>s, the input repo used as output, or Skipjack-specific values."""
    if not Path(path).exists():
        return [f"{path} does not exist: cp {OPERATOR_TEMPLATE.relative_to(REPO)} "
                f"{Path(path).relative_to(REPO) if str(path).startswith(str(REPO)) else path} and fill it in"]
    probs = []
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        body = _strip_comment(line)
        for m in PLACEHOLDER_RE.findall(body):
            probs.append(f"line {i}: unresolved placeholder {m}")
        low = body.lower()
        if "output_repo" in low and INPUT_REPO.lower() in low:
            probs.append(f"line {i}: output_repo is the read-only INPUT repo {INPUT_REPO}")
        for bad in FORBIDDEN_RUNTIME_STRINGS:
            if bad in low:
                probs.append(f"line {i}: contains preparer-site value {bad!r}; use your own paths/accounts")
        if re.search(r"(hf_[A-Za-z0-9]{20,}|token\s*:)", body):
            probs.append(f"line {i}: looks like a credential; never put tokens in the config")
    return probs


def _yaml():
    import yaml  # noqa: PLC0415

    return yaml


@dataclass
class Paths:
    work: Path

    @property
    def env(self):
        return self.work / "envs" / "rewrite"

    @property
    def inputs(self):
        return self.work / "inputs"

    @property
    def models(self):
        return self.work / "models"

    @property
    def qwen(self):
        return self.models / "Qwen2.5-7B-Instruct"

    @property
    def llama2(self):
        return self.inputs / "tokenizer" / "llama2"

    @property
    def cache(self):
        return self.work / "cache"

    @property
    def run(self):
        return self.work / "run"

    @property
    def smoke(self):
        return self.work / "smoke"

    @property
    def logs(self):
        return self.work / "logs"

    @property
    def gen(self):
        return self.run / "generation"

    @property
    def reports(self):
        return self.run / "reports"


class Config:
    def __init__(self, operator_path: Path = OPERATOR_YAML, release_path: Path = RELEASE_YAML,
                 work_root_override: str | None = None, mock: bool = False):
        y = _yaml()
        self.release_path = Path(release_path)
        self.release = y.safe_load(self.release_path.read_text())
        self.release_sha256 = sha256_file(self.release_path)
        self.mock = bool(mock)
        if work_root_override is None:
            probs = placeholder_problems(operator_path)
            if probs:
                raise ConfigError("configs/operator.yaml is not ready:\n  " + "\n  ".join(probs))
            self.operator = y.safe_load(Path(operator_path).read_text())
        else:  # tests / mock runs only
            if not self.mock:
                raise ConfigError("work_root_override is for mock/test runs only")
            self.operator = dict(work_root=work_root_override, gpus="0,1", output_repo="mock/mock",
                                 output_private=True, launcher="local", cpu_workers=2)
            mc = Path(work_root_override) / "MOCK_CONFIG.json"
            if mc.exists():
                import json

                self.operator.update(json.loads(mc.read_text()))
        wr = Path(str(self.operator["work_root"])).expanduser()
        if not wr.is_absolute():
            raise ConfigError(f"work_root must be absolute: {wr}")
        self.paths = Paths(wr)
        self._check_release()

    # ------------------------------------------------------------------ release invariants
    def _check_release(self):
        r = self.release
        lam = float(r["experiment"]["lambda"])
        if lam != 0.0:
            raise ConfigError(f"release.yaml lambda is {lam}; this package builds λ=0 only")
        if r["experiment"]["retention_mode"] != "pass1_then_key":
            raise ConfigError("retention_mode must be pass1_then_key (production DA rule)")
        # generation block must equal the vendored production vllm.yaml
        vy = _yaml().safe_load((VENDOR / "configs" / "vllm.yaml").read_text())
        g = r["generation"]
        if g["engine"] != vy["engine"]:
            raise ConfigError(f"engine {g['engine']} != vendored vllm.yaml {vy['engine']}")
        if g["sampling"] != vy["sampling"]:
            raise ConfigError(f"sampling {g['sampling']} != vendored {vy['sampling']}")
        if g["input_drop"] != vy["input_drop"]:
            raise ConfigError(f"input_drop {g['input_drop']} != vendored {vy['input_drop']}")
        for p, key in (("p1", "p1_wiki"), ("distill", "p2_distill")):
            spec = g["prompts"][p]
            f = REPO / spec["file"]
            if sha256_file(f) != spec["sha256"]:
                raise ConfigError(f"prompt {f} sha256 differs from release.yaml")
            if hashlib.md5(f.read_text().encode()).hexdigest() != spec["md5"]:
                raise ConfigError(f"prompt {f} md5 differs from release.yaml")
            if int(vy["prompt_overheads"][key]) != int(spec["templated_overhead"]):
                raise ConfigError(f"templated overhead for {p} differs from vendored vllm.yaml")
        if self.release["runtime"]["forbid_quantization"] is not True:
            raise ConfigError("quantization must stay forbidden")

    # ------------------------------------------------------------------ accessors
    @property
    def lam(self) -> float:
        return float(self.release["experiment"]["lambda"])

    @property
    def target(self) -> int:
        if self.mock and "mock_target" in self.operator:   # tiny fixtures only; never in production
            return int(self.operator["mock_target"])
        return int(self.release["experiment"]["rewritten_target_train_tokens"])

    @property
    def seed(self) -> int:
        return int(self.release["experiment"]["seed"])

    @property
    def gen(self) -> dict:
        return self.release["generation"]

    @property
    def input_revision(self) -> str:
        rev = str(self.release["inputs"]["revision"])
        if self.mock:
            return rev
        if not re.fullmatch(r"[0-9a-f]{40}", rev):
            raise ConfigError(f"release.yaml inputs.revision {rev!r} is not a pinned commit sha")
        return rev

    def gpu_list(self) -> list[str]:
        g = str(self.operator.get("gpus", "")).strip()
        ids = [x.strip() for x in g.split(",") if x.strip()]
        if not ids or not all(re.fullmatch(r"\d+", x) for x in ids):
            raise ConfigError(f"gpus must be a comma-separated list of device indices, got {g!r}")
        if len(set(ids)) != len(ids):
            raise ConfigError(f"gpus lists a device twice: {g!r}")
        return ids

    def cpu_workers(self) -> int:
        v = self.operator.get("cpu_workers", "auto")
        if v in (None, "auto"):
            try:
                n = len(os.sched_getaffinity(0))
            except AttributeError:
                n = os.cpu_count() or 2
            return max(1, min(32, n - 2))
        return max(1, int(v))

    def output_repo(self) -> str:
        repo = str(self.operator["output_repo"])
        if repo.lower() == INPUT_REPO.lower():
            raise ConfigError("output_repo must not be the input repo")
        if not re.fullmatch(r"[A-Za-z0-9][\w.-]*/[\w.-]+", repo):
            raise ConfigError(f"output_repo {repo!r} is not <namespace>/<name>")
        return repo

    def runtime_env(self) -> dict:
        """Environment for every child process: all caches under WORK_ROOT, offline once inputs exist."""
        c = self.paths.cache
        # caches move under WORK_ROOT, but credentials stay where the operator's normal `hf auth login`
        # put them: only the token's PATH is passed on (HF_TOKEN in the environment still takes precedence)
        user_hf_home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        token_path = os.environ.get("HF_TOKEN_PATH") or os.path.join(user_hf_home, "token")
        if str(c) in token_path:      # already-derived env (re-entrant call): keep what was set
            token_path = os.environ.get("HF_TOKEN_PATH", token_path)
        return {
            "HF_TOKEN_PATH": token_path,
            "HF_HOME": str(c / "huggingface"),
            "HF_HUB_CACHE": str(c / "huggingface" / "hub"),
            "PIP_CACHE_DIR": str(c / "pip"),
            "XDG_CACHE_HOME": str(c / "xdg"),
            "TMPDIR": str(c / "tmp"),
            "VLLM_CACHE_ROOT": str(c / "vllm"),
            "TORCHINDUCTOR_CACHE_DIR": str(c / "torchinductor"),
            "TRITON_CACHE_DIR": str(c / "triton"),
            "FLASHINFER_WORKSPACE_BASE": str(c / "flashinfer"),
            "VLLM_USE_FLASHINFER_SAMPLER": "0",       # production setting (commit c6ef63b)
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1",
        }
