#!/usr/bin/env bash
# ONE setup command:  ./setup.sh
#   1. refuse unresolved placeholders in configs/operator.yaml (stdlib only, nothing downloaded)
#   2. host diagnostics (arch, GPUs, driver, RAM, disk, tools) -> <WORK_ROOT>/reports/envcheck.json
#   3. create or verify the isolated environment <WORK_ROOT>/envs/rewrite (pinned, hash-checked)
#   4. download + sha256-verify the pinned inputs and the pinned Qwen2.5-7B-Instruct
#   5. re-run diagnostics inside the environment (torch/vLLM/CUDA/arch) and write STATUS.md
set -euo pipefail
REPO="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO"
PY0="$(command -v python3 || true)"
[[ -n "$PY0" ]] || { echo "need python3 on PATH for the pre-checks"; exit 2; }
"$PY0" - <<'PY'
import sys; sys.path.insert(0, ".")
from l0yaki.config import placeholder_problems
p = placeholder_problems()
if p:
    print("configs/operator.yaml is not ready:\n  " + "\n  ".join(p)); sys.exit(2)
PY
WORK_ROOT="$("$PY0" -c "import re,sys;t=open('configs/operator.yaml').read();print(re.search(r'^work_root:\s*(\S+)',t,re.M).group(1).strip('\"\''))")"
GPUS="$("$PY0" -c "import re;t=open('configs/operator.yaml').read();print(re.search(r'^gpus:\s*\"?([0-9, ]+)\"?',t,re.M).group(1))")"
mkdir -p "$WORK_ROOT/reports" "$WORK_ROOT/logs"
"$PY0" -m l0yaki.envcheck --work-root "$WORK_ROOT" --gpus "$GPUS" || echo "[setup] diagnostics reported FAIL items above (continuing to env creation; ./run.sh re-checks)"
bash scripts/create_env.sh "$WORK_ROOT"
PY="$WORK_ROOT/envs/rewrite/bin/python"
export PYTHONPATH="$REPO"
eval "$("$PY" -c "import shlex;from l0yaki.config import Config;[print(f'export {k}={shlex.quote(v)}') for k,v in Config().runtime_env().items()]")"
mkdir -p "$TMPDIR"
"$PY" -m l0yaki.cli fetch
"$PY" -m l0yaki.envcheck --work-root "$WORK_ROOT" --gpus "$GPUS"
"$PY" -m l0yaki.cli status >/dev/null
echo "[setup] done. Next: ./run.sh smoke   then   ./run.sh"
