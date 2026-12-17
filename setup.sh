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
export PYTHONNOUSERSITE=1
unset PYTHONHOME
WORK_ROOT="$(python3 -I -c 'import sys; sys.path.insert(0, sys.argv[1]); from l0yaki.config import operator_scalar; print(operator_scalar(sys.argv[2]))' "$REPO" work_root)" || exit 2
GPUS="$(python3 -I -c 'import sys; sys.path.insert(0, sys.argv[1]); from l0yaki.config import operator_scalar; print(operator_scalar(sys.argv[2]))' "$REPO" gpus)" || exit 2
LAUNCHER="$(python3 -I -c 'import sys; sys.path.insert(0, sys.argv[1]); from l0yaki.config import operator_scalar
try: print(operator_scalar("launcher"))
except Exception: print("local")' "$REPO")"
[[ "$WORK_ROOT" == /* ]] || { echo "work_root must be an absolute path: $WORK_ROOT"; exit 2; }
mkdir -p "$WORK_ROOT/reports" "$WORK_ROOT/logs"
# hard host problems (arch, glibc, and -- for launcher local -- GPU/driver) stop here, before the env build
"$PY0" -m l0yaki.envcheck --work-root "$WORK_ROOT" --gpus "$GPUS" --launcher "$LAUNCHER" \
  || { echo "[setup] STOP: fix the FAIL items above first (nothing was installed or downloaded)"; exit 2; }
bash scripts/create_env.sh "$WORK_ROOT"
PY="$WORK_ROOT/envs/rewrite/bin/python"
export PYTHONPATH="$REPO"
eval "$("$PY" -c "import shlex;from l0yaki.config import Config;[print(f'export {k}={shlex.quote(v)}') for k,v in Config().runtime_env().items()]")"
mkdir -p "$TMPDIR"
"$PY" -m l0yaki.cli fetch
# the strip self-test again, now with the verified llama-2 tokenizer (changed-text path)
env -u PYTHONPATH "$PY" -I scripts/env_selftest.py "$REPO" --llama2 "$WORK_ROOT/inputs/tokenizer/llama2"
"$PY" -m l0yaki.envcheck --work-root "$WORK_ROOT" --gpus "$GPUS" --launcher "$LAUNCHER"
"$PY" -m l0yaki.cli status >/dev/null
echo "[setup] done. Next: ./run.sh smoke   then   ./run.sh"
