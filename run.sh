#!/usr/bin/env bash
# ONE resumable run command:
#   ./run.sh            production pipeline (requires allow_production: true and a passed smoke test); safe to re-run
#   ./run.sh --no-upload   the same, without publishing (no HF write token needed)
#   ./run.sh smoke      on-device smoke test of both prompts (namespace smoke/, never merged)
#   ./run.sh status     STATUS.md: stages, generation units, live workers, claims, last error
#   ./run.sh stop       stop this host's workers
#   ./run.sh check      diagnostics + placeholder validation
set -euo pipefail
REPO="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO"
if [[ $# -eq 0 || "$1" == -* ]]; then CMD=run; else CMD="$1"; shift; fi   # ./run.sh --no-upload == ./run.sh run --no-upload
python3 - <<'PY' || exit 2
import sys; sys.path.insert(0, ".")
from l0yaki.config import placeholder_problems
p = placeholder_problems()
if p:
    print("configs/operator.yaml is not ready:\n  " + "\n  ".join(p)); sys.exit(2)
PY
export PYTHONNOUSERSITE=1
unset PYTHONHOME
WORK_ROOT="$(python3 -I -c 'import sys; sys.path.insert(0, sys.argv[1]); from l0yaki.config import operator_scalar; print(operator_scalar(sys.argv[2]))' "$REPO" work_root)" || exit 2
PY="$WORK_ROOT/envs/rewrite/bin/python"
[[ -x "$PY" ]] || { echo "environment missing: run ./setup.sh first"; exit 2; }
export PYTHONPATH="$REPO"
eval "$("$PY" -c "import shlex;from l0yaki.config import Config;[print(f'export {k}={shlex.quote(v)}') for k,v in Config().runtime_env().items()]")"
mkdir -p "$TMPDIR" "$WORK_ROOT/logs"
case "$CMD" in
  run)    "$PY" -m l0yaki.cli run "$@" 2>&1 | tee -a "$WORK_ROOT/logs/run_$(date +%Y%m%d_%H%M%S).log" ;;
  smoke|status|stop|check|fetch) exec "$PY" -m l0yaki.cli "$CMD" "$@" ;;
  *) echo "unknown command $CMD"; exit 2 ;;
esac
