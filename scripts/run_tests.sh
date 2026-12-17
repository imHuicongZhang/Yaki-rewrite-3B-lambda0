#!/usr/bin/env bash
# CPU test suite.  scripts/run_tests.sh [<WORK_ROOT>]   (default: work_root from configs/operator.yaml)
#  - static/config/λ-audit/prompt tests: always
#  - chat-template + mock end-to-end tests: need the downloaded Qwen + llama-2 tokenizers (after ./setup.sh)
#  - preparer reference test: skipped unless the production reference data exists
# The mock backend is a labelled CPU double; these tests say nothing about GPU inference.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; cd "$REPO"
export PYTHONNOUSERSITE=1
if [[ $# -ge 1 ]]; then WR="$1"; else
WR="$(python3 -I -c 'import sys; sys.path.insert(0, sys.argv[1]); from l0yaki.config import operator_scalar; print(operator_scalar(sys.argv[2]))' "$REPO" work_root)" || exit 2
fi
PY="$WR/envs/rewrite/bin/python"
[[ -x "$PY" ]] || { echo "environment missing: run ./setup.sh first"; exit 2; }
TD="$WR/cache/testdeps"
[[ -d "$TD/pytest" ]] || "$PY" -m pip install -q --no-deps --only-binary=:all: --target "$TD" -r requirements/test.txt
[[ -f "$WR/models/Qwen2.5-7B-Instruct/tokenizer.json" ]] && export L0_TEST_QWEN_DIR="$WR/models/Qwen2.5-7B-Instruct"
[[ -f "$WR/inputs/tokenizer/llama2/tokenizer.json" ]] && export L0_TEST_LLAMA2_DIR="$WR/inputs/tokenizer/llama2"
export TOKENIZERS_PARALLELISM=false PYTHONPATH="$TD:$REPO"
mkdir -p "$WR/cache/pytest"
exec "$PY" -m pytest -q -p no:cacheprovider --basetemp="$WR/cache/pytest/tmp" -rs tests "${@:2}"
