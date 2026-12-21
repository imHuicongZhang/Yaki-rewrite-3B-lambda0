#!/usr/bin/env bash
# Create or verify the isolated Python environment `rewrite` at <WORK_ROOT>/envs/rewrite.
#
#   scripts/create_env.sh <WORK_ROOT>
#
# * Never touches the base/system Python or any other environment; never deletes an existing env.
# * Python 3.11 (the production interpreter) from conda/mamba/micromamba (`create -p`, packages cached
#   under <WORK_ROOT>/cache) or from a python3.11 on PATH (`-m venv`).
# * Installs EXACTLY requirements/runtime.<arch>.hashes.txt with --no-deps --only-binary=:all:
#   --require-hashes: no resolver, no source builds, no unpinned packages.
# * Isolated: PYTHONNOUSERSITE=1, PYTHONPATH/PYTHONHOME unset; venvs never see system site-packages.
# * Fatal unless: all lock pins, scripts/check_dependencies.py and scripts/env_selftest.py pass
#   (essential imports incl. pandas, isolation, a real vendored strip_shard on an int32 Parquet).
set -euo pipefail
WORK_ROOT="${1:?usage: create_env.sh <WORK_ROOT>}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV="$WORK_ROOT/envs/rewrite"
ARCH="$(uname -m)"
LOCK="$REPO/requirements/runtime.${ARCH}.hashes.txt"
[[ -f "$LOCK" ]] || { echo "[env] no lock for architecture $ARCH ($LOCK)"; exit 2; }
export PIP_CACHE_DIR="$WORK_ROOT/cache/pip" CONDA_PKGS_DIRS="$WORK_ROOT/cache/conda_pkgs" TMPDIR="$WORK_ROOT/cache/tmp"
mkdir -p "$WORK_ROOT/envs" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" "$TMPDIR"
unset PYTHONPATH PYTHONHOME PIP_REQUIRE_VIRTUALENV PIP_USER PIP_TARGET PIP_PREFIX
export PYTHONNOUSERSITE=1

verify() {
  "$ENV/bin/python" - "$REPO" <<'PY'
import importlib.metadata as md, re, sys
repo = sys.argv[1]
want = {}
for ln in open(f"{repo}/requirements/runtime.lock.txt"):
    ln = ln.strip()
    if ln and not ln.startswith("#") and "==" in ln:
        n, v = ln.split("==")
        want[re.sub(r"[-_.]+", "-", n).lower()] = v
have = {re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower(): d.version for d in md.distributions()}
bad = [f"{n}: want {v}, have {have.get(n)}" for n, v in want.items() if have.get(n) != v]
if sys.version_info[:2] != (3, 11):
    bad.append(f"python {sys.version.split()[0]} != 3.11")
if bad:
    print("[env] MISMATCH:\n  " + "\n  ".join(bad[:30])); sys.exit(1)
print(f"[env] {len(want)} pinned packages match the lock (python {sys.version.split()[0]})")
PY
}

selftest() {
  "$ENV/bin/python" -I "$REPO/scripts/check_dependencies.py" || {
    echo "[env] FAIL: dependency verification failed (see above)"
    return 1
  }
  "$ENV/bin/python" -I "$REPO/scripts/env_selftest.py" "$REPO" "$@"
}

if [[ -e "$ENV" && ! -x "$ENV/bin/python" ]]; then
  echo "[env] $ENV exists but is not a Python environment. It is NOT modified or removed; move it aside yourself."
  exit 3
fi
if [[ -x "$ENV/bin/python" ]]; then
  echo "[env] $ENV exists; verifying (never modified)"
  if verify && selftest; then exit 0; fi
  echo "[env] the existing environment does not match the lock or fails the self-test. It is NOT modified or removed."
  echo "[env] Move it aside yourself (e.g. mv \"$ENV\" \"$ENV.old\") and re-run ./setup.sh."
  exit 3
fi

if command -v micromamba >/dev/null; then CONDA=micromamba
elif command -v mamba >/dev/null; then CONDA=mamba
elif command -v conda >/dev/null; then CONDA=conda
else CONDA=""; fi
if [[ -n "$CONDA" ]]; then
  echo "[env] creating $ENV with $CONDA (python=3.11, conda-forge)"
  "$CONDA" create -y -p "$ENV" --override-channels -c conda-forge "python=3.11" pip
elif command -v python3.11 >/dev/null; then
  echo "[env] creating $ENV with $(command -v python3.11) -m venv"
  python3.11 -m venv --without-pip "$ENV"
  "$ENV/bin/python" -m ensurepip --upgrade
else
  echo "[env] need conda/mamba/micromamba or python3.11 on PATH"; exit 2
fi
# packaging tools pinned to the production env (pip 26.2.1, setuptools 65.5.0 -- torch 2.11 needs setuptools<82)
"$ENV/bin/python" -m pip install --only-binary=:all: "pip==26.2.1" "setuptools==65.5.0" "wheel==0.48.0"
"$ENV/bin/python" -m pip install --no-deps --only-binary=:all: --require-hashes -r "$LOCK"
verify
selftest || { echo "[env] FAIL: the new environment is not usable (see above). It is left in place for inspection."; exit 4; }
echo "[env] created $ENV"
