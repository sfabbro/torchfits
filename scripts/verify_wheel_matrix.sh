#!/usr/bin/env bash
# Test a wheel of torchfits in fresh environments, as the release workflow does:
# install it with a CPU torch from the PyTorch index, then run import + CLI +
# the release smoke test. Every requested Python is tested with every requested
# torch minor. Exits non-zero if any of them fails.
#
# Usage:
#   bash scripts/verify_wheel_matrix.sh [--torch 2.12,2.15] [--python 3.11,3.13]
#                                       [--jobs 2] [WHEEL or its directory]
#   default torch: the supported floor and the newest tested minor
#   (scripts/torch_support.json); default wheel: one that is built from this
#   tree.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TORCHES=""
PYTHONS="3.11,3.13"
JOBS=2
WHEEL=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --torch) TORCHES="$2"; shift 2 ;;
    --python) PYTHONS="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    -*) echo "unknown flag: $1" >&2; exit 2 ;;
    *) WHEEL="$1"; shift ;;
  esac
done

if [[ -z "$TORCHES" ]]; then
  TORCHES="$(python3 -c 'import json, sys; s = json.load(open(sys.argv[1])); print(",".join(dict.fromkeys([s["torch_min"], s["torch_tested"]])))' \
    "$ROOT/scripts/torch_support.json")"
fi
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/logs"

if [[ -z "$WHEEL" ]]; then
  uv build --wheel --out-dir "$WORK/dist" "$ROOT"
  WHEEL="$WORK/dist"
fi
if [[ -d "$WHEEL" ]]; then
  shopt -s nullglob
  wheels=("$WHEEL"/torchfits-*-py3-none-any.whl)
  if [[ ${#wheels[@]} -ne 1 ]]; then
    echo "$WHEEL holds ${#wheels[@]} wheels of torchfits, not one" >&2
    exit 2
  fi
  WHEEL="${wheels[0]}"
elif [[ ! -f "$WHEEL" ]]; then
  echo "no wheel $WHEEL" >&2
  exit 2
fi

verify_steps() {
  local python="$1" torch="$2" venv="$WORK/venv-py$1-torch$2"
  uv venv --python "$python" --no-project "$venv" --quiet
  uv pip install --python "$venv/bin/python" --quiet \
    "$WHEEL" "torch==$torch.*" numpy pytest \
    --extra-index-url https://download.pytorch.org/whl/cpu
  "$venv/bin/python" -c 'import torchfits, torch; print("import ok:", torchfits.__version__, "torch", torch.__version__)'
  "$venv/bin/torchfits" --help >/dev/null
  "$venv/bin/python" -m pytest -c /dev/null --noconftest \
    "$ROOT/tests/test_release_smoke.py" -q
}

verify() {
  local cell="py$1 torch $2" log="$WORK/logs/py$1-torch$2.log"
  # A separate `bash -eo pipefail` process: errexit is ignored inside an `if`
  # condition, so a failing step in an `if { ...; }` body reported OK.
  if bash -eo pipefail -c 'verify_steps "$@"' _ "$1" "$2" >"$log" 2>&1; then
    echo "[ OK ] $cell"
  else
    echo "[FAIL] $cell"
    tail -20 "$log"
    return 1
  fi
}

export -f verify verify_steps
export ROOT WORK WHEEL

echo "== $(basename "$WHEEL"): Python $PYTHONS, torch $TORCHES =="
for python in ${PYTHONS//,/ }; do
  for torch in ${TORCHES//,/ }; do
    echo "$python $torch"
  done
done | xargs -P "$JOBS" -L1 bash -c 'verify "$1" "$2"' _
