#!/usr/bin/env bash
# The part of action.yml that makes the wheel and .wheel/requirements.txt.
set -euo pipefail

wheels="${PWD}/.wheel-cache"
mkdir -p .wheel "${wheels}"
if ! ls "${wheels}"/torchfits-*.whl > /dev/null 2>&1; then
  CARGO_TARGET_DIR="${RUNNER_TEMP:-/tmp}/cargo" python -m pip wheel . --no-deps -w "${wheels}"
fi

python - "${wheels}"/torchfits-*.whl > .wheel/requirements.txt <<'PY'
import sys
import tomllib

with open("pyproject.toml", "rb") as file:
    needed = tomllib.load(file)["project"]["dependencies"]
# Each job installs the PyTorch that it tests.
print(*(r for r in needed if not r.startswith("torch")), sep="\n")
print(*sys.argv[1:], sep="\n")
PY
