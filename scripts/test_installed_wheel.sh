#!/usr/bin/env bash
# Test the installed torchfits: a CPU torch from the supported range, then the
# release smoke tests. $1 is the source tree, which holds the tests.
# TORCHFITS_TEST_TORCH_SPEC names another torch than the newest one, such as
# the floor. Run it from outside the source tree so that the installed wheel,
# not src/, is imported.
set -euo pipefail

PROJECT="${1:?name the source tree}"
# Default: the supported floor, uncapped (scripts/torch_support.json), so pip
# resolves the newest PyTorch that has a wheel for this CPython.
FLOOR="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["torch_min"])' \
  "${PROJECT}/scripts/torch_support.json")"
test -n "${FLOOR}"
TORCH_SPEC="${TORCHFITS_TEST_TORCH_SPEC:->=${FLOOR}}"
# torch 2.12-2.14's cp315 macOS wheels were built against CPython 3.15.0b3
# headers and segfault on the first tensor op outside the main thread
# (pytorch/pytorch#200779, fixed in 2.15): test that cell against 2.15+.
if [[ "$(uname -s)" == "Darwin" ]] &&
  python -c 'import sys; sys.exit(0 if sys.version_info >= (3, 15) else 1)'; then
  TORCH_SPEC="${TORCH_SPEC},>=2.15"
fi

python -m pip install "torch${TORCH_SPEC}" --extra-index-url https://download.pytorch.org/whl/cpu
# The spec must have held: pip leaves an already-installed torch alone only if
# it satisfies it, so this names the torch the tests below actually ran.
python - "${TORCH_SPEC}" <<'PY'
import sys
from importlib.metadata import version

spec = sys.argv[1]
installed = version("torch").split("+")[0]
print(f"torch {installed} (requested torch{spec})")
if spec.startswith("==") and spec.endswith(".*"):
    want = spec[2:-2]
    assert installed == want or installed.startswith(want + "."), (
        f"torch {installed} does not satisfy torch{spec}"
    )
PY

# The part that reads and writes the files must not import torch.
python -c 'import sys, torchfits._native; assert "torch" not in sys.modules, "the compiled module loaded torch"'
python -m pytest -c /dev/null --noconftest -p no:cacheprovider \
  "${PROJECT}/tests/test_release_smoke.py" \
  "${PROJECT}/tests/test_bz2.py" \
  "${PROJECT}/tests/test_dlpack_boundary.py" -q
