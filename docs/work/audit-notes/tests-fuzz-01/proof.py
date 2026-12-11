"""The scaled-image integer oracle accepts a BLANK pixel as a real count.

Run with the built extension preloaded:

LD_LIBRARY_PATH=/tmp/torchfits-build/src/torchfits/cpp_src \
PYTHONPATH=/agent/repos/torchfits/src \
/tmp/tf-venv/bin/python docs/work/audit-notes/tests-fuzz-01/proof.py
"""

# The built extension is loaded before torchfits is imported.
# ruff: noqa: E402
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits as afits


def _load(name: str, filename: str) -> None:
    path = f"/tmp/torchfits-build/src/torchfits/cpp_src/{filename}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


_load("torchfits._core", "_core.cpython-312-x86_64-linux-gnu.so")
_load("torchfits._C", "_C.cpython-312-x86_64-linux-gnu.so")

import torchfits


def integer_oracle(
    raw: np.ndarray, full: np.ndarray, bscale: float, bzero: float
) -> bool:
    """The branch in tests/test_fuzz_images.py lines 133-140."""
    if full.dtype.kind not in "iu":
        return False
    if not (bscale == 1.0 and bzero == int(bzero)):
        return False
    want = np.array(
        [int(v) + int(bzero) for v in raw.reshape(-1).tolist()], dtype=object
    )
    return full.reshape(-1).astype(object).tolist() == want.tolist()


def read_pair(raw: np.ndarray, header: dict) -> None:
    directory = Path(tempfile.mkdtemp())
    path = directory / "s.fits"
    torchfits.write(path, raw, header=header, overwrite=True)
    full = torchfits.read(str(path)).cpu().numpy()
    stored = torchfits.read(str(path), raw_scale=True).cpu().numpy()
    with afits.open(path) as hdul:
        astropy = np.array(hdul[0].data)
    blank = header.get("BLANK")
    print(
        f"BSCALE={header['BSCALE']} BZERO={header['BZERO']} BLANK={blank} "
        f"stored={stored.reshape(-1).tolist()}"
    )
    print(f"  torchfits {full.dtype} {full.reshape(-1).tolist()}")
    print(f"  astropy   {astropy.dtype} {astropy.reshape(-1).tolist()}")
    print(
        f"  integer oracle accepts torchfits: {integer_oracle(raw, full, float(header['BSCALE']), float(header['BZERO']))}"
    )
    if blank is not None:
        at = np.flatnonzero(stored.reshape(-1) == blank)
        print(f"  stored pixels equal to BLANK: {at.tolist()}")


def main() -> None:
    raw16 = np.array([0, 1, 5, 100, -1, -5, 7, 32767], dtype=np.int16)
    read_pair(raw16, {"BSCALE": 1.0, "BZERO": 32768.0, "BLANK": 5})
    read_pair(raw16, {"BSCALE": 1.0, "BZERO": 0.0, "BLANK": 5})
    read_pair(
        np.array([0, 1, 5, -2], dtype=np.int32),
        {"BSCALE": 1.0, "BZERO": 2.0**31, "BLANK": 5},
    )
    read_pair(
        np.array([0, 1, 5, -1], dtype=np.int64),
        {"BSCALE": 1.0, "BZERO": 2.0**63, "BLANK": 5},
    )
    # Same blank, but not an unsigned convention: the float oracle requires NaN.
    read_pair(raw16, {"BSCALE": 2.0, "BZERO": 32768.0, "BLANK": 5})


if __name__ == "__main__":
    main()
