"""Files that Astropy makes at random are read as Astropy reads them, in all ways that there are.

With TORCHFITS_FILES=5000 it takes some minutes, and TORCHFITS_SEED=2 leads to other files. A seed always makes the same file
with the same Astropy.
"""

import os

import numpy as np
import pytest

from torchfits import _native

pytest.importorskip("astropy")
pytest.importorskip("pyarrow")

from against_astropy import differences
from made_by_astropy import write

FILES = int(os.environ.get("TORCHFITS_FILES", 200))
FIRST = 1_000_000 * int(os.environ.get("TORCHFITS_SEED", 1))
TOGETHER = 20


@pytest.fixture(autouse=True)
def numpy_arrays():
    before = _native.set_library("numpy")
    yield
    _native.set_library(before)


@pytest.mark.parametrize("first", range(FIRST, FIRST + FILES, TOGETHER))
def test_files_that_astropy_writes(tmp_path, first):
    found = []
    for seed in range(first, first + TOGETHER):
        path = write(np.random.default_rng(seed), tmp_path)
        found += [f"seed {seed}, {line}" for line in differences(path)]
    assert not found, "\n".join(found[:20])
