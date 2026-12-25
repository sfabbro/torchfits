"""table.read(rows=...) gives the rows in the order in which somebody asks for them.

The result equals ``full.take(rows)`` for any order and any row that is there
twice, for every kind of column, also for one with arrays of different lengths.
"""

from __future__ import annotations

import numpy as np
import pytest

from torchfits import table

N = 2000


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    p = tmp_path_factory.mktemp("rows") / "t.fits"
    rng = np.random.default_rng(0)
    table.write(
        str(p),
        {
            "i": np.arange(N, dtype=np.int64),
            "f": rng.random(N).astype(np.float32),
            "v3": rng.random((N, 3)),
            "u": rng.integers(0, 65535, N).astype(np.uint16),
            "s": np.array([f"r{i}" for i in range(N)]),
            "vla": [np.arange(i % 5, dtype=np.float64) + i for i in range(N)],
        },
        schema={"vla": {"format": "1PD"}},
    )
    return str(p)


SELECTIONS = {
    "unsorted_dups": [7, 2, 2, 1999, 0, 7, 1000],
    "dense_scatter": np.random.default_rng(1).choice(N, 600, replace=False).tolist(),
    "sparse": [5, 900, 1800],
    "contiguous": list(range(300, 420)),
    "reversed": list(range(N - 1, N - 50, -1)),
    "single": [1234],
}


@pytest.mark.parametrize("name", sorted(SELECTIONS))
def test_rows_match_full_take(path, name):
    rows = SELECTIONS[name]
    full = table.read(path)
    out = table.read(path, rows=rows)
    assert out.equals(full.take(rows))


def test_rows_with_column_projection(path):
    rows = [10, 3, 3, 1500, 11]
    full = table.read(path, columns=["vla", "i"])
    out = table.read(path, columns=["vla", "i"], rows=rows)
    assert out.equals(full.take(rows))
