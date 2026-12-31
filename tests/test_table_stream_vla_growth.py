"""A table stream's batches extend the table once, whatever its column order.

Writing past a table's last row makes CFITSIO extend it a write at a time,
moving the whole heap each time when the table has one. A batch whose
variable-length column came first therefore moved the heap once per cell, so
each batch of a stream took longer than the one before (quadratic in rows):
200,000 cells took 24 s, against 3 s for table.write.
"""

from __future__ import annotations

import time

import numpy as np

import torchfits.table as table

N = 32_000
BATCHES = 8


def _stream(path, order: str) -> float:
    cells = [np.arange(i % 7 + 1, dtype=np.int16) for i in range(N)]
    keys = np.arange(N, dtype=np.int32)
    started = time.perf_counter()
    with table.writer(str(path), overwrite=True) as writer:
        for k in range(BATCHES):
            rows = slice(k * N // BATCHES, (k + 1) * N // BATCHES)
            batch = {"V": cells[rows], "K": keys[rows]}
            writer.write({name: batch[name] for name in order})
    return time.perf_counter() - started


def test_a_variable_length_column_first_does_not_slow_a_stream(tmp_path):
    # In turns, so that other work on the computer does not slow only one of them.
    took = [
        (_stream(tmp_path / "vk.fits", "VK"), _stream(tmp_path / "kv.fits", "KV"))
        for _ in range(8)
    ]
    vla_first, fixed_first = map(min, zip(*took))
    # Before the fix the ratio was 3 to 5 (and grew with N); it is about 1 now.
    assert vla_first < 2 * fixed_first, (vla_first, fixed_first)
    for name in ("vk.fits", "kv.fits"):
        got = table.read(str(tmp_path / name))
        assert got.num_rows == N
        assert got["K"].to_pylist() == list(range(N))
        cells = got["V"].to_pylist()
        assert cells[0] == [0] and cells[-1] == list(range((N - 1) % 7 + 1))
