"""``delete_fits_table_rows`` runs its file rewrite without holding the GIL.

Deleting rows near the start of a table shifts every later row, which is pure
file I/O. The native caches of the path are dropped once the rewrite is done, so
a read that ran meanwhile cannot leave a stale row count.
"""

from __future__ import annotations

import sys
import threading
import time

import numpy as np

import torchfits
import torchfits._C as cpp

N_ROWS = 2_000_000
N_DELETES = 20


def test_delete_rows_lets_other_threads_run(tmp_path) -> None:
    path = str(tmp_path / "big.fits")
    torchfits.write(path, {"a": np.arange(N_ROWS, dtype=np.int64)}, overwrite=True)

    ticks: list[float] = []
    calls: list[tuple[float, float]] = []
    stop = threading.Event()

    def ticker() -> None:
        while not stop.is_set():
            ticks.append(time.perf_counter())

    # A short switch interval bounds how long the ticker can keep the GIL
    # around the edges of the call, so the window checked below is the call.
    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-4)
    t = threading.Thread(target=ticker)
    t.start()
    try:
        time.sleep(0.01)
        # A single one can end before the other thread gets a processor.
        for _ in range(N_DELETES):
            start = time.perf_counter()
            cpp.delete_fits_table_rows(path, 1, 1, 1)
            calls.append((start, time.perf_counter()))
    finally:
        stop.set()
        t.join()
        sys.setswitchinterval(old_interval)

    def runs_during(start: float, end: float) -> bool:
        # Ignore the edges, where the ticker may run before the native call takes
        # (or after it gives back) the GIL even when the call holds it throughout.
        margin = min(0.002, (end - start) / 4)
        return any(start + margin < x < end - margin for x in ticks)

    assert any(runs_during(*call) for call in calls), "no other thread ran"

    assert torchfits.read_nrows(path, 1) == N_ROWS - N_DELETES
    got = cpp.read_fits_table_rows(path, 1, ["a"], 1, 3, False)["a"]
    assert got.tolist() == [N_DELETES, N_DELETES + 1, N_DELETES + 2]
