"""Threads that change the same file at the same time.

Handles that write to one file share its state in the library underneath, so two
threads that did it at once ended the process, or lost what the other had written.
"""

import subprocess
import sys
import textwrap

import pytest

SCRIPT = textwrap.dedent(
    """
    import sys, threading
    import torch, torchfits

    path, what = sys.argv[1:]
    THREADS, TIMES = 4, 40
    if what in ("rows", "cells"):
        torchfits.table.write(path, {"a": torch.zeros(5, dtype=torch.int64), "v": [torch.arange(2)] * 5})
    else:
        torchfits.write(path, torch.zeros(30, 40))

    def change(thread, time):
        number = 1 + thread * TIMES + time
        if what == "rows":
            rows = {"a": torch.full((3,), number), "v": [torch.full((4,), number)] * 3}
            with torchfits.open(path) as file:
                file[1].append_rows_file(rows)
        elif what == "cells":
            with torchfits.open(path) as file:
                file[1].update_rows_file({"a": torch.full((1,), number)}, slice(thread, thread + 1))
        elif what == "hdus":
            torchfits.insert_hdu(path, torch.full((3, 3), number), index=1)
        else:
            torchfits.update_header(path, {f"KEY{number}": number})
            torchfits.write_subset(path, torch.full((5, 40), float(number)), (thread * 5, 0))

    failures = []

    def loop(thread):
        try:
            for time in range(TIMES):
                change(thread, time)
        except Exception as error:
            failures.append(error)

    sys.setswitchinterval(1e-5)
    threads = [threading.Thread(target=loop, args=(i,)) for i in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures, failures[0]

    numbers = set(range(1, 1 + THREADS * TIMES))
    last = [(thread + 1) * TIMES for thread in range(THREADS)]
    if what == "rows":
        table = torchfits.table.read_torch(path, hdu=1)
        assert len(table["a"]) == 5 + 3 * len(numbers)
        assert set(table["a"][5:].tolist()) == numbers
        for a, v in zip(table["a"][5:], table["v"][5:]):
            assert v.tolist() == [int(a)] * 4
    elif what == "cells":
        assert torchfits.table.read_torch(path, hdu=1)["a"][:THREADS].tolist() == last
    elif what == "hdus":
        n = torchfits.read_num_hdus(path)
        assert {int(torchfits.read(path, i)[0, 0]) for i in range(1, n)} == numbers
    else:
        header = torchfits.read_header(path)
        assert all(header[f"KEY{number}"] == number for number in numbers)
        assert torchfits.read(path)[: 5 * THREADS : 5, 7].tolist() == last
    """
)


@pytest.mark.parametrize("what", ["rows", "cells", "hdus", "header"])
def test_no_change_is_lost(tmp_path, what):
    args = [sys.executable, "-c", SCRIPT, str(tmp_path / "file.fits"), what]
    done = subprocess.run(args, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
