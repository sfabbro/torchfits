"""Several programs that change one file at the same time.

Native code locks a file while it changes it in its place. Python locks it as well while
it makes a copy that takes its place, or a change that another program makes meanwhile
would be gone with the old file.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
import threading
import time

import numpy as np
import pytest
import torch

import torchfits
import torchfits.table as T
from _sums import without_sums
from torchfits import _native
from torchfits._io_engine import _file_ops

TIMES = 10
# The change number i of a file, for each program.
CHANGES = {
    "in its place": "T.append_rows(path, {'N': [i]}, hdu=1)",
    "row in a copy": "T.append_rows(path, {'N': [100 + i]}, hdu=1, atomic=True)",
    "card": "torchfits.update_header(path, {f'KEY{i}': i}, history=['step'] * 40)",
    "column": "T.insert_column(path, f'C{i}', [i] * 3, hdu=2)",
    "hdu": "torchfits.insert_hdu(path, torch.full((3,), i), index=3)",
    "table": "with T.writer(path, append=True) as new: new.write({'T': [i]})",
}
SCRIPT = textwrap.dedent(
    """
    import os, sys, time
    import torch, torchfits
    import torchfits.table as T

    path, count, change = sys.argv[1:]
    print("ready", flush=True)
    sys.stdin.readline()
    for i in range(int(count)):
        exec(change)
    """
)


@pytest.fixture
def path(tmp_path) -> str:
    path = str(tmp_path / "file.fits")
    torchfits.write(path, torch.zeros(3, 4))
    torchfits.insert_hdu(path, {"N": torch.tensor([-1])}, index=1)
    torchfits.insert_hdu(path, {"C": torch.tensor([1, 2, 3])}, index=2)
    return path


def test_no_change_of_another_program_is_lost(path):
    programs = [
        subprocess.Popen(
            [sys.executable, "-c", SCRIPT, path, str(TIMES), change],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for change in CHANGES.values()
    ]
    for program in programs:
        assert program.stdout is not None
        assert program.stdout.readline() == "ready\n"
    for program in programs:
        assert program.stdin is not None
        program.stdin.write("\n")
        program.stdin.flush()
    errors = [program.communicate(timeout=120)[1] for program in programs]
    assert not any(program.returncode for program in programs), "\n".join(errors)

    expected = {-1, *range(TIMES), *range(100, 100 + TIMES)}
    rows = T.read(path, hdu=1)["N"].to_pylist()
    assert sorted(rows) == sorted(expected)
    header = torchfits.read_header(path)
    assert [header[f"KEY{i}"] for i in range(TIMES)] == list(range(TIMES))
    assert header.get_history() == ["step"] * 40 * TIMES
    columns = T.read(path, hdu=2).to_pydict()
    assert columns == {"C": [1, 2, 3], **{f"C{i}": [i] * 3 for i in range(TIMES)}}
    images, tables = [], []
    for hdu in range(3, torchfits.read_num_hdus(path)):
        if torchfits.read_header(path, hdu)["XTENSION"] == "IMAGE":
            images.append(int(torchfits.read(path, hdu=hdu)[0]))
        else:
            tables += T.read(path, hdu=hdu)["T"].to_pylist()
    assert sorted(images) == sorted(tables) == list(range(TIMES))


IN_A_COPY = {
    "insert_column": lambda path: T.insert_column(path, "D", [4, 5, 6], hdu=2),
    "replace_column": lambda path: T.replace_column(path, "C", [4, 5, 6], hdu=2),
    "insert_hdu": lambda path: torchfits.insert_hdu(path, torch.ones(2), index=1),
    "replace_hdu": lambda path: torchfits.replace_hdu(path, 1, torch.ones(2)),
    "delete_hdu": lambda path: torchfits.delete_hdu(path, 1),
    "long header": lambda path: torchfits.update_header(path, history=["x"] * 40),
}
# These happen in the file itself, unless somebody asks for a copy.
WITH_ATOMIC = {
    "append_rows": lambda path, **how: T.append_rows(path, {"C": [4]}, 2, **how),
    "insert_rows": lambda path, **how: T.insert_rows(
        path, {"C": [4]}, row=1, hdu=2, **how
    ),
    "update_rows": lambda path, **how: T.update_rows(
        path, {"C": [4]}, slice(1, 2), 2, **how
    ),
    "delete_rows": lambda path, **how: T.delete_rows(path, 1, hdu=2, **how),
    "rename_columns": lambda path, **how: T.rename_columns(path, {"C": "D"}, 2, **how),
    "drop_columns": lambda path, **how: T.drop_columns(path, ["C"], 2, **how),
    "update_header": lambda path, **how: torchfits.update_header(
        path, {"KEY": 1}, hdu=2, **how
    ),
    "write_checksums": lambda path, **how: torchfits.write_checksums(path, 2, **how),
    "write_subset": lambda path, **how: torchfits.write_subset(
        path, torch.ones(2, 2), (0, 1), **how
    ),
}


@pytest.mark.parametrize("name", [*IN_A_COPY, *WITH_ATOMIC])
def test_a_change_in_a_copy_waits_for_others(path, name, monkeypatch):
    monkeypatch.setattr(_file_ops, "PATIENCE_S", 0.02)

    def change():
        if name in IN_A_COPY:
            IN_A_COPY[name](path)
        else:
            WITH_ATOMIC[name](path, atomic=True)

    with open(path, "rb") as file:
        before = file.read()
    # What a program has while it changes the file in its place.
    other = _native.hold_file(path, 0.0)
    if other is None:
        pytest.skip("this system has no locks")
    with pytest.raises(RuntimeError, match="somebody else is changing it"):
        change()
    assert os.listdir(os.path.dirname(path)) == ["file.fits"]
    with open(path, "rb") as file:
        assert file.read() == before
    other.release()
    change()
    # The file with the lock has gone, and the new one is free.
    with open(path, "rb") as file:
        assert file.read() != before
    _native.hold_file(path, 0.0).release()


IN_ITS_PLACE = {
    "append_rows": lambda path: T.append_rows(path, {"C": [4]}, 2),
    "update_rows": lambda path: T.update_rows(path, {"C": [4]}, slice(1, 2), 2),
    "update_header": lambda path: torchfits.update_header(path, {"KEY": 1}, hdu=2),
    "write_subset": lambda path: torchfits.write_subset(path, torch.ones(2, 2), (0, 1)),
}


@pytest.mark.parametrize("name", IN_ITS_PLACE)
def test_a_change_in_its_place_waits_for_who_makes_a_copy(path, name):
    """The two had different locks once. A change that came between the copy and the
    moment when it took the place of the file was lost, about once in a thousand."""
    if _native.hold_file(path, 0.0) is None:
        pytest.skip("this system has no locks")
    change = threading.Thread(target=IN_ITS_PLACE[name], args=(path,))
    with open(path, "rb") as file:
        before = file.read()
    copy = path + ".new"
    with _file_ops.locked(path):
        change.start()
        shutil.copy(path, copy)
        time.sleep(0.05)
        assert change.is_alive()
        with open(path, "rb") as file:
            assert file.read() == before
        # Nobody who reads the file waits.
        assert T.read(path, hdu=2)["C"].to_pylist() == [1, 2, 3]
        os.replace(copy, path)
    change.join(30)
    assert not change.is_alive()
    with open(path, "rb") as file:
        assert file.read() != before


@pytest.mark.parametrize("name", WITH_ATOMIC)
def test_a_change_is_the_same_in_a_copy(path, name, tmp_path):
    other = str(tmp_path / "other.fits")
    with open(path, "rb") as file, open(other, "wb") as copy:
        copy.write(file.read())
    inodes = [os.stat(name).st_ino for name in (path, other)]
    WITH_ATOMIC[name](path)
    WITH_ATOMIC[name](other, atomic=True)
    with open(path, "rb") as one, open(other, "rb") as two:
        assert without_sums(one.read()) == without_sums(two.read())
    assert os.stat(path).st_ino == inodes[0]
    assert os.stat(other).st_ino != inodes[1]
    assert sorted(os.listdir(tmp_path)) == ["file.fits", "other.fits"]


@pytest.mark.parametrize("name", ["append_rows", "insert_rows", "update_rows"])
def test_a_change_without_room_leaves_the_file_as_it_was(tmp_path, name):
    resource = pytest.importorskip("resource")
    path = tmp_path / "file.fits"
    cells = [np.arange(i) for i in range(300)]
    T.write(str(path), {"C": np.arange(300), "V": cells})
    torchfits.insert_hdu(str(path), torch.ones(30, 40), index=2)
    before = path.read_bytes()
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    rows = {"C": np.arange(5), "V": [np.arange(4000)] * 5}
    resource.setrlimit(resource.RLIMIT_FSIZE, (len(before) + 3000, hard))
    try:
        with pytest.raises(RuntimeError, match="too large"):
            if name == "append_rows":
                T.append_rows(str(path), rows)
            elif name == "insert_rows":
                T.insert_rows(str(path), rows, row=7)
            else:
                T.update_rows(str(path), rows, slice(3, 8))
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    assert path.read_bytes() == before
