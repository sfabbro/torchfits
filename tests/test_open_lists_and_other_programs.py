"""An open list of HDUs notices what other programs do to its file, also after a change by
this process, and never gives the pixels of one HDU under the header of another."""

from __future__ import annotations

import os
import random
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

import _fuzz
import torchfits
from torchfits import FileChangedError, HDUList, TableHDU, TensorHDU
from torchfits.hdu import Header

fits = pytest.importorskip("astropy.io.fits")

HOWS: dict[str, Callable[[TensorHDU], Any]] = {
    "to_tensor": lambda hdu: hdu.to_tensor(),
    "a part": lambda hdu: hdu.data[1:2, 1:2],
    "data[...]": lambda hdu: hdu.data[...],
    "chunks": lambda hdu: next(iter(hdu.chunks((2, 4)))),
}


def image(value: float, **cards: object) -> TensorHDU:
    pixels = torch.full((3, 4), float(value))
    return TensorHDU(pixels, header=Header({"ID": int(value), **cards}))


def rows(value: float) -> TableHDU:
    return TableHDU({"A": torch.full((5,), float(value))}, header=Header({"ID": value}))


@pytest.fixture
def path(tmp_path: Path) -> str:
    path = str(tmp_path / "file.fits")
    torchfits.write(path, HDUList([image(0), image(1), image(2), rows(3)]))
    return path


def by_astropy(path: str, change: Callable[[Any], None]) -> None:
    """What another program does: it writes a new file with this name."""
    with fits.open(path, memmap=False) as hdus:
        change(hdus)
        hdus.writeto(path, overwrite=True)


def insert(hdus: Any) -> None:
    hdus.insert(1, fits.ImageHDU(torch.full((3, 4), 50.0).numpy()))


def check(
    kept: HDUList, changed: set[int], values: dict[int, float] | None = None
) -> None:
    """Images give what is in the file, or the error. Never the pixels of another one."""
    for n in range(3):
        for how, read in HOWS.items():
            if n in changed:
                with pytest.raises(FileChangedError, match=f"HDU {n} .*open it again"):
                    read(kept[n])
            else:
                expected = (values or {}).get(n, float(n))
                assert read(kept[n]).unique().tolist() == [expected], (n, how)
    if 3 in changed:
        with pytest.raises(FileChangedError):
            kept[3].read()
    else:
        assert kept[3].read()["A"].tolist() == [float((values or {}).get(3, 3))] * 5


def add_a_card(path: str) -> None:
    torchfits.update_header(path, {"X": 1}, hdu=0)


def add_many_cards(path: str) -> None:
    torchfits.update_header(path, {f"X{n}": n for n in range(80)}, hdu=0)


def write_pixels(path: str) -> None:
    torchfits.write_subset(path, torch.full((3, 4), 2.0), (0, 0), hdu=2)


def add_and_remove(path: str) -> None:
    torchfits.insert_hdu(path, torch.zeros(3, 3), index=0)
    torchfits.delete_hdu(path, 0)


def fail(path: str) -> None:
    with pytest.raises(Exception):
        torchfits.table.append_rows(path, {"NOT THERE": [1]}, hdu=3)


OURS = [None, add_a_card, add_many_cards, write_pixels, add_and_remove, fail]


@pytest.mark.parametrize("is_read_before", [False, True])
@pytest.mark.parametrize(
    "ours", OURS, ids=lambda it: getattr(it, "__name__", "nothing")
)
def test_another_program_after_our_change(path: str, ours: Any, is_read_before: bool):
    """After any change of its own, a list took what stood at the old place."""
    kept = torchfits.open(path)
    if is_read_before:
        check(kept, set())
    if ours is not None:
        ours(path)
        check(kept, set())
        ours(path)
    by_astropy(path, insert)
    check(kept, {1, 2, 3})
    # The other program takes it out again, and writes other pixels.
    by_astropy(path, lambda hdus: hdus.pop(1))

    def double(hdus: Any) -> None:
        hdus[2].data = hdus[2].data * 0 + 2.5

    by_astropy(path, double)
    check(kept, set(), {2: 2.5})


@pytest.mark.parametrize("ours", OURS[1:], ids=lambda it: it.__name__)
def test_another_program_before_our_change(path: str, ours: Any):
    """Our change must not hide that of another program."""
    kept = torchfits.open(path)

    def change(hdus: Any) -> None:
        hdus[1].header["NEW"] = 1
        hdus[1].data = hdus[1].data * 0 + 70

    by_astropy(path, change)
    ours(path)
    check(kept, {1})
    ours(path)
    check(kept, {1})
    assert float(torchfits.open(path)[1].to_tensor()[0, 0]) == 70


@pytest.mark.parametrize("change", [insert, None])
def test_another_program_right_after_our_change(path, monkeypatch, change):
    """Nobody can tell what is new in the file if it changes while this process looks at
    what it has done, so it looks at the headers once more."""
    from torchfits._hdu import open_file

    kept, looks, read_headers = torchfits.open(path), [], open_file.read_headers

    def and_another_program(name: str) -> Any:
        looks.append(read_headers(name))
        if len(looks) == 1:
            by_astropy(path, change or (lambda hdus: None))
        return looks[-1]

    monkeypatch.setattr(open_file, "read_headers", and_another_program)
    torchfits.update_header(path, {"X": 1}, hdu=0)
    check(kept, set() if change is None else {1, 2, 3})
    assert len(looks) > 1


def test_a_file_that_is_gone_after_our_change(path, monkeypatch):
    """Another program puts a file with other HDUs into its place later."""
    from torchfits._hdu import open_file

    kept, read_headers = torchfits.open(path), open_file.read_headers
    monkeypatch.setattr(
        open_file, "read_headers", lambda name: os.unlink(name) or 1 / 0
    )
    torchfits.update_header(path, {"X": 1}, hdu=0)
    monkeypatch.setattr(open_file, "read_headers", read_headers)
    with pytest.raises(FileNotFoundError):
        kept[1].to_tensor()
    torchfits.write(path + ".new", HDUList([image(0), image(5), image(2)]))
    os.rename(path + ".new", path)
    check(kept, {1, 3})


def test_a_file_that_is_replaced_twice(path: str, tmp_path: Path):
    """The second time, the list still read the file of the first time."""
    kept = torchfits.open(path)
    new = str(tmp_path / "new.fits")

    def put(*hdus: Any) -> None:
        torchfits.write(new, HDUList(list(hdus)), overwrite=True)
        os.replace(new, path)

    put(image(0), image(9), image(1), image(2), rows(3))
    check(kept, {1, 2, 3})
    put(image(0), image(1), image(2.5), rows(3))
    check(kept, set(), {2: 2.5})
    put(image(0), image(1), image(2), rows(3))
    check(kept, set())


def test_several_with_the_same_header(tmp_path: Path):
    """With one HDU more, nobody can tell which of them is which."""
    path = str(tmp_path / "same.fits")
    same = [TensorHDU(torch.full((3, 4), float(n))) for n in range(3)]
    torchfits.write(path, HDUList([*same, rows(3)]))
    for ours in (None, add_a_card):
        kept = torchfits.open(path)
        if ours is not None:
            ours(path)
        by_astropy(path, insert)
        with pytest.raises(FileChangedError):
            kept[2].to_tensor()
        by_astropy(path, lambda hdus: hdus.pop(1))
        assert kept[2].to_tensor().unique().tolist() == [2.0]


def test_two_lists_and_one_is_written_over_the_file(path: str):
    """The other one lost all of its HDUs, although they are in the new file."""
    one, other = torchfits.open(path), torchfits.open(path)
    HDUList([one[0], one[3], one[2]]).write(path, overwrite=True)
    check(other, {1})
    assert one[2].to_tensor().unique().tolist() == [2.0]
    # Now the first list gives an HDU another header. For the other, it is another HDU.
    one[0].header["NEW"] = 1
    HDUList([one[0], one[2], one[3]]).write(path, overwrite=True)
    check(other, {0, 1})
    by_astropy(path, insert)
    check(other, {0, 1, 2, 3})


CHILD = """
import os, signal, sys, threading, time, warnings
import torch, torchfits
from torchfits import FileChangedError
warnings.simplefilter("ignore")  # Python warns about threads and forks
path, end = sys.argv[1], time.monotonic() + float(sys.argv[2])
kept, stop = torchfits.open(path), threading.Event()

def read():
    while not stop.is_set():
        assert kept[2].data[0:2, 0:2].unique().tolist() == [2.0]

def write():
    while not stop.is_set():
        torchfits.insert_hdu(path, torch.zeros(3, 3), index=1)
        torchfits.delete_hdu(path, 1)

threads = [threading.Thread(target=work, daemon=True) for work in (read, read, write)]
for thread in threads:
    thread.start()
said = {"right": 0, "changed": 0, "wrong": 0, "hung": 0}
while time.monotonic() < end:
    child = os.fork()
    if child == 0:
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(10)
        try:
            is_right = kept[2].data[0:1, 0:1].item() == 2.0
            os._exit(0 if is_right else 2)
        except FileChangedError:
            os._exit(1)
        except BaseException as error:
            os.write(2, repr(error).encode())
            os._exit(2)
    _, status = os.waitpid(child, 0)
    how = "hung" if os.WIFSIGNALED(status) else ("right", "changed", "wrong")[status >> 8]
    said[how] += 1
stop.set()
print(said["right"] + said["changed"] > 20, said["wrong"], said["hung"])
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_children_while_threads_read_and_change_the_file(path: str, tmp_path: Path):
    """They hung at the lock of the list, or read the pixels of another HDU."""
    script = tmp_path / "forks.py"
    script.write_text(CHILD)
    done = subprocess.run(
        [sys.executable, str(script), path, "4"],
        capture_output=True,
        text=True,
        timeout=100,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert done.stdout.split() == ["True", "0", "0"], done.stderr[-2000:]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_child_whose_parent_goes_on(path: str):
    kept = torchfits.open(path)
    add_a_card(path)
    (wait, go), (hear, say) = os.pipe(), os.pipe()
    child = os.fork()
    if child == 0:
        os.read(wait, 1)
        try:
            os.write(say, str(kept[2].to_tensor()[0, 0].item()).encode())
        except BaseException as error:
            os.write(say, type(error).__name__.encode())
        os._exit(0)
    torchfits.insert_hdu(path, torch.full((3, 4), 50.0), index=1)
    os.write(go, b"x")
    os.waitpid(child, 0)
    assert os.read(hear, 100) == b"FileChangedError"
    check(kept, set())
    for end in (wait, go, hear, say):
        os.close(end)


def test_threads_read_while_the_file_is_replaced(path: str, tmp_path: Path):
    """One thread closes the old file while another one still reads it."""
    kept, stop, wrong = torchfits.open(path), threading.Event(), []

    def read() -> None:
        while not stop.is_set():
            for n in (0, 1, 2):
                try:
                    found = float(kept[n].data[0:1, 0:1])
                except Exception as error:
                    found = error
                if found != n and not isinstance(found, FileChangedError):
                    wrong.append((n, found))

    threads = [threading.Thread(target=read) for _ in range(3)]
    for thread in threads:
        thread.start()
    states = [
        HDUList([image(0), image(9), image(1), image(2), rows(3)]),
        HDUList([image(0), image(1), image(2), rows(3)]),
    ]
    new, end = str(tmp_path / "new.fits"), time.monotonic() + 1.5
    while time.monotonic() < end:
        for state in states:
            torchfits.write(new, state, overwrite=True)
            os.replace(new, path)
    stop.set()
    for thread in threads:
        thread.join()
    assert not wrong, wrong[:3]


@pytest.mark.parametrize("seed", _fuzz.seeds(10))
def test_stories_of_two_programs(tmp_path, seed):
    """Both change the file in turns, while several lists of its HDUs are open. Each HDU
    has pixels that say which header is theirs."""
    rng, ids = random.Random(seed), iter(range(1, 100))
    path, lists, story = str(tmp_path / "file.fits"), [], [f"story {seed}"]

    def ours(hdu: int) -> Any:
        return rows(hdu) if hdu % 4 == 3 else image(hdu)

    def theirs(hdu: int) -> Any:
        header = fits.Header([("ID", hdu)])
        if hdu % 4 == 3:
            column = fits.Column("A", "E", array=[hdu] * 5)
            return fits.BinTableHDU.from_columns([column], header=header)
        kind = fits.CompImageHDU if hdu % 4 == 2 else fits.ImageHDU
        return kind(torch.full((3, 4), float(hdu)).numpy(), header)

    def write_again() -> None:
        kept = rng.choice(lists)
        try:
            kept.write(path, overwrite=True)
        except FileChangedError:
            story.append("refused")

    def insert_ours(at: int) -> None:
        hdu = next(ids)
        pixels, column = torch.full((3, 4), float(hdu)), torch.full((5,), float(hdu))
        data = {"A": column} if hdu % 4 == 3 else pixels
        torchfits.insert_hdu(path, data, index=at, header={"ID": hdu})

    def cards(name: str) -> dict[str, int]:
        return {f"{name}{n}": n for n in range(rng.choice([1, 40]))}

    changes: dict[str, Callable[[int], Any]] = {
        "open": lambda at: lists.append(torchfits.open(path)),
        "insert": lambda at: insert_ours(max(at, 1)),
        "delete": lambda at: at and torchfits.delete_hdu(path, at),
        "header": lambda at: torchfits.update_header(path, cards("X"), hdu=at),
        "write": lambda at: lists and write_again(),
        "their insert": lambda at: by_astropy(
            path, lambda hdus: hdus.insert(max(at, 1), theirs(next(ids)))
        ),
        "their delete": lambda at: at and by_astropy(path, lambda hdus: hdus.pop(at)),
        "their other": lambda at: (
            at
            and by_astropy(path, lambda hdus: hdus.__setitem__(at, theirs(next(ids))))
        ),
        "their header": lambda at: by_astropy(
            path, lambda hdus: hdus[at].header.update(cards("Y"))
        ),
        "their copy": lambda at: by_astropy(path, lambda hdus: None),
    }
    torchfits.write(path, HDUList([image(0), *(ours(next(ids)) for _ in range(3))]))
    right = 0
    for step in range(15):
        name = "open" if step == 0 else rng.choice(["open", *changes])
        count = torchfits.read_num_hdus(path)
        at = rng.randrange(1, count) if count > 1 else 0
        story.append(f"{name} {at}")
        changes[name](at)
        for kept in lists:
            for hdu in kept:
                try:
                    if isinstance(hdu, TensorHDU):
                        found = rng.choice(list(HOWS.values()))(hdu)
                    else:
                        found = hdu.read()["A"]
                except FileChangedError:
                    continue
                assert found.unique().tolist() == [hdu.header["ID"]], story
                right += 1
    assert right
