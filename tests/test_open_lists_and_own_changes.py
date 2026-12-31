"""An open list of HDUs knows where its HDUs are after this process has changed its file."""

from __future__ import annotations

import pickle
import threading
from pathlib import Path
from typing import Any

import pytest
import torch

import torchfits
from torchfits import FileChangedError, HDUList, TableHDU, TensorHDU
from torchfits._hdu.open_file import OpenFile
from torchfits._io_engine import caches
import os
import signal

fits = pytest.importorskip("astropy.io.fits")

NAMES = ["", "SCI", "ERR", "CAT", "NEXT"]


def image(value: float, name: str) -> TensorHDU:
    return TensorHDU(torch.full((3, 4), float(value)), header={"EXTNAME": name})


def rows(value: float, name: str) -> TableHDU:
    return TableHDU({"A": torch.full((5,), float(value))}, header={"EXTNAME": name})


@pytest.fixture
def path(tmp_path: Path) -> str:
    """Each HDU holds its own number. Their headers differ by the names only."""
    path = str(tmp_path / "file.fits")
    primary = TensorHDU(torch.full((3, 4), 0.0))
    others = [image(1, "SCI"), image(2, "ERR"), rows(3, "CAT"), rows(4, "NEXT")]
    torchfits.write(path, HDUList([primary, *others]))
    return path


def value_of(hdu: Any, *, in_parts: bool = True) -> float:
    if hasattr(hdu, "read"):
        assert hdu.to_arrow()["A"].to_pylist() == hdu.read()["A"].tolist()
        return float(hdu.read()["A"][0])
    found = float(hdu.to_tensor()[0, 0])
    assert float(hdu.data[1:2, 1:2]) == found == float(hdu.data[...][0, 0])
    if in_parts:
        assert float(next(iter(hdu.chunks((1,))))[0, 0]) == found
    return found


def in_file(path: str) -> list[tuple[str, float]]:
    """What Astropy finds, by name."""
    with fits.open(path) as hdus:
        return [
            (hdu.name, float(hdu.data["A"][0] if hdu.is_image is False else 0))
            if not hdu.is_image
            else (hdu.name, float(hdu.data[0, 0]) if hdu.data is not None else -1)
            for hdu in hdus
        ]


@pytest.mark.parametrize("is_read_before", [False, True])
def test_a_list_in_another_order_over_its_own_file(path: str, is_read_before: bool):
    """The second time, the data of two HDUs were swapped."""
    kept = torchfits.open(path)
    if is_read_before:
        assert [value_of(hdu) for hdu in kept] == [0, 1, 2, 3, 4]
    order = [0, 2, 4, 1, 3]
    turned = HDUList([kept[n] for n in order])
    expected = [(NAMES[n] or "PRIMARY", float(n)) for n in order]
    for _ in range(3):
        turned.write(path, overwrite=True)
        assert in_file(path) == expected
        assert [value_of(hdu) for hdu in turned] == order
        assert [value_of(hdu) for hdu in kept] == [0, 1, 2, 3, 4]


def test_a_list_with_fewer_hdus_and_a_new_primary(path: str):
    kept = torchfits.open(path)
    before = [value_of(hdu) for hdu in kept]
    # A table cannot be the first HDU, so an empty one comes before it.
    HDUList([kept[3], kept[1]]).write(path, overwrite=True)
    assert [name for name, _ in in_file(path)] == ["PRIMARY", "CAT", "SCI"]
    assert (value_of(kept[3]), value_of(kept[1])) == (before[3], before[1])
    for gone in (0, 2, 4):
        with pytest.raises(FileChangedError, match=f"HDU {gone} .* open it again"):
            value_of(kept[gone])
    HDUList([kept[1], kept[3]]).write(path, overwrite=True)
    assert in_file(path)[-2:] == [("SCI", 1.0), ("CAT", 3.0)]
    with pytest.raises(FileChangedError):
        kept.write(path, overwrite=True)
    assert in_file(path)[-2:] == [("SCI", 1.0), ("CAT", 3.0)]


@pytest.mark.parametrize("index", [0, 1, 3, 5])
@pytest.mark.parametrize("is_read_before", [False, True])
def test_a_new_hdu(path: str, index: int, is_read_before: bool):
    kept = torchfits.open(path)
    if is_read_before:
        assert [value_of(hdu) for hdu in kept] == [0, 1, 2, 3, 4]
    for times in range(1, 3):
        torchfits.insert_hdu(path, torch.full((3, 4), 9.0), index=index)
        assert [value_of(hdu) for hdu in kept] == [0, 1, 2, 3, 4]
        assert len(torchfits.open(path)) == 5 + times
    copy = pickle.loads(pickle.dumps(kept[3]))
    assert value_of(copy) == 3
    assert kept[3]._source_hdu == copy._source_hdu == 3 + 2 * (index <= 3)


@pytest.mark.parametrize("gone", [0, 1, 2, 3, 4])
def test_an_hdu_that_goes(path: str, gone: int):
    kept = torchfits.open(path)
    torchfits.delete_hdu(path, gone)
    for n, hdu in enumerate(kept):
        if n != gone:
            assert value_of(hdu) == n
            continue
        with pytest.raises(FileChangedError, match=f"HDU {n} .* open it again") as info:
            value_of(hdu)
        assert info.value.path == path
    if gone == 2:
        torchfits.insert_hdu(path, torch.full((3, 4), 9.0), index=2)
        with pytest.raises(FileChangedError):
            value_of(kept[2])
        assert value_of(kept[3]) == 3


def test_an_hdu_that_another_one_replaces(path: str):
    kept = torchfits.open(path)
    torchfits.replace_hdu(path, "SCI", torch.full((3, 4), 9.0))
    with pytest.raises(FileChangedError):
        value_of(kept[1])
    assert value_of(kept[2]) == 2 and value_of(kept[3]) == 3


@pytest.mark.parametrize("how", ["write", "table.write", "writer", "stream", "gone"])
def test_another_file_with_the_name(path: str, how: str):
    """Before, the new HDUs were taken for the old ones."""
    kept = torchfits.open(path)
    assert value_of(kept[1]) == 1 and value_of(kept[3]) == 3
    table = {"A": torch.full((5,), 9.0)}
    if how == "gone":
        Path(path).unlink()
    if how in ("write", "gone"):
        others = [image(7, "SCI"), image(8, "SCI"), rows(9, "CAT")]
        torchfits.write(path, HDUList(others), overwrite=True)
    elif how == "table.write":
        torchfits.table.write(path, table, overwrite=True)
    elif how == "writer":
        with torchfits.table.writer(path, overwrite=True) as out:
            out.write(table)
    else:
        with torchfits.image.writer(path, (3, 4), torch.float32, overwrite=True) as out:
            out.write(torch.full((3, 4), 9.0))
    for n in (0, 1, 3):
        with pytest.raises(FileChangedError, match=f"HDU {n} .* open it again"):
            value_of(kept[n])


def test_changes_that_move_nothing(path: str):
    kept = torchfits.open(path)
    assert value_of(kept[1]) == 1
    torchfits.write_subset(path, torch.full((3, 4), 5.0), (0, 0), hdu=1)
    torchfits.update_header(path, {"NOTE": "x" * 60}, hdu=1)
    torchfits.table.append_rows(path, {"A": torch.ones(2)}, hdu=3)
    torchfits.table.insert_column(path, "B", torch.arange(7), hdu=3)
    assert value_of(kept[1]) == 5
    assert kept[3].read(columns=["A"])["A"].tolist() == [3.0] * 5 + [1.0] * 2
    assert value_of(kept[4]) == 4


def test_a_table_of_a_closed_list(path: str):
    with torchfits.open(path) as hdus:
        table, pixels = hdus["CAT"], hdus["SCI"]
        view = pixels.data
        assert value_of(table) == 3 and value_of(pixels) == 1
    torchfits.insert_hdu(path, torch.full((3, 4), 9.0), index=1)
    assert value_of(table) == 3
    for ask in (pixels.to_tensor, lambda: view[0:1, 0:1], lambda: view[...]):
        with pytest.raises(RuntimeError, match="closed"):
            ask()
    torchfits.delete_hdu(path, "CAT")
    with pytest.raises(FileChangedError):
        table.read()


def test_only_lists_that_somebody_has_are_known(path: str):
    import gc

    gc.collect()
    caches._open_hdulist_registry.clear()
    with torchfits.open(path) as hdus:
        table = hdus["CAT"]
        assert caches.open_files_of(path)
    del hdus
    gc.collect()
    assert caches.open_files_of(path)  # because of the table
    del table
    gc.collect()
    assert not caches.open_files_of(path)
    assert not caches._open_hdulist_registry


@pytest.mark.parametrize("change", ["insert", "delete", "write", "another list"])
def test_a_read_in_the_moment_in_which_the_places_change(path, change, monkeypatch):
    """It looked for the new place of an HDU in the old file, or said that this program
    had removed it."""
    kept, wrong, threads = torchfits.open(path), [], []
    follow = OpenFile.follow

    def pixel(n: int) -> float:  # from the file that is open
        return float(kept[n].data[1:2, 1:2])

    assert [pixel(n) for n in (0, 1, 2)] == [0, 1, 2]

    def read(n: int) -> None:
        try:
            found = pixel(n)
        except Exception as error:
            found = error
        if found != n:
            wrong.append((n, found))

    def and_read(file: OpenFile) -> None:
        for step in (lambda: None, lambda: follow(file)):
            step()
            new = [threading.Thread(target=read, args=(n,)) for n in (0, 1, 2)]
            threads.extend(new)
            for thread in new:
                thread.start()
            for thread in new:
                thread.join(0.05)  # it may have to wait for the end of the change

    monkeypatch.setattr(OpenFile, "follow", and_read)
    if change == "insert":
        torchfits.insert_hdu(path, torch.full((3, 4), 9.0), index=1)
    elif change == "delete":
        torchfits.delete_hdu(path, 3)
    else:
        source = kept if change == "write" else torchfits.open(path)
        HDUList([source[n] for n in (0, 4, 2, 3, 1)]).write(path, overwrite=True)
    for thread in threads:
        thread.join()
    assert threads and not wrong


def test_threads_that_read_while_another_one_moves_the_hdus(path: str):
    kept, stop, wrong = torchfits.open(path), threading.Event(), []

    def read() -> None:
        while not stop.is_set():
            for n in (1, 2, 3, 4):
                try:
                    found = value_of(kept[n], in_parts=False)
                except Exception as error:
                    found = error
                if found != n:
                    wrong.append((n, found))
                    return

    threads = [threading.Thread(target=read) for _ in range(3)]
    for thread in threads:
        thread.start()
    try:
        for _ in range(40):
            torchfits.insert_hdu(path, torch.full((3, 4), 9.0), index=1)
            torchfits.update_header(path, {"NOTE": "x" * 60}, hdu=2)
            torchfits.delete_hdu(path, 1)
            HDUList([kept[n] for n in (0, 4, 2, 3, 1)]).write(path, overwrite=True)
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    assert not wrong


@pytest.mark.parametrize("ask", ["the open file", "the name", "a path"])
def test_changes_that_come_one_after_the_other_wait_for_a_read(path: str, ask: str):
    """A read of a large image began again after each of them, and never ended."""
    from torchfits._io_engine.one_version import of_one_version

    kept, threads = torchfits.open(path), []
    opened = kept._lazy_handle

    def change() -> None:
        torchfits.update_header(path, {"NOTE": len(threads)}, hdu=2)

    def pixels() -> float:
        if len(threads) < 20:
            threads.append(threading.Thread(target=change))
            threads[-1].start()
            threads[-1].join(0.3)  # it is over long before, unless it has to wait
        if ask == "the open file":
            return float(kept[1].data[1:2, 1:2])
        return float(torchfits.read_tensor(path, "SCI")[1, 1])

    if ask == "a path":
        assert of_one_version(path, pixels) == 1
    else:
        assert opened.read(1, pixels, by_name=ask == "the name") == 1
    for thread in threads:
        thread.join(30)
        assert not thread.is_alive()
    assert 2 <= len(threads) <= 5
    assert torchfits.read_header(path, 2)["NOTE"] >= 1
    assert value_of(kept[1]) == 1 and value_of(kept[2]) == 2


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")
def test_a_child_while_threads_change_the_file(path: str):
    kept, stop = torchfits.open(path), threading.Event()

    def change() -> None:
        while not stop.is_set():
            torchfits.insert_hdu(path, torch.full((3, 4), 9.0), index=1)
            torchfits.delete_hdu(path, 1)

    thread = threading.Thread(target=change)
    thread.start()
    try:
        for _ in range(10):
            child = os.fork()
            if child == 0:
                signal.alarm(30)
                try:
                    kept[2].to_tensor()
                    kept[2].data[0:1, 0:1]
                except RuntimeError:
                    pass  # it does not know where the HDU went
                os._exit(0)
            assert os.waitpid(child, 0)[1] == 0
    finally:
        stop.set()
        thread.join()
