"""An open list of HDUs goes to a worker that is started fresh, and copies of it."""

import copy
import multiprocessing
import os
import pickle
import sys
import threading

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

import torchfits
from torchfits import FileChangedError, HDUList, TensorHDU
from torchfits._io_engine import _file_ops


def through_pickle(thing):
    return pickle.loads(pickle.dumps(thing))


COPIES = pytest.mark.parametrize("copied", [through_pickle, copy.deepcopy])


@pytest.fixture
def path(tmp_path):
    path = str(tmp_path / "file.fits")
    torchfits.write(path, torch.arange(12.0).reshape(3, 4), header={"OBJECT": "M 31"})
    pixels = torch.arange(30, dtype=torch.int32).reshape(5, 6)
    torchfits.insert_hdu(path, pixels, index=1, compress="RICE")
    table = str(tmp_path / "table.fits")
    torchfits.table.write(table, {"A": torch.arange(7), "S": list("abcdefg")})
    with torchfits.open(path) as images, torchfits.open(table) as tables:
        torchfits.write(path, HDUList([*images, tables[1]]), overwrite=True)
    return path


def check(hdus):
    assert hdus[0].header["OBJECT"] == "M 31"
    assert hdus[0].data[1:3, 2:4].tolist() == [[6.0, 7.0], [10.0, 11.0]]
    assert hdus[1].to_tensor().tolist() == torch.arange(30).reshape(5, 6).tolist()
    assert hdus[2].read()["A"].tolist() == list(range(7))
    assert len(hdus[2]) == 7


@COPIES
@pytest.mark.parametrize("is_in_use", [False, True])
def test_a_copy_reads_the_file(path, copied, is_in_use):
    with torchfits.open(path) as hdus:
        hdus[0].header["NEW"] = 5  # which is only in memory
        if is_in_use:
            check(hdus)
        other = copied(hdus)
        assert other[0].header["NEW"] == 5
        check(other)
        del other[0].header["NEW"]
        assert hdus[0].header["NEW"] == 5
        for n in range(3):
            alone = copied(hdus[n])
            assert type(alone) is type(hdus[n])
        assert copied(hdus[1]).data[0:2, 0:2].tolist() == [[0, 1], [6, 7]]
        other.close()
        check(hdus)
    check(copied(torchfits.open(path)))


@COPIES
def test_pixels_and_readers(path, copied):
    pixels = torchfits.open(path)[0].data
    expected = pixels[0:2, 1:3]
    for _ in range(2):
        pixels = copied(pixels)
        assert torch.equal(pixels[0:2, 1:3], expected)
        assert pixels.shape == (3, 4)
    for hdu in (0, 1):
        with torchfits.open_subset_reader(path, hdu) as reader:
            other = copied(reader)
            box = reader.read_subset(1, 0, 3, 2)
            assert torch.equal(other.read_subset(1, 0, 3, 2), box)
            other.close()
            assert torch.equal(reader.read_subset(1, 0, 3, 2), box)
        with pytest.raises(RuntimeError, match="closed"):
            copied(reader)


@COPIES
def test_a_copy_of_a_closed_list_is_closed(path, copied):
    with torchfits.open(path) as hdus:
        pass
    with pytest.raises(RuntimeError, match="closed"):
        copied(hdus)[0].data[0:1, 0:1]


@COPIES
def test_a_copy_follows_the_changes_of_this_process(path, copied):
    other = copied(torchfits.open(path))
    torchfits.insert_hdu(path, torch.zeros(9, 9), index=1)
    check(other)
    torchfits.delete_hdu(path, 2)
    with pytest.raises(FileChangedError, match="has removed HDU 1"):
        other[1].to_tensor()
    assert other[2].read()["A"].tolist() == list(range(7))


@pytest.mark.parametrize("copied", [pickle.dumps, copy.deepcopy])
def test_a_copy_waits_for_the_end_of_a_change(path, tmp_path, copied):
    """Nobody told a copy from the middle of a change when that was over. It took the
    file for the right one that was there when somebody first read from it."""
    another = str(tmp_path / "another.fits")
    torchfits.write(another, torch.full((3, 4), 99.0))
    begins, goes_on = threading.Event(), threading.Event()

    def change():
        with _file_ops._our_change_of(os.path.realpath(path)):
            begins.set()
            goes_on.wait(60)
            torchfits.update_header(path, {"NEW": 5}, hdu=0)

    with torchfits.open(path) as hdus:
        copies = []
        threads = [
            threading.Thread(target=change),
            threading.Thread(target=lambda: copies.append(copied(hdus))),
        ]
        threads[0].start()
        begins.wait(60)
        threads[1].start()
        threads[1].join(0.2)
        goes_on.set()
        for thread in threads:
            thread.join()
        check(hdus)
        if copied is pickle.dumps:
            copies = [pickle.loads(copies[0]) for _ in range(2)]
        check(copies[0])
        os.replace(another, path)  # as another program does it
        for wrong in (hdus, *copies):
            with pytest.raises(FileChangedError):
                wrong[0].to_tensor()


@COPIES
def test_copies_while_threads_read(tmp_path, copied):
    """RuntimeError: dictionary changed size during iteration."""
    path = str(tmp_path / "many.fits")
    numbers = range(200)
    torchfits.write(path, HDUList([TensorHDU(torch.full((2,), n)) for n in numbers]))
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        for n in range(5):
            hdus = torchfits.open(path)
            os.utime(path, (n, n))  # so each HDU looks if it is the same
            readers = [
                threading.Thread(target=lambda: [hdu.to_tensor() for hdu in hdus])
                for _ in range(3)
            ]
            for thread in readers:
                thread.start()
            while any(thread.is_alive() for thread in readers):
                assert copied(hdus)[7].to_tensor().tolist() == [7, 7]
            for thread in readers:
                thread.join()
    finally:
        sys.setswitchinterval(interval)


@pytest.mark.parametrize("change", ["another file", "another HDU in front"])
def test_the_copy_of_a_reader_whose_file_has_changed(path, tmp_path, change):
    with torchfits.open_subset_reader(path, 1) as reader:
        expected = reader(0, 0, 3, 2)
        sent, other = pickle.dumps(reader), copy.deepcopy(reader)
        assert torch.equal(pickle.loads(sent)(0, 0, 3, 2), expected)
        if change == "another file":
            another = str(tmp_path / "another.fits")
            torchfits.write(another, torch.ones(3, 4))
            torchfits.insert_hdu(another, torch.ones(5, 6), index=1)
            os.replace(another, path)
        else:
            torchfits.insert_hdu(path, torch.ones(5, 6), index=1)
        for open_again in (pickle.loads, copy.deepcopy):
            with pytest.raises(FileChangedError, match="since its reader was opened"):
                open_again(sent if open_again is pickle.loads else reader)
        # Both go on with the file that they have open.
        assert torch.equal(other(0, 0, 3, 2), expected)
        assert torch.equal(reader(0, 0, 3, 2), expected)


@pytest.mark.parametrize("when", ["before", "after"])
def test_a_file_that_is_another_one_now(path, tmp_path, when):
    """The header in the list and the data in the file have to belong together, also if
    the file is replaced while the list is on its way."""
    hdus = torchfits.open(path)
    sent = pickle.dumps(hdus)
    new = str(tmp_path / "new.fits")
    torchfits.write(new, HDUList([TensorHDU(torch.ones(2, 2)), hdus[1]]))
    other = pickle.loads(sent) if when == "before" else None
    os.replace(new, path)
    other = other or pickle.loads(sent)
    with pytest.raises(FileChangedError, match="changed the header of HDU 0"):
        other[0].data[0:1, 0:1]
    assert other[1].to_tensor()[4, 5] == 29
    with pytest.raises(FileChangedError):
        other[2].read()


class OfOneList(Dataset):
    def __init__(self, hdus):
        self.hdus = hdus

    def __len__(self):
        return 12

    def __getitem__(self, index):
        image, _, table = self.hdus
        row, column = divmod(index, 4)
        pixel = image.data[row : row + 1, column : column + 1]
        return os.getpid(), pixel.item(), table.read()["A"][index % 7].item()


@pytest.mark.parametrize("how", multiprocessing.get_all_start_methods())
def test_workers_of_every_kind(path, how):
    """`spawn` is what Python takes on a Mac. The list could not go there."""
    with torchfits.open(path) as hdus:
        data = OfOneList(hdus)
        assert data[5][1:] == (5.0, 5)  # so its file is open
        loader = DataLoader(
            data, batch_size=2, num_workers=2, multiprocessing_context=how
        )
        batches = list(loader)
    assert os.getpid() not in {pid for pids, *_ in batches for pid in pids.tolist()}
    assert torch.cat([pixels for _, pixels, _ in batches]).tolist() == list(range(12))
    assert torch.cat([a for *_, a in batches]).tolist() == [n % 7 for n in range(12)]
