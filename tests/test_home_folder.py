"""``~`` is the home folder in every function that takes the name of a file.

The reads knew it, and ``open()``, ``open_image()`` and everything that writes looked for a
folder with the name ``~``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torchfits
from torchfits import data, table


@pytest.fixture
def home(tmp_path, monkeypatch):
    home, elsewhere = tmp_path / "home", tmp_path / "elsewhere"
    home.mkdir()
    elsewhere.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(elsewhere)
    torchfits.write(home / "a.fits", torch.ones(3, 3))
    table.write(home / "t.fits", {"A": [1, 2]})
    yield home
    assert not list(elsewhere.iterdir())


READS = {
    "read": torchfits.read,
    "read_header": torchfits.read_header,
    "read_tensor": torchfits.read_tensor,
    "read_shape": torchfits.read_shape,
    "read_num_hdus": torchfits.read_num_hdus,
    "read_keys": lambda path: torchfits.read_keys(path, ["BITPIX"]),
    "read_subset": lambda path: torchfits.read_subset(path, 0, 0, 0, 1, 1),
    "read_cutouts": lambda path: torchfits.read_cutouts(path, 0, [(0, 0)], 1),
    "read_batch": lambda path: torchfits.read_batch([path]),
    "verify_checksums": torchfits.verify_checksums,
    "open": lambda path: torchfits.open(path).close(),
    "open_image": lambda path: torchfits.open_image(path).close(),
    "image.info": torchfits.image.info,
    "open_subset_reader": lambda path: torchfits.open_subset_reader(path).close(),
    "dataset": lambda path: data.FitsImageDataset([path])[0],
}
CHANGES = {
    "update_header": lambda path: torchfits.update_header(path, {"A": 1}),
    "write_subset": lambda path: torchfits.write_subset(
        path, torch.zeros(1, 1), (0, 0)
    ),
    "write_checksums": torchfits.write_checksums,
    "insert_hdu": lambda path: torchfits.insert_hdu(path, torch.zeros(1, 1)),
    "write": lambda path: torchfits.write(path, torch.zeros(1, 1), overwrite=True),
    "write_tensor": lambda path: torchfits.write_tensor(
        path, torch.zeros(1, 1), overwrite=True
    ),
    "hdul.write": lambda path: torchfits.HDUList(
        [torchfits.TensorHDU(torch.zeros(1, 1))]
    ).write(path, overwrite=True),
}
OF_TABLES = {
    "table.read": table.read,
    "table.read_torch": table.read_torch,
    "table.scan": lambda path: list(table.scan(path)),
    "read_nrows": torchfits.read_nrows,
    "open_table_reader": lambda path: torchfits.open_table_reader(path).close(),
    "append_rows": lambda path: table.append_rows(path, {"A": [3]}),
    "delete_rows": lambda path: table.delete_rows(path, (0, 1)),
    "rename_columns": lambda path: table.rename_columns(path, {"A": "B"}),
    "table.write": lambda path: table.write(path, {"A": [1]}, overwrite=True),
    "table.write of zstd": lambda path: table.write(
        path, {"A": [1]}, overwrite=True, compress=True
    ),
}


def _stream(path, **options):
    with table.writer(path, **options) as writer:
        writer.write({"A": [1, 2]})


OF_TABLES["table.writer"] = lambda path: _stream(path, overwrite=True)
OF_TABLES["table.writer(append=True)"] = lambda path: _stream(path, append=True)


@pytest.mark.parametrize("kind", [str, Path])
@pytest.mark.parametrize("name", [*READS, *CHANGES, *OF_TABLES])
def test_the_home_folder(home, name, kind):
    is_of_table = name in OF_TABLES
    ask = {**READS, **CHANGES, **OF_TABLES}[name]
    before = {path.name: path.stat().st_ino for path in home.iterdir()}
    ask(kind("~/t.fits" if is_of_table else "~/a.fits"))
    assert {path.name for path in home.iterdir()} == set(before)
    if kind is str and name not in ("open_image",):
        with pytest.raises(OSError):
            ask("~/no-such-folder/a.fits")


def test_new_files_go_to_the_home_folder(home):
    torchfits.write("~/new.fits", torch.ones(2, 2))
    table.write("~/rows.fits", {"A": [1]})
    names = ["a.fits", "new.fits", "rows.fits", "t.fits"]
    assert sorted(path.name for path in home.iterdir()) == names
    with pytest.raises(FileExistsError):
        torchfits.write("~/new.fits", torch.ones(2, 2))
    with pytest.raises(ValueError, match="starts with '!'"):
        torchfits.write("!~/new.fits", torch.ones(2, 2))


def test_only_the_beginning_of_a_name_counts(home, tmp_path):
    folder = tmp_path / "~"
    folder.mkdir()
    torchfits.write(folder / "b~.fits", torch.ones(2, 2) * 7)
    assert torchfits.read(tmp_path / "~" / "b~.fits")[0, 0] == 7
    torchfits.update_header(folder / "b~.fits", {"A": 1})
