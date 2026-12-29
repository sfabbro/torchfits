"""Which HDU a command takes: the first image, the one of ``-e``, or the one that a
name such as ``file.fits[2]`` ends with. What it cannot take, it says."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import torchfits
from torchfits.cli.main import main

PIXELS = torch.arange(20, dtype=torch.float32).reshape(4, 5) + 1


@pytest.fixture
def files(tmp_path, monkeypatch):
    """``images.fits`` with an empty HDU and two images, and ``tables.fits`` with an
    empty one and two tables."""
    monkeypatch.chdir(tmp_path)
    fits = pytest.importorskip("astropy.io.fits")
    images = [fits.PrimaryHDU(), fits.ImageHDU(PIXELS.numpy(), name="SCI")]
    images.append(fits.CompImageHDU(PIXELS.numpy().astype("i2") * 2, name="COMP"))
    fits.HDUList(images).writeto("images.fits")
    tables = [fits.PrimaryHDU()]
    for number, name in enumerate("AB", 1):
        column = fits.Column(name, "J", array=[number, number])
        tables.append(fits.BinTableHDU.from_columns([column], name=name))
    fits.HDUList(tables).writeto("tables.fits")
    torchfits.write_tensor("empty.fits", torch.zeros(0))
    return tmp_path


def test_transform_takes_the_first_image(files, capsys):
    """It took HDU 0, which a compressed file has nothing in, and wrote nothing."""
    command = ["transform", "--name", "SqrtStretch", "images.fits", "out.fits"]
    assert main(command) == 0
    torch.testing.assert_close(torchfits.read_tensor("out.fits"), PIXELS.sqrt())
    assert main([*command, "-e", "2"]) == 0
    found = torchfits.read_tensor("out.fits")
    torch.testing.assert_close(found, (PIXELS * 2).sqrt(), check_dtype=False)
    assert main([*command, "-e", "0"]) == 3
    assert "images.fits: no pixels in HDU 0; name an image with -e" in (
        capsys.readouterr().err
    )
    # The file from before is still there.
    torch.testing.assert_close(torchfits.read_tensor("out.fits"), found)
    assert main(["transform", "--name", "SqrtStretch", "empty.fits", "x.fits"]) == 3
    assert not Path("x.fits").exists()


@pytest.mark.parametrize("form", ["fits", "csv", "parquet", "votable"])
def test_convert_takes_the_hdu_of_the_name(files, capsys, form):
    assert main(["convert", "tables.fits[2]", "out", "--to", form]) == 0
    if form == "fits":
        assert torchfits.table.read("out").to_pydict() == {"B": [2, 2]}
    assert main(["convert", "tables.fits[B]", "out", "--to", form]) == 0
    assert main(["convert", "tables.fits[2]", "out", "--to", form, "-e", "2"]) == 0
    capsys.readouterr()
    assert main(["convert", "tables.fits[2]", "new", "--to", form, "-e", "1"]) == 2
    assert "tables.fits[2] names an HDU, and -e 1 is another one" in (
        capsys.readouterr().err
    )
    assert not Path("new").exists()


@pytest.mark.parametrize("form", ["fits", "csv", "tsv", "parquet", "arrow", "votable"])
def test_convert_needs_a_table(files, capsys, form):
    """The empty primary HDU became an empty file, and nobody was told."""
    for name, hdu in [("tables.fits", 0), ("images.fits", 0), ("images.fits", 1)]:
        assert main(["convert", name, "out", "--to", form, "-e", str(hdu)]) == 3
        assert f"{name}: HDU {hdu} is not a table" in capsys.readouterr().err
        assert not Path("out").exists()


@pytest.mark.parametrize(
    "command",
    [
        ["info", "images.fits[1]"],
        ["header", "images.fits[1]"],
        ["stats", "images.fits[1]"],
        ["verify", "images.fits[1]"],
        ["table", "images.fits[1]"],
        ["compress", "images.fits[1]", "out.fits"],
        ["decompress", "images.fits[1]", "out.fits"],
        ["arith", "images.fits[1]", "--op", "add", "--value", "1", "-o", "out.fits"],
        ["setkey", "images.fits[1]", "--key", "A", "--value", "1"],
    ],
)
def test_other_commands_tell_of_their_option(files, capsys, command):
    """They said that ``open()`` wants a file, which is a function of Python."""
    assert main(command) == 2
    assert capsys.readouterr().err == (
        "images.fits[1] names an HDU, and a file is wanted: "
        "pass images.fits with -e 1\n"
    )
    command[1] = "images.fits[SCI]"
    assert main(command) == 2
    assert "pass images.fits with -e NUMBER\n" in capsys.readouterr().err


def test_diff_takes_whole_files(files, capsys):
    assert main(["diff", "tables.fits", "tables.fits[1]"]) == 2
    assert capsys.readouterr().err.endswith("a file is wanted: pass tables.fits\n")


def test_a_file_whose_name_has_brackets(files):
    Path("tables.fits").rename("tables[1].fits")
    assert main(["info", "tables[1].fits"]) == 0
    assert main(["convert", "tables[1].fits", "out.csv", "-e", "2"]) == 0


@pytest.mark.parametrize("name", ["HIERARCH ESO TEL ALT", "hierarch eso *", "ESO TEL*"])
def test_a_keyword_as_it_stands_in_the_file(tmp_path, capsys, name):
    path = str(tmp_path / "eso.fits")
    torchfits.write_tensor(path, PIXELS, header={"ESO TEL ALT": 45.5, "HIER": 1})
    assert main(["header", path, "-k", name]) == 0
    assert capsys.readouterr().out.splitlines()[1:] == ["HIERARCH ESO TEL ALT = 45.5"]
    other = str(tmp_path / "other.fits")
    torchfits.write_tensor(other, PIXELS, header={"ESO TEL ALT": 60.0, "HIER": 1})
    assert main(["diff", path, other]) == 1
    assert main(["diff", path, other, "--ignore-keyword", name]) == 0


@pytest.mark.parametrize("form", ["C", "M", "PC()", "2C"])
def test_diff_of_complex_columns(tmp_path, capsys, form):
    """It gave up at such a column instead of comparing it."""
    fits = pytest.importorskip("astropy.io.fits")

    def write(name: str, change: complex = 0, form: str = form) -> str:
        cells = np.arange(8).reshape(4, 2) + 1j
        cells[2, 1] += change
        cells[3, 0] = np.nan
        if form.startswith("P"):
            rows = np.empty(4, object)
            rows[:] = [
                row[: 1 + i % 2] if i != 2 else row for i, row in enumerate(cells)
            ]
            cells = rows
        elif form in "CM":
            cells = cells[:, 1]
        columns = [
            fits.Column("Z", form, array=cells),
            fits.Column("A", "J", array=[1, 2, 3, 4]),
        ]
        path = tmp_path / name
        fits.BinTableHDU.from_columns(columns).writeto(path)
        return str(path)

    first = write("a.fits")
    assert main(["diff", first, write("same.fits")]) == 0
    second = write("b.fits", 0.5j)
    capsys.readouterr()
    assert main(["diff", first, second]) == 1
    assert capsys.readouterr().err == "HDU 1 table column 'Z': 1 of 4 rows differ\n"
    assert main(["diff", first, second, "--atol", "0.6"]) == 0
    assert main(["diff", first, second, "--atol", "0.4"]) == 1
    assert main(["diff", first, second, "--ignore-fields", "Z"]) == 0
    capsys.readouterr()
    if form == "C":
        third = write("c.fits", form="M")
        assert main(["diff", first, third, "--ignore-keyword", "TFORM1,NAXIS1"]) == 1
        assert "'Z' type: torch.complex64 [] vs torch.complex128 []" in (
            capsys.readouterr().err
        )
