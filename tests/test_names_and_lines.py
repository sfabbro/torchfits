"""Small things about the names of HDUs and the lines of ``HISTORY``."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

import torchfits
from torchfits.cli.main import main
from torchfits.data import FitsSpectrumDataset


@pytest.fixture
def path(tmp_path):
    path = str(tmp_path / "a.fits")
    header = torchfits.Header({"A": 1})
    for line in ("one", "two", "three"):
        header.add_history(line)
    header["B"] = 2
    header.add_comment("mine")
    image = torch.zeros(3, 4)
    hdus = [
        torchfits.TensorHDU(header=torchfits.Header({"OBJECT": "M31"})),
        torchfits.TensorHDU(image, header=torchfits.Header({"EXTNAME": "SCI"})),
        torchfits.TensorHDU(image, header=header),
    ]
    torchfits.write(path, torchfits.HDUList(hdus))
    return path


def test_info_makes_up_no_name(path, capsys):
    assert main(["info", path, "-f", "json"]) == 0
    found = json.loads(capsys.readouterr().out)
    assert [(one["name"], one["type"]) for one in found] == [
        ("PRIMARY", "EMPTY"),
        ("SCI", "IMAGE"),
        ("", "IMAGE"),
    ]
    assert main(["header", path]) == 0
    titles = [line for line in capsys.readouterr().out.splitlines() if line[:1] == "#"]
    assert titles == [
        f"# HDU 0 (PRIMARY) in {path}:",
        f"# HDU 1 (SCI) in {path}:",
        f"# HDU 2 in {path}:",
    ]


@pytest.mark.parametrize("key", ["HISTORY", "COMMENT", "history"])
def test_all_lines_can_be_deleted(path, key):
    before = torchfits.read_header(path, 2)
    torchfits.update_header(path, hdu=2, delete=key)
    after = torchfits.read_header(path, 2)
    want = [card for card in before.cards if card.key != key.upper()]
    assert [tuple(card) for card in after.cards] == [tuple(card) for card in want]
    with pytest.raises(torchfits.KeywordNotFoundError, match=key.upper()):
        torchfits.update_header(path, hdu=2, delete=[key])


def test_other_lines_in_their_place(path):
    torchfits.update_header(path, hdu=2, delete=["HISTORY", "A"], history=["four"])
    header = torchfits.read_header(path, 2)
    assert header.get_history() == ["four"] and header["B"] == 2 and "A" not in header
    assert main(["setkey", path, "-e", "2", "--delete", "HISTORY"]) == 0
    assert torchfits.read_header(path, 2).get_history() == []


def test_a_thousand_lines(tmp_path):
    path = str(tmp_path / "long.fits")
    header = torchfits.Header({"A": 1})
    for i in range(1000):
        header.add_history(f"step {i} " + "x" * 90)
    header["B"] = 2
    data = torch.arange(100.0)
    torchfits.write(path, data, header=header, checksum=True)
    torchfits.update_header(path, delete="HISTORY")
    header = torchfits.read_header(path)
    assert "HISTORY" not in header and (header["A"], header["B"]) == (1, 2)
    assert torch.equal(torchfits.read(path), data)
    assert torchfits.verify_checksums(path)["ok"]


@pytest.mark.parametrize("hdu", [1, "COADD", ("COADD", 1)])
def test_a_spectrum_in_a_table_by_its_name(tmp_path, hdu):
    path = str(tmp_path / "spectrum.fits")
    flux = np.arange(10, dtype=np.float32)
    torchfits.table.write(path, {"FLUX": flux}, extname="COADD")
    dataset = FitsSpectrumDataset([path], hdu=hdu, column="FLUX")
    found = dataset[0]
    found = found["flux"] if isinstance(found, dict) else found
    assert found.tolist() == flux.tolist()
