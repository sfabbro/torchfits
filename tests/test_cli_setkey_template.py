"""``torchfits setkey --template FILE``: fthedit-style batches of edits."""

from __future__ import annotations

import pytest
import torch

import torchfits
from torchfits.cli.main import main


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "img.fits"
    torchfits.write(
        str(path),
        torch.zeros(4, 4),
        header={"OBJECT": "M31", "OLDKEY": 1, "JUNK": "x"},
    )
    return path


def test_template_sets_deletes_renames_and_appends(tmp_path, image):
    template = tmp_path / "edits.txt"
    template.write_text(
        "# observing log fixes\n"
        "\n"
        "OBJECT = 'NGC 224'  / target name\n"
        "EXPTIME = 30.5 / seconds\n"
        "NCOMBINE  12\n"
        "GAIN = 1.5D0\n"
        "DONE = T\n"
        "FILTER = r\n"
        "QUOTED = 'it''s'\n"
        "EQUALS 'a = b'\n"
        "HIERARCH ESO DET CHIP = 'CCD1'\n"
        "-JUNK\n"
        "-OLDKEY NEWKEY\n"
        "HISTORY  reprocessed with torchfits\n"
        "COMMENT  see the observing log\n"
    )
    assert main(["setkey", str(image), "--template", str(template)]) == 0
    header = torchfits.read_header(str(image))
    assert header["OBJECT"] == "NGC 224"
    assert header.card("OBJECT").comment == "target name"
    assert header["EXPTIME"] == 30.5 and header["NCOMBINE"] == 12
    assert header["GAIN"] == 1.5 and header["DONE"] is True
    assert header["FILTER"] == "r" and header["QUOTED"] == "it's"
    assert header["EQUALS"] == "a = b"
    assert header["ESO DET CHIP"] == "CCD1"
    assert "JUNK" not in header and "OLDKEY" not in header and header["NEWKEY"] == 1
    assert any("reprocessed with torchfits" in h for h in header.get_history())
    assert any("see the observing log" in c for c in header.get_comment())


@pytest.mark.parametrize(
    "line",
    ["OBJECT = 'unterminated", "-A B C", "NAXIS = 3", "KEY = 'x' junk", "= 5"],
)
def test_bad_template_lines_are_usage_errors_and_edit_nothing(tmp_path, image, line):
    before = image.read_bytes()
    template = tmp_path / "bad.txt"
    template.write_text(f"EXPTIME = 1\n{line}\n")
    assert main(["setkey", str(image), "--template", str(template)]) == 2
    assert image.read_bytes() == before


def test_missing_template_is_a_usage_error(tmp_path, image):
    assert main(["setkey", str(image), "--template", str(tmp_path / "none")]) == 2


def test_a_template_without_edits_is_a_usage_error(tmp_path, image):
    template = tmp_path / "empty.txt"
    template.write_text("# nothing to do\n\n")
    assert main(["setkey", str(image), "--template", str(template)]) == 2


def test_template_lines_apply_in_file_order(tmp_path, image):
    """As CFITSIO applies a template: one line at a time, against the header
    as the earlier lines leave it."""
    template = tmp_path / "order.txt"
    template.write_text(
        "FOO = 3\n"
        "-FOO\n"
        "OLD = 5 / five\n"
        "-OLD NEW\n"
        "COMMENT  first\n"
        "HISTORY  second\n"
        "COMMENT  third\n"
        "        OBJECT NGC1\n"
    )
    assert main(["setkey", str(image), "--template", str(template)]) == 0
    header = torchfits.read_header(str(image))
    assert "FOO" not in header and "OLD" not in header
    assert header["NEW"] == 5 and header.card("NEW").comment == "five"
    raw = image.read_bytes()[:2880].decode("ascii")
    cards = [raw[i : i + 80] for i in range(0, 2880, 80)]
    commentary = [
        c.rstrip() for c in cards if c[:8] in ("COMMENT ", "HISTORY ", " " * 8)
    ]
    assert [c for c in commentary if c][-4:] == [
        "COMMENT  first",
        "HISTORY  second",
        "COMMENT  third",
        "        OBJECT NGC1",
    ]
    assert header["OBJECT"] == "M31"  # a blank-keyword card, not OBJECT='NGC1'

    out = tmp_path / "rewritten.fits"
    with torchfits.open(str(image)) as hdul:
        assert any(
            c.key == "" and c.value == "OBJECT NGC1" for c in hdul[0].header.cards
        )
        hdul.write(str(out))
    assert b"        OBJECT NGC1" in out.read_bytes()
    assert torchfits.read_header(str(out))[""] == "OBJECT NGC1"


def test_template_errors_name_the_file_and_line(tmp_path, image, capsys):
    template = tmp_path / "bad.txt"
    template.write_text("EXPTIME = 1\nNAXIS1 = 5\n")
    assert main(["setkey", str(image), "--template", str(template)]) == 2
    assert f"{template}:2" in capsys.readouterr().err
    template.write_text("BAD*KEY = 1\n")
    assert main(["setkey", str(image), "--template", str(template)]) == 2
    assert f"{template}:1" in capsys.readouterr().err
