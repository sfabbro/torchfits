"""``torchfits diff`` fitsdiff-style options (CLI parity).

``--ignore-keyword`` (fitsdiff ``-k``), ``--ignore-comment`` (``-c``) and
``--rtol`` / ``--atol`` (``-r`` / ``-a``). Without them the comparison stays
exact.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits.cli.main import main


@pytest.fixture
def pair(tmp_path):
    a = tmp_path / "a.fits"
    b = tmp_path / "b.fits"
    image = torch.linspace(1, 2, 64, dtype=torch.float32).reshape(8, 8)
    mag = np.linspace(10, 20, 30).astype(np.float64)
    torchfits.write(str(a), image, header={"DATE": "2020-01-01", "EXPTIME": 30.0})
    torchfits.write(
        str(b),
        image * (1 + 1e-6),
        header={"DATE": "2026-11-29", "EXPTIME": 30.0 * (1 + 1e-9)},
    )
    for path, values in ((a, mag), (b, mag * (1 + 1e-7))):
        with torchfits.table.writer(str(path), append=True) as writer:
            writer.write({"MAG": values, "ID": np.arange(30)})
    return a, b


def test_default_is_exact(pair, capsys):
    a, b = pair
    assert main(["diff", str(a), str(b)]) == 1
    err = capsys.readouterr().err
    assert "DATE" in err and "EXPTIME" in err
    assert "image data" in err and "'MAG'" in err


def test_ignore_keyword_and_tolerance(pair, capsys):
    a, b = pair
    args = ["diff", str(a), str(b), "--ignore-keyword", "DATE", "--rtol", "1e-5"]
    assert main(args) == 0, capsys.readouterr().err


def test_tolerance_alone_still_reports_keyword(pair, capsys):
    a, b = pair
    assert main(["diff", str(a), str(b), "--rtol", "1e-5"]) == 1
    err = capsys.readouterr().err
    assert "DATE" in err
    assert "EXPTIME" not in err and "image data" not in err and "MAG" not in err


def test_atol_bounds_absolute_difference(pair, capsys):
    a, b = pair
    base = ["diff", str(a), str(b), "--ignore-keyword", "D*"]
    assert main([*base, "--atol", "1e-3"]) == 0
    assert main([*base, "--atol", "1e-9"]) == 1
    assert "image data" in capsys.readouterr().err


def test_integer_values_stay_exact(tmp_path):
    a = tmp_path / "a.fits"
    b = tmp_path / "b.fits"
    torchfits.write(str(a), torch.arange(10, dtype=torch.int32))
    torchfits.write(str(b), torch.arange(10, dtype=torch.int32) + 1)
    assert main(["diff", str(a), str(b), "--rtol", "0.5"]) == 1


def test_ignore_comment(tmp_path, capsys):
    a = tmp_path / "a.fits"
    b = tmp_path / "b.fits"
    image = torch.zeros(4, 4)
    torchfits.write(str(a), image, header={"OBJECT": ("M31", "target")})
    torchfits.write(str(b), image, header={"OBJECT": ("M31", "the target")})
    assert main(["diff", str(a), str(b)]) == 1
    assert "OBJECT" in capsys.readouterr().err
    assert main(["diff", str(a), str(b), "--ignore-comment", "OBJ*"]) == 0
    assert main(["diff", str(a), str(b), "--ignore-comment", "*"]) == 0
    assert main(["diff", str(a), str(b), "--ignore-comment", "BITPIX,NAXIS"]) == 1


def test_ignore_keyword_comma_list_and_case(pair):
    a, b = pair
    args = ["diff", str(a), str(b), "--ignore-keyword", "date,exptime"]
    assert main([*args, "--atol", "1e-5"]) == 0


@pytest.mark.parametrize("flag,value", [("--rtol", "-1"), ("--atol", "nan")])
def test_bad_tolerance_is_usage_error(pair, flag, value, capsys):
    a, b = pair
    assert main(["diff", str(a), str(b), flag, value]) == 2
    assert flag in capsys.readouterr().err


@pytest.mark.parametrize(
    "card_a,card_b",
    [
        ("FLAG    =                    T", "FLAG    =                    1"),
        ("EXPTIME =                   30", "EXPTIME =                  30."),
    ],
)
def test_card_value_type_differs(tmp_path, capsys, card_a, card_b):
    paths = []
    for name, card in (("a.fits", card_a), ("b.fits", card_b)):
        path = tmp_path / name
        torchfits.write(str(path), torch.zeros(2, 2), header={"FLAG": 0})
        raw = bytearray(path.read_bytes())
        at = raw.index(b"FLAG    =")
        raw[at : at + 80] = card.ljust(80).encode("ascii")
        path.write_bytes(bytes(raw))
        paths.append(str(path))
    assert main(["diff", *paths]) == 1
    err = capsys.readouterr().err
    key = card_a.split()[0]
    assert err.count(key) == 2, err


def test_a_card_that_one_header_has_is_one_line(tmp_path, capfd):
    # The cards were paired by their places, so that one more card made
    # a difference of each card behind it.
    a, b = tmp_path / "a.fits", tmp_path / "b.fits"
    header = torchfits.Header({f"KEY{i}": i for i in range(30)})
    header.add_history("the first step")
    header.add_history("the second step")
    torchfits.write(str(a), torch.zeros(2, 2), header=header)
    torchfits.update_header(str(a), {"KEY7": 70})
    more = torchfits.Header(header.cards)
    more.insert(3, ("NEW", 1.5, "of b alone"))
    more.add_history("the third step")
    torchfits.write(str(b), torch.zeros(2, 2), header=more)
    assert main(["diff", str(a), str(b)]) == 1
    lines = capfd.readouterr().err.splitlines()
    assert len(lines) == 3, lines
    assert "None vs ('NEW', 1.5, 'of b alone')" in lines[0]
    assert "('KEY7', 70, '') vs ('KEY7', 7, '')" in lines[1]
    assert "/" in lines[1].split(":")[0]  # The card has another place in b.
    assert "None vs ('HISTORY', 'the third step', '')" in lines[2]


def test_cards_in_another_order_differ(tmp_path, capfd):
    a, b = tmp_path / "a.fits", tmp_path / "b.fits"
    torchfits.write(str(a), torch.zeros(2, 2), header={"ONE": 1, "TWO": 2, "SIX": 6})
    torchfits.write(str(b), torch.zeros(2, 2), header={"TWO": 2, "ONE": 1, "SIX": 6})
    assert main(["diff", str(a), str(b)]) == 1
    lines = capfd.readouterr().err.splitlines()
    assert len(lines) == 2
    assert sum("None vs" in line for line in lines) == 1
