"""Changes of an ASCII table leave the bytes of its other columns as they are.

The columns of an ASCII table can come in any order in a row, with or without a blank
between them, and several can have the same bytes, such as a date and its month. CFITSIO
takes the next column of the header for the neighbor, and so did torchfits up to 1.4: to
drop a column took away a letter or a sign of another one.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest

import torchfits
from torchfits import table

fits = pytest.importorskip("astropy.io.fits")

Column = tuple[str, str, int]  # its name, format and first byte, counted from 1


def card(key: str, value: object) -> str:
    text = f"'{value:<8}'" if isinstance(value, str) else str(value)
    return f"{key:<8}= {text:>20}".ljust(80)


def write(path: Path, rows: list[str], columns: list[Column], **more: object) -> str:
    """An ASCII table with these rows, byte by byte."""
    primary = ["SIMPLE  =                    T".ljust(80), card("BITPIX", 8)]
    primary += [card("NAXIS", 0), "END".ljust(80)]
    table = [card("XTENSION", "TABLE"), card("BITPIX", 8), card("NAXIS", 2)]
    table += [card("NAXIS1", len(rows[0])), card("NAXIS2", len(rows))]
    table += [card("PCOUNT", 0), card("GCOUNT", 1), card("TFIELDS", len(columns))]
    for number, (name, form, start) in enumerate(columns, 1):
        table += [card(f"TBCOL{number}", start), card(f"TFORM{number}", form)]
        table += [card(f"TTYPE{number}", name)]
    table += [card(key, value) for key, value in more.items()] + ["END".ljust(80)]
    units = ("".join(primary), "".join(table), "".join(rows))
    path.write_bytes(
        b"".join(it.ljust(-(-len(it) // 2880) * 2880).encode() for it in units)
    )
    return str(path)


def in_file(path: str) -> dict[str, list[object]]:
    """The cells byte by byte. (Astropy takes the rest of the row for the last column.)"""
    with fits.open(path) as hdus:
        header, start = hdus[1].header, hdus[1].fileinfo()["datLoc"]
    length, found = header["NAXIS1"], {}
    data = Path(path).read_bytes()[start:]
    rows = [data[n * length :][:length].decode() for n in range(header["NAXIS2"])]
    for n in range(1, header["TFIELDS"] + 1):
        at, form = header[f"TBCOL{n}"] - 1, header[f"TFORM{n}"]
        texts = [row[at : at + int(form[1:].split(".")[0])].rstrip() for row in rows]
        number = {"A": str, "I": int, "F": float, "E": float}[form[0]]
        is_null = {"", header.get(f"TNULL{n}")}
        cells = [it if it.strip() in is_null else number(it) for it in texts]
        found[header[f"TTYPE{n}"]] = cells
    return found


def test_a_column_that_stands_before_the_one_it_follows_in_the_header(tmp_path):
    """The minus sign of FLUX went away with ID."""
    columns = [("FLUX", "F6.1", 4), ("ID", "I2", 2), ("Q", "A2", 11)]
    path = write(tmp_path / "t.fits", [" 17-123.4 xx", " 18 -56.7 yy"], columns)
    table.drop_columns(path, ["ID"])
    expected = {"FLUX": [-123.4, -56.7], "Q": ["xx", "yy"]}
    assert in_file(path) == expected
    read = table.read(path)
    assert read["Q"].to_pylist() == expected["Q"]
    assert np.allclose(read["FLUX"], expected["FLUX"])


DATES = [("DATE", "A10", 1), ("MONTH", "I2", 6), ("MAG", "F5.2", 12)]


@pytest.fixture
def dates(tmp_path: Path) -> str:
    return write(tmp_path / "d.fits", ["2026-12-29 17.25", "2025-01-31 18.50"], DATES)


@pytest.mark.parametrize("gone", ["DATE", "MONTH", "MAG"])
def test_a_column_inside_of_another_one(dates: str, gone: str):
    before = in_file(dates)
    table.drop_columns(dates, [gone])
    after = in_file(dates)
    assert after == {name: cells for name, cells in before.items() if name != gone}
    assert before["MONTH"] == [12, 1]


def test_new_rows_that_say_nothing_about_a_column_inside_of_another_one(dates: str):
    """The 0 for the month was written over the date."""
    table.append_rows(dates, {"DATE": ["2024-07-15"], "MAG": [19.0]})
    table.insert_rows(dates, {"DATE": ["2023-08-16"], "MAG": [16.0]}, row=0)
    found = in_file(dates)
    assert found["DATE"] == ["2023-08-16", "2026-12-29", "2025-01-31", "2024-07-15"]
    assert found["MONTH"] == [8, 12, 1, 7]
    assert found["MAG"] == [16.0, 17.25, 18.5, 19.0]
    # Without a date, the month stands alone, and without both there are only blanks.
    table.append_rows(dates, {"MONTH": [4]})
    table.append_rows(dates, {"MAG": [3.0]})
    found = in_file(dates)
    assert found["DATE"][-2:] == ["      4", ""] and found["MONTH"][-2] == 4
    assert table.read(dates)["MONTH"].to_pylist()[-1] in (0, None)


def test_a_null_of_a_column_inside_of_another_one(tmp_path: Path):
    path = write(tmp_path / "n.fits", ["2026-12-29 17.25"], DATES, TNULL2="**")
    table.append_rows(path, {"DATE": ["2024-07-15"], "MAG": [19.0]})
    assert in_file(path)["DATE"] == ["2026-12-29", "2024-07-15"]


@pytest.mark.parametrize("seed", range(40))
def test_any_order_and_any_gap(tmp_path: Path, seed: int):
    """Columns go one by one, and the others keep each of their bytes."""
    chance = random.Random(seed)
    count = chance.randint(2, 7)
    widths, at, places = [], 1 + chance.randint(0, 2), []
    for _ in range(count):
        widths.append(chance.randint(1, 6))
        places.append(at)
        at += widths[-1] + chance.choice([0, 0, 1, 1, 2, 3])
    columns = [(f"C{n}", f"A{widths[n]}", places[n]) for n in range(count)]
    if chance.random() < 0.5:  # and one more inside of, or across, the others
        width = chance.randint(1, 5)
        columns.append(("SHARED", f"A{width}", chance.randint(1, max(1, at - width))))
    chance.shuffle(columns)
    length = max(start + int(form[1:]) for _, form, start in columns) - 1
    length += chance.randint(0, 2)
    rows = [
        "".join(chance.choice("abcdefghij") for _ in range(length)) for _ in range(3)
    ]
    path = write(tmp_path / "t.fits", rows, columns)
    expected = in_file(path)
    names = [name for name, _, _ in columns]
    while len(names) > 1:
        gone = chance.choice(names)
        names.remove(gone)
        table.drop_columns(path, [gone])
        expected = {name: expected[name] for name in names}
        assert in_file(path) == expected
        assert {name: table.read(path)[name].to_pylist() for name in names} == expected
        assert torchfits.verify_checksums(path, 1)
        header = torchfits.read_header(path, 1)
        ends = [
            header[f"TBCOL{n}"] + int(header[f"TFORM{n}"][1:]) - 1
            for n in range(1, len(names) + 1)
        ]
        assert max(ends) <= header["NAXIS1"]


def test_the_blank_between_two_columns_goes_with_one_of_them(tmp_path: Path):
    columns = [("A", "I3", 1), ("B", "I3", 5), ("C", "I3", 9)]
    for gone, length, places in (("A", 7, [1, 5]), ("B", 7, [1, 5]), ("C", 7, [1, 5])):
        path = write(tmp_path / "t.fits", ["  1   2   3", " 11  12  13"], columns)
        table.drop_columns(path, [gone])
        header = torchfits.read_header(path, 1)
        assert header["NAXIS1"] == length
        assert [header["TBCOL1"], header["TBCOL2"]] == places


@pytest.mark.parametrize("form", ["I1", "I2", "F2.0", "I3"])
def test_a_null_in_a_narrow_field(tmp_path: Path, form: str):
    """It was refused as a number that does not fit."""
    path = str(tmp_path / "q.fits")

    def new(rows: list[object]) -> None:
        schema = {"Q": {"format": form, "tnull": "*"}, "K": {"format": "I4"}}
        cells = {"Q": rows, "K": list(range(len(rows)))}
        table.write(path, cells, schema=schema, table_type="ascii", overwrite=True)

    def found() -> list[object]:
        return table.read(path)["Q"].to_pylist()

    new([1, None, 2])
    assert found() == [1, None, 2]
    new([1, 2])
    table.append_rows(path, {"Q": [None, 3], "K": [0, 0]})
    table.insert_rows(path, {"Q": [None], "K": [0]}, row=0)
    assert found() == [None, 1, 2, None, 3]
    table.update_rows(path, {"Q": [None]}, slice(1, 2))
    assert found() == [None, None, 2, None, 3]
    table.replace_column(path, "K", list(range(5)))
    assert found() == [None, None, 2, None, 3]
    table.replace_column(path, "Q", [4, None, 5, 6, None])
    assert found() == [4, None, 5, 6, None]
    table.insert_column(path, "R", [None, 1, 2, 3, None], format=form, tnull="*")
    assert table.read(path)["R"].to_pylist() == [None, 1, 2, 3, None]
    with fits.open(path) as hdus:
        assert hdus[1].data["K"].tolist() == [0, 1, 2, 3, 4]
    if form != "I3":
        with pytest.raises(Exception, match="fall outside|does not go into"):
            table.append_rows(path, {"Q": [1234], "K": [0]})
