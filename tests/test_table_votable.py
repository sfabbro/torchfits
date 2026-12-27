"""``table.write_votable`` and ``torchfits convert ... out.vot`` (VOTable 1.4)."""

from __future__ import annotations

import io
import math
import xml.etree.ElementTree as ET

import numpy as np
import pyarrow as pa
import pytest

import torchfits
from torchfits.cli.main import main

NS = {"v": "http://www.ivoa.net/xml/VOTable/v1.3"}


@pytest.fixture
def catalog(tmp_path):
    path = tmp_path / "cat.fits"
    torchfits.table.write(
        str(path),
        {
            "ID": np.arange(5, dtype=np.int64),
            "RA": np.linspace(10.0, 11.0, 5),
            "MAG": np.array([18.5, np.nan, 20.25, 21.0, 19.0], dtype=np.float32),
            "FLAG": np.array([True, False, True, True, False]),
            "NAME": np.array([b"a<b", b"c&d", b"e", b"f", b"g"]),
            "VEC": np.arange(30, dtype=np.int16).reshape(5, 3, 2),
            "U8": np.arange(5, dtype=np.uint8),
        },
        header={"EXTNAME": "OBJECTS", "TUNIT2": "deg"},
    )
    return path


def _parse(text: str):
    root = ET.fromstring(text)
    table = root.find("v:RESOURCE/v:TABLE", NS)
    fields = {f.get("name"): f.attrib for f in table.findall("v:FIELD", NS)}
    rows = [
        [td.text for td in tr.findall("v:TD", NS)]
        for tr in table.findall("v:DATA/v:TABLEDATA/v:TR", NS)
    ]
    return root, table, fields, rows


def test_votable_declares_types_units_shapes_and_rows(tmp_path, catalog):
    out = tmp_path / "cat.vot"
    torchfits.table.write_votable(str(out), str(catalog), stream=True)
    root, table, fields, rows = _parse(out.read_text())
    assert root.get("version") == "1.4" and table.get("name") == "OBJECTS"
    assert fields["ID"]["datatype"] == "long"
    assert fields["RA"]["datatype"] == "double" and fields["RA"]["unit"] == "deg"
    assert fields["MAG"]["datatype"] == "float"
    assert fields["FLAG"]["datatype"] == "boolean"
    assert fields["NAME"]["datatype"] == "char" and fields["NAME"]["arraysize"] == "*"
    assert fields["VEC"]["datatype"] == "short" and fields["VEC"]["arraysize"] == "2x3"
    assert fields["U8"]["datatype"] == "unsignedByte"
    assert len(rows) == 5
    names = list(fields)
    first = dict(zip(names, rows[0]))
    assert first["ID"] == "0" and float(first["RA"]) == 10.0
    assert first["FLAG"] == "T" and first["NAME"] == "a<b"  # escaped, parsed back
    assert first["VEC"] == "0 1 2 3 4 5"
    assert dict(zip(names, rows[1]))["MAG"] == "NaN"
    assert dict(zip(names, rows[1]))["NAME"] == "c&d"


def test_votable_from_arrow_with_nulls_and_selection(tmp_path, catalog):
    buf = io.StringIO()
    table = pa.table(
        {
            "a": pa.array([1, None, 3], type=pa.int32()),
            "s": pa.array(["x", None, "z"]),
            "l": pa.array([[1.0, 2.0], None, [3.0]]),
        }
    )
    torchfits.table.write_votable(buf, table, name="T")
    _, table_el, fields, rows = _parse(buf.getvalue())
    assert fields["l"]["arraysize"] == "*"
    assert rows[1] == [None, None, None]  # nulls are empty cells
    # Variable-length cells print each value's shortest form, as every other
    # numeric column does.
    assert rows[2] == ["3", "z", "3"]
    assert fields["s"]["datatype"] == "unicodeChar"  # not from a FITS 'A' column
    out = tmp_path / "sel.vot"
    torchfits.table.write_votable(
        str(out),
        str(catalog),
        columns=["ID", "MAG"],
        where="MAG > 19",
        row_slice=(0, 4),
    )
    _, _, fields, rows = _parse(out.read_text())
    assert list(fields) == ["ID", "MAG"]
    assert [r[0] for r in rows] == ["2", "3"]


def test_convert_writes_votable_by_extension(tmp_path, catalog):
    for name in ("cat.vot", "cat.xml"):
        out = tmp_path / name
        assert main(["convert", str(catalog), str(out), "-c", "ID,RA"]) == 0
        _, _, fields, rows = _parse(out.read_text())
        assert list(fields) == ["ID", "RA"] and len(rows) == 5
    out = tmp_path / "custom.txt"
    assert main(["convert", str(catalog), str(out), "--to", "votable"]) == 0
    assert out.read_text().startswith("<?xml")


def test_votable_refuses_types_it_cannot_hold(tmp_path):
    table = pa.table({"d": pa.array([1], type=pa.decimal128(5, 2))})
    with pytest.raises(TypeError, match="'d'"):
        torchfits.table.write_votable(str(tmp_path / "x.vot"), table)
    assert not (tmp_path / "x.vot").exists()
    big = pa.table({"u": pa.array([2**64 - 1], type=pa.uint64())})
    with pytest.raises(ValueError, match="'u'"):
        torchfits.table.write_votable(str(tmp_path / "y.vot"), big)
    assert not (tmp_path / "y.vot").exists()


def test_votable_reads_back_with_astropy(tmp_path, catalog):
    votable = pytest.importorskip("astropy.io.votable")
    out = tmp_path / "cat.vot"
    torchfits.table.write_votable(str(out), str(catalog))
    back = votable.parse_single_table(str(out)).to_table()
    assert list(back["ID"]) == list(range(5))
    assert str(back["RA"].unit) == "deg"
    assert back["VEC"].shape == (5, 3, 2)
    assert math.isnan(back["MAG"][1])


def test_null_array_elements_use_a_declared_sentinel(tmp_path):
    """An array element has no empty form: integer arrays declare their FITS
    TNULL in <VALUES null=...>, booleans use '?', and an integer array with
    no sentinel is refused before anything is published."""
    path = tmp_path / "tn.fits"
    torchfits.table.write(
        str(path),
        pa.table({"iv": pa.array([[1, None], [3, 4]], type=pa.list_(pa.int32(), 2))}),
    )
    out = tmp_path / "tn.vot"
    torchfits.table.write_votable(str(out), str(path))
    root, _, fields, rows = _parse(out.read_text())
    values = root.find("v:RESOURCE/v:TABLE/v:FIELD/v:VALUES", NS)
    assert values is not None and values.get("null") == str(-(2**31))
    assert rows[0] == [f"1 {-(2**31)}"] and rows[1] == ["3 4"]
    buf = io.StringIO()
    flags = pa.array([[True, None]], type=pa.list_(pa.bool_(), 2))
    torchfits.table.write_votable(buf, pa.table({"b": flags}))
    assert _parse(buf.getvalue())[3] == [["T ?"]]
    bare = pa.table({"iv": pa.array([[1, None]], type=pa.list_(pa.int32(), 2))})
    with pytest.raises(ValueError, match="'iv'"):
        torchfits.table.write_votable(str(tmp_path / "bare.vot"), bare)
    assert not (tmp_path / "bare.vot").exists()


def test_convert_reports_unrepresentable_values_as_usage_errors(tmp_path):
    path = tmp_path / "u.fits"
    torchfits.table.write(
        str(path), pa.table({"u": pa.array([2**64 - 1], type=pa.uint64())})
    )
    assert main(["convert", str(path), str(tmp_path / "u.vot")]) == 2
    assert not (tmp_path / "u.vot").exists()


def test_unsigned_vector_nulls_use_the_decoded_tnull(tmp_path):
    path = tmp_path / "u16.fits"
    torchfits.table.write(
        str(path),
        pa.table({"u": pa.array([[1, None], [7, 8]], type=pa.list_(pa.uint16(), 2))}),
    )
    buf = io.StringIO()
    torchfits.table.write_votable(buf, str(path))
    root, _, fields, rows = _parse(buf.getvalue())
    null = root.find("v:RESOURCE/v:TABLE/v:FIELD/v:VALUES", NS).get("null")
    assert fields["u"]["datatype"] == "int"
    assert rows == [[f"1 {null}"], ["7 8"]]
    assert null not in ("1", "7", "8")


def test_null_vector_cells_keep_every_later_row_in_place():
    """A null cell of a fixed-size vector column is written as null slots;
    the rows after it keep their own values (also from a sliced batch)."""
    vec = pa.array(
        [[1.0, 2.0], None, [3.0, float("nan")], [5.0, 6.0]],
        type=pa.list_(pa.float64(), 2),
    )
    flags = pa.array(
        [[True, False], None, [False, None], [True, True]],
        type=pa.list_(pa.bool_(), 2),
    )
    grid = pa.array(
        [[[1, 2], [3, 4]], None, [[5, 6], None], [[7, 8], [9, 10]]],
        type=pa.list_(pa.list_(pa.float32(), 2), 2),
    )
    table = pa.table({"v": vec, "b": flags, "g": grid})
    buf = io.StringIO()
    torchfits.table.write_votable(buf, table)
    rows = _parse(buf.getvalue())[3]
    assert rows == [
        ["1 2", "T F", "1 2 3 4"],
        ["NaN NaN", "? ?", "NaN NaN NaN NaN"],
        ["3 NaN", "F ?", "5 6 NaN NaN"],
        ["5 6", "T T", "7 8 9 10"],
    ]
    buf = io.StringIO()
    torchfits.table.write_votable(buf, table.slice(2, 2))
    assert _parse(buf.getvalue())[3] == rows[2:]


def test_null_sub_arrays_of_variable_length_cells_keep_their_slots():
    """A (2, *) cell [[1, 2], null] is 4 elements: astropy refused the
    3-element cell the per-value writer produced."""
    col = pa.array(
        [[[1.0, 2.0], None], None, [[3.0, 4.0]]],
        type=pa.list_(pa.list_(pa.float64(), 2)),
    )
    buf = io.StringIO()
    torchfits.table.write_votable(buf, pa.table({"v": col}))
    _, _, fields, rows = _parse(buf.getvalue())
    assert fields["v"]["arraysize"] == "2x*"
    assert rows == [["1 2 NaN NaN"], [None], ["3 4"]]


def test_fits_string_arrays_are_refused_not_merged(tmp_path):
    """A FITS string array (nA + a TDIM of 2+ axes) reads as one string per
    row; written as one char cell its elements would merge."""
    path = tmp_path / "sarr.fits"
    torchfits.table.write(
        str(path),
        {"S": np.array([[b"ab", b"cd"], [b"ef", b"gh"]])},
    )
    assert torchfits.read_header(str(path), 1)["TDIM1"] == "(2,2)"
    with pytest.raises(TypeError, match="'S'"):
        torchfits.table.write_votable(str(tmp_path / "s.vot"), str(path))
    assert not (tmp_path / "s.vot").exists()
    assert main(["convert", str(path), str(tmp_path / "s2.vot")]) == 2


def test_time_zones_carriage_returns_and_unicode_text():
    import datetime

    plus2 = datetime.timezone(datetime.timedelta(hours=2))
    table = pa.table(
        {
            "t": pa.array(
                [datetime.datetime(2020, 5, 31, 14, 0, tzinfo=plus2)],
                type=pa.timestamp("s", tz="UTC"),
            ),
            "s": pa.array(["a\rb ü"]),
        }
    )
    buf = io.StringIO()
    torchfits.table.write_votable(buf, table)
    text = buf.getvalue()
    _, _, fields, rows = _parse(text)
    assert rows == [["2020-05-31T12:00:00", "a\rb ü"]]  # UTC, no offset; CR kept
    assert "&#13;" in text and fields["s"]["datatype"] == "unicodeChar"


def test_convert_names_a_complex_column_as_a_usage_error(tmp_path, capsys):
    path = tmp_path / "c.fits"
    torchfits.table.write(
        str(path), {"C": np.array([1 + 2j], dtype=np.complex64), "X": np.arange(1)}
    )
    assert main(["convert", str(path), str(tmp_path / "c.vot")]) == 2
    assert "'C'" in capsys.readouterr().err
    assert main(["convert", str(path), str(tmp_path / "c.vot"), "-c", "X"]) == 0


def test_a_scheme_inside_a_local_path_is_a_local_destination(tmp_path):
    # Only a leading scheme is a URL: "d/http://t.vot" is the local file
    # d/http:/t.vot, which any "://" refused as a URL destination.
    folder = tmp_path / "d" / "http:"
    folder.mkdir(parents=True)
    torchfits.table.write_votable(f"{tmp_path}/d/http://t.vot", pa.table({"a": [1]}))
    assert _parse((folder / "t.vot").read_text())[3] == [["1"]]


def test_a_missing_cell_with_one_integer_is_empty():
    # It needs no TNULL: only a missing element next to others has no form.
    cells = pa.array([[1], None, [3]], pa.list_(pa.int32(), 1))
    out = io.StringIO()
    torchfits.table.write_votable(out, pa.table({"A": cells}))
    rows = out.getvalue().split("<TABLEDATA>\n")[1].split("</TABLEDATA>")[0]
    assert rows == ("<TR><TD>1</TD></TR>\n<TR><TD/></TR>\n<TR><TD>3</TD></TR>\n")
