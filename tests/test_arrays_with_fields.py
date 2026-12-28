"""Tables as NumPy arrays with named fields, which fitsio and ``astropy.io.fits`` return."""

import numpy as np
import pytest
import torch

import torchfits
from torchfits.hdu import HDUList, TableHDU, TensorHDU

_ROWS = np.zeros(
    4,
    dtype=[
        ("RA", ">f8"),
        ("MAG", "f4"),
        ("ID", "i8"),
        ("N", ">i2"),
        ("FLAGS", "u2"),
        ("GOOD", "?"),
        ("NAME", "S5"),
        ("WORD", "U3"),
        ("SHAPE", "f4", (2, 3)),
        ("PAIR", "c8"),
    ],
)
_ROWS["RA"] = [10.5, 11, 12, np.nan]
_ROWS["ID"] = 2**60 + np.arange(4)
_ROWS["N"] = [-1, 2, -3, 4]
_ROWS["FLAGS"] = [0, 1, 65535, 2]
_ROWS["GOOD"] = [True, False, True, True]
_ROWS["NAME"] = [b"M31", b"", b"M33", b"NGC55"]
_ROWS["WORD"] = ["a", "bc", "def", ""]
_ROWS["SHAPE"] = np.arange(24).reshape(4, 2, 3)
_ROWS["PAIR"] = [1 + 2j, 3, 4j, 5]
_COLUMNS = {name: _ROWS[name] for name in _ROWS.dtype.names}


def _write(path, rows):
    torchfits.write(path, rows)


def _table_write(path, rows):
    torchfits.table.write(path, rows)


def _writer(path, rows):
    with torchfits.table.writer(path) as writer:
        writer.write(rows)
        writer.write(rows)


def _batches(path, rows):
    torchfits.table.write(path, [rows, rows])


def _ascii(path, rows):
    names = ["RA", "MAG", "N", "NAME", "WORD"]
    rows = rows[names] if isinstance(rows, np.ndarray) else {n: rows[n] for n in names}
    torchfits.table.write(path, rows, table_type="ascii")


def _compressed(path, rows):
    torchfits.table.write(path, rows, compress=True)


def _hdu(path, rows):
    HDUList([TensorHDU(torch.zeros(2, 2)), TableHDU(rows)]).write(path)


def _inserted(path, rows):
    torchfits.write(path, torch.zeros(2, 2))
    torchfits.insert_hdu(path, rows, index=1)


def _replaced(path, rows):
    torchfits.table.write(path, {"X": np.arange(3)})
    torchfits.replace_hdu(path, 1, rows)


def _changed(path, rows):
    names = [name for name in _ROWS.dtype.names if name != "SHAPE"]
    rows = rows[names] if isinstance(rows, np.ndarray) else {n: rows[n] for n in names}
    torchfits.table.write(path, {name: _COLUMNS[name] for name in names})
    torchfits.table.append_rows(path, rows)
    torchfits.table.insert_rows(path, rows, row=1)
    torchfits.table.update_rows(path, rows, slice(6, 10))


@pytest.mark.parametrize(
    "write",
    [
        _write,
        _table_write,
        _writer,
        _batches,
        _ascii,
        _compressed,
        _hdu,
        _inserted,
        _replaced,
        _changed,
    ],
)
def test_an_array_with_fields_is_a_table(tmp_path, write):
    write(tmp_path / "rows.fits", _ROWS)
    write(tmp_path / "columns.fits", _COLUMNS)
    ours = (tmp_path / "rows.fits").read_bytes()
    assert ours == (tmp_path / "columns.fits").read_bytes()
    assert b"NGC55" in ours or write is _compressed


def test_the_columns_come_back(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    torchfits.table.write(tmp_path / "a.fits", _ROWS)
    theirs = fits.getdata(tmp_path / "a.fits", 1)
    for name in _ROWS.dtype.names:
        expected = _ROWS[name]
        if expected.dtype.kind == "S":
            expected = expected.astype("U5")
        np.testing.assert_array_equal(theirs[name], expected)
        assert theirs[name].shape == expected.shape


def test_a_view_a_part_and_no_rows(tmp_path):
    path = tmp_path / "a.fits"
    for rows in (_ROWS[::2], _ROWS[["RA", "NAME"]], _ROWS[:0], _ROWS.view(np.recarray)):
        torchfits.table.write(path, rows, overwrite=True)
        columns = {name: rows[name] for name in rows.dtype.names}
        torchfits.table.write(tmp_path / "b.fits", columns, overwrite=True)
        assert path.read_bytes() == (tmp_path / "b.fits").read_bytes()
        assert torchfits.read_nrows(path) == len(rows)


def test_masked_values_are_nulls(tmp_path):
    rows = np.ma.masked_array(np.zeros(3, dtype=[("X", "f4"), ("N", "i4")]))
    rows["N"] = [1, 2, 3]
    rows["N"][1] = np.ma.masked
    rows["X"][2] = np.ma.masked
    torchfits.table.write(tmp_path / "a.fits", rows)
    columns = {name: rows[name] for name in ("X", "N")}
    torchfits.table.write(tmp_path / "b.fits", columns)
    assert (tmp_path / "a.fits").read_bytes() == (tmp_path / "b.fits").read_bytes()
    back = torchfits.table.read(tmp_path / "a.fits")
    assert back["N"].to_pylist() == pytest.approx([1, np.nan, 3], nan_ok=True)


@pytest.fixture
def of_astropy(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    column = fits.Column
    columns = [
        column("RA", "D", unit="deg", array=[1.5, 2.5, 3.5]),
        column("N", "J", null=-99, array=[1, -99, 3]),
        column("U", "I", bzero=32768, array=np.array([0, 40000, 65535], "u2")),
        column("GOOD", "L", array=[True, False, True]),
        column("NAME", "6A", array=["one", "two", "three"]),
        column("SCALED", "I", unit="mag", array=[1, 2, 4]),
        column("CELL", "4E", dim="(2,2)", array=np.arange(12.0).reshape(3, 2, 2)),
        column("LISTS", "PJ()", array=np.array([[1], [2, 3], []], dtype=object)),
    ]
    path = tmp_path / "theirs.fits"
    fits.BinTableHDU.from_columns(columns).writeto(path)
    fits.setval(path, "TSCAL6", value=0.5, ext=1)
    fits.setval(path, "TZERO6", value=10.0, ext=1)
    return path


def test_a_table_of_astropy_io_fits(tmp_path, of_astropy):
    fits = pytest.importorskip("astropy.io.fits")
    with fits.open(of_astropy) as hdus:
        for number, write in enumerate((torchfits.table.write, torchfits.write)):
            path = tmp_path / f"{number}.fits"
            write(path, hdus[1].data)
            back = fits.getdata(path, 1)
            for name in hdus[1].columns.names:
                if name == "N" and write is torchfits.write:
                    # It has no schema=, and writes integers with nulls as float64.
                    np.testing.assert_array_equal(back[name], [1, np.nan, 3])
                    continue
                for one, other in zip(back[name], hdus[1].data[name], strict=True):
                    np.testing.assert_array_equal(one, other)
            units = {column.name: column.unit for column in back.columns}
            assert (units["RA"], units["SCALED"], units["N"]) == ("deg", "mag", None)
            if write is torchfits.table.write:
                assert torchfits.table.read(path)["N"].to_pylist() == [1, None, 3]


def test_rows_of_astropy_io_fits_go_to_a_table_with_another_null(tmp_path, of_astropy):
    fits = pytest.importorskip("astropy.io.fits")
    rows = fits.getdata(of_astropy, 1)
    path = tmp_path / "a.fits"
    names = ["RA", "N", "GOOD", "NAME"]
    columns = {name: rows[name][:1] for name in names}
    torchfits.table.write(path, columns, schema={"N": {"tnull": -1}})
    with pytest.raises(ValueError, match="U"):  # which the file does not have
        torchfits.table.append_rows(path, rows)
    fits.setval(of_astropy, "TNULL2", value=3, ext=1)
    with fits.open(of_astropy) as hdus:
        columns = fits.ColDefs(hdus[1].columns[:2])
        rows = fits.BinTableHDU.from_columns(columns).data.copy()
    torchfits.table.write(path, rows, overwrite=True, schema={"N": {"tnull": -1}})
    torchfits.table.append_rows(path, rows)
    assert torchfits.table.read(path)["N"].to_pylist() == [1, -99, None] * 2
    assert fits.getdata(path, 1)["N"].tolist() == [1, -99, -1] * 2


def test_a_table_of_fitsio(tmp_path, of_astropy):
    fitsio = pytest.importorskip("fitsio")
    rows = fitsio.read(str(of_astropy))
    torchfits.table.write(tmp_path / "a.fits", rows)
    back = fitsio.read(str(tmp_path / "a.fits"))
    assert back.dtype.names == rows.dtype.names
    for name in rows.dtype.names:
        for one, other in zip(back[name], rows[name], strict=True):
            if name == "NAME":  # fitsio keeps the blanks at the end
                one, other = one.rstrip(), other.rstrip()
            np.testing.assert_array_equal(one, other)


def test_rows_in_another_unit_are_refused(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    path = tmp_path / "a.fits"
    torchfits.table.write(path, {"RA": np.arange(2.0)}, schema={"RA": {"unit": "rad"}})
    column = fits.Column("RA", "D", unit="deg", array=[1.5, 2.5])
    rows = fits.BinTableHDU.from_columns([column]).data
    with pytest.raises(ValueError, match="deg"):
        torchfits.table.append_rows(path, rows)


def test_what_is_no_table_says_what_is(tmp_path):
    path = tmp_path / "a.fits"
    with pytest.raises(ValueError, match=r"has the shape \(2, 2\)"):
        torchfits.table.write(path, _ROWS.reshape(2, 2))
    for wrong in ({}, np.zeros(3), 5):
        with pytest.raises(ValueError, match="data must be a table .* named fields"):
            torchfits.table.write(path, wrong)
    torchfits.table.write(path, {"X": np.arange(3)})
    for wrong in ({}, np.zeros(3), 5):
        with pytest.raises(ValueError, match="rows must be a table .* named fields"):
            torchfits.table.append_rows(path, wrong)
