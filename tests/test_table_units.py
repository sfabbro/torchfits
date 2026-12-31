"""What a table says about its columns goes with it: units, nulls and keywords.

A table with units was written without them, and rows in nJy went into a column
in mJy as they were. Astropy is the judge of each file.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torchfits

u = pytest.importorskip("astropy.units")
fits = pytest.importorskip("astropy.io.fits")
astropy_table = pytest.importorskip("astropy.table")
MaskedColumn = astropy_table.MaskedColumn
QTable = astropy_table.QTable
Table = astropy_table.Table

FLUX = [1.5, 2.5]


def _table(**meta):
    counts = MaskedColumn(np.array([1, 2], "i2"), mask=[False, True], fill_value=-9)
    return Table({"FLUX": FLUX * u.nJy, "N": counts}, meta=meta)


def _units(path, hdu=1):
    with fits.open(path) as hdus:
        return [column.unit for column in hdus[hdu].columns]


def _write_hdus(path, table, **options):
    hdus = [torchfits.TensorHDU(), torchfits.TableHDU(table)]
    torchfits.HDUList(hdus).write(path, **options)


def _write_batches(path, table, **options):
    with torchfits.table.writer(path, **options) as writer:
        writer.write(table)


def _insert(path, table, **options):
    torchfits.write(path, torch.zeros(2, 2), **options)
    torchfits.insert_hdu(path, table, 1)


WRITERS = {
    "table.write": torchfits.table.write,
    "table.write, ascii": lambda *a, **k: torchfits.table.write(
        *a, table_type="ascii", **k
    ),
    "write": torchfits.write,
    "write, compressed": lambda *a, **k: torchfits.write(*a, compress=True, **k),
    "TableHDU": _write_hdus,
    "writer": _write_batches,
    "insert_hdu": _insert,
}
TABLES = {
    "Table": lambda: _table(),
    "QTable": lambda: QTable(_table()),
    "columns": lambda: {"FLUX": FLUX * u.nJy, "N": np.array([1, 2], "i2")},
}


@pytest.mark.parametrize("table", TABLES)
@pytest.mark.parametrize("write", WRITERS)
def test_every_writer_keeps_the_units(tmp_path, write, table):
    path = str(tmp_path / "a.fits")
    WRITERS[write](path, TABLES[table](), overwrite=True)
    assert _units(path) == ["nJy", None]
    assert fits.getdata(path, 1)["FLUX"].tolist() == FLUX


def test_a_compressed_table_keeps_the_units(tmp_path):
    path = str(tmp_path / "a.fits")
    torchfits.table.write(path, _table(), compress=True)
    header = fits.getheader(path, 1)  # astropy leaves such a table as it is stored
    assert (header["ZTABLE"], header["TUNIT1"]) == (True, "nJy")


def test_a_unit_that_fits_has_no_name_for_is_its_text(tmp_path):
    path = str(tmp_path / "a.fits")
    torchfits.table.write(path, {"A": [1.0] * u.imperial.mile, "B": [1.0] * u.m / u.s})
    assert _units(path) == ["mi", "m s-1"]


def test_an_arrow_table_with_metadata_keeps_units_and_nulls(tmp_path):
    source, path = str(tmp_path / "source.fits"), str(tmp_path / "a.fits")
    _table().write(source)
    table = torchfits.table.read(source, include_fits_metadata=True)
    torchfits.table.write(path, table)
    header = fits.getheader(path, 1)
    assert (header["TUNIT1"], header["TNULL2"], header["TFORM2"]) == ("nJy", -9, "1I")
    assert torchfits.table.read(path).equals(torchfits.table.read(source))


def test_batches_of_a_scan_keep_units_and_nulls(tmp_path):
    source, path = str(tmp_path / "source.fits"), str(tmp_path / "a.fits")
    _table().write(source)
    with torchfits.table.writer(path) as writer:
        for batch in torchfits.table.scan(source, include_fits_metadata=True):
            writer.write(batch)
    header = fits.getheader(path, 1)
    assert (header["TUNIT1"], header["TNULL2"], header["TFORM2"]) == ("nJy", -9, "1I")


@pytest.mark.parametrize("scale, zero", [(2.0, 0.0), (1.0, 32768.0), (1.0, 0.0)])
def test_a_null_of_stored_numbers_is_not_one_of_values(tmp_path, scale, zero):
    """``TNULLn`` is about what is stored, and a scaled column has other values."""
    source, path = str(tmp_path / "source.fits"), str(tmp_path / "a.fits")
    stored = np.array([(1,), (2,), (3,)], [("N", ">i2")])
    header = fits.Header({"TNULL1": 2, "TSCAL1": scale, "TZERO1": zero})
    fits.BinTableHDU(stored, header).writeto(source)
    with fits.open(source, mode="update") as hdus:
        hdus[1].header.update(header)
    values = [scale + zero, None, 3 * scale + zero]
    table = torchfits.table.read(source, include_fits_metadata=True)
    assert table["N"].to_pylist() == values
    torchfits.table.write(path, table)
    # A null of a floating-point column is a NaN in the file.
    written = torchfits.table.read(path)["N"].to_pylist()
    assert [None if value != value else value for value in written] == values


def test_what_the_caller_says_wins(tmp_path):
    path = str(tmp_path / "a.fits")
    write = torchfits.table.write
    write(path, _table(), schema={"FLUX": {"unit": "Jy"}}, overwrite=True)
    assert _units(path) == ["Jy", None]
    cards = {"TTYPE1": "FLUX", "TUNIT1": "mJy"}
    write(path, _table(obs="a"), header=cards, overwrite=True)
    assert _units(path) == ["mJy", None]
    assert "OBS" not in fits.getheader(path, 1)
    torchfits.write(path, _table(), header=cards, overwrite=True)
    assert _units(path) == ["mJy", None]


@pytest.mark.parametrize("write", ["table.write", "write", "write, compressed"])
def test_the_keywords_of_an_astropy_table_go_along(tmp_path, write):
    path = str(tmp_path / "a.fits")
    meta = {
        "observer": "me",
        "exptime": np.float32(1.5),
        "comments": ["one", "two"],
        "long keyword here": 3,
        # What a header cannot hold, or the writer knows better.
        "nested": {"a": 1},
        "none": None,
        "nan": float("nan"),
        "text": "\u03b1",
        "a=b": 1,
        "NAXIS1": 5,
        "TFORM1": "A",
        "__serialized_columns__": {},
    }
    WRITERS[write](path, _table(**meta), overwrite=True)
    header = fits.getheader(path, 1)
    assert (header["OBSERVER"], header["EXPTIME"]) == ("me", 1.5)
    assert list(header["COMMENT"]) == ["one", "two"]
    assert header["LONG KEYWORD HERE"] == 3
    assert (header["NAXIS1"], header["TFORM1"]) == (16, "1D")
    for name in ("NESTED", "NONE", "NAN", "TEXT", "A=B", "__SERIALIZED_COLUMNS__"):
        assert name not in header


@pytest.mark.parametrize("compress", [False, True])
def test_a_commentary_card_of_a_table_is_written_once(tmp_path, compress):
    """The compressed writer added them once with the table, and once more behind it."""
    path = str(tmp_path / "a.fits")
    cards = [("COMMENT", "one"), ("HISTORY", "two"), ("X", 1)]
    torchfits.write(path, {"A": torch.arange(3)}, header=cards, compress=compress)
    header = fits.getheader(path, 1)
    assert (list(header["COMMENT"]), list(header["HISTORY"])) == (["one"], ["two"])


def test_a_new_column_has_the_unit_of_its_values(tmp_path):
    path = str(tmp_path / "a.fits")
    torchfits.table.write(path, _table())
    torchfits.table.insert_column(path, "D", [1.0, 2.0] * u.km)
    torchfits.table.insert_column(path, "E", [1.0, 2.0] * u.km, unit="m")
    torchfits.table.replace_column(path, "FLUX", [3.0, 4.0] * u.mJy)
    assert _units(path) == ["mJy", None, "km", "m"]


ROWS = {
    "append_rows": lambda path, rows: torchfits.table.append_rows(path, rows),
    "insert_rows": lambda path, rows: torchfits.table.insert_rows(path, rows, row=0),
    "update_rows": lambda path, rows: torchfits.table.update_rows(path, rows, (0, 1)),
}


@pytest.mark.parametrize("change", ROWS)
def test_rows_in_another_unit_are_an_error(tmp_path, change):
    path = str(tmp_path / "a.fits")
    torchfits.table.write(path, _table())
    before = open(path, "rb").read()
    for flux in ([1.0] * u.mJy, [1.0] * u.m):
        for rows in ({"FLUX": flux}, Table({"FLUX": flux}), QTable({"FLUX": flux})):
            with pytest.raises(ValueError, match=f"{change}: .*'FLUX'.*in nJy"):
                ROWS[change](path, rows)
    assert open(path, "rb").read() == before


@pytest.mark.parametrize("change", ROWS)
def test_rows_in_the_same_unit_or_without_one_go_in(tmp_path, change):
    path = str(tmp_path / "a.fits")
    torchfits.table.write(path, _table())
    same = u.Unit("1e-9 Jy")
    for flux in ([7.0] * u.nJy, [7.0] * same, [7.0], np.array([7.0])):
        ROWS[change](path, {"FLUX": flux, "N": np.array([5], "i2")})
        assert 7.0 in fits.getdata(path, 1)["FLUX"]
    assert _units(path) == ["nJy", None]


def test_rows_with_a_unit_go_into_a_column_without_one(tmp_path):
    path = str(tmp_path / "a.fits")
    torchfits.table.write(path, {"FLUX": np.array(FLUX)})
    torchfits.table.append_rows(path, {"FLUX": [7.0] * u.mJy})
    assert fits.getdata(path, 1)["FLUX"].tolist() == [*FLUX, 7.0]
