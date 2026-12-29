"""Nulls, units, names, and cards that a table brings from the library that made it."""

import importlib

import numpy as np
import pytest

import torchfits
from torchfits import table

pa = pytest.importorskip("pyarrow")
fits = importlib.import_module("astropy.io.fits")
Table = importlib.import_module("astropy.table").Table
units = importlib.import_module("astropy.units")


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "table.fits")


@pytest.fixture
def new(tmp_path):
    return str(tmp_path / "new.fits")


def write(path, *columns, name=None):
    fits.BinTableHDU.from_columns(columns, name=name).writeto(path, overwrite=True)


def contents(path):
    return table.read(path).to_pydict()


def write_batches(path, *batches):
    with table.writer(path, overwrite=True) as out:
        for batch in batches:
            out.write(batch)


WRITERS = {
    "table.write": lambda path, rows: table.write(path, rows, overwrite=True),
    "write": lambda path, rows: torchfits.write(path, rows, overwrite=True),
    "writer": lambda path, rows: write_batches(path, rows),
}

# The dtype of the stored numbers, TZERO, TSCAL, and TNULL of a column.
STORED = [
    (">i2", 32768, 1, -32765),
    (">i2", 0, 1, 3),
    (">i2", 0, 0.5, 3),
    (">i2", 10, 1, 3),
    (">i2", 100.5, 2, 3),
    (">i4", 2**31, 1, -5),
    (">i8", 2**63, 1, 3 - 2**63),
]


@pytest.mark.parametrize("writer", [*WRITERS, "append_rows"])
@pytest.mark.parametrize("stored", STORED)
def test_the_nulls_of_a_fits_rec(path, new, stored, writer):
    """The null of an unsigned column became a number, 3 of a TZERO of 32768."""
    dtype, zero, scale, null = stored
    letter = {"2": "I", "4": "J", "8": "K"}[dtype[-1]]
    write(path, fits.Column("a", letter, null=null, array=np.zeros(3, dtype)))
    with open(path, "rb") as file:
        data = file.read().replace(
            np.zeros(3, dtype).tobytes().ljust(2880, b"\0"),
            np.array([1, null, 7], dtype).tobytes().ljust(2880, b"\0"),
        )
    with open(path, "wb") as file:
        file.write(data)
    fits.setval(path, "TSCAL1", value=scale, ext=1)
    fits.setval(path, "TZERO1", value=zero, ext=1)

    values = contents(path)["a"]
    assert values[1] is None and None not in values[::2]
    records = fits.getdata(path, 1)
    if writer == "append_rows":
        table.append_rows(path, records)
        assert contents(path)["a"] == values * 2
    else:
        WRITERS[writer](new, records)
        # What becomes a column of floating point numbers has NaN for a null.
        got = contents(new)["a"]
        assert got[::2] == values[::2]
        assert got[1] is None or np.isnan(got[1])


def test_a_null_that_the_notes_of_an_arrow_table_name(path, new):
    """A valid value that equals this TNULL became a null, too."""
    write(path, fits.Column("a", "J", null=-9, array=[1, -9]))
    first = table.read(path, include_fits_metadata=True)
    column = pa.array([-9, None], pa.int32())
    second = first.set_column(0, first.schema.field("a"), column)
    for name in ("table.write", "writer"):
        WRITERS[name](new, second)
        got = contents(new)["a"]
        assert got[0] == -9 and (got[1] is None or np.isnan(got[1]))
        assert fits.getheader(new, 1).get("TNULL1") != -9
        WRITERS[name](new, first)
        assert contents(new) == {"a": [1, None]}
        assert fits.getheader(new, 1)["TNULL1"] == -9
    torchfits.write(new, second, overwrite=True)
    assert contents(new)["a"][0] == -9
    # The first batch has chosen the null of the whole table.
    with pytest.raises(ValueError, match="-9"):
        write_batches(new, first, second)
    write_batches(new, second, first)
    assert contents(new) == {"a": [-9, None, 1, None]}


@pytest.mark.parametrize("writer", WRITERS)
def test_the_null_of_a_vector_column(path, new, writer):
    """Its cells became cells of any length with the type float64 in one writer."""
    cells = pa.array([[1, 2], [3, None], None], pa.list_(pa.int32(), 2))
    values = [[1, 2], [3, None], [None, None]]
    for null, kept in ((None, None), (-9, -9), (3, None)):
        notes = None if null is None else {"fits_tnull": str(null)}
        field = pa.field("a", cells.type, metadata=notes)
        WRITERS[writer](new, pa.table([cells], pa.schema([field])))
        header = fits.getheader(new, 1)
        assert header["TFORM1"] == "2J"
        assert contents(new)["a"] == values
        if kept is not None and writer != "write":
            assert header["TNULL1"] == kept
    WRITERS[writer](new, pa.table({"a": cells.cast(pa.list_(pa.float32(), 2))}))
    assert fits.getheader(new, 1)["TFORM1"] == "2E"
    want = np.array([[1, 2], [3, np.nan], [np.nan] * 2], "f4")
    np.testing.assert_array_equal(table.read_torch(new)["a"].numpy(), want)


@pytest.mark.parametrize("writer", WRITERS)
def test_nulls_in_cells_of_several_axes(path, new, writer):
    cells = np.array([[[1, 2], [3, -9]], [[-9, 5], [6, 7]]])
    write(path, fits.Column("a", "4J", dim="(2,2)", null=-9, array=cells))
    rows = table.read(path, include_fits_metadata=True)
    WRITERS[writer](new, rows)
    want = [[1, 2, 3, None], [None, 5, 6, 7]]
    got = np.array(contents(new)["a"], float).reshape(2, 4)
    np.testing.assert_array_equal(got, np.array(want, float))
    assert fits.getheader(new, 1)["TDIM1"] == "(2,2)"


def test_keywords_of_the_user_that_begin_like_those_of_columns(new):
    """TEMP1 and TIME3 were taken for keywords that describe a column."""
    rows = Table({"a": [1, 2]})
    mine = {"TEMP1": 270.5, "TEXP2": 60, "TIME3": "x", "TBCK1": 1, "OBJECT": "M13"}
    rows.meta.update(mine, TFORM9="J", TDIM1="(1)", TNULL1=5)
    for writer in ("table.write", "write"):
        WRITERS[writer](new, rows)
        header = fits.getheader(new, 1)
        assert {key: header.get(key) for key in mine} == mine
        assert not {"TFORM9", "TDIM1", "TNULL1"} & set(header)


UNITS = [
    *("1/s", "Msun", "hr", "au", "l", "%", "bar", "gauss", "100 km/s", "1e-17 erg/s"),
    *("deg C", "counts", "ADU", "erg/s/cm^2/Hz", "mag/arcsec**2", "maggy", "DN"),
    *("e-/s", "log(cm.s**-2)", "weird unit", "10**-17 erg s-1", "km s-1", "[solMass]"),
]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("unit", UNITS)
def test_a_table_takes_its_own_rows_with_their_units(path, unit):
    """Astropy writes "1/s" as "1 / s" and "Msun" as "solMass"."""
    write(path, fits.Column("f", "D", unit=unit, array=[1.0, 2.0]))
    table.append_rows(path, table.read_astropy(path))
    assert contents(path)["f"] == [1.0, 2.0, 1.0, 2.0]
    assert fits.getheader(path, 1)["TUNIT1"] == unit


def test_rows_with_other_units(path):
    write(path, fits.Column("f", "D", unit="km/s", array=[1.0]))
    for unit in (units.m / units.s, units.km / units.hour, units.mag):
        with pytest.raises(ValueError, match="km/s"):
            table.append_rows(path, {"f": [1.0] * unit})
    assert contents(path)["f"] == [1.0]


def test_rows_without_a_text_column_of_any_length(path):
    texts = np.array(["abc"], object)
    write(path, fits.Column("a", "J", array=[1]), fits.Column("t", "PA()", array=texts))
    table.append_rows(path, {"a": [2]})
    table.insert_rows(path, {"a": [0, 5]}, row=0)
    assert contents(path) == {"a": [0, 5, 1, 2], "t": ["", "", "abc", ""]}


@pytest.mark.parametrize("name", [None, "MINE"])
def test_a_table_without_a_name_gets_none(path, new, name):
    """Only one of the ways to write a table called it "Table"."""
    write(path, fits.Column("a", "J", array=[1, 2]), name=name)
    header, rows = torchfits.read_header(path, 1), table.read(path)
    table.write(new, rows, header=header, overwrite=True)
    assert fits.getheader(new, 1).get("EXTNAME") == name
    table.write(new, iter(rows.to_batches()), header=header, overwrite=True)
    assert fits.getheader(new, 1).get("EXTNAME") == name
    with table.writer(new, header=header, overwrite=True) as out:
        out.write(rows)
    assert fits.getheader(new, 1).get("EXTNAME") == name


def test_the_home_folder_in_names_of_other_formats(path, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "home").mkdir()
    write(path, fits.Column("a", "J", array=[1, 2]))
    (tmp_path / "home" / "in.fits").write_bytes(open(path, "rb").read())
    for ending in ("csv", "parquet", "ipc", "votable"):
        write_as = getattr(table, f"write_{ending}")
        write_as(f"~/rows.{ending}", pa.table({"a": [1, 2]}))
        write_as(f"~/file.{ending}", "~/in.fits")
        for made in ("rows", "file"):
            assert (tmp_path / "home" / f"{made}.{ending}").stat().st_size
    assert not (tmp_path / "~").exists()


@pytest.mark.parametrize("null", [-1, 256])
@pytest.mark.parametrize("reads", ["arrow", "astropy"])
@pytest.mark.parametrize("writer", [table.write, torchfits.write, write_batches])
def test_a_tnull_that_no_cell_can_have(path, new, writer, reads, null):
    write(path, fits.Column("x", "B", array=np.array([1, 2], "u1")))
    fits.setval(path, "TNULL1", value=null, ext=1)
    arrow = reads == "arrow"
    rows = table.read(path, include_fits_metadata=True) if arrow else fits.getdata(path)
    writer(new, rows)
    assert contents(new) == {"x": [1, 2]}
    assert "TNULL1" not in torchfits.read_header(new, 1)


def test_the_null_of_large_numbers_that_a_float_cannot_tell_apart(path, new):
    write(path, fits.Column("x", "K", null=0, array=np.array([9, -7, 0])))
    fits.setval(path, "TZERO1", value=2**63, ext=1)
    for uint in (True, False):
        with fits.open(path, uint=uint) as hdus:
            table.write(new, hdus[1].data, overwrite=True)
        found = contents(new)["x"]
        assert [value is None or value != value for value in found] == [0, 0, 1]


@pytest.mark.parametrize(
    "there, here", [("ms", "m s"), ("ms-1", "m s-1"), ("km", "k m")]
)
def test_a_blank_between_two_units_is_a_product(path, there, here):
    table.write(path, {"t": np.array([1.0])}, schema={"t": {"unit": there}})
    rows = Table({"t": np.array([5.0])})
    for unit in (here, there):
        table.replace_column(path, "t", np.array([1.0]), unit=unit)
        rows["t"].unit = units.Unit(there)
        if unit == there:
            table.append_rows(path, rows)
            assert contents(path) == {"t": [1.0, 5.0]}
        else:
            with pytest.raises(ValueError, match="Convert them first"):
                table.append_rows(path, rows)


@pytest.mark.parametrize("there, here", [("km/s", "km / s"), ("m**2", "m ** 2")])
def test_other_blanks_in_units_mean_nothing(path, there, here):
    table.write(path, {"t": np.array([1.0])}, schema={"t": {"unit": there}})
    field = pa.field("t", pa.float64(), metadata={"fits_tunit": here})
    table.append_rows(path, pa.table([pa.array([5.0])], pa.schema([field])))
    assert contents(path) == {"t": [1.0, 5.0]}


def test_keywords_about_columns_in_the_notes_of_a_table(new):
    """They name a column by its number, which the next change of the table can make
    that of another one. Astropy leaves them out as well."""
    rows = Table({"a": [1]}, meta={"TCTYP1": "RA", "TCRVL1": 1.0, "TEMP1": 4})
    table.write(new, rows)
    header = torchfits.read_header(new, 1)
    assert header["TEMP1"] == 4
    assert "TCTYP1" not in header and "TCRVL1" not in header
