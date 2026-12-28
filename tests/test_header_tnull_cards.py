"""A header's ``TNULLn`` is written only as the null the column is stored with.

A header read from a file carries the ``TNULLn`` of the column it was read
with: the stored integer that marks a null cell of that column. Written
again with a column stored the same way, the card keeps marking those cells;
written with a column stored otherwise, it marked a valid value as null
(``TNULL1 = -1`` of an ``int16`` column over a float or ``int32`` column
holding a valid -1), and over the column ``table.writer`` stores its nulls
in, it named another value than the writer's own sentinel. Every table
writer drops such a card, and a ``schema=`` null wins over the header's.
"""

import numpy as np
import pyarrow as pa
import pytest

import torchfits
import torchfits.table as table
from torchfits import Header
from torchfits.hdu import HDUList, TableHDU, TensorHDU


def _inserted(out, columns, header):
    torchfits.write(out, np.zeros((2, 2), np.float32))
    torchfits.insert_hdu(out, TableHDU(columns, header=header), index=1)


def _replaced(out, columns, header):
    table.write(out, {"x": np.arange(3, dtype=np.int32)})
    torchfits.replace_hdu(out, 1, TableHDU(columns, header=header))


def _streamed(out, columns, header, **kwargs):
    with table.writer(out, header=header, **kwargs) as writer:
        writer.write(columns)


def _streamed_after_image(out, columns, header):
    torchfits.write(out, np.zeros((2, 2), np.float32))
    _streamed(out, columns, header, append=True)


_WRITERS = {
    "to_fits": lambda o, c, h: TableHDU(c, header=h).to_fits(o),
    "hdulist": lambda o, c, h: HDUList(
        [TensorHDU(header=Header()), TableHDU(c, header=h)]
    ).write(o),
    "insert-hdu": _inserted,
    "replace-hdu": _replaced,
    "table.write": lambda o, c, h: table.write(o, c, header=h),
    "table.write-compress": lambda o, c, h: table.write(o, c, header=h, compress=True),
    "write": lambda o, c, h: torchfits.write(o, c, header=h),
    "write-compress": lambda o, c, h: torchfits.write(o, c, header=h, compress=True),
    "table.writer": _streamed,
    "table.writer-compress": lambda o, c, h: _streamed(o, c, h, compress=True),
    "table.writer-append": _streamed_after_image,
}

# The writers that take an Arrow table (TableHDU takes a dict of columns).
_ARROW_WRITERS = {
    "table.write": _WRITERS["table.write"],
    "table.write-compress": _WRITERS["table.write-compress"],
    "write": _WRITERS["write"],
    "write-compress": _WRITERS["write-compress"],
}

_STREAM_WRITERS = {
    "table.writer": _streamed,
    "table.writer-compress": lambda o, c, h: _streamed(o, c, h, compress=True),
    "table.writer-append": _streamed_after_image,
    "table.writer-ascii": lambda o, c, h: _streamed(o, c, h, table_type="ascii"),
}


def _read_header(tmp_path):
    """The header of an int16 column ``a`` whose nulls are stored as -1."""
    src = str(tmp_path / "src.fits")
    table.write(src, {"a": np.array([1, -1, 3], np.int16)}, schema={"a": {"null": -1}})
    header = torchfits.read_header(src, hdu=1)
    assert header["TNULL1"] == -1
    return header


def _written(path):
    hdu = 1 if torchfits.read_header(path, hdu=1).get("TFIELDS") else 2
    header = torchfits.read_header(path, hdu=hdu)
    return header.get("TNULL1"), table.read(path, hdu=hdu)["a"].to_pylist()


@pytest.mark.parametrize("how", sorted(_WRITERS))
def test_a_column_stored_as_read_keeps_the_headers_tnull(tmp_path, how):
    out = str(tmp_path / "out.fits")
    _WRITERS[how](out, {"a": np.array([1, -1, 3], np.int16)}, _read_header(tmp_path))
    assert _written(out) == (-1, [1, None, 3])


@pytest.mark.parametrize("how", sorted(_WRITERS))
def test_a_column_stored_as_another_integer_drops_the_headers_tnull(tmp_path, how):
    out = str(tmp_path / "out.fits")
    columns = {"a": np.array([0, -1, 70000], np.int32)}
    _WRITERS[how](out, columns, _read_header(tmp_path))
    assert _written(out) == (None, [0, -1, 70000])


@pytest.mark.parametrize("how", sorted(_WRITERS))
def test_a_column_stored_under_another_zero_drops_the_headers_tnull(tmp_path, how):
    out = str(tmp_path / "out.fits")
    columns = {"a": np.array([1, 65535, 3], np.uint16)}
    _WRITERS[how](out, columns, _read_header(tmp_path))
    assert _written(out) == (None, [1, 65535, 3])


@pytest.mark.parametrize("how", sorted(_WRITERS))
def test_a_float_column_drops_the_headers_tnull(tmp_path, how):
    out = str(tmp_path / "out.fits")
    _WRITERS[how](out, {"a": np.array([1.0, -1.0, 5.0])}, _read_header(tmp_path))
    assert _written(out) == (None, [1.0, -1.0, 5.0])


@pytest.mark.parametrize("ascii_writer", ["table.write", "table.writer"])
def test_an_ascii_float_field_drops_an_integer_columns_tnull(tmp_path, ascii_writer):
    out = str(tmp_path / "out.fits")
    columns = {"a": np.array([1.0, -1.0, 5.0])}
    header = _read_header(tmp_path)
    if ascii_writer == "table.write":
        table.write(out, columns, header=header, table_type="ascii")
    else:
        _streamed(out, columns, header, table_type="ascii")
    assert _written(out) == (None, [1.0, -1.0, 5.0])


@pytest.mark.parametrize("ascii_writer", ["table.write", "table.writer"])
def test_an_ascii_integer_field_keeps_the_headers_tnull(tmp_path, ascii_writer):
    out = str(tmp_path / "out.fits")
    columns = {"a": np.array([1, -1, 3], np.int16)}
    header = _read_header(tmp_path)
    if ascii_writer == "table.write":
        table.write(out, columns, header=header, table_type="ascii")
    else:
        _streamed(out, columns, header, table_type="ascii")
    assert _written(out) == (-1, [1, None, 3])


@pytest.mark.parametrize("how", sorted(_ARROW_WRITERS))
def test_a_nullable_column_stored_as_float_drops_the_headers_tnull(tmp_path, how):
    # A nullable integer column is stored as float64 (NaN for null) by the
    # one-shot writers; the header's TNULL1 = -1 turned its valid -1 null.
    out = str(tmp_path / "out.fits")
    columns = pa.table({"a": pa.array([1, None, -1, 5], pa.int16())})
    _ARROW_WRITERS[how](out, columns, _read_header(tmp_path))
    tnull, values = _written(out)
    assert tnull is None
    assert values[0] == 1.0 and np.isnan(values[1]) and values[2:] == [-1.0, 5.0]


@pytest.mark.parametrize("how", sorted(_STREAM_WRITERS))
def test_the_stream_writers_own_null_wins_over_the_headers_tnull(tmp_path, how):
    out = str(tmp_path / "out.fits")
    columns = pa.table({"a": pa.array([1, None, -1, 5], pa.int16())})
    _STREAM_WRITERS[how](out, columns, _read_header(tmp_path))
    assert _written(out) == (-32768, [1, None, -1, 5])


@pytest.mark.parametrize("ascii_table", [False, True])
def test_a_schema_null_wins_over_the_headers_tnull(tmp_path, ascii_table):
    out = str(tmp_path / "out.fits")
    table.write(
        out,
        {"a": np.array([1, -1, 5], np.int16)},
        header=_read_header(tmp_path),
        schema={"a": {"null": 5}},
        table_type="ascii" if ascii_table else "binary",
    )
    assert _written(out) == (5, [1, -1, None])


def _ascii_source(tmp_path, tnull):
    """A one-column ASCII table (``I6``) whose second field is null."""
    path = tmp_path / "ascii.fits"

    def card(key, value):
        return f"{key:<8}= {value:>20}".ljust(80).encode()

    primary = b"".join(
        [card("SIMPLE", "T"), card("BITPIX", "8"), card("NAXIS", "0")]
    ) + b"END".ljust(80)
    cards = [
        card("XTENSION", "'TABLE   '"),
        card("BITPIX", "8"),
        card("NAXIS", "2"),
        card("NAXIS1", "6"),
        card("NAXIS2", "3"),
        card("PCOUNT", "0"),
        card("GCOUNT", "1"),
        card("TFIELDS", "1"),
        card("TTYPE1", "'a       '"),
        card("TBCOL1", "1"),
        card("TFORM1", "'I6      '"),
        card("TNULL1", tnull),
    ]
    header = b"".join(cards) + b"END".ljust(80)
    null = tnull.strip("'").ljust(6)
    data = (b"     1" + null.encode() + b"     3").ljust(2880, b" ")
    path.write_bytes(primary.ljust(2880, b" ") + header.ljust(2880, b" ") + data)
    return str(path)


@pytest.mark.parametrize("how", sorted(_WRITERS))
def test_an_ascii_tables_integer_null_goes_to_a_binary_table(tmp_path, how):
    # The ASCII header's TFORM1 = 'I6' is no binary layout: its TNULL1, the
    # value a null field reads as, marks the null in the binary table too.
    src = _ascii_source(tmp_path, "-32768")
    out = str(tmp_path / "out.fits")
    raw = table.read_torch(src, hdu=1)["a"].numpy()
    _WRITERS[how](out, {"a": raw}, torchfits.read_header(src, hdu=1))
    assert _written(out) == (-32768, [1, None, 3])


@pytest.mark.parametrize("how", sorted(_WRITERS))
def test_an_ascii_tables_null_string_goes_to_a_binary_table_as_its_null(tmp_path, how):
    # TNULL1 = 'NULL' is no binary null (a binary TNULLn is an integer): it
    # is written as the value read_torch reads the null field as, the I6
    # field's int32 minimum, so the null stays null.
    src = _ascii_source(tmp_path, "'NULL'")
    out = str(tmp_path / "out.fits")
    raw = table.read_torch(src, hdu=1)["a"].numpy()
    _WRITERS[how](out, {"a": raw}, torchfits.read_header(src, hdu=1))
    assert _written(out) == (-(2**31), [1, None, 3])


@pytest.mark.parametrize("how", sorted(_WRITERS))
def test_reordered_columns_keep_their_headers_tnull(tmp_path, how):
    # Each card follows its column by name: the TFORMn compared with a
    # written column is that of the header column of its name.
    src = str(tmp_path / "src.fits")
    table.write(
        src,
        {"a": np.array([1, -1, 3], np.int16), "b": np.array([5, -9, 7], np.int32)},
        schema={"a": {"null": -1}, "b": {"null": -9}},
    )
    out = str(tmp_path / "out.fits")
    columns = {
        "b": np.array([5, -9, 7], np.int32),
        "a": np.array([1, -1, 3], np.int16),
    }
    _WRITERS[how](out, columns, torchfits.read_header(src, hdu=1))
    hdu = 1 if torchfits.read_header(out, hdu=1).get("TFIELDS") else 2
    header = torchfits.read_header(out, hdu=hdu)
    got = table.read(out, hdu=hdu)
    assert [header.get("TNULL1"), header.get("TNULL2")] == [-9, -1]
    assert got["b"].to_pylist() == [5, None, 7]
    assert got["a"].to_pylist() == [1, None, 3]


_OFFSET_NULLS = {
    "uint16": (np.uint16, 65535),
    "uint32": (np.uint32, 2**32 - 1),
    "uint64": (np.uint64, 2**64 - 1),
    "int8": (np.int8, -128),
}


@pytest.mark.parametrize("dtype", sorted(_OFFSET_NULLS))
@pytest.mark.parametrize("how", sorted(_WRITERS))
def test_an_offset_column_stored_as_read_keeps_the_headers_tnull(tmp_path, how, dtype):
    # Stored under its TZEROn as the header's file stored it, so the card
    # still names its null.
    kind, null = _OFFSET_NULLS[dtype]
    values = np.array([1, null, 3], kind)
    src = str(tmp_path / "src.fits")
    table.write(src, {"a": values}, schema={"a": {"null": null}})
    out = str(tmp_path / "out.fits")
    _WRITERS[how](out, {"a": values.copy()}, torchfits.read_header(src, hdu=1))
    tnull, got = _written(out)
    assert tnull is not None and got == [1, None, 3]


def _compressed_read_header(tmp_path, values, null):
    """The header ``read_header`` gives of a tile-compressed table whose
    column ``a`` stores its nulls as *null*: its ``TFORM1`` is the
    compressed tile column ('1QB(...)'), its ``ZFORM1`` the column's own."""
    src = str(tmp_path / "zsrc.fits")
    table.write(src, {"a": values}, schema={"a": {"null": null}}, compress=True)
    header = torchfits.read_header(src, hdu=1, decompress=False)
    assert header["ZTABLE"] is True
    assert str(header["TFORM1"]).startswith("1Q")
    assert header.get("TNULL1") is not None
    return header


@pytest.mark.parametrize("dtype", ["int16", *sorted(_OFFSET_NULLS)])
@pytest.mark.parametrize("how", sorted(_WRITERS))
def test_a_compressed_tables_header_keeps_the_tnull_of_its_columns(
    tmp_path, how, dtype
):
    kind, null = _OFFSET_NULLS.get(dtype, (np.int16, -1))
    values = np.array([1, null, 3], kind)
    header = _compressed_read_header(tmp_path, values, null)
    out = str(tmp_path / "out.fits")
    _WRITERS[how](out, {"a": values.copy()}, header)
    tnull, got = _written(out)
    assert tnull == header["TNULL1"]
    assert got == [1, None, 3]


@pytest.mark.parametrize("how", sorted(_WRITERS))
def test_a_compressed_tables_header_tnull_goes_from_another_layout(tmp_path, how):
    header = _compressed_read_header(tmp_path, np.array([1, -1, 3], np.int16), -1)
    out = str(tmp_path / "out.fits")
    _WRITERS[how](out, {"a": np.array([0, -1, 70000], np.int32)}, header)
    assert _written(out) == (None, [0, -1, 70000])


def _written_column(path, name):
    hdu = 1 if torchfits.read_header(path, hdu=1).get("TFIELDS") else 2
    return table.read(path, hdu=hdu)[name].to_pylist()


@pytest.mark.parametrize("order", [("g", "a"), ("g",)], ids=["reordered", "subset"])
@pytest.mark.parametrize("how", sorted(_WRITERS))
def test_a_compressed_tables_moved_columns_keep_their_headers_tnull(
    tmp_path, how, order
):
    """A column's ZFORMn moves with its other cards: g's TNULLn was checked
    against the ZFORMn of the column in its place and dropped, so g's null
    read back as 255."""
    src = str(tmp_path / "zsrc.fits")
    values = {"a": np.int32([1, 2, 3]), "g": np.uint8([1, 255, 3])}
    table.write(src, values, schema={"g": {"null": 255}}, compress=True)
    header = torchfits.read_header(src, hdu=1, decompress=False)
    out = str(tmp_path / "out.fits")
    _WRITERS[how](out, {name: values[name].copy() for name in order}, header)
    assert _written_column(out, "g") == [1, None, 3]


@pytest.mark.parametrize("how", sorted(_WRITERS))
def test_a_compressed_tables_moved_column_of_another_layout_drops_its_tnull(
    tmp_path, how
):
    """Checked against the ZFORMn of the column in its place (int32, as it
    is written), an int16 column's TNULLn made the valid -1 null."""
    src = str(tmp_path / "zsrc.fits")
    table.write(
        src,
        {"x": np.int16([1, -1, 3]), "y": np.int32([4, 5, 6])},
        schema={"x": {"null": -1}},
        compress=True,
    )
    header = torchfits.read_header(src, hdu=1, decompress=False)
    out = str(tmp_path / "out.fits")
    _WRITERS[how](out, {"y": np.int32([4, 5, 6]), "x": np.int32([-1, 7, 8])}, header)
    assert _written_column(out, "x") == [-1, 7, 8]
