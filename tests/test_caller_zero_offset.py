"""A caller offset of 0 means zero.

uint16 / uint32 / int8 data is stored through the FITS offset conventions
(TZERO/BZERO = 32768, 2**31, -128). The convention shift ran even when the
caller set the offset to 0, and the caller's card was written anyway, so the
stored codes were shifted under ``TZERO = 0``: uint16 [0, 1, 32768, 65535]
read back as [-32768, -32767, 0, 32767] and int8 [-128, -1, 0, 127] as
[0, 127, 128, 255].
"""

import numpy as np
import pytest

import torchfits
import native_calls as cpp
import torchfits.table as table

U16 = [0, 1, 32768, 65535]
I8 = [-128, -1, 0, 127]


@pytest.mark.parametrize(
    "kwargs, tform",
    [
        ({"schema": {"c": {"bzero": 0}}}, "J"),
        ({"header": {"TZERO1": 0}}, "J"),
        ({"schema": {"c": {"bzero": 0, "format": "J"}}}, "J"),
        ({"schema": {"c": {"bzero": 0, "format": "K"}}}, "K"),
    ],
)
def test_uint16_column_with_tzero_zero(tmp_path, kwargs, tform):
    path = str(tmp_path / "t.fits")
    table.write(path, {"c": np.array(U16, np.uint16)}, **kwargs)
    header = torchfits.read_header(path, hdu=1)
    assert header["TZERO1"] == 0
    assert header["TFORM1"] == tform
    assert table.read(path).column("c").to_pylist() == U16


def test_int8_column_with_bzero_zero(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(path, {"c": np.array(I8, np.int8)}, schema={"c": {"bzero": 0}})
    header = torchfits.read_header(path, hdu=1)
    assert (header["TFORM1"], header["TZERO1"]) == ("I", 0)
    assert table.read(path).column("c").to_pylist() == I8


@pytest.mark.parametrize(
    "kwargs", [{"schema": {"v": {"bzero": 0}}}, {"header": {"TZERO1": 0}}]
)
def test_int8_vla_cells_with_tzero_zero(tmp_path, kwargs):
    # The cells were stored in the signed-byte convention (XOR 0x80) under the
    # caller's TZERO = 0, so [-1, 5] read back as [127, 133].
    path = str(tmp_path / "t.fits")
    cells = [np.array([-1, 5], np.int8), np.array(I8, np.int8)]
    table.write(path, {"v": cells}, **kwargs)
    assert table.read(path).column("v").to_pylist() == [[-1, 5], I8]
    header = torchfits.read_header(path, hdu=1)
    assert (header["TFORM1"], header["TZERO1"]) == ("1PI(4)", 0)


def test_caller_offset_that_does_not_fit_is_refused(tmp_path):
    path = str(tmp_path / "t.fits")
    with pytest.raises(ValueError, match="do not fit TFORM I"):
        table.write(
            path,
            {"c": np.array(U16, np.uint16)},
            schema={"c": {"bzero": 0, "format": "I"}},
        )


def test_caller_offset_moves_tnull(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(
        path,
        {"c": np.array([0, 7, 65535], np.uint16)},
        schema={"c": {"bzero": 0, "null": 7}},
    )
    assert torchfits.read_header(path, hdu=1)["TNULL1"] == 7
    assert table.read(path).column("c").to_pylist() == [0, None, 65535]


def test_convention_offset_still_written(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(path, {"c": np.array(U16, np.uint16)})
    header = torchfits.read_header(path, hdu=1)
    assert (header["TFORM1"], header["TZERO1"]) == ("I", 32768)
    assert table.read(path).column("c").to_pylist() == U16


@pytest.mark.parametrize(
    "values, dtype, bzero",
    [
        (U16, np.uint16, 32768),
        (I8, np.int8, -128),
        ([0, 1, 2**31, 2**32 - 1], np.uint32, 2147483648),
    ],
)
def test_native_image_writes_the_offset_it_used(tmp_path, values, dtype, bzero):
    path = str(tmp_path / "i.fits")
    data = np.array(values, dtype)
    cpp.write_fits_file(path, [{"data": data, "header": {"BZERO": 0}}], True)
    assert torchfits.read(path).tolist() == values
    assert torchfits.read_header(path)["BZERO"] == bzero


@pytest.mark.parametrize(
    "column, zero",
    [
        (np.array(U16, np.uint16), 0),
        (np.array(I8, np.int8), 100),
        (np.array([0, 5, 2**32 - 1], np.uint32), 5),
        ([np.array(I8, np.int8), np.array([3], np.int8)], 0),
    ],
    ids=["uint16", "int8", "uint32", "int8 cells"],
)
def test_table_writer_takes_a_header_tzero_as_table_write_does(tmp_path, column, zero):
    # table.writer stored the column through its dtype's convention and
    # dropped the header's TZEROn: the file differed from table.write's
    # (uint16 under TZERO = 0 was 1I + 32768 instead of 1J + 0).
    from torchfits._io_engine._hdu_splice import hdu_byte_spans

    written, streamed = str(tmp_path / "w.fits"), str(tmp_path / "s.fits")
    table.write(written, {"c": column}, header={"TZERO1": zero})
    with table.writer(streamed, header={"TZERO1": zero}) as w:
        w.write({"c": column})
    data = []
    for path in (written, streamed):
        _, start, end = hdu_byte_spans(path)[1]
        data.append(open(path, "rb").read()[start:end])
    assert data[0] == data[1]
    cards = [dict(torchfits.read_header(p, hdu=1)) for p in (written, streamed)]
    assert cards[0] == cards[1] and float(cards[1]["TZERO1"]) == zero


@pytest.mark.parametrize(
    "kwargs",
    [
        {"schema": {"c": {"bzero": 2**63 + 1}}},
        {"schema": {"c": {"bzero": np.uint64(2**63 + 1)}}},
        {"schema": {"c": {"bzero": str(2**63 + 1)}}},
        {"header": {"TZERO1": 2**63 + 1}},
    ],
    ids=["int", "numpy", "text", "header"],
)
def test_tzero_float64_cannot_hold_is_refused(tmp_path, kwargs):
    # FITS readers (CFITSIO included) read TZERO as a float64: 2**63 + 1
    # was written (rounded, or as text) and read as 2**63, so every value
    # read back one less than written.
    path = tmp_path / "t.fits"
    data = {"c": np.array([2**63 + 1, 2**64 - 1], np.uint64)}
    with pytest.raises(ValueError, match="'c': TZERO = 9223372036854775809"):
        table.write(str(path), data, **kwargs)
    assert not path.exists()


def test_tzero_float64_holds_is_written_exactly(tmp_path):
    path = str(tmp_path / "t.fits")
    zero = 2**63 + 2048  # a float64
    table.write(
        path,
        {"c": np.array([zero, zero + 2048], np.uint64)},
        schema={"c": {"bzero": zero}},
    )
    assert torchfits.read_header(path, hdu=1)["TZERO1"] == float(zero)
    assert table.read(path)["c"].to_pylist() == [float(zero), float(zero + 2048)]


def _replaced(path, column, zero):
    from torchfits.hdu import TableHDU

    table.write(path, {"x": np.arange(3.0)})
    torchfits.replace_hdu(path, 1, TableHDU({"c": column}), header={"TZERO1": zero})


def _inserted(path, column, zero):
    from torchfits.hdu import TableHDU

    torchfits.write(path, np.zeros((2, 2), np.float32))
    torchfits.insert_hdu(
        path, TableHDU({"c": column}), index=1, header={"TZERO1": zero}
    )


def _hdulist(path, column, zero):
    from torchfits import Header
    from torchfits.hdu import HDUList, TableHDU, TensorHDU

    hdus = [
        TensorHDU(header=Header()),
        TableHDU({"c": column}, header={"TZERO1": zero}),
    ]
    HDUList(hdus).write(path)


_TABLE_PATHS = {
    "write": lambda p, c, z: torchfits.write(p, {"c": c}, header={"TZERO1": z}),
    "write-compress": lambda p, c, z: torchfits.write(
        p, {"c": c}, header={"TZERO1": z}, compress=True
    ),
    # A list of HDUs takes header= on its first.
    "list-compress": lambda p, c, z: torchfits.write(
        p, [{"c": c}], header={"TZERO1": z}, compress=True
    ),
    "hdulist": _hdulist,
    "insert-hdu": _inserted,
    "replace-hdu": _replaced,
}


@pytest.mark.parametrize("how", sorted(_TABLE_PATHS))
@pytest.mark.parametrize(
    "column, zero",
    [
        (np.array(U16, np.uint16), 0),
        (np.array(I8, np.int8), 100),
        (np.array([0, 5, 2**32 - 1], np.uint32), 5),
        ([np.array(I8, np.int8), np.array([3], np.int8)], 0),
    ],
    ids=["uint16", "int8", "uint32", "int8 cells"],
)
def test_every_table_writer_takes_a_header_tzero_as_table_write_does(
    tmp_path, how, column, zero
):
    # write(dict), its compress= form, HDUList and the HDU rewrites stored the
    # column through its dtype's convention and dropped the header's TZEROn,
    # where table.write, table.writer and TableHDU.to_fits keep it: uint16
    # under TZERO = 0 was 1I + 32768 instead of 1J + 0. A list written with
    # compress= laid the header over a table already stored without it.
    from torchfits._io_engine._hdu_splice import hdu_byte_spans

    written, other = str(tmp_path / "w.fits"), str(tmp_path / "o.fits")
    table.write(written, {"c": column}, header={"TZERO1": zero})
    _TABLE_PATHS[how](other, column, zero)
    data = []
    for path in (written, other):
        _, start, end = hdu_byte_spans(path)[1]
        data.append(open(path, "rb").read()[start:end])
    assert data[0] == data[1]
    cards = [dict(torchfits.read_header(p, hdu=1)) for p in (written, other)]
    # The compressed writer spells a table's TFORM with its repeat count
    # ("1J" for "J"), as 1.4.0 did: the same column.
    for card in cards:
        card["TFORM1"] = card["TFORM1"].removeprefix("1")
    assert cards[0] == cards[1] and float(cards[1]["TZERO1"]) == zero


def _selected_b(path, columns):
    """``select(["b"])`` of the table *columns* written to and read from *path*."""
    from torchfits.hdu import TableHDU

    table.write(path, columns)
    with torchfits.open(path) as hdus:
        hdu = hdus[1]
        if not isinstance(hdu, TableHDU):
            hdu = hdu.materialize(device="cpu")
        return hdu.select(["b"])


def _sel_hdulist(path, sel, b, header):
    from torchfits import Header
    from torchfits.hdu import HDUList, TensorHDU

    HDUList([TensorHDU(header=Header()), sel]).write(path)


def _sel_inserted(path, sel, b, header):
    torchfits.write(path, np.zeros((2, 2), np.float32))
    torchfits.insert_hdu(path, sel, index=1)


def _sel_replaced(path, sel, b, header):
    table.write(path, {"x": np.arange(3, dtype=np.int32)})
    torchfits.replace_hdu(path, 1, sel)


_RENUMBERED_PATHS = {
    "hdulist": _sel_hdulist,
    "insert-hdu": _sel_inserted,
    "replace-hdu": _sel_replaced,
    "table.write": lambda p, s, b, h: table.write(p, {"b": b}, header=h),
    "write": lambda p, s, b, h: torchfits.write(p, {"b": b}, header=h),
    "write-compress": lambda p, s, b, h: torchfits.write(
        p, {"b": b}, header=h, compress=True
    ),
}
# Column a, then column b, each with its dtype's offset convention.
_SOURCES = {
    # Under a's TZERO1 = 32768, b read back as float64, its low bits lost.
    "uint64 after uint16": (
        np.array([0, 1, 2], np.uint16),
        np.array([2**62 + 1, 2**62 + 3, 2**62 + 5], np.uint64),
    ),
    "uint16 after uint64": (
        np.array([0, 1, 2**63], np.uint64),
        np.array([0, 1, 65535], np.uint16),
    ),
    "int8 after uint16": (
        np.array([0, 1, 65535], np.uint16),
        np.array([-128, 0, 127], np.int8),
    ),
}


@pytest.mark.parametrize("how", sorted(_RENUMBERED_PATHS))
@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_a_header_tzero_follows_its_column_by_name(tmp_path, how, source):
    # select() and drop_columns() keep the source header, whose TZERO1 is
    # the source's first column's; a header read from a file names the
    # columns it describes. TableHDU.to_fits renumbers such a header's
    # column cards by name; the other writers took TZEROn by position and
    # offset another column with it.
    from torchfits._io_engine._hdu_splice import hdu_byte_spans

    a, b = _SOURCES[source]
    src = str(tmp_path / "src.fits")
    sel = _selected_b(src, {"a": a, "b": b})
    header = torchfits.read_header(src, hdu=1)
    reference, other = str(tmp_path / "ref.fits"), str(tmp_path / "o.fits")
    sel.to_fits(reference)
    _RENUMBERED_PATHS[how](other, sel, b, header)
    data = []
    for path in (reference, other):
        _, start, end = hdu_byte_spans(path)[1]
        data.append(open(path, "rb").read()[start:end])
    assert data[0] == data[1]
    cards = [torchfits.read_header(p, hdu=1) for p in (reference, other)]
    tforms = [str(card["TFORM1"]).removeprefix("1") for card in cards]
    assert tforms[0] == tforms[1]
    assert cards[0].get("TZERO1") == cards[1].get("TZERO1")
    got = torchfits.read(other, hdu=1)["b"]
    assert got.dtype == torchfits.read(reference, hdu=1)["b"].dtype
    assert [int(v) for v in got.tolist()] == [int(v) for v in b]


def _written_by(how, path, column, zero):
    if how == "table.write":
        table.write(path, {"c": column}, header={"TZERO1": zero})
    else:
        _TABLE_PATHS[how](path, column, zero)


@pytest.mark.parametrize("how", ["table.write", *sorted(_TABLE_PATHS)])
@pytest.mark.parametrize(
    "column",
    [
        np.array([0.5, 1.5, -2.0], np.float32),
        np.array([0, 1, -2], np.int16),
        np.array([0, 1, -(2**40)], np.int64),
    ],
    ids=["float32", "int16", "int64"],
)
def test_a_header_tzero_is_checked_only_where_it_offsets_the_column(
    tmp_path, how, column
):
    # A header TZEROn offsets an int8 or unsigned column only: every writer
    # drops the card of any other column and stores its values as given. A
    # TZERO float64 cannot hold was refused there all the same (table.write,
    # then every writer once the header reached them), where 1.4.0 wrote the
    # table.
    path = str(tmp_path / "t.fits")
    _written_by(how, path, column, 2**53 + 1)
    assert torchfits.read_header(path, hdu=1).get("TZERO1") is None
    got = torchfits.read(path, hdu=1)["c"]
    assert str(got.dtype) == f"torch.{column.dtype}"
    assert got.tolist() == column.tolist()


@pytest.mark.parametrize("how", ["table.write", *sorted(_TABLE_PATHS)])
def test_a_header_tzero_float64_cannot_hold_is_refused_on_every_writer(tmp_path, how):
    path = str(tmp_path / "t.fits")
    with pytest.raises(ValueError, match="'c': TZERO = 9007199254740993 cannot"):
        _written_by(how, path, np.array(U16, np.uint16), 2**53 + 1)


def _source_hdu(path):
    from torchfits.hdu import TableHDU

    with torchfits.open(path) as hdus:
        hdu = hdus[1]
        return hdu if isinstance(hdu, TableHDU) else hdu.materialize(device="cpu")


def _recast_hdu(src, new):
    return _source_hdu(src).add_column("id", new, overwrite=True)


def _renamed_hdu(src, new):
    hdu = _source_hdu(src).drop_columns(["id"]).add_column("tmp", new)
    return hdu.rename_column("tmp", "id")


def _recast_dict(src, new, *, read_header):
    data, header = torchfits.read(src, hdu=1, return_header=True)
    data = {name: value.numpy() for name, value in data.items()}
    data["id"] = new
    return data, (torchfits.read_header(src, hdu=1) if read_header else header)


def _recast_hdulist(out, src, new):
    from torchfits import Header
    from torchfits.hdu import HDUList, TensorHDU

    HDUList([TensorHDU(header=Header()), _recast_hdu(src, new)]).write(out)


def _recast_inserted(out, src, new):
    torchfits.write(out, np.zeros((2, 2), np.float32))
    torchfits.insert_hdu(out, _recast_hdu(src, new), index=1)


def _recast_replaced(out, src, new):
    table.write(out, {"x": np.arange(3, dtype=np.int32)})
    torchfits.replace_hdu(out, 1, _recast_hdu(src, new))


def _recast_streamed(out, src, new):
    data, header = _recast_dict(src, new, read_header=True)
    with table.writer(out, header=header) as writer:
        writer.write(data)


def _recast_written(write, out, src, new, *, read_header=True, **kwargs):
    data, header = _recast_dict(src, new, read_header=read_header)
    write(out, data, header=header, **kwargs)


_RECAST_PATHS = {
    "to_fits": lambda o, s, n: _recast_hdu(s, n).to_fits(o),
    "to_fits-renamed": lambda o, s, n: _renamed_hdu(s, n).to_fits(o),
    "hdulist": _recast_hdulist,
    "insert-hdu": _recast_inserted,
    "replace-hdu": _recast_replaced,
    "table.write": lambda o, s, n: _recast_written(table.write, o, s, n),
    "table.write-read": lambda o, s, n: _recast_written(
        table.write, o, s, n, read_header=False
    ),
    "write": lambda o, s, n: _recast_written(torchfits.write, o, s, n),
    "write-read": lambda o, s, n: _recast_written(
        torchfits.write, o, s, n, read_header=False
    ),
    "write-compress": lambda o, s, n: _recast_written(
        torchfits.write, o, s, n, compress=True
    ),
    "table.writer": _recast_streamed,
}
# Column "id" in the file, then the column of another dtype that replaces it.
_RECAST = {
    "uint64 for uint32": (
        np.array([1, 2, 3], np.uint32),
        np.array([2**62 + 1, 2**62 + 3, 2**63 + 7], np.uint64),
    ),
    "uint32 for uint16": (
        np.array([0, 1, 65535], np.uint16),
        np.array([0, 2**31 + 1, 2**32 - 1], np.uint32),
    ),
    "uint16 for uint64": (
        np.array([0, 1, 2**63], np.uint64),
        np.array([0, 1, 65535], np.uint16),
    ),
    "int8 for uint16": (
        np.array([0, 1, 65535], np.uint16),
        np.array([-128, 0, 127], np.int8),
    ),
    "uint64 for int8": (
        np.array([-128, 0, 127], np.int8),
        np.array([0, 2**63, 2**64 - 1], np.uint64),
    ),
}
_CONVENTION = {"uint16": 32768, "uint32": 2**31, "uint64": 2**63, "int8": -128}


@pytest.mark.parametrize("how", sorted(_RECAST_PATHS))
@pytest.mark.parametrize("recast", sorted(_RECAST))
def test_a_read_header_tzero_does_not_offset_a_recast_column(tmp_path, how, recast):
    # A header read from a file gives every column's TFORMn and TZEROn: they
    # describe the column as it was in the file. Taken as the offset of a
    # column of the same name and another dtype, uint32's TZERO = 2**31
    # stored a uint64 column as K under 2**31, which every reader reads as
    # float64: distinct IDs beyond 2**53 read back as one value.
    old, new = _RECAST[recast]
    src, out = str(tmp_path / "src.fits"), str(tmp_path / "out.fits")
    table.write(src, {"id": old, "n": np.arange(3, dtype=np.int16)})
    _RECAST_PATHS[how](out, src, new)
    header = torchfits.read_header(out, hdu=1)
    index = next(
        i for i in range(1, int(header["TFIELDS"]) + 1) if header[f"TTYPE{i}"] == "id"
    )
    assert int(header[f"TZERO{index}"]) == _CONVENTION[str(new.dtype)]
    got = torchfits.read(out, hdu=1)["id"]
    assert str(got.dtype) == f"torch.{new.dtype}"
    assert [int(v) for v in got.tolist()] == [int(v) for v in new]
