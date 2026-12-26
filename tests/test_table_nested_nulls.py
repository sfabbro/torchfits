"""Nulls in vector / N-D Arrow cells keep the fixed TFORM on write."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

import torchfits

T = torchfits.table


def _write(tmp_path, column, **kwargs):
    path = str(tmp_path / "nulls.fits")
    T.write(path, pa.table({"c": column}), overwrite=True, **kwargs)
    return path, torchfits.read_header(path, 1)


@pytest.mark.parametrize(
    ("typ", "tform", "tnull"),
    [
        (pa.int16(), "3I", -32768),
        (pa.int32(), "3J", -(2**31)),
        (pa.int64(), "3K", -(2**63)),
        (pa.uint8(), "3B", 255),
        (pa.uint16(), "3I", 32767),  # stored: 65535 - TZERO
    ],
)
def test_integer_vector_nulls_use_tnull(tmp_path, typ, tform, tnull):
    column = pa.array([[1, None, 3], None, [4, 5, 6]], type=pa.list_(typ, 3))
    path, hdr = _write(tmp_path, column)
    assert hdr["TFORM1"] == tform and hdr["TNULL1"] == tnull
    assert T.read(path)["c"].to_pylist() == [
        [1, None, 3],
        [None, None, None],  # FITS nulls are per element
        [4, 5, 6],
    ]


def test_float_vector_nulls_are_nan(tmp_path):
    column = pa.array([[1.5, None], None], type=pa.list_(pa.float32(), 2))
    path, hdr = _write(tmp_path, column)
    assert hdr["TFORM1"] == "2E" and "TNULL1" not in hdr
    got = T.read_torch(path)["c"].numpy()
    assert got[0, 0] == 1.5 and np.isnan(got[0, 1]) and np.isnan(got[1]).all()


def test_nd_cells_with_nulls_keep_tform_and_tdim(tmp_path):
    column = pa.array(
        [[[1, None], [3, 4]], [[5, 6], [7, 8]]],
        type=pa.list_(pa.list_(pa.int32(), 2), 2),
    )
    path, hdr = _write(tmp_path, column)
    assert (hdr["TFORM1"], hdr["TDIM1"]) == ("4J", "(2,2)")
    table = T.read(path, shape_cells=True)
    assert table["c"].to_pylist() == [[[1, None], [3, 4]], [[5, 6], [7, 8]]]
    # Round trip: the nulls come back and the layout is unchanged.
    out = str(tmp_path / "rt.fits")
    T.write(out, table, overwrite=True)
    rt = torchfits.read_header(out, 1)
    assert (rt["TFORM1"], rt["TDIM1"]) == ("4J", "(2,2)")
    assert T.read(out, shape_cells=True)["c"].to_pylist() == table["c"].to_pylist()


def test_nd_cells_of_a_sliced_child_keep_their_values(tmp_path):
    from torchfits._table._cell_shape import arrow_unnest

    leaf = pa.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], type=pa.int32())
    child = pa.FixedSizeListArray.from_arrays(leaf, 2).slice(1, 4)
    column = pa.FixedSizeListArray.from_arrays(child, 2)
    assert column.to_pylist() == [[[3, 4], [5, 6]], [[7, 8], [9, 10]]]
    # The child's offset was dropped: [[1, 2, 3, 4], [5, 6, 7, 8]].
    assert arrow_unnest(pa, column).to_pylist() == [[3, 4, 5, 6], [7, 8, 9, 10]]
    # A null cell sends the write through arrow_unnest.
    nulls = pa.FixedSizeListArray.from_arrays(child, 2, mask=pa.array([False, True]))
    path, hdr = _write(tmp_path, nulls)
    assert (hdr["TFORM1"], hdr["TDIM1"]) == ("4J", "(2,2)")
    assert T.read(path, shape_cells=True)["c"].to_pylist()[0] == [[3, 4], [5, 6]]


def test_schema_tnull_is_used_and_checked(tmp_path):
    column = pa.array([[1, None], [3, 4]], type=pa.list_(pa.int32(), 2))
    path, hdr = _write(tmp_path, column, schema={"c": {"tnull": -1}})
    assert hdr["TNULL1"] == -1
    assert T.read(path)["c"].to_pylist() == [[1, None], [3, 4]]
    with pytest.raises(ValueError, match="TNULL 3"):
        _write(tmp_path, column, schema={"c": {"tnull": 3}})


def test_sentinel_avoids_values_the_column_holds(tmp_path):
    column = pa.array([[-128, 127], [None, 0]], type=pa.list_(pa.int8(), 2))
    path, hdr = _write(tmp_path, column)
    assert T.read(path)["c"].to_pylist() == [[-128, 127], [None, 0]]


def test_streaming_writer_keeps_the_fixed_layout_for_vector_nulls(tmp_path):
    """On the streaming path: vector cells with nulls in any batch keep
    the fixed TFORM, as the one-shot writer does (NaN for floats, a TNULL
    for integers)."""
    import pyarrow as pa

    import torchfits

    floats = pa.array([[1.0, 2.0], None, [3.0, None]], type=pa.list_(pa.float32(), 2))
    ints = pa.array([[1, None], [3, 4], None], type=pa.list_(pa.int32(), 2))
    table = pa.table({"v": floats, "i": ints})
    stream = str(tmp_path / "stream.fits")
    with torchfits.table.writer(stream) as w:
        for batch in table.to_batches(max_chunksize=1):
            w.write(batch)
    oneshot = str(tmp_path / "oneshot.fits")
    torchfits.table.write(oneshot, table)
    for path in (stream, oneshot):
        header = torchfits.read_header(path, 1)
        assert (header["TFORM1"], header["TFORM2"]) == ("2E", "2J")
        back = torchfits.table.read(path)
        v = back.column("v").to_pylist()
        assert v[0] == [1.0, 2.0] and all(x != x for x in v[1]) and v[2][1] != v[2][1]
        assert back.column("i").to_pylist() == [[1, None], [3, 4], [None, None]]
    assert (
        torchfits.read_header(stream, 1)["TNULL2"]
        == torchfits.read_header(oneshot, 1)["TNULL2"]
    )


def test_streaming_writer_vector_int_nulls_need_a_tnull_after_the_first_batch(
    tmp_path,
):
    import pyarrow as pa

    import torchfits

    first = pa.table({"i": pa.array([[1, 2]], type=pa.list_(pa.int16(), 2))})
    later = pa.table({"i": pa.array([[3, None]], type=pa.list_(pa.int16(), 2))})
    path = str(tmp_path / "late.fits")
    with pytest.raises(ValueError, match="no TNULL"):
        with torchfits.table.writer(path) as w:
            w.write(first)
            w.write(later)
    assert not (tmp_path / "late.fits").exists()
    with torchfits.table.writer(path, schema={"i": {"tnull": -99}}) as w:
        w.write(first)
        w.write(later)
    assert torchfits.read_header(path, 1)["TNULL1"] == -99
    assert torchfits.table.read(path).column("i").to_pylist() == [[1, 2], [3, None]]
    # A later batch holding the TNULL the writer chose would read back as null.
    nulls = pa.table({"i": pa.array([[None, 1]], type=pa.list_(pa.int16(), 2))})
    with pytest.raises(ValueError, match="TNULL"):
        with torchfits.table.writer(str(tmp_path / "hit.fits")) as w:
            w.write(nulls)
            w.write(
                pa.table({"i": pa.array([[-32768, 0]], type=pa.list_(pa.int16(), 2))})
            )


def _data_unit(path: str, nbytes: int) -> bytes:
    with open(path, "rb") as handle:
        raw = handle.read()
    end = raw.index(b"END" + b" " * 77, 2880)
    start = (end // 2880 + 1) * 2880
    return raw[start : start + nbytes]


@pytest.mark.parametrize(
    ("column", "expected", "stored"),
    [
        (pa.array([True, None, False]), [True, False, False], b"T\0F"),
        (
            pa.array([[True, False], None, [True, True]], type=pa.list_(pa.bool_(), 2)),
            [[True, False], [False, False], [True, True]],
            b"TF\0\0TT",
        ),
        (
            pa.array(
                [[True, None], [False, True], [True, True]],
                type=pa.list_(pa.bool_(), 2),
            ),
            [[True, False], [False, True], [True, True]],
            b"T\0FTTT",
        ),
    ],
    ids=["scalar", "null-cell", "null-element"],
)
def test_boolean_nulls_are_written_as_fits_logical_nulls(
    tmp_path, column, expected, stored
):
    """Boolean nulls are stored as the FITS logical null (byte 0, CFITSIO's
    fits_write_colnull) by both writers, in the fixed TFORM, and read back
    as False -- what astropy and fitsio return for them too."""
    table = pa.table({"FLAG": column})
    for name, write in (
        ("oneshot", lambda p: T.write(p, table)),
        ("stream", lambda p: T.write(p, iter(table.to_batches(max_chunksize=1)))),
    ):
        path = str(tmp_path / f"{name}.fits")
        write(path)
        assert torchfits.read_header(path, 1)["TFORM1"].endswith("L")
        assert T.read(path).column("FLAG").to_pylist() == expected
        assert _data_unit(path, len(stored)) == stored, name


def test_boolean_nulls_from_pandas_and_column_lists(tmp_path):
    pd = pytest.importorskip("pandas")
    for data in (
        pd.DataFrame({"FLAG": pd.array([True, None], dtype="boolean")}),
        {"FLAG": [True, None]},
    ):
        path = str(tmp_path / "f.fits")
        T.write(path, data, overwrite=True)
        assert T.read(path).column("FLAG").to_pylist() == [True, False]
        assert _data_unit(path, 2) == b"T\0"


def test_row_mutations_write_boolean_nulls_as_logical_nulls(tmp_path):
    path = str(tmp_path / "m.fits")
    T.write(path, {"FLAG": np.array([True, False])})
    T.append_rows(path, {"FLAG": [None, True]})
    T.update_rows(path, {"FLAG": [None]}, row_slice=(1, 2))
    assert T.read(path).column("FLAG").to_pylist() == [True, False, False, True]
    assert _data_unit(path, 4) == b"T\0\0T"


def test_nd_boolean_cells_keep_their_nulls_and_tdim(tmp_path):
    nested = pa.array(
        [[[True, None], [False, True]], None],
        type=pa.list_(pa.list_(pa.bool_(), 2), 2),
    )
    for name, data in (
        ("arrow", pa.table({"FLAG": nested})),
        ("lists", {"FLAG": [[[True, None], [False, True]], None]}),
    ):
        path = str(tmp_path / f"{name}.fits")
        T.write(path, data)
        header = torchfits.read_header(path, 1)
        assert header["TFORM1"] == "4L" and header["TDIM1"] == "(2,2)", name
        assert _data_unit(path, 8) == b"T\0FT\0\0\0\0", name


def test_variable_length_boolean_columns_keep_their_empty_cells(tmp_path):
    """Only whole cells null: the variable-length column of 1.3 (empty cells),
    not a fixed-width one; a null element there has no form and is refused."""
    for data in (
        {"FLAG": [np.array([True, False]), np.array([True]), None]},
        {"FLAG": [np.array([True, False]), None]},
        pa.table(
            {"FLAG": pa.array([[True], None, [False, True]], type=pa.list_(pa.bool_()))}
        ),
    ):
        path = str(tmp_path / "vla.fits")
        T.write(path, data, overwrite=True)
        assert torchfits.read_header(path, 1)["TFORM1"].startswith("1P"), data
    for data in (
        {"FLAG": [[True, None], [False, True, True]]},
        pa.table(
            {"FLAG": pa.array([[True, None], [False]], type=pa.list_(pa.bool_()))}
        ),
        pa.table(
            {
                "FLAG": pa.array(
                    [[[True, False], None]], type=pa.list_(pa.list_(pa.bool_(), 2))
                )
            }
        ),
    ):
        with pytest.raises(ValueError, match="'FLAG': a null inside a variable-length"):
            T.write(str(tmp_path / "bad.fits"), data, overwrite=True)


@pytest.mark.parametrize(
    "values",
    [[True, None, "False"], [True, None, 0, 5], [None, True, 2.5]],
    ids=["str", "int", "float"],
)
def test_booleans_and_nulls_mixed_with_other_values_are_refused(tmp_path, values):
    """Only booleans and nulls make a logical column with nulls: anything
    else was written as True ('False', 5)."""
    with pytest.raises(ValueError, match="'FLAG'.*every value is a bool or a null"):
        T.write(str(tmp_path / "mixed.fits"), {"FLAG": values})


def test_nan_is_a_null_in_a_boolean_object_column(tmp_path):
    """pandas leaves NaN in an object column (pd.concat of bool and missing)."""
    path = str(tmp_path / "nan.fits")
    T.write(path, {"FLAG": np.array([True, None, False, float("nan")], dtype=object)})
    assert _data_unit(path, 4) == b"T\0F\0"


def test_streaming_boolean_nulls_never_become_numbers(tmp_path):
    for first in ({"F": np.array([1.5, 2.5])}, {"F": np.array([1, 2], np.int32)}):
        with pytest.raises(TypeError, match="'F'"):
            with T.writer(str(tmp_path / "s.fits"), overwrite=True) as w:
                w.write(first)
                w.write({"F": [True, None]})
        assert not (tmp_path / "s.fits").exists()


def test_streaming_all_null_batches_of_a_boolean_column(tmp_path):
    pd = pytest.importorskip("pandas")
    path = str(tmp_path / "s.fits")
    with T.writer(path) as w:
        w.write({"F": np.array([True, False])})
        w.write({"F": [None, None]})
        w.write(pd.DataFrame({"F": pd.array([None], dtype="boolean")}))
    assert _data_unit(path, 5) == b"TF\0\0\0"
    first = str(tmp_path / "f.fits")
    T.write(first, pd.DataFrame({"F": pd.array([None, None], dtype="boolean")}))
    assert torchfits.read_header(first, 1)["TFORM1"] == "1L"
    assert _data_unit(first, 2) == b"\0\0"


def test_logical_tdim_metadata_survives_nulls(tmp_path):
    field = pa.field("F", pa.list_(pa.bool_(), 4), metadata={b"fits_tdim": b"(2,2)"})
    schema = pa.schema([field])
    batches = [
        pa.record_batch(
            [pa.array([[True, False, True, False]], type=field.type)], schema=schema
        ),
        pa.record_batch(
            [pa.array([[True, None, True, False]], type=field.type)], schema=schema
        ),
    ]
    one = str(tmp_path / "one.fits")
    T.write(one, pa.Table.from_batches(batches))
    stream = str(tmp_path / "stream.fits")
    T.write(stream, iter(batches))
    for path in (one, stream):
        assert torchfits.read_header(path, 1)["TDIM1"] == "(2,2)", path
        assert _data_unit(path, 8) == b"TFTFT\0TF", path


def test_boolean_nulls_into_a_bit_column_are_refused(tmp_path):
    path = str(tmp_path / "bits.fits")
    with pytest.raises(ValueError, match="'F': a bit"):
        T.write(path, {"F": [True, None, False]}, schema={"F": {"format": "1X"}})
    with pytest.raises(ValueError, match="'F': a bit"):
        with T.writer(path, overwrite=True, schema={"F": {"format": "1X"}}) as w:
            w.write({"F": [True, None, False]})
    T.write(
        path,
        {"F": np.array([[True, False, True], [False, True, True]])},
        schema={"F": {"format": "3X"}},
        overwrite=True,
    )
    # The bits themselves, most significant first (a bool payload is read as
    # bytes, never through a C++ bool).
    assert _data_unit(path, 2) == bytes([0b10100000, 0b01100000])
    with pytest.raises(TypeError, match="'F'"):
        T.append_rows(path, {"F": [[True, None, False]]})
    assert _data_unit(path, 2) == bytes([0b10100000, 0b01100000])


def test_an_all_null_boolean_vector_column_keeps_its_width(tmp_path):
    path = str(tmp_path / "allnull.fits")
    T.write(
        path,
        pa.table(
            {"FLAG": pa.array([None, [None, None]], type=pa.list_(pa.bool_(), 2))}
        ),
    )
    assert torchfits.read_header(path, 1)["TFORM1"] == "2L"
    assert _data_unit(path, 4) == b"\0\0\0\0"


def test_boolean_nulls_into_a_non_logical_column_are_refused(tmp_path):
    path = str(tmp_path / "int.fits")
    T.write(path, {"X": np.array([5, 6], dtype=np.int32)})
    with pytest.raises(TypeError, match="'X'"):
        T.update_rows(path, {"X": [True, None]}, row_slice=(0, 2))
    with pytest.raises(TypeError, match="'X'"):
        T.append_rows(path, {"X": [None, True]})


def test_row_mutations_of_vector_logical_columns_take_null_cells(tmp_path):
    path = str(tmp_path / "v.fits")
    T.write(path, {"FLAG": np.array([[True, True], [False, False]])})
    T.append_rows(path, {"FLAG": [[None, True], None]})
    T.update_rows(path, {"FLAG": [None, None]}, row_slice=(0, 2))
    assert _data_unit(path, 8) == b"\0\0\0\0\0T\0\0"


def test_row_mutations_refuse_nulls_in_variable_length_logical_cells(tmp_path):
    path = str(tmp_path / "vla.fits")
    T.write(path, {"FLAG": [np.array([True, False]), np.array([True])]})
    assert torchfits.read_header(path, 1)["TFORM1"].startswith("1P")
    before = open(path, "rb").read()
    for bad in ([[True, None, False]], [[True, float("nan")]]):
        with pytest.raises(ValueError, match="'FLAG': a null inside a variable-length"):
            T.append_rows(path, {"FLAG": bad})
    assert open(path, "rb").read() == before


def test_rewrites_keep_the_logical_nulls_of_other_columns(tmp_path):
    """insert_column / delete_column rewrite the whole table from its reads,
    which see a logical null as False: the nulls must survive."""
    path = str(tmp_path / "keep.fits")
    T.write(
        path, {"FLAG": [True, None, False], "V": [[None, True], [False, False], None]}
    )
    T.insert_column(path, "X", np.arange(3, dtype=np.int16))
    flag = _data_unit(path, 3 * 5)  # rows of FLAG (1) + V (2) + X (2)
    rows = [flag[i * 5 : (i + 1) * 5] for i in range(3)]
    assert [r[:3] for r in rows] == [b"T\0T", b"\0FF", b"F\0\0"]
    T.drop_columns(path, ["X"])
    assert _data_unit(path, 9) == b"T\0T\0FFF\0\0"


def test_python_carries_logical_nulls_as_valid_bools_and_a_mask():
    """No Python array holds a byte a bool cannot: a boolean column with
    nulls is plain values (False at a null) plus a mask, and only the native
    writer sees the FITS null. A lost mask degrades a null to False -- what
    every reader returns for it -- never to True."""
    from torchfits._io_engine._write_helpers import (
        is_logical_nulls,
        logical_with_nulls,
        split_logical_nulls,
    )

    carried = logical_with_nulls([True, None, False, None], "F")
    assert is_logical_nulls(carried)
    plain = np.asarray(carried)
    assert plain.dtype == np.bool_ and set(plain.view(np.uint8).tolist()) <= {0, 1}
    assert plain.tolist() == [True, False, False, False]
    data, nulls = split_logical_nulls({"F": carried, "X": np.arange(4)})
    assert set(data["F"].view(np.uint8).tolist()) <= {0, 1}
    assert nulls is not None and nulls["F"].tolist() == [False, True, False, True]
    assert split_logical_nulls({"X": np.arange(4)})[1] is None


def test_the_native_writers_take_the_null_mask_as_an_argument(tmp_path):
    import native_calls as cpp

    path = str(tmp_path / "native.fits")
    values = np.array([[True, False], [True, True]])
    mask = np.array([[False, True], [True, False]])
    cpp.write_fits_table(path, {"F": values}, {}, True, logical_nulls={"F": mask})
    assert _data_unit(path, 4) == b"T\0\0T"
    with pytest.raises(ValueError, match="'F': 3 null flags for 4 values"):
        cpp.write_fits_table(
            path, {"F": values}, {}, True, logical_nulls={"F": mask[0:3].ravel()[:3]}
        )
    with pytest.raises(ValueError, match="'G'"):
        cpp.write_fits_table(path, {"F": values}, {}, True, logical_nulls={"G": mask})


def test_a_users_masked_boolean_array_writes_its_masked_elements_as_nulls(tmp_path):
    """A masked element is a null on every writer (test_table_null_inputs.py):
    in a boolean column the FITS logical null, byte 0. torchfits 1.4.0 wrote
    the element's value, as astropy and fitsio do (they ignore the mask)."""
    path = str(tmp_path / "masked.fits")
    T.write(
        path, {"F": np.ma.masked_array([True, True, False], mask=[False, True, False])}
    )
    assert _data_unit(path, 3) == b"T\0F"


@pytest.mark.parametrize(
    "compress", [None, "RICE_1"], ids=["plain", "images-compressed"]
)
def test_hdu_list_writes_keep_boolean_nulls(tmp_path, compress):
    """A table HDU written in an HDU list (beside an image, compressed or
    not) stores its boolean nulls as logical nulls, as table.write does."""
    import re

    path = str(tmp_path / "list.fits")
    table = torchfits.TableHDU(
        {
            "B": np.array([True, None, False], dtype=object),
            "V": np.array([[True, None], None, [False, True]], dtype=object),
        }
    )
    image = torchfits.TensorHDU(np.zeros((300, 300), np.float32))
    kwargs = {"compress": compress} if compress else {}
    torchfits.write(path, torchfits.HDUList([image, table]), overwrite=True, **kwargs)
    raw = open(path, "rb").read()
    last_end = [m.start() for m in re.finditer(rb"END {77}", raw)][-1]
    start = (last_end // 2880 + 1) * 2880
    assert raw[start : start + 9] == b"TT\0\0\0\0FFT"
