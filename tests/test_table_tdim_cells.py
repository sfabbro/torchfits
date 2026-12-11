"""N-D table cells: TDIM on read (``shape_cells=True``) and on write.

``TDIM = '(a,b)'`` makes a ``TFORM = '<a*b>X'`` cell an ``(b, a)`` array in C
order. Writers store ``(N, d1, d2)`` values flat with that TDIM; readers
return them flat by default and shaped with ``shape_cells=True``.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pyarrow as pa
import pytest
import torch

import torchfits

T = torchfits.table
CUBE = np.arange(24, dtype=np.float32).reshape(4, 2, 3)


def _cards(path):
    hdr = torchfits.read_header(str(path), 1)
    return {
        k: v for k, v in hdr.items() if k[:5] in ("TFORM", "TDIM1", "TDIM2", "TDIM3")
    }


@pytest.fixture
def cells(tmp_path):
    path = tmp_path / "cells.fits"
    T.write(
        str(path),
        {
            "img": CUBE,
            "id": np.arange(4, dtype=np.int64),
            "k": torch.arange(16, dtype=torch.int32).reshape(4, 2, 2),
        },
        overwrite=True,
    )
    return str(path)


def test_write_nd_cells_emits_tform_and_tdim(cells):
    cards = _cards(cells)
    assert cards["TFORM1"] == "6E" and cards["TDIM1"] == "(3,2)"
    assert cards["TFORM3"] == "4J" and cards["TDIM3"] == "(2,2)"
    assert "TDIM2" not in cards


def test_default_reads_stay_flat(cells):
    assert T.read_torch(cells)["img"].shape == (4, 6)
    assert T.read(cells).schema.field("img").type == pa.list_(pa.float32(), 6)


def test_read_torch_shape_cells(cells):
    got = T.read_torch(cells, shape_cells=True)
    assert torch.equal(got["img"], torch.from_numpy(CUBE))
    assert got["k"].shape == (4, 2, 2)
    assert got["id"].shape == (4,)
    data, _hdr = T.read_torch(cells, shape_cells=True, return_header=True)
    assert data["img"].shape == (4, 2, 3)


@pytest.mark.parametrize("kwargs", [{}, {"mmap": False}, {"where": "id > 1"}])
def test_read_shape_cells_nests_fixed_size_lists(cells, kwargs):
    got = T.read(cells, shape_cells=True, **kwargs)
    assert got.schema.field("img").type == pa.list_(pa.list_(pa.float32(), 3), 2)
    expected = CUBE[2:] if "where" in kwargs else CUBE
    assert np.array(got["img"].to_pylist()).tolist() == expected.tolist()


def test_streaming_and_schema_readers_agree(cells):
    nested = pa.list_(pa.list_(pa.float32(), 3), 2)
    assert {
        b.schema.field("img").type
        for b in T.scan(cells, shape_cells=True, batch_size=3)
    } == {nested}
    assert [
        b["img"].shape for b in T.scan_torch(cells, shape_cells=True, batch_size=3)
    ] == [
        (3, 2, 3),
        (1, 2, 3),
    ]
    assert T.schema(cells, shape_cells=True).field("img").type == nested
    empty = T.reader(cells, shape_cells=True, where="id > 100")
    assert empty.schema.field("img").type == nested
    if importlib.util.find_spec("polars") is not None:  # optional in CI
        assert T.to_polars(cells, shape_cells=True).schema["img"].shape == (2, 3)


@pytest.mark.parametrize("metadata", [False, True])
def test_fits_arrow_fits_round_trip_keeps_tdim(cells, tmp_path, metadata):
    # Shaped cells carry TDIM in their nesting; flat cells read with
    # include_fits_metadata=True carry it as fits_tdim field metadata.
    table = (
        T.read(cells, include_fits_metadata=True)
        if metadata
        else T.read(cells, shape_cells=True)
    )
    out = tmp_path / "rt.fits"
    T.write(str(out), table, overwrite=True)
    cards = _cards(out)
    assert cards["TDIM1"] == "(3,2)" and cards["TDIM3"] == "(2,2)"
    assert torch.equal(
        T.read_torch(str(out), shape_cells=True)["img"], torch.from_numpy(CUBE)
    )


def test_write_fixed_shape_tensor_column(tmp_path):
    storage = pa.FixedSizeListArray.from_arrays(pa.array(CUBE.ravel()), 6)
    tensor = pa.ExtensionArray.from_storage(
        pa.fixed_shape_tensor(pa.float32(), (2, 3)), storage
    )
    out = tmp_path / "t.fits"
    T.write(str(out), pa.table({"img": tensor}), overwrite=True)
    assert _cards(out)["TDIM1"] == "(3,2)"
    assert torch.equal(
        T.read_torch(str(out), shape_cells=True)["img"], torch.from_numpy(CUBE)
    )


def test_mutations_take_nd_cells(tmp_path):
    path = str(tmp_path / "m.fits")
    T.write(path, {"id": np.arange(4)}, overwrite=True)
    T.insert_column(path, "img", CUBE)
    assert _cards(path)["TDIM2"] == "(3,2)"
    T.update_rows(path, {"img": -CUBE[:2]}, row_slice=(0, 2))
    T.append_rows(path, {"img": CUBE[:1], "id": np.array([9])})
    got = T.read_torch(path, shape_cells=True)["img"]
    assert got.shape == (5, 2, 3)
    assert got[0].tolist() == (-CUBE[0]).tolist()
    assert got[4].tolist() == CUBE[0].tolist()
    T.replace_column(path, "img", np.zeros((5, 3, 2), np.float32))
    assert _cards(path)["TDIM2"] == "(2,3)"
    with pytest.raises(ValueError, match="does not describe"):
        T.insert_column(path, "bad", np.zeros((5, 2, 3)), dim="(2,3)")


def test_streaming_writer_takes_nd_cells(tmp_path):
    path = str(tmp_path / "s.fits")
    with T.writer(path, overwrite=True) as w:
        w.write({"img": CUBE[:2]})
        w.write({"img": CUBE[2:]})
    assert _cards(path)["TDIM1"] == "(3,2)"
    assert torch.equal(
        T.read_torch(path, shape_cells=True)["img"], torch.from_numpy(CUBE)
    )
    with pytest.raises(ValueError, match="cell shape"):
        with T.writer(str(tmp_path / "s2.fits"), overwrite=True) as w:
            w.write({"img": CUBE[:2]})
            w.write({"img": np.zeros((1, 3, 2), np.float32)})


def test_tnull_and_string_tdim_columns(tmp_path):
    path = str(tmp_path / "n.fits")
    v = np.array([[1, -99, 3, 4, 5, 6], [7, 8, 9, 10, 11, -99]], dtype=np.int32)
    T.write(
        path,
        {"s": ["ab   cd", "efghijklmn"], "v": v},
        schema={
            "s": {"format": "10A", "dim": "(5,2)"},
            "v": {"format": "6J", "dim": "(3,2)", "tnull": -99},
        },
        overwrite=True,
    )
    # Without shape_cells a string array reads as one string per row.
    assert T.read(path)["s"].to_pylist() == ["ab   cd", "efghijklmn"]
    got = T.read(path, shape_cells=True)
    # With it, TDIM = '(5,2)' gives two 5-character strings per row.
    assert got["s"].to_pylist() == [["ab", "cd"], ["efghi", "jklmn"]]
    assert got["v"].to_pylist() == [
        [[1, None, 3], [4, 5, 6]],
        [[7, 8, 9], [10, 11, None]],
    ]
    assert T.read_torch(path, shape_cells=True)["v"].shape == (2, 2, 3)
    meta = (
        T.read(path, include_fits_metadata=True, shape_cells=True)
        .schema.field("s")
        .metadata
    )
    assert meta[b"fits_tdim"] == b"(5,2)"


def test_tdim_not_describing_the_whole_cell_stays_flat(tmp_path):
    path = str(tmp_path / "p.fits")
    T.write(
        path,
        {"v": np.zeros((2, 6), np.float32)},
        schema={"v": {"format": "6E", "dim": "(2,2)"}},
        overwrite=True,
    )
    assert T.read_torch(path, shape_cells=True)["v"].shape == (2, 6)


def test_to_astropy_shape_cells(cells):
    pytest.importorskip("astropy")
    assert T.to_astropy(cells, shape_cells=True)["img"].shape == (4, 2, 3)


def test_zero_row_mutations_of_nd_cells(tmp_path):
    # reshape(N, -1) cannot infer -1 when N == 0: appending or inserting an
    # explicit (0, d1, d2) block raised "cannot reshape array of size 0".
    path = str(tmp_path / "zero_cells.fits")
    torchfits.table.write(
        path, {"img": np.zeros((3, 2, 3), dtype=np.float32), "id": np.arange(3)}
    )
    empty = np.zeros((0, 2, 3), dtype=np.float32)
    torchfits.table.append_rows(path, {"img": empty})
    torchfits.table.insert_rows(path, {"img": torch.from_numpy(empty)}, row=1)
    assert torchfits.read_nrows(path, 1) == 3
    out = torchfits.table.read_torch(path, shape_cells=True)
    assert out["img"].shape == (3, 2, 3)


# -- string arrays ---------------------------------------------------------

WORDS = np.array(
    [
        [["a", "bb", "ccc"], ["d", "e", "f"]],
        [["g", "h", "i"], ["jjjj", "k", ""]],
        [["l", "m", "n"], ["o", "p", "q"]],
    ]
)


@pytest.fixture
def words(tmp_path):
    path = tmp_path / "words.fits"
    T.write(
        str(path),
        {
            "w": WORDS,
            "pair": WORDS[:, 0, :2].astype("U2"),
            "id": np.arange(3, dtype=np.int16),
        },
        overwrite=True,
    )
    return str(path)


def test_string_arrays_write_tform_and_tdim(words):
    hdr = torchfits.read_header(words, 1)
    assert (hdr["TFORM1"], hdr["TDIM1"]) == ("24A", "(4,3,2)")
    assert (hdr["TFORM2"], hdr["TDIM2"]) == ("4A", "(2,2)")
    # Flat reads keep one (blank-padded) string per row.
    assert T.read(words)["pair"].to_pylist() == ["a bb", "g h", "l m"]


@pytest.mark.parametrize(
    "kwargs", [{}, {"mmap": False}, {"where": "id > 0"}, {"row_slice": (1, 3)}]
)
def test_string_arrays_read_shaped(words, kwargs):
    got = T.read(words, shape_cells=True, **kwargs)
    nested = pa.list_(pa.list_(pa.string(), 3), 2)
    assert got.schema.field("w").type == nested
    assert got.schema.field("pair").type == pa.list_(pa.string(), 2)
    rows = slice(1, 3) if set(kwargs) & {"where", "row_slice"} else slice(None)
    assert got["w"].to_pylist() == WORDS[rows].tolist()
    assert T.schema(words, shape_cells=True).field("w").type == nested
    batches = list(T.scan(words, shape_cells=True, batch_size=2, **kwargs))
    assert {b.schema.field("w").type for b in batches} == {nested}
    assert [w for b in batches for w in b["w"].to_pylist()] == WORDS[rows].tolist()
    empty = T.reader(words, shape_cells=True, where="id > 10")
    assert empty.schema.field("w").type == nested


def test_string_arrays_string_where_and_raw_bytes(words):
    got = T.read(words, shape_cells=True, where="pair == 'g h'")
    assert got["w"].to_pylist() == WORDS[1:2].tolist()
    raw = T.read(words, shape_cells=True, decode_bytes=False)
    assert raw.schema.field("pair").type == pa.list_(pa.binary(2), 2)
    assert raw["pair"].to_pylist()[0] == [b"a ", b"bb"]


def test_string_arrays_torch_cells(words):
    got = T.read_torch(words, shape_cells=True)
    assert got["w"].shape == (3, 2, 3, 4) and got["w"].dtype == torch.uint8
    assert bytes(got["w"][1, 1, 0].tolist()) == b"jjjj"
    assert [b["pair"].shape for b in T.scan_torch(words, shape_cells=True)] == [
        (3, 2, 2)
    ]


def test_nul_padded_string_elements(tmp_path):
    # astropy pads each element with NULs; a plain decode stops at the first.
    path = tmp_path / "nul.fits"
    T.write(
        str(path),
        {"s": np.array([["aXXX", "bbXX"], ["cccX", "dddd"]])},
        overwrite=True,
    )
    blob = path.read_bytes()
    start = blob.index(b"aXXX")
    patched = blob[:start] + blob[start : start + 16].replace(b"X", b"\0")
    path.write_bytes(patched + blob[start + 16 :])
    got = T.read(str(path), shape_cells=True)["s"].to_pylist()
    assert got == [["a", "bb"], ["ccc", "dddd"]]


@pytest.mark.parametrize("via", ["shape_cells", "metadata"])
def test_string_arrays_arrow_round_trip_keeps_tdim(words, tmp_path, via):
    table = (
        T.read(words, shape_cells=True, include_fits_metadata=True)
        if via == "shape_cells"
        else T.read(words, include_fits_metadata=True)
    )
    out = tmp_path / "rt.fits"
    T.write(str(out), table, overwrite=True)
    hdr = torchfits.read_header(str(out), 1)
    assert (hdr["TFORM1"], hdr["TDIM1"]) == ("24A", "(4,3,2)")
    assert (hdr["TFORM2"], hdr["TDIM2"]) == ("4A", "(2,2)")
    assert T.read(str(out), shape_cells=True)["w"].to_pylist() == WORDS.tolist()


def test_nested_arrow_strings_write(tmp_path):
    table = pa.table(
        {"s": pa.array([["ab", "c"], ["defgh", ""]], type=pa.list_(pa.string(), 2))}
    )
    out = tmp_path / "nested.fits"
    T.write(str(out), table, overwrite=True)
    hdr = torchfits.read_header(str(out), 1)
    assert (hdr["TFORM1"], hdr["TDIM1"]) == ("10A", "(5,2)")
    assert T.read(str(out), shape_cells=True)["s"].to_pylist() == [
        ["ab", "c"],
        ["defgh", ""],
    ]


def test_none_string_element_is_written_blank(tmp_path):
    # The None element was stored as the text 'None' (TFORM 8A, TDIM (4,2)).
    out = str(tmp_path / "none.fits")
    cells = np.array([["ab", None], ["cd", "ef"]], dtype=object)
    T.write(out, {"s": cells}, overwrite=True)
    hdr = torchfits.read_header(out, 1)
    assert (hdr["TFORM1"], hdr["TDIM1"]) == ("4A", "(2,2)")
    assert T.read(out, shape_cells=True)["s"].to_pylist() == [
        ["ab", ""],
        ["cd", "ef"],
    ]


def test_zero_size_string_arrays(tmp_path):
    # np.char.ljust raised "zero-size array to reduction operation maximum"
    # for both shapes.
    out = str(tmp_path / "z.fits")
    T.write(out, {"s": np.zeros((0, 3), dtype="U4")}, overwrite=True)
    hdr = torchfits.read_header(out, 1)
    assert (hdr["TFORM1"], hdr["TDIM1"], hdr["NAXIS2"]) == ("12A", "(4,3)", 0)
    with pytest.raises(ValueError, match="zero elements per row"):
        T.write(out, {"s": np.zeros((2, 0), dtype="U4")}, overwrite=True)


def test_string_array_dim_is_checked(tmp_path):
    out = str(tmp_path / "d.fits")
    T.write(
        out,
        {"s": np.array([["a", "b"]])},
        schema={"s": {"dim": "(3,2)"}},
        overwrite=True,
    )
    hdr = torchfits.read_header(out, 1)
    assert (hdr["TFORM1"], hdr["TDIM1"]) == ("6A", "(3,2)")
    with pytest.raises(ValueError, match="does not describe"):
        T.write(out, {"s": np.array([["a", "b"]])}, schema={"s": {"dim": "(3,3)"}})
    with pytest.raises(ValueError, match="wider"):
        T.write(
            out,
            {"s": np.array([["abcd", "b"]])},
            schema={"s": {"dim": "(2,2)"}},
            overwrite=True,
        )
