"""Character columns with several texts in each cell (``12A``, ``TDIM (4,3)``).

Astropy and fitsio fill a short text up with NULs. The first of them ended the
whole cell, so a read returned only the first text, and the row edits stored
the spelling of an array ("['m', 'nn'") in place of its texts.
"""

import warnings

import numpy as np
import pytest

import torchfits
from torchfits import table

TEXTS = [["ab", "cdef", "g"], ["h", "", "ijk"]]
ROWS = ["ab  cdefg", "h       ijk"]
NEW = [["m", "nn", "oooo"], ["p", "", "q"]]
MASKED = np.ma.array(NEW, mask=[[False, True, False], [False] * 3])


@pytest.fixture(params=["tdim", "tform"])
def path(request, tmp_path):
    """The file as Astropy writes it, or with ``12A4`` and no ``TDIM``."""
    path = str(tmp_path / "texts.fits")
    table.write(path, {"t": np.array(TEXTS, "S4"), "n": np.arange(2, dtype="i4")})
    data = open(path, "rb").read()
    for row in TEXTS:
        blank = "".join(text.ljust(4) for text in row).encode()
        assert data.count(blank) == 1
        data = data.replace(blank, "".join(t.ljust(4, "\0") for t in row).encode())
    if request.param == "tform":
        data = data.replace(b"TFORM1  = '12A     '", b"TFORM1  = '12A4    '")
        data = data.replace(b"TDIM1   =", b"XDIM1   =")
        assert b"12A4" in data
    open(path, "wb").write(data)
    return path


def texts_of(path, name="t", width=4):
    """The texts of every row, from the bytes of the file."""
    cells = table.read_torch(path, hdu=1)[name].numpy()
    assert cells.dtype == np.uint8
    return [
        [bytes(text).rstrip(b" \0").decode() for text in row.reshape(-1, width)]
        for row in cells
    ]


def layout(path, column=1):
    header = torchfits.read_header(path, 1)
    return header[f"TFORM{column}"].strip(), header.get(f"TDIM{column}")


# --- reading -----------------------------------------------------------------


@pytest.mark.parametrize("mmap", [True, False])
@pytest.mark.parametrize("encoding", ["ascii", "latin-1"])
def test_a_read_returns_every_text(path, mmap, encoding):
    got = table.read(path, hdu=1, mmap=mmap, encoding=encoding)
    assert got["t"].to_pylist() == ROWS


def test_a_read_without_strip_keeps_the_blanks(path):
    got = table.read(path, hdu=1, strip=False)["t"].to_pylist()
    assert got == ["ab  cdefg   ", "h       ijk "]


def test_a_scan_returns_every_text(path):
    batches = list(table.scan(path, hdu=1, batch_size=1))
    assert [text for b in batches for text in b.to_pydict()["t"]] == ROWS


def test_where_compares_every_text(path):
    for where, rows in (("t == 'ab  cdefg'", [0]), ("t == 'ab'", [])):
        assert table.read(path, hdu=1, where=where)["n"].to_pylist() == rows
        got = [n for b in table.scan(path, hdu=1, where=where) for n in b["n"].tolist()]
        assert got == rows
        with torchfits.open(path) as hdus:
            assert hdus[1].filter(where)["n"].tolist() == rows
            assert hdus[1].materialize().filter(where)["n"].tolist() == rows


def test_the_bytes_and_the_shaped_cells_stay_as_they_are(path):
    raw = table.read(path, hdu=1, decode_bytes=False)["t"].to_pylist()
    assert raw[0] == b"ab\0\0cdefg\0\0\0"
    if layout(path)[1]:
        assert table.read(path, hdu=1, shape_cells=True)["t"].to_pylist() == TEXTS


def test_get_string_column_returns_every_text(path):
    with torchfits.open(path) as hdus:
        assert hdus[1].get_string_column("t") == ROWS
        assert hdus[1].materialize().get_string_column("t") == ROWS


def test_a_header_says_where_the_texts_are_for_arrow_and_pandas(path):
    data, header = table.read_torch(path, hdu=1, return_header=True)
    got = torchfits.to_arrow(data, decode_bytes=True, header=header)
    assert got["t"].to_pylist() == ROWS
    assert torchfits.to_arrow(data, decode_bytes=True)["t"].to_pylist() == ROWS
    pytest.importorskip("pandas")
    got = torchfits.to_pandas(data, decode_bytes=True, header=header)
    assert got["t"].tolist() == ROWS


def test_a_tdim_of_less_than_the_cell_still_names_the_width(path):
    data = open(path, "rb").read()
    if b"'(4,3)" not in data:
        pytest.skip("no TDIM")
    open(path, "wb").write(data.replace(b"'(4,3)", b"'(4,2)"))
    assert table.read(path, hdu=1)["t"].to_pylist() == ROWS


def test_one_text_in_a_cell_ends_at_its_nul(tmp_path):
    path = str(tmp_path / "one.fits")
    table.write(path, {"t": ["ab  cdefg"]})
    data = open(path, "rb").read()
    open(path, "wb").write(data.replace(b"ab  cdefg", b"ab\0\0cdefg"))
    assert table.read(path, hdu=1)["t"].to_pylist() == ["ab"]
    with torchfits.open(path) as hdus:
        for encoding in ("ascii", "cp1252"):
            for hdu in (hdus[1], hdus[1].materialize()):
                assert hdu.get_string_column("t", encoding=encoding) == ["ab"]


# --- writing what was read ---------------------------------------------------


def _to_fits(path, out):
    with torchfits.open(path) as hdus:
        hdus[1].materialize().to_fits(out)


def _write_hdus(path, out):
    with torchfits.open(path) as hdus:
        torchfits.write(out, hdus)


def _write_torch(path, out):
    header = torchfits.read_header(path, 1)
    table.write(out, table.read_torch(path, hdu=1), header=header)


def _writer(path, out):
    with table.writer(out, header=torchfits.read_header(path, 1)) as writer:
        writer.write(table.read_torch(path, hdu=1))


@pytest.mark.parametrize("write", [_to_fits, _write_hdus, _write_torch, _writer])
def test_a_copy_keeps_the_texts(path, tmp_path, write):
    out = str(tmp_path / "copy.fits")
    write(path, out)
    assert texts_of(out) == TEXTS
    form, dim = layout(out)
    assert form in ("12A", "12A4")
    assert dim == layout(path)[1]
    assert table.read(out, hdu=1)["t"].to_pylist() == ROWS


# --- edits of rows -----------------------------------------------------------


PAYLOADS = {
    "str": np.array(NEW),
    "bytes": np.array(NEW, "S4"),
    "object": np.array(NEW, object),
    "lists": NEW,
    "arrays": [np.array(row) for row in NEW],
    "one text for a row": ["m   nn  oooo", "p       q"],
}


@pytest.mark.parametrize("values", PAYLOADS.values(), ids=PAYLOADS)
def test_row_edits_store_the_texts(path, values):
    rows = {"t": values, "n": np.array([7, 8], "i4")}
    table.append_rows(path, rows, hdu=1)
    assert texts_of(path) == TEXTS + NEW
    table.insert_rows(path, rows, row=1, hdu=1)
    assert texts_of(path) == [TEXTS[0], *NEW, TEXTS[1], *NEW]
    table.update_rows(path, rows, slice(3, 5), hdu=1)
    assert texts_of(path) == [TEXTS[0], *NEW, *NEW, NEW[1]]


def test_a_null_text_is_blank_and_the_others_stay(path):
    want = [["m", "", "oooo"], ["p", "", "q"]]
    table.append_rows(path, {"t": MASKED}, hdu=1)
    table.append_rows(path, {"t": [["m", None, "oooo"], None]}, hdu=1)
    assert texts_of(path)[2:] == [*want, want[0], ["", "", ""]]


def test_rows_of_an_arrow_table_with_shaped_cells(path):
    rows = table.read(path, hdu=1, shape_cells=True)
    table.append_rows(path, rows, hdu=1)
    assert texts_of(path) == TEXTS + TEXTS


def test_a_text_that_is_too_long_is_cut_with_a_warning(path):
    with pytest.warns(RuntimeWarning, match="width 4: 1 value"):
        table.append_rows(path, {"t": np.array([["12345", "a", "b"]])}, hdu=1)
    assert texts_of(path)[2] == ["1234", "a", "b"]


@pytest.mark.parametrize("values", [np.array([["a", "b"]]), [["a", "b", "c", "d"]]])
def test_another_number_of_texts_is_refused(path, values):
    before = open(path, "rb").read()
    with pytest.raises(
        ValueError, match="has 3 texts in each row, and these rows have"
    ):
        table.append_rows(path, {"t": values}, hdu=1)
    with pytest.raises(
        ValueError, match="has 3 texts in each row, and these rows have"
    ):
        table.update_rows(path, {"t": values}, slice(0, 1), hdu=1)
    assert open(path, "rb").read() == before


def test_an_array_of_texts_does_not_go_into_a_column_of_one(tmp_path):
    path = str(tmp_path / "one.fits")
    table.write(path, {"t": np.array(["abcdefgh"])})
    with pytest.raises(
        ValueError, match="has one text in each row, and these rows have 2"
    ):
        table.append_rows(path, {"t": np.array([["a", "b"]])}, hdu=1)
    table.append_rows(path, {"t": np.array([["a"]])}, hdu=1)
    assert table.read(path, hdu=1)["t"].to_pylist() == ["abcdefgh", "a"]


# --- edits of columns --------------------------------------------------------


@pytest.mark.parametrize("edit", ["insert", "replace"])
def test_an_edit_of_another_column_keeps_the_texts(path, edit):
    values = np.array([5, 6], "i4")
    if edit == "insert":
        table.insert_column(path, "z", values, hdu=1)
    else:
        table.replace_column(path, "n", values, hdu=1)
    assert texts_of(path) == TEXTS
    assert table.read(path, hdu=1)["t"].to_pylist() == ROWS


def test_replace_column_keeps_a_layout_that_fits(path):
    before = layout(path)
    table.replace_column(path, "t", np.array(NEW), hdu=1)
    assert texts_of(path) == NEW
    assert layout(path) == before


def test_replace_column_with_fewer_texts(path):
    texts = [["m", "nn"], ["a", "b"]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table.replace_column(path, "t", np.array(texts), hdu=1)
    assert layout(path) == ("4A", "(2,2)")
    assert texts_of(path, width=2) == texts


@pytest.mark.parametrize("write", ["write", "torchfits.write", "replace", "insert"])
def test_what_a_mask_hides_is_not_written(path, tmp_path, write):
    name = "t"
    if write == "write":
        table.write(path, {"t": MASKED}, overwrite=True)
    elif write == "torchfits.write":
        torchfits.write(path, {"t": MASKED}, overwrite=True)
    elif write == "replace":
        table.replace_column(path, "t", MASKED, hdu=1)
    else:
        name = "z"
        table.insert_column(path, "z", MASKED, hdu=1)
    assert texts_of(path, name) == [["m", "", "oooo"], ["p", "", "q"]]


# --- tables written in batches -----------------------------------------------


def _write_batches(path, *batches, schema=None):
    with table.writer(path, overwrite=True, schema=schema) as writer:
        for batch in batches:
            writer.write({"t": batch})


SHORT = [["x", "y", "zz"]]


@pytest.mark.parametrize("kind", ["numpy", "arrow"])
def test_shorter_texts_of_a_later_batch_keep_their_places(tmp_path, kind):
    path = str(tmp_path / "batches.fits")
    first, second = np.array(TEXTS), np.array(SHORT)
    if kind == "arrow":
        pa = pytest.importorskip("pyarrow")
        typ = pa.list_(pa.string(), 3)
        first, second = pa.array(TEXTS, typ), pa.array(SHORT, typ)
    _write_batches(path, first, second)
    assert texts_of(path) == TEXTS + SHORT


def test_a_format_makes_room_for_longer_texts_of_a_later_batch(tmp_path):
    path = str(tmp_path / "batches.fits")
    schema = {"t": {"format": "12A"}}
    _write_batches(path, np.array(SHORT), np.array(TEXTS), schema=schema)
    assert texts_of(path) == SHORT + TEXTS
    assert layout(path) == ("12A", "(4,3)")


@pytest.mark.parametrize(
    "first, second, message",
    [
        (np.array(SHORT), np.array(TEXTS), "does not fit the 2 characters"),
        (np.array(TEXTS), np.array([["a", "b"]]), "these rows have 2"),
    ],
    ids=["longer texts", "fewer texts"],
)
def test_a_batch_that_does_not_fit_the_layout_is_refused(
    tmp_path, first, second, message
):
    path = str(tmp_path / "batches.fits")
    with pytest.raises(ValueError, match=message):
        _write_batches(path, first, second)


@pytest.mark.parametrize("form", ["PA", "QA"])
def test_texts_of_any_length_beside_shaped_cells(tmp_path, form):
    """They came back as bytes if any column had a ``TDIM``."""
    path = str(tmp_path / "t.fits")
    texts = ["abc", "", "de"]
    schema = {"v": {"format": form}, "i": {"format": "6J", "tdim": "(3,2)"}}
    numbers = np.arange(18, dtype="i4").reshape(3, 2, 3)
    table.write(path, {"v": texts, "i": numbers}, schema=schema)
    assert torchfits.read_header(path, 1)["TDIM2"].replace(" ", "") == "(3,2)"
    read = table.read(path, shape_cells=True)
    assert read["i"].to_pylist() == numbers.tolist()
    frames = [read, *table.scan(path, shape_cells=True, batch_size=2)]
    assert [text for part in frames for text in part["v"].to_pylist()] == texts * 2
    raw = table.read(path, shape_cells=True, decode_bytes=False)
    assert raw["v"].to_pylist() == [text.encode() for text in texts]
    pytest.importorskip("astropy")
    astropy = table.read_astropy(path)
    assert [str(text) for text in astropy["v"]] == texts
