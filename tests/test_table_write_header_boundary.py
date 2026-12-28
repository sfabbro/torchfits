"""``table.write`` keeps ``header=`` to the write boundary on every path.

With ``schema=`` (and for ASCII tables, unsigned or quantized columns and
logical nulls) ``header=`` went to the native writer unfiltered, where
``write()`` drops the cards the writer derives: a header copied from another
table renamed the new columns (``TTYPEn``) and kept cards for columns the
table lacks, and HISTORY / COMMENT cards were written twice, once as value
cards (``HISTORY = 'h1'``).

The boundary also drops an ASCII table's ``TBCOLn`` (a copy moved the new
fields and they read as other numbers) and a tile-compressed table's
``ZTABLE`` / ``ZFORMn`` / ``ZCTYPn`` / ``ZTILELEN`` (a copy made the new
file unreadable). ``extname=`` keeps every HISTORY / COMMENT card, and the
writer's ``TDIMn`` of an N-D cell column wins over a copied one.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits import Header

PATHS = pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"schema": {"a": {"format": "J"}}},
        {"table_type": "ascii"},
        {"data": {"a": np.arange(3, dtype=np.uint16)}},
    ],
    ids=["plain", "schema", "ascii", "unsigned"],
)


def _write(path, header, kwargs):
    kwargs = dict(kwargs)
    data = kwargs.pop("data", {"a": np.arange(3, dtype=np.int32)})
    torchfits.table.write(path, data, header=header, **kwargs)


def _copied_header(tmp_path):
    src = str(tmp_path / "src.fits")
    torchfits.table.write(src, {"z": np.arange(3, dtype=np.int16), "w": np.arange(3.0)})
    return torchfits.read_header(src, hdu=1)


@PATHS
def test_a_copied_table_header_does_not_rename_columns(tmp_path, kwargs):
    path = str(tmp_path / "t.fits")
    _write(path, _copied_header(tmp_path), kwargs)
    header = torchfits.read_header(path, hdu=1)
    assert header["TTYPE1"] == "a"
    assert "TTYPE2" not in header and "TFORM2" not in header
    assert torchfits.table.read(path).to_pydict() == {"a": [0, 1, 2]}


@PATHS
@pytest.mark.parametrize("extname", [None, "CAT"])
def test_table_history_and_comment_cards_are_written_once(tmp_path, kwargs, extname):
    header = Header()
    header["OBSERVER"] = "x"
    header["HISTORY"] = "h1"
    header["HISTORY"] = "h2"
    header["COMMENT"] = "c1"
    path = str(tmp_path / "t.fits")
    _write(path, header, dict(kwargs, extname=extname))
    cards = [
        (c.key, c.value)
        for c in torchfits.read_header(path, hdu=1).cards
        if c.key in ("OBSERVER", "HISTORY", "COMMENT")
    ]
    assert cards == [
        ("OBSERVER", "x"),
        ("HISTORY", "h1"),
        ("HISTORY", "h2"),
        ("COMMENT", "c1"),
    ]


def test_stream_writer_extname_keeps_every_history_card(tmp_path):
    header = Header()
    header["HISTORY"] = "h1"
    header["HISTORY"] = "h2"
    path = str(tmp_path / "t.fits")
    with torchfits.table.writer(path, header=header, extname="CAT") as out:
        out.write({"a": np.arange(3, dtype=np.int32)})
    cards = torchfits.read_header(path, hdu=1).cards
    history = [c.value for c in cards if c.key == "HISTORY"]
    assert history == ["h1", "h2"]


def test_a_copied_ascii_header_does_not_move_the_fields(tmp_path):
    src = str(tmp_path / "src.fits")
    torchfits.table.write(
        src,
        {"name": np.array(["abcdefgh", "ijklmnop"]), "x": np.array([1.5, 2.5])},
        table_type="ascii",
    )
    new = {"a": np.array([7, 8], dtype=np.int32), "b": np.array([3.25, 4.25])}
    plain, copied = str(tmp_path / "plain.fits"), str(tmp_path / "copied.fits")
    torchfits.table.write(plain, new, table_type="ascii")
    torchfits.table.write(
        copied, new, table_type="ascii", header=torchfits.read_header(src, hdu=1)
    )
    expected = torchfits.read_header(plain, hdu=1)
    header = torchfits.read_header(copied, hdu=1)
    for key in ("TBCOL1", "TBCOL2"):
        assert header[key] == expected[key]
    assert torchfits.table.read(copied).to_pydict() == {"a": [7, 8], "b": [3.25, 4.25]}


@pytest.mark.parametrize(
    "kwargs", [{}, {"schema": {"x": {"format": "D"}}}], ids=["plain", "schema"]
)
def test_a_compressed_table_header_keeps_the_file_readable(tmp_path, kwargs):
    src = str(tmp_path / "src.fits")
    torchfits.table.write(
        src, {"a": np.arange(100, dtype=np.int32), "b": np.arange(100.0)}, compress=True
    )
    copied = torchfits.read_header(src, hdu=1, decompress=False)
    assert copied.get("ZTABLE") is True
    path = str(tmp_path / "t.fits")
    torchfits.table.write(path, {"x": np.arange(3.0)}, header=copied, **kwargs)
    header = torchfits.read_header(path, hdu=1)
    assert not [k for k in header.keys() if str(k).startswith("Z")]
    assert torchfits.table.read(path).to_pydict() == {"x": [0.0, 1.0, 2.0]}


def _tdim_source(tmp_path):
    src = str(tmp_path / "src.fits")
    torchfits.table.write(src, {"m": np.arange(12.0).reshape(2, 2, 3)})
    header = torchfits.read_header(src, hdu=1)
    assert header["TDIM1"] == "(3,2)"
    return header


def test_a_copied_tdim_does_not_relabel_nd_cells(tmp_path):
    path = str(tmp_path / "t.fits")
    cells = np.arange(12.0).reshape(2, 3, 2)
    torchfits.table.write(path, {"m": cells}, header=_tdim_source(tmp_path))
    assert torchfits.read_header(path, hdu=1)["TDIM1"] == "(2,3)"


def test_a_copied_tdim_does_not_relabel_streamed_nd_cells(tmp_path):
    path = str(tmp_path / "t.fits")
    with torchfits.table.writer(path, header=_tdim_source(tmp_path)) as out:
        out.write({"m": np.arange(12.0).reshape(2, 3, 2)})
    assert torchfits.read_header(path, hdu=1)["TDIM1"] == "(2,3)"


def test_a_tdim_annotation_of_a_flat_column_is_kept(tmp_path):
    # Read back flat, a shaped column round-trips with its own header.
    path = str(tmp_path / "t.fits")
    flat = np.arange(12.0).reshape(2, 6)
    torchfits.table.write(path, {"m": flat}, header=_tdim_source(tmp_path))
    assert torchfits.read_header(path, hdu=1)["TDIM1"] == "(3,2)"


@pytest.mark.parametrize("cells", [4, 1], ids=["vector", "scalar"])
@pytest.mark.parametrize("stream", [False, True], ids=["write", "writer"])
def test_a_copied_tdim_that_does_not_fit_a_flat_column_is_dropped(
    tmp_path, cells, stream
):
    # '(3,2)' over a 4-element (or scalar) column asked every reader for six.
    path = str(tmp_path / "t.fits")
    flat = np.arange(2.0 * cells).reshape(2, cells) if cells > 1 else np.arange(2.0)
    header = _tdim_source(tmp_path)
    if stream:
        with torchfits.table.writer(path, header=header) as out:
            out.write({"x": flat})
    else:
        torchfits.table.write(path, {"x": flat}, header=header)
    assert "TDIM1" not in torchfits.read_header(path, hdu=1)
    assert torchfits.table.read(path)["x"].to_pylist() == flat.tolist()


def test_an_hdulist_table_drops_a_tdim_that_does_not_fit(tmp_path):
    path = str(tmp_path / "t.fits")
    flat = np.arange(8.0).reshape(2, 4)
    table = torchfits.TableHDU({"x": flat}, header={"TDIM1": "(3,2)"})
    torchfits.HDUList([torchfits.TensorHDU(torch.zeros(1)), table]).write(path)
    assert "TDIM1" not in torchfits.read_header(path, hdu=1)
    fits_ok = torchfits.TableHDU({"x": flat}, header={"TDIM1": "(2,2)"})
    torchfits.HDUList([torchfits.TensorHDU(torch.zeros(1)), fits_ok]).write(
        path, overwrite=True
    )
    assert torchfits.read_header(path, hdu=1)["TDIM1"] == "(2,2)"


def test_a_malformed_tdim_over_a_flat_column_is_dropped(tmp_path):
    path = str(tmp_path / "t.fits")
    flat = np.arange(8.0).reshape(2, 4)
    torchfits.table.write(path, {"x": flat}, header={"TDIM1": "(2,two)"})
    assert "TDIM1" not in torchfits.read_header(path, hdu=1)
    assert torchfits.table.read(path)["x"].to_pylist() == flat.tolist()


@pytest.mark.parametrize("payload", ["dict", "list"])
def test_a_compressed_table_drops_a_tdim_that_does_not_fit(tmp_path, payload):
    # compress=True builds a dict table's header on a path of its own, which
    # skipped the check: TDIM1 = '(3,2)' went out over 4 elements per cell.
    path = str(tmp_path / "t.fits")
    table = {"x": np.arange(8.0).reshape(2, 4)}
    data = table if payload == "dict" else [table]
    torchfits.write(path, data, header={"TDIM1": "(3,2)"}, compress=True)
    header = torchfits.read_header(path, hdu=1)
    assert header["TFORM1"] == "4D" and "TDIM1" not in header
    torchfits.write(
        path, data, header={"TDIM1": "(2,2)"}, compress=True, overwrite=True
    )
    assert torchfits.read_header(path, hdu=1)["TDIM1"] == "(2,2)"


@pytest.mark.parametrize("stream", [False, True], ids=["write", "writer"])
def test_a_tdim_that_fits_the_schema_format_is_kept(tmp_path, stream):
    # A 0-row column given 1-D has no cell shape to count: the writer stores
    # the schema's 4E, which (2,2) describes.
    path = str(tmp_path / "t.fits")
    data, schema = {"a": np.zeros(0, np.float32)}, {"a": {"format": "4E"}}
    if stream:
        with torchfits.table.writer(
            path, header={"TDIM1": "(2,2)"}, schema=schema
        ) as out:
            out.write(data)
    else:
        torchfits.table.write(path, data, header={"TDIM1": "(2,2)"}, schema=schema)
    header = torchfits.read_header(path, hdu=1)
    assert (header["TFORM1"], header["TDIM1"]) == ("4E", "(2,2)")
    torchfits.table.write(
        path, data, header={"TDIM1": "(3,2)"}, schema=schema, overwrite=True
    )
    assert "TDIM1" not in torchfits.read_header(path, hdu=1)


def test_the_tdim_check_reads_no_string_or_variable_length_rows(monkeypatch):
    # It worked out the layout of every row (+60 ms for 1M strings, +200 ms
    # for 200k variable-length rows) only to discard all but a numeric one.
    from torchfits._io_engine import _write_helpers as helpers

    def scanned(value):
        raise AssertionError("the TDIM check scanned the rows")

    monkeypatch.setattr(helpers, "_derived_column_layout", scanned)
    header = Header({"TDIM1": "(5,2)", "TDIM2": "(3)"})
    data = {"s": ["abcdeABCDE"] * 3, "v": [np.arange(3.0)] * 3}
    assert helpers._without_unfit_column_cards(header, data, None) is header


# Cards of a third column, over a two-column table.
_PAST_THE_LAST = (
    "TDIM3",
    "TUNIT3",
    "TNULL3",
    "TDISP3",
    "TCNAM3",
    "TCRDE3",
    "TCSYE3",
    "TRPOS3",
    "TCTYP3A",
    "TCUNI3A",
)


@pytest.mark.parametrize(
    "writer", ["table.write", "schema", "write", "writer", "compressed", "hdulist"]
)
def test_column_cards_past_the_last_column_are_dropped(tmp_path, writer):
    # A header copied from a wider table kept TDIM3, TUNIT3, TNULL3 and
    # TDISP3 over a two-column table, so a column added later took them over;
    # TCNAM3, TRPOS3 and the alternate-WCS TCTYP3A stayed after that.
    path = str(tmp_path / "t.fits")
    header = {**dict.fromkeys(_PAST_THE_LAST, "x"), "TUNIT2": "s", "EXTNAME": "T"}
    header.update({"TDIM3": "(3,2)", "TNULL3": 5, "TRPOS3": 1})
    data = {"a": np.zeros((3, 4)), "b": np.arange(3)}
    if writer == "table.write":
        torchfits.table.write(path, data, header=header)
    elif writer == "schema":
        torchfits.table.write(path, data, header=header, schema={"b": {"format": "K"}})
    elif writer == "write":
        torchfits.write(path, data, header=header)
    elif writer == "writer":
        with torchfits.table.writer(path, header=header) as out:
            out.write(data)
    elif writer == "compressed":
        torchfits.write(path, data, header=header, compress=True)
    else:
        table = torchfits.TableHDU(data, header=header)
        torchfits.HDUList([torchfits.TensorHDU(torch.zeros(1)), table]).write(path)
    written = torchfits.read_header(path, hdu=1)
    assert written["TFIELDS"] == 2
    assert [k for k in _PAST_THE_LAST if k in written] == []
    assert written["TUNIT2"] == "s" and written["EXTNAME"] == "T"


def test_the_cards_of_a_position_another_column_took_go_stale(tmp_path):
    # An HDU-list write drops the cards of a header position that now holds
    # a different column; TCNAM1, TRPOS1 and the alternate-WCS TCTYP1A stayed
    # and described column "b".
    path = str(tmp_path / "t.fits")
    stale = {"TUNIT1": "m", "TCNAM1": "alpha", "TRPOS1": 1, "TCTYP1A": "RA---TAN"}
    table = torchfits.TableHDU(
        {"b": np.arange(3)}, header={"TTYPE1": "a", "TFORM1": "D", **stale}
    )
    torchfits.HDUList([torchfits.TensorHDU(torch.zeros(1)), table]).write(path)
    written = torchfits.read_header(path, hdu=1)
    assert written["TTYPE1"] == "b"
    assert [k for k in stale if k in written] == []


@pytest.mark.parametrize(
    "key, value",
    [
        ("TNULL3  ", 5),  # past the last column
        ("TCNAM3  ", "x"),
        ("TCTYP3A ", "x"),
        ("TSCAL1  ", 2.0),  # derived from the payload
        ("TTYPE1  ", "renamed"),
        ("TFORM1  ", "E"),
        ("CHECKSUM  ", "stale"),
    ],
)
def test_a_padded_key_is_dropped_as_its_bare_name_is(tmp_path, key, value):
    """A key with blanks around it (a name cut from a card image) passed
    every write-boundary drop, and the writer wrote it under its bare name:
    a padded TSCAL1 rescaled the column, TTYPE1 renamed it, TNULL3 outlived
    its column."""
    data = {"a": np.arange(3, dtype=np.int16), "b": np.arange(3.0)}
    padded, bare = str(tmp_path / "padded.fits"), str(tmp_path / "bare.fits")
    torchfits.table.write(padded, data, header={key: value})
    torchfits.table.write(bare, data, header={key.strip(): value})
    assert dict(torchfits.read_header(padded, 1)) == dict(
        torchfits.read_header(bare, 1)
    )
    back = torchfits.table.read(padded)
    assert back.column_names == ["a", "b"]
    assert back["a"].to_pylist() == [0, 1, 2]


def test_a_padded_tzero_leaves_unsigned_values_as_they_are(tmp_path):
    path = str(tmp_path / "u.fits")
    values = np.array([0, 1, 32768, 65535], dtype=np.uint16)
    torchfits.table.write(path, {"u": values}, header={"TZERO1  ": 0})
    assert torchfits.table.read(path)["u"].to_pylist() == values.tolist()
