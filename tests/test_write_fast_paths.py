"""Regression tests for the write fast paths.

Each fast path must produce exactly the bytes and semantics of the path it
replaces; these tests pin that, plus the mechanism (so a refactor that
silently drops back to the slow path is caught).
"""

from __future__ import annotations

import errno
import gc
import os
import stat
import sys

import numpy as np
import pytest
import torch

import torchfits
from bolide import _native
from torchfits._io_engine import _file_ops

linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="renameat2 is Linux-only"
)


@linux_only
def test_overwrite_publishes_with_exchange_not_rename(tmp_path, monkeypatch):
    """An overwrite swaps the names instead of renaming over the target.

    rename() over an existing file makes ext4/btrfs start writeback of the
    new file (2-3x the cost of the write itself); the swap does not.
    """
    path = tmp_path / "img.fits"
    torchfits.write(str(path), torch.zeros(4, 4), overwrite=True)
    os.chmod(path, 0o640)
    inode_before = os.stat(path).st_ino

    def no_replace(*args, **kwargs):
        raise AssertionError("os.replace used for an overwrite")

    monkeypatch.setattr(_file_ops.os, "replace", no_replace)
    torchfits.write(str(path), torch.ones(4, 4), overwrite=True)
    monkeypatch.undo()

    assert os.stat(path).st_ino != inode_before
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o640
    assert torch.equal(torchfits.read(str(path)), torch.ones(4, 4))
    assert sorted(os.listdir(tmp_path)) == ["img.fits"], "old file left behind"


def test_overwrite_falls_back_to_replace_without_exchange(tmp_path, monkeypatch):
    path = tmp_path / "img.fits"
    torchfits.write(str(path), torch.zeros(3), overwrite=True)

    def refuse(a, b):
        raise OSError(errno.ENOSYS, "not here")

    monkeypatch.setattr(_native, "exchange_files", refuse)
    torchfits.write(str(path), torch.full((3,), 7.0), overwrite=True)
    assert torch.equal(torchfits.read(str(path)), torch.full((3,), 7.0))
    assert sorted(os.listdir(tmp_path)) == ["img.fits"]


@linux_only
def test_exchange_files_swaps_and_reports_errno(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"A")
    b.write_bytes(b"B")
    _native.exchange_files(a, b)
    assert (a.read_bytes(), b.read_bytes()) == (b"B", b"A")
    with pytest.raises(FileNotFoundError):
        _native.exchange_files(a, tmp_path / "missing")
    assert np.array_equal(np.frombuffer(a.read_bytes(), np.uint8), [ord("B")])


_DTYPES = [
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.uint16,
    torch.int32,
    torch.uint32,
    torch.int64,
    torch.uint64,
    torch.float32,
    torch.float64,
]


def _ramp(n: int, dtype: torch.dtype) -> torch.Tensor:
    info = torch.iinfo(dtype) if not dtype.is_floating_point else None
    if info is None:
        return torch.linspace(-1e6, 1e6, n, dtype=torch.float64).to(dtype)
    # Cover both extremes (offset conventions flip the sign bit there). Built
    # in numpy: torch 2.12 cannot assign 2**64 - 1 into a uint64 element.
    arr = np.empty(n, dtype=torch.empty(0, dtype=dtype).numpy().dtype)
    span = float(info.max) - float(info.min)
    inner = np.linspace(0.0, 1.0, n)[1:-1] * span + float(info.min)
    arr[1:-1] = inner.astype(arr.dtype)
    arr[0], arr[-1] = info.min, info.max
    return torch.from_numpy(arr)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_raw_image_writer_round_trips_across_chunks(tmp_path, dtype):
    """The big-endian writer feeds CFITSIO ~1 MiB chunks: cross several,
    end mid-record, and keep every value (including the unsigned extremes)."""
    n = 300_007  # 2.4 MB of float64: three chunks plus a partial record
    data = _ramp(n, dtype)
    path = tmp_path / "ramp.fits"
    torchfits.write(str(path), data, overwrite=True)
    back = torchfits.read(str(path))
    assert back.dtype == dtype
    assert torch.equal(back, data)
    assert os.path.getsize(path) % 2880 == 0


def test_native_writer_stores_unsigned_without_a_signed_copy(tmp_path):
    """write_file takes unsigned tensors itself (BZERO storage), so the
    Python layer no longer builds an int32 and an int16 copy of a uint16
    image; a payload without the cards gets them from the writer."""
    path = tmp_path / "u16.fits"
    data = torch.tensor([[0, 1, 32767, 32768, 65535]], dtype=torch.uint16)
    _native.write_file(str(path), [{"data": data}])
    assert torch.equal(torchfits.read(str(path)), data)
    header = torchfits.read_header(str(path))
    assert int(header["BZERO"]) == 32768 and float(header["BSCALE"]) == 1.0


def test_header_cards_and_checksums_are_written_in_one_handle(tmp_path, monkeypatch):
    """No second open per HDU for the card replay or the checksum stamp."""

    def reopened(*args, **kwargs):
        raise AssertionError("file reopened after the native write")

    monkeypatch.setattr(_native, "write_cards", reopened)
    monkeypatch.setattr(_native, "write_checksums", reopened)
    header = torchfits.Header({"OBJECT": "M31"})
    header.add_history("calibrated")
    header.add_comment("one comment")
    header["LONGSTR"] = "x" * 150
    image = torch.arange(64.0).reshape(8, 8)
    path = tmp_path / "img.fits"
    torchfits.write(str(path), image, header=header, checksum=True)
    hdul_path = tmp_path / "mef.fits"
    torchfits.write(
        str(hdul_path),
        torchfits.HDUList(
            [
                torchfits.TensorHDU(image, header=header),
                torchfits.TableHDU({"x": torch.arange(5)}, header=header),
            ]
        ),
        checksum=True,
    )
    monkeypatch.undo()

    cards = torchfits.read_header(str(path))
    assert cards["OBJECT"] == "M31" and cards["LONGSTR"] == "x" * 150
    assert "calibrated" in str(cards.get("HISTORY"))
    keys = [str(card.key) for card in cards.cards]
    # Value cards first, then the commentary, then the checksum pair.
    assert keys.index("LONGSTR") < keys.index("HISTORY") < keys.index("CHECKSUM")
    assert keys[-2:] == ["CHECKSUM", "DATASUM"]
    assert torch.equal(torchfits.read(str(path)), image)
    for p, nhdu in ((path, 1), (hdul_path, 2)):
        for hdu in range(nhdu):
            assert torchfits.verify_checksums(str(p), hdu=hdu)["ok"]
    assert "calibrated" in str(torchfits.read_header(str(hdul_path), hdu=1))


def test_header_replay_names_each_card_once(monkeypatch):
    """The replay merges the spellings of a keyword as written_cards does,
    less CFITSIO's standard COMMENT block, naming each card once. Merging
    every header with named_written_cards doubled the replay of 100k
    HISTORY cards; starting over with it at a keyword's second spelling
    read such a header twice."""
    import random

    from torchfits import Header
    from torchfits._hdu import card as card_module
    from torchfits._hdu.card import named_written_cards
    from torchfits._io_engine import _write_helpers

    standard = sorted(_write_helpers._CFITSIO_STANDARD_COMMENTS)

    def want(header):
        return [
            card
            for name, card in named_written_cards(header.cards)
            if not (name == "COMMENT" and str(card[1]).strip() in standard)
        ]

    plain = Header(
        [
            ("OBJECT", "a", "first"),
            ("HISTORY", "h1", ""),
            ("COMMENT", standard[0], ""),
            ("OBJECT", "b", ""),
            ("history", "h2", ""),
            ("", "blank", ""),
            *[("HISTORY", f"s{i}", "") for i in range(3)],
        ]
    )
    respelled = Header(
        [("OBJECT", "a", "first"), ("HISTORY", "h", ""), ("object", "b", "")]
    )
    wanted = want(plain)
    named = []
    written_key_name = card_module.written_key_name

    def counted(key):
        named.append(key)
        return written_key_name(key)

    monkeypatch.setattr(card_module, "written_key_name", counted)
    monkeypatch.setattr(_write_helpers, "written_key_name", counted)
    assert _write_helpers._replay_cards(plain) == wanted
    assert _write_helpers._replay_cards(respelled) == [
        ("OBJECT", "b", "first"),
        ("HISTORY", "h", ""),
    ]
    assert len(named) == len(plain.cards) + len(respelled.cards)
    monkeypatch.undo()

    keys = ["OBJECT", "object", "HIERARCH OBJECT", "EXPTIME", "exptime"]
    keys += ["HISTORY", "history", "COMMENT", "comment", "", "CONTINUE"]
    rng = random.Random(7)
    for _ in range(2000):
        cards = []
        for _ in range(rng.randint(0, 10)):
            key = rng.choice(keys)
            value = rng.choice(["a", "b", 1, *standard[:2]])
            cards.append((key, value, rng.choice(["", "c1", "c2"])))
        header = Header(cards)
        assert _write_helpers._replay_cards(header) == (want(header) or None), cards


def test_a_header_realigns_its_column_cards_only(monkeypatch):
    """A header that names its columns, written reordered, has its column
    cards renumbered in column order, and every other card as given: the
    realign named and parsed every card of the header again, about 80 ms
    for 100k HISTORY cards, and left TUNIT2 ahead of TUNIT1."""
    from torchfits import Header
    from torchfits._hdu import card as card_module
    from torchfits._io_engine import _write_helpers

    history = [("HISTORY", f"step {i}", "") for i in range(2000)]
    header = Header(
        [
            ("TTYPE1", "a", ""),
            ("TUNIT1", "m", ""),
            ("TTYPE2", "b", ""),
            ("TUNIT2", "s", "time"),
            *history,
        ]
    )
    named, parsed = [], []
    written_key_name = card_module.written_key_name
    coerce = Header._coerce_card

    def counted(key):
        named.append(key)
        return written_key_name(key)

    def counted_coerce(card):
        parsed.append(card)
        return coerce(card)

    monkeypatch.setattr(card_module, "written_key_name", counted)
    monkeypatch.setattr(_write_helpers, "written_key_name", counted)
    monkeypatch.setattr(Header, "_coerce_card", staticmethod(counted_coerce))
    aligned = _write_helpers._aligned_table_header(header, ["b", "a"])
    monkeypatch.undo()
    assert [tuple(card) for card in aligned.cards[:4]] == [
        ("TTYPE1", "b", ""),
        ("TUNIT1", "s", "time"),
        ("TTYPE2", "a", ""),
        ("TUNIT2", "m", ""),
    ]
    assert aligned.cards[4:] == header.cards[4:]
    assert list(aligned.items()) == list(Header(list(aligned.cards)).items())
    # A few names and parses per distinct key and column card (the naming
    # cards are read as a header of their own), none per HISTORY card.
    assert len(named) < 50 and len(parsed) < 10


@pytest.mark.parametrize("how", ["table.write", "write", "to_fits", "image"])
def test_a_written_header_is_not_parsed_again(tmp_path, monkeypatch, how):
    """The write boundary copies a header less the cards the writer derives:
    rebuilt card by card, each card was parsed again, about 30 ms for 100k
    HISTORY cards (twice for TableHDU.to_fits, which merges the spellings
    of its keys first)."""
    from torchfits import Header
    from torchfits.hdu import TableHDU

    header = Header(
        [("TTYPE1", "a", ""), *[("HISTORY", f"step {i}", "") for i in range(2000)]]
    )
    column = {"a": np.arange(3, dtype=np.int16)}
    out = str(tmp_path / "h.fits")
    write = {
        "table.write": lambda: torchfits.table.write(out, column, header=header),
        "write": lambda: torchfits.write(out, column, header=header),
        "to_fits": lambda: TableHDU(column, header=header).to_fits(out),
        "image": lambda: torchfits.write(
            out, np.zeros((2, 2), np.float32), header=header
        ),
    }[how]
    parsed = []
    coerce = Header._coerce_card

    def counted(card):
        parsed.append(card)
        return coerce(card)

    monkeypatch.setattr(Header, "_coerce_card", staticmethod(counted))
    write()
    monkeypatch.undo()
    assert len(parsed) < 10
    assert (
        torchfits.read_header(out, hdu=1 if how != "image" else 0).get_history()[-1]
        == "step 1999"
    )


def _hdu_inserted(out, columns, header):
    from torchfits.hdu import TableHDU

    torchfits.write(out, np.zeros((2, 2), np.float32))
    torchfits.insert_hdu(out, TableHDU(columns, header=header), index=1)


def _hdu_replaced(out, columns, header):
    from torchfits.hdu import TableHDU

    torchfits.table.write(out, {"x": np.arange(3, dtype=np.int32)})
    torchfits.replace_hdu(out, 1, TableHDU(columns, header=header))


def _two_batches(out, columns, header):
    with torchfits.table.writer(out, header=header) as writer:
        writer.write(columns)
        writer.write(columns)


def _hdu_to_fits(out, columns, header):
    from torchfits.hdu import TableHDU

    TableHDU(columns, header=header).to_fits(out)


def _hdu_list(out, columns, header):
    from torchfits import Header
    from torchfits.hdu import HDUList, TableHDU, TensorHDU

    HDUList([TensorHDU(header=Header()), TableHDU(columns, header=header)]).write(out)


_TABLE_WRITERS = {
    "table.write": lambda o, c, h: torchfits.table.write(o, c, header=h),
    "table.write-compress": lambda o, c, h: torchfits.table.write(
        o, c, header=h, compress=True
    ),
    "write": lambda o, c, h: torchfits.write(o, c, header=h),
    "write-compress": lambda o, c, h: torchfits.write(o, c, header=h, compress=True),
    "table.writer": _two_batches,
    "to_fits": _hdu_to_fits,
    "hdulist": _hdu_list,
    "insert-hdu": _hdu_inserted,
    "replace-hdu": _hdu_replaced,
}


@pytest.mark.parametrize("how", sorted(_TABLE_WRITERS))
def test_a_table_write_names_its_headers_columns_once(tmp_path, monkeypatch, how):
    """A table write names its header's columns once: each writer puts the
    header's column cards on the columns of their names, then read the
    columns' TZEROn from the header so aligned after aligning it again,
    which named its columns a second time (2 ms of a 30 ms write of 300
    columns under their read header)."""
    from torchfits._io_engine import _write_helpers

    src = str(tmp_path / "src.fits")
    unsigned = np.array([0, 1, 65535], np.uint16)
    torchfits.table.write(src, {"a": np.arange(3, dtype=np.int16), "u": unsigned})
    header = torchfits.read_header(src, hdu=1)
    columns = {"u": unsigned, "a": np.arange(3, dtype=np.int16)}
    out = str(tmp_path / "out.fits")
    named = []
    positions = _write_helpers._header_column_positions

    def counted(header, columns):
        named.append(list(columns))
        return positions(header, columns)

    monkeypatch.setattr(_write_helpers, "_header_column_positions", counted)
    _TABLE_WRITERS[how](out, columns, header)
    monkeypatch.undo()
    assert named == [["u", "a"]]
    back = torchfits.table.read(out, hdu=1)
    assert back["u"].to_pylist()[:3] == [0, 1, 65535]
    assert back["a"].to_pylist()[:3] == [0, 1, 2]


def test_large_header_does_not_move_written_data(tmp_path):
    """Cards go in before the pixels: a header that needs several blocks is
    laid out like one written up front, and the data reads back intact."""
    header = {f"KEY{i:04d}": float(i) for i in range(200)}
    image = torch.rand(256, 256)
    path = tmp_path / "hdr.fits"
    torchfits.write(str(path), image, header=header, checksum=True)
    raw = path.read_bytes()
    end = raw.index(b"END" + b" " * 77)
    data_start = (end // 2880 + 1) * 2880
    assert len(raw) == data_start + ((image.numel() * 4 + 2879) // 2880) * 2880
    stored = np.frombuffer(raw[data_start : data_start + image.numel() * 4], ">f4")
    assert np.array_equal(stored.reshape(256, 256), image.numpy())
    assert torchfits.verify_checksums(str(path))["ok"]


def test_temp_name_is_not_precreated(tmp_path, monkeypatch):
    """The temp file is created once, by CFITSIO: no mkstemp create+unlink
    (an inode allocation per write, more than a small image's write)."""
    import tempfile

    def no_mkstemp(*args, **kwargs):
        raise AssertionError("mkstemp used for the write temp file")

    monkeypatch.setattr(tempfile, "mkstemp", no_mkstemp)
    path = tmp_path / "small.fits"
    torchfits.write(str(path), torch.ones(2, 2))
    torchfits.write(str(path), torch.zeros(2, 2), overwrite=True)
    temp = _file_ops._sibling_temp_path(str(path))
    assert os.path.dirname(temp) == str(tmp_path)
    assert os.path.basename(temp).startswith(".small.fits.")
    assert temp.endswith(".tmp.fits") and not os.path.lexists(temp)
    assert sorted(os.listdir(tmp_path)) == ["small.fits"]


def _mixed_table(n: int) -> dict:
    rng = np.random.default_rng(7)
    return {
        "f8": rng.random(n),
        "f4": rng.random(n).astype(np.float32),
        "i2": rng.integers(-3000, 3000, n).astype(np.int16),
        "i4": rng.integers(-(2**31), 2**31 - 1, n).astype(np.int32),
        "i8": rng.integers(-(2**62), 2**62, n),
        "u1": rng.integers(0, 255, n).astype(np.uint8),
        "u2": rng.integers(0, 65535, n).astype(np.uint16),
        "flag": rng.random(n) > 0.5,
        "c8": (rng.random(n) + 1j * rng.random(n)).astype(np.complex64),
        "vec": rng.random((n, 3)).astype(np.float32),
        "name": np.array([f"obj{i % 977}" for i in range(n)], dtype="S8"),
        "uname": np.array([f"u{i % 13}" for i in range(n)]),
        "vla": [np.arange(i % 4, dtype=np.int32) for i in range(n)],
    }


@pytest.mark.parametrize("nrows", [0, 1, 70_001])
def test_row_packed_table_round_trips(tmp_path, nrows):
    """Fixed-width columns are written row-packed in ~1 MiB chunks (70k rows
    of this table is several chunks); VLA columns still go per column."""
    data = _mixed_table(nrows)
    if nrows == 0:
        data = {k: v for k, v in data.items() if k not in {"vla", "name", "uname"}}
    path = tmp_path / "t.fits"
    torchfits.table.write(str(path), data, overwrite=True)
    back = torchfits.table.read_torch(str(path))
    for name, value in data.items():
        got = back[name]
        if name in {"name", "uname"}:
            assert _strings(got) == [str(v) for v in value.astype(str)], name
        elif name == "vla":
            assert all(np.array_equal(a.numpy(), b) for a, b in zip(got, value))
        else:
            assert np.array_equal(got.numpy(), value), name


def _strings(cells: torch.Tensor) -> list[str]:
    """read_torch string cells (blank-padded uint8 rows) as str."""
    return [bytes(row).rstrip(b" ").decode("ascii") for row in cells.tolist()]


def test_numpy_string_columns_skip_python_str(tmp_path, monkeypatch):
    """numpy 'S'/'U' columns reach the native writer as fixed-width bytes,
    not a Python str per cell."""
    from torchfits._io_engine import _write_helpers

    def no_tolist(self):
        raise AssertionError("string column converted to a list of str")

    monkeypatch.setattr(_write_helpers._FixedWidthStrings, "tolist", no_tolist)
    names = np.array([b"alpha", b"be", b""], dtype="S5")
    path = tmp_path / "s.fits"
    torchfits.table.write(str(path), {"s": names, "u": names.astype(str)})
    torchfits.write(str(path), {"s": names, "x": np.arange(3)}, overwrite=True)
    torchfits.table.write(
        str(path), {"s": names}, schema={"s": {"format": "6A"}}, overwrite=True
    )
    assert _strings(torchfits.table.read_torch(str(path))["s"]) == ["alpha", "be", ""]


_UNICODE_COLUMNS = {
    "native": np.array(["alpha", "be", ""], dtype="U5"),
    "big-endian": np.array(["alpha", "be", ""], dtype=">U5"),
    "little-endian": np.array(["alpha", "be", ""], dtype="<U5"),
    "inner-nul": np.array(["a\x00b", "x", "abcd"], dtype="U4"),
    "strided": np.array(["s00000", "s00001", "s00002", "s00003"])[::2],
    "edges": np.array(["~" * 7, " lead", "trail ", "!"], dtype="U7"),
    "control": np.array(["\x7f", "\x01"], dtype="U1"),  # the writer refuses
    "empty": np.array([], dtype="U3"),
}


@pytest.mark.parametrize("name", list(_UNICODE_COLUMNS))
def test_an_ascii_unicode_column_reaches_the_writer_as_its_ascii_bytes(name):
    """The bytes the native writer gets for a numpy 'U' column are numpy's own
    U -> S cast of it, whatever its byte order, stride or padding."""
    from torchfits._io_engine._write_helpers import _fixed_width_strings

    column = _UNICODE_COLUMNS[name]
    fixed = _fixed_width_strings(column)
    expected = column.astype(f"S{column.dtype.itemsize // 4}")
    assert fixed is not None
    assert fixed._array.dtype == expected.dtype
    assert fixed._array.tobytes() == expected.tobytes()
    assert fixed._fits_fixed_bytes.shape == (len(column), expected.dtype.itemsize)


@pytest.mark.parametrize("text", ["é", "\x80", "日本", "\U0001f600"])
def test_a_non_ascii_unicode_column_takes_the_generic_path(text):
    from torchfits._io_engine._write_helpers import _fixed_width_strings

    assert _fixed_width_strings(np.array(["ok", text])) is None


@pytest.mark.parametrize("name", ["big-endian", "strided", "edges"])
def test_an_ascii_unicode_column_round_trips(tmp_path, name):
    column = _UNICODE_COLUMNS[name]
    path = tmp_path / "u.fits"
    torchfits.table.write(str(path), {"u": column})
    assert _strings(torchfits.table.read_torch(str(path))["u"]) == [
        str(v).rstrip(" ") for v in column
    ]


@pytest.mark.parametrize("schema", [None, {"x": {"unit": "m"}}])
def test_table_cards_and_checksums_in_one_handle(tmp_path, monkeypatch, schema):
    def reopened(*args, **kwargs):
        raise AssertionError("file reopened after the native table write")

    monkeypatch.setattr(_native, "write_cards", reopened)
    monkeypatch.setattr(_native, "write_checksums", reopened)
    header = torchfits.Header({"OBJECT": "M31"})
    header.add_history("built")
    path = tmp_path / "t.fits"
    torchfits.table.write(
        str(path),
        {"x": np.arange(10.0), "s": np.array([b"a"] * 10)},
        header=header,
        schema=schema,
        checksum=True,
    )
    monkeypatch.undo()
    hdr = torchfits.read_header(str(path), hdu=1)
    assert hdr["OBJECT"] == "M31" and "built" in str(hdr.get("HISTORY"))
    for hdu in (0, 1):
        assert torchfits.verify_checksums(str(path), hdu=hdu)["ok"]


def test_stream_batches_and_appends_round_trip(tmp_path):
    """Later stream batches and appends go row-packed when every column is
    written in its stored type; scaled and partial writes keep per-column."""
    first, second = _mixed_table(40_000), _mixed_table(30_000)
    for batch in (first, second):
        batch.pop("vla")
        batch.pop("c8")  # read_torch below; complex is covered elsewhere
    path = tmp_path / "s.fits"
    with torchfits.table.writer(str(path)) as writer:
        writer.write(first)
        writer.write(second)
    torchfits.table.append_rows(str(path), first)
    back = torchfits.table.read_torch(str(path))
    for name in first:
        want = np.concatenate([first[name], second[name], first[name]])
        got = back[name]
        if name in {"name", "uname"}:
            assert _strings(got) == [str(v) for v in want.astype(str)], name
        else:
            assert np.array_equal(got.numpy(), want), name

    scaled = tmp_path / "scaled.fits"
    torchfits.table.write(
        str(scaled),
        {"x": np.arange(4.0), "k": np.arange(4, dtype=np.int16)},
        schema={"x": {"format": "J", "bscale": 0.5, "bzero": 3.0}},
    )
    torchfits.table.append_rows(
        str(scaled), {"x": np.array([5.5, 7.0]), "k": np.array([9, 8], np.int16)}
    )
    back = torchfits.table.read_torch(str(scaled))
    # table.write stores the payload as given; append_rows takes physical values.
    assert back["x"].tolist() == [3.0, 3.5, 4.0, 4.5, 5.5, 7.0]
    assert back["k"].tolist() == [0, 1, 2, 3, 9, 8]


def test_stream_looks_up_the_header_tzero_once(tmp_path, monkeypatch):
    """table.writer works out the header's TZEROn of its columns from the
    first batch and stores every batch under them: looked up per batch, a
    header of many cards was searched again for every batch."""
    from torchfits._io_engine import _write_helpers

    looked_up = []
    header_zeros = _write_helpers._header_zeros

    def counted(header, columns):
        looked_up.append(list(columns))
        return header_zeros(header, columns)

    monkeypatch.setattr(_write_helpers, "_header_zeros", counted)
    path = str(tmp_path / "s.fits")
    batch = {"c": np.array([0, 1, 65535], np.uint16), "x": np.arange(3.0)}
    with torchfits.table.writer(path, header={"TZERO1": 0}) as writer:
        for _ in range(4):
            writer.write(batch)
    assert looked_up == [["c", "x"]]
    assert int(torchfits.read_header(path, hdu=1)["TZERO1"]) == 0
    assert torchfits.table.read(path)["c"].to_pylist() == [0, 1, 65535] * 4


@pytest.mark.parametrize("dtype", [np.uint16, np.uint32])
def test_unsigned_column_storage_has_no_widened_temporary(dtype):
    """Uint16/uint32 columns become signed storage by a sign-bit flip
    into one output buffer (the old path built an int32/int64 copy first)."""
    import tracemalloc

    from torchfits._io_engine._write_helpers import _convention_storage

    info = np.iinfo(dtype)
    values = np.linspace(0, info.max, 1_000_000).astype(dtype)
    values[-1] = info.max
    tracemalloc.start()
    try:
        raw, _, tzero = _convention_storage(values)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1.5 * values.nbytes
    assert raw.dtype == np.dtype(f"i{values.itemsize}")
    assert np.array_equal(raw.astype(np.int64) + int(tzero), values.astype(np.int64))


# --- publishing over something that is not a regular file -------------------
# The exchange swaps any two names: over a directory it used to hide the
# directory under the temp name, leave the file at its path, then fail.


def _dir_target(tmp_path):
    target = tmp_path / "out.parquet"
    target.mkdir()
    (target / "part-0.parquet").write_bytes(b"keep")
    os.chmod(target, 0o755)
    return target


def _assert_dir_untouched(tmp_path, target):
    assert target.is_dir()
    assert (target / "part-0.parquet").read_bytes() == b"keep"
    assert sorted(p.name for p in tmp_path.iterdir()) == [target.name]


def test_atomic_writer_refuses_directory_target(tmp_path):
    target = _dir_target(tmp_path)
    with pytest.raises(IsADirectoryError):
        with _file_ops.atomic_write_target(str(target), True, gzip_gz=False) as tmp:
            with open(tmp, "wb") as fh:
                fh.write(b"payload")
    _assert_dir_untouched(tmp_path, target)


def test_write_parquet_refuses_directory_target(tmp_path):
    pytest.importorskip("pyarrow")
    from torchfits import table

    target = _dir_target(tmp_path)
    with pytest.raises(IsADirectoryError):
        table.write_parquet(str(target), {"a": [1, 2, 3]})
    _assert_dir_untouched(tmp_path, target)


def test_atomic_writer_refuses_symlink_to_directory(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    with pytest.raises(IsADirectoryError):
        with _file_ops.atomic_write_target(str(link), True, gzip_gz=False) as tmp:
            with open(tmp, "wb") as fh:
                fh.write(b"payload")
    assert link.is_symlink() and real.is_dir()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["link", "real"]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs")
def test_atomic_writer_refuses_fifo_target(tmp_path):
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(OSError, match="not a regular file"):
        with _file_ops.atomic_write_target(str(fifo), True, gzip_gz=False) as tmp:
            with open(tmp, "wb") as fh:
                fh.write(b"payload")
    assert stat.S_ISFIFO(os.lstat(fifo).st_mode)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pipe"]


@pytest.mark.parametrize("kind", ["dir", "fifo"])
def test_publish_over_never_swaps_in_non_regular_target(tmp_path, kind):
    """The publish step itself (a target that changed kind after the writer
    checked it) leaves the non-regular target in place."""
    if kind == "fifo" and not hasattr(os, "mkfifo"):
        pytest.skip("no FIFOs")
    target = tmp_path / "target"
    if kind == "dir":
        target.mkdir()
    else:
        os.mkfifo(target)
    publish = tmp_path / ".target.tmp.fits"
    publish.write_bytes(b"payload")
    with pytest.raises(OSError):
        _file_ops._publish_over(str(publish), str(target))
    assert target.is_dir() if kind == "dir" else stat.S_ISFIFO(os.lstat(target).st_mode)
    assert publish.read_bytes() == b"payload"


@linux_only
def test_publish_over_swaps_back_when_target_changed_kind(tmp_path, monkeypatch):
    """A directory that replaced the target between the check and the
    exchange is swapped back and the publish refused."""
    target = tmp_path / "target"
    target.write_bytes(b"old")
    publish = tmp_path / ".target.tmp.fits"
    publish.write_bytes(b"payload")
    real_exchange = _native.exchange_files

    raced = []

    def racing_exchange(a, b):
        if not raced:
            raced.append(b)
            os.unlink(b)
            os.mkdir(b)
        return real_exchange(a, b)

    monkeypatch.setattr(_native, "exchange_files", racing_exchange)
    with pytest.raises(IsADirectoryError):
        _file_ops._publish_over(str(publish), str(target))
    assert target.is_dir()
    assert publish.read_bytes() == b"payload"


def test_cli_output_directory_is_left_alone(tmp_path):
    from torchfits.cli.main import main

    src = tmp_path / "in.fits"
    torchfits.write(str(src), torch.zeros(4, 4), overwrite=True)
    out = tmp_path / "outdir"
    out.mkdir()
    (out / "keep").write_bytes(b"keep")
    rc = main(["compress", str(src), "-o", str(out)])
    assert rc != 0
    assert out.is_dir() and (out / "keep").read_bytes() == b"keep"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.fits", "outdir"]


def test_cache_invalidation_skips_realpath_with_no_open_hdulist(tmp_path, monkeypatch):
    """A write's cache invalidation resolved the path once per spelling just
    to look up open HDULists (~7 us each, a third of a tiny write's
    overhead); with none open it does no path resolution, and an open one is
    still closed before the file is replaced."""
    from torchfits._io_engine import caches

    path = tmp_path / "img.fits"
    torchfits.write(str(path), torch.zeros(2, 2), overwrite=True)
    # Earlier tests may have left HDULists for the collector: start empty.
    gc.collect()
    monkeypatch.setattr(caches, "_open_hdulist_registry", {})
    calls = []
    real = os.path.realpath
    monkeypatch.setattr(
        caches.os.path, "realpath", lambda p, **k: calls.append(p) or real(p, **k)
    )
    caches._close_hdulist_for_path(str(path))
    assert calls == []
    monkeypatch.setattr(caches.os.path, "realpath", real)

    hdul = torchfits.open(str(path))
    _ = hdul[0].to_tensor()  # opens the shared native handle
    assert caches._open_hdulist_registry
    torchfits.write(str(path), torch.ones(2, 2), overwrite=True)
    assert hdul._lazy_handle is None  # closed and unregistered by the write
    hdul.close()
    assert torch.equal(torchfits.read_tensor(str(path)), torch.ones(2, 2))


def test_collected_unclosed_hdulists_do_not_keep_the_slow_path(tmp_path, monkeypatch):
    """A registry entry whose HDUList and handle were collected without a
    close() stayed forever, so every later write paid the path lookup."""
    from torchfits._io_engine import caches

    path = tmp_path / "img.fits"
    torchfits.write(str(path), torch.zeros(2, 2), overwrite=True)

    def dead():
        return None

    monkeypatch.setattr(
        caches, "_open_hdulist_registry", {str(tmp_path / "gone.fits"): [(dead, dead)]}
    )
    torchfits.write(str(path), torch.ones(2, 2), overwrite=True)
    assert not caches._open_hdulist_registry


def test_new_file_writes_resolve_symlinks_like_existing_ones(tmp_path):
    """A new file is published at its own name without a realpath walk; a
    name that is a symlink (dangling included) still writes its target, and
    a symlinked directory still holds the new file."""
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    linked_dir = tmp_path / "linked"
    linked_dir.symlink_to(real_dir)
    torchfits.write(str(linked_dir / "a.fits"), torch.ones(2, 2))
    assert (real_dir / "a.fits").is_file() and not (real_dir / "a.fits").is_symlink()
    dangling = tmp_path / "dangling.fits"
    dangling.symlink_to(real_dir / "b.fits")
    torchfits.write(str(dangling), torch.full((2, 2), 2.0))
    assert dangling.is_symlink()
    assert torch.equal(
        torchfits.read(str(real_dir / "b.fits")), torch.full((2, 2), 2.0)
    )
    # Read, then rewrite under the other spelling: no stale cached data.
    assert torch.equal(torchfits.read(str(real_dir / "a.fits")), torch.ones(2, 2))
    torchfits.write(str(linked_dir / "a.fits"), torch.zeros(2, 2), overwrite=True)
    assert torch.equal(torchfits.read(str(real_dir / "a.fits")), torch.zeros(2, 2))
