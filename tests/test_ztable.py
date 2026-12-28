"""Tile-compressed tables (ZTABLE, FITS 4.0 section 10.3; ``fpack -table``).

Every table API reads a compressed table exactly as the uncompressed table it
stores; ``table.write(compress=...)`` / ``table.writer(compress=...)`` write
one; compress/decompress round trips are byte-exact.
"""

from __future__ import annotations

import gzip
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch

import torchfits
from torchfits._table import ztable

N = 50
TILE = 7  # 8 tiles, the last one short


def _kitchen_sink(n: int = N, seed: int = 0):
    rng = np.random.default_rng(seed)
    nul = rng.integers(-1000, 1000, n).astype(np.int32)
    nul[::5] = -99
    data = {
        "i2": rng.integers(-3000, 3000, n).astype(np.int16),
        "i4": rng.integers(-(10**6), 10**6, n).astype(np.int32),
        "i8": rng.integers(-(10**12), 10**12, n),
        "u1": rng.integers(0, 255, n).astype(np.uint8),
        "u2": rng.integers(0, 65535, n).astype(np.uint16),
        "u4": rng.integers(0, 2**32 - 1, n, dtype=np.uint64).astype(np.uint32),
        "f4": rng.normal(size=n).astype(np.float32),
        "f8": rng.normal(size=n),
        "vec": rng.normal(size=(n, 6)).astype(np.float32),
        "flag": rng.integers(0, 2, n).astype(bool),
        "bits": rng.integers(0, 2, (n, 5)).astype(bool),
        "name": np.array([f"obj{i}" * (1 + i % 3) for i in range(n)]),
        "scaled": rng.integers(0, 1000, n).astype(np.int16),
        "nul": nul,
        "c8": (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64),
        "c16": rng.normal(size=n) + 1j * rng.normal(size=n),
        "vla": [rng.normal(size=i % 5) for i in range(n)],
        "vlaq": [np.arange(i % 4, dtype=np.int32) * i for i in range(n)],
        "vlai": [np.arange(i % 3, dtype=np.int16) - i for i in range(n)],
    }
    schema = {
        "vec": {"tdim": "(3,2)"},
        "bits": {"format": "5X"},
        "scaled": {"format": "I", "bscale": 0.5, "bzero": 10.0},
        "nul": {"tnull": -99},
        "vlaq": {"format": "1QJ"},
        "f8": {"unit": "deg"},
    }
    return data, schema


ARROW_COLS = [
    "i2",
    "i4",
    "i8",
    "u1",
    "u2",
    "u4",
    "f4",
    "f8",
    "vec",
    "flag",
    "bits",
    "name",
    "scaled",
    "nul",
    "vla",
    "vlaq",
    "vlai",
]


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """(plain, compressed) files holding the same table at HDU 2."""
    root = tmp_path_factory.mktemp("ztable")
    data, schema = _kitchen_sink()
    plain = str(root / "plain.fits")
    torchfits.write(plain, torch.zeros(2, 3), overwrite=True)  # image primary
    tmp = str(root / "tbl.fits")
    torchfits.table.write(tmp, data, schema=schema, extname="CAT", overwrite=True)
    # HDU 2: append the table HDU behind an image extension.
    with torchfits.open(tmp) as hdul:
        table = hdul[1].materialize()
    torchfits.write(
        plain,
        torchfits.HDUList(
            [
                torchfits.TensorHDU(data=torch.zeros(2, 3)),
                torchfits.TensorHDU(data=torch.ones(4, 4)),
                table,
            ]
        ),
        overwrite=True,
    )
    packed = str(root / "packed.fits")
    assert ztable.compress_file(plain, packed, tile_rows=TILE) == [2]
    return plain, packed


def _same_torch(a, b):
    assert set(a) == set(b)
    for key in a:
        x, y = a[key], b[key]
        if isinstance(x, torch.Tensor):
            assert torch.equal(x, y), key
        else:
            assert len(x) == len(y), key
            for u, v in zip(x, y):
                if isinstance(u, torch.Tensor):
                    assert torch.equal(u, v), key
                else:
                    assert u == v, key


def test_compressed_header_layout(pair):
    _plain, packed = pair
    header = torchfits.read_header(packed, 2, decompress=False)
    assert header["ZTABLE"] is True
    assert header["ZTILELEN"] == TILE
    assert header["ZNAXIS2"] == N
    assert header["NAXIS2"] == 8
    tforms = [header[f"TFORM{i}"] for i in range(1, header["TFIELDS"] + 1)]
    assert all(t.startswith("1QB(") for t in tforms)
    codecs = {header[f"TTYPE{i}"]: header[f"ZCTYP{i}"] for i in range(1, 20)}
    # fpack's defaults (complex: GZIP_1, see torchfits._table.ztable).
    assert codecs["i4"] == "RICE_1"
    assert codecs["i2"] == codecs["i8"] == codecs["f8"] == "GZIP_2"
    assert codecs["name"] == codecs["flag"] == codecs["bits"] == "GZIP_1"
    assert codecs["c8"] == codecs["c16"] == "GZIP_1"
    assert codecs["vlaq"] == "RICE_1" and codecs["vla"] == "GZIP_2"


def test_arrow_reads_match_uncompressed(pair):
    plain, packed = pair
    cols = ARROW_COLS
    full = torchfits.table.read(plain, 2, columns=cols)
    assert torchfits.table.read(packed, 2, columns=cols).equals(full)
    assert torchfits.table.read(packed, "CAT", columns=cols).equals(full)
    for window in [(0, 7), (5, 23), (13, 14), (48, 50), (21, 21)]:
        assert torchfits.table.read(packed, 2, columns=cols, row_slice=window).equals(
            torchfits.table.read(plain, 2, columns=cols, row_slice=window)
        ), window
    rows = [0, 6, 7, 20, 49]
    assert torchfits.table.read(packed, 2, columns=["i4", "vla"], rows=rows).equals(
        torchfits.table.read(plain, 2, columns=["i4", "vla"], rows=rows)
    )
    where = "i4 > 0 AND f8 < 0.5"
    assert torchfits.table.read(packed, 2, columns=["name"], where=where).equals(
        torchfits.table.read(plain, 2, columns=["name"], where=where)
    )
    meta = dict(include_fits_metadata=True, columns=["f8", "nul", "scaled", "vec"])
    assert torchfits.table.read(packed, 2, **meta).equals(
        torchfits.table.read(plain, 2, **meta)
    )
    assert torchfits.table.read(packed, 2, **meta).schema.equals(
        torchfits.table.read(plain, 2, **meta).schema, check_metadata=True
    )
    shaped = dict(columns=["vec"], shape_cells=True)
    assert torchfits.table.read(packed, 2, **shaped).equals(
        torchfits.table.read(plain, 2, **shaped)
    )


def test_scans_schema_and_readers_match(pair):
    plain, packed = pair
    cols = ARROW_COLS
    for kwargs in (
        {"batch_size": 9},
        {"batch_size": 4, "row_slice": (3, 31)},
        {"batch_size": 5, "where": "u2 > 30000"},
    ):
        a = list(torchfits.table.scan(plain, 2, columns=cols, **kwargs))
        b = list(torchfits.table.scan(packed, 2, columns=cols, **kwargs))
        assert len(a) == len(b) and all(x.equals(y) for x, y in zip(a, b)), kwargs
    assert torchfits.table.schema(packed, 2, columns=cols).equals(
        torchfits.table.schema(plain, 2, columns=cols)
    )
    for path in (plain, packed):  # same refusal of the complex columns
        with pytest.raises(NotImplementedError, match="complex"):
            torchfits.table.schema(path, 2)
    assert (
        torchfits.table.reader(packed, 2, columns=cols, row_slice=(10, 40))
        .read_all()
        .equals(
            torchfits.table.reader(
                plain, 2, columns=cols, row_slice=(10, 40)
            ).read_all()
        )
    )
    assert (
        torchfits.table.dataset(packed, hdu=2, columns=["i8", "name"])
        .to_table()
        .equals(
            torchfits.table.dataset(plain, hdu=2, columns=["i8", "name"]).to_table()
        )
    )
    pl = pytest.importorskip("polars")
    assert torchfits.table.read_polars(
        packed, hdu=2, columns=["i2", "name"]
    ).frame.equals(
        torchfits.table.read_polars(plain, hdu=2, columns=["i2", "name"]).frame
    )
    del pl


def test_torch_reads_match(pair):
    plain, packed = pair
    _same_torch(
        torchfits.table.read_torch(plain, 2), torchfits.table.read_torch(packed, 2)
    )
    _same_torch(
        torchfits.table.read_torch(plain, 2, start_row=6, num_rows=17),
        torchfits.table.read_torch(packed, 2, start_row=6, num_rows=17),
    )
    _same_torch(
        torchfits.table.read_torch(plain, "CAT", columns=["c8", "c16", "u4"]),
        torchfits.table.read_torch(packed, "CAT", columns=["c8", "c16", "u4"]),
    )
    _same_torch(
        torchfits.table.read_torch(plain, 2, where="i2 > 0"),
        torchfits.table.read_torch(packed, 2, where="i2 > 0"),
    )
    _same_torch(
        torchfits.read(plain, hdu=2, columns=["i4", "vlaq"], start_row=8, num_rows=9),
        torchfits.read(packed, hdu=2, columns=["i4", "vlaq"], start_row=8, num_rows=9),
    )
    _same_torch(torchfits.read(plain, hdu=2), torchfits.read(packed, hdu=2))
    a = list(torchfits.table.scan_torch(plain, 2, batch_size=6, row_slice=(4, 44)))
    b = list(torchfits.table.scan_torch(packed, 2, batch_size=6, row_slice=(4, 44)))
    assert len(a) == len(b)
    for x, y in zip(a, b):
        _same_torch(x, y)


def test_hdulist_describes_the_stored_table(pair):
    plain, packed = pair
    with torchfits.open(packed) as hdul, torchfits.open(plain) as ref:
        hdu = hdul[2]
        assert isinstance(hdu, torchfits.TableHDURef)
        assert hdu.num_rows == N
        assert hdu.columns == ref[2].columns
        assert hdu.header["NAXIS2"] == N
        assert "ZTABLE" not in hdu.header
        assert hdu.header["TFORM1"] == ref[2].header["TFORM1"]
        _same_torch(hdu.read(columns=["i4", "vla"]), ref[2].read(columns=["i4", "vla"]))
        assert "(50R x 19C)" in repr(hdul)
    lazy = torchfits.TableHDURef(source_path=packed, source_hdu=2)
    assert lazy.num_rows == N and "ZTABLE" not in lazy.header


def test_decompress_is_byte_exact(pair, tmp_path):
    plain, packed = pair
    out = str(tmp_path / "out.fits")
    assert ztable.decompress_file(packed, out) == [2]
    with open(plain, "rb") as a, open(out, "rb") as b:
        assert a.read() == b.read()


def test_tile_boundaries_and_partial_decode(tmp_path):
    data = {"a": np.arange(1000, dtype=np.int32), "b": np.arange(1000.0) * 1.5}
    path = str(tmp_path / "t.fits")
    torchfits.table.write(path, data, compress=True, tile_rows=100)
    for a, b in [(0, 1), (99, 101), (199, 200), (950, 1000), (0, 1000), (333, 667)]:
        got = torchfits.table.read(path, 1, columns=["b"], row_slice=(a, b))
        assert got.column("b").to_pylist() == list(np.arange(a, b) * 1.5)
    got = torchfits.table.read(path, 1, rows=[5, 999, 500])
    assert got.column("a").to_pylist() == [5, 999, 500]


def test_empty_table_is_written_plain(tmp_path):
    path = str(tmp_path / "empty.fits")
    torchfits.table.write(path, {"a": np.zeros(0, dtype=np.int32)}, compress=True)
    assert "ZTABLE" not in torchfits.read_header(path, 1)
    assert torchfits.table.read(path, 1).num_rows == 0


def _handmade(path, rows, ncols_forms, codecs, tile, *, znaxis2=None):
    """A ZTABLE written from first principles (independent of the encoder).

    ``rows`` is an (n, width) uint8 array of big-endian row bytes;
    ``ncols_forms`` the per-column (TTYPE, TFORM, width-in-bytes, shuffle width).
    """
    n = rows.shape[0] if znaxis2 is None else znaxis2
    blocks = []
    heap = b""
    ntiles = 0 if n == 0 else (n - 1) // tile + 1
    for t in range(ntiles):
        chunk = rows[t * tile : min(n, (t + 1) * tile)]
        off = 0
        desc = []
        for (name, form, width, sw), codec in zip(ncols_forms, codecs):
            field = np.ascontiguousarray(chunk[:, off : off + width])
            off += width
            if codec == "GZIP_2" and sw:
                elems = field.reshape(-1, sw)
                raw = elems.T.copy().tobytes()
            else:
                raw = field.tobytes()
            blob = gzip.compress(raw, compresslevel=1)
            desc.append((len(blob), len(heap)))
            heap += blob
        blocks.append(desc)
    ncols = len(ncols_forms)

    def card(key, value):
        return f"{key:<8}= {value:>20}".ljust(80)

    def scard(key, value):
        return f"{key:<8}= {repr(value).replace(chr(34), chr(39)):<20}".ljust(80)

    cards = [
        scard("XTENSION", "BINTABLE"),
        card("BITPIX", 8),
        card("NAXIS", 2),
        card("NAXIS1", 16 * ncols),
        card("NAXIS2", ntiles),
        card("PCOUNT", len(heap)),
        card("GCOUNT", 1),
        card("TFIELDS", ncols),
    ]
    for i, (name, form, _w, _s) in enumerate(ncols_forms, start=1):
        cards += [scard(f"TTYPE{i}", name), scard(f"TFORM{i}", "1QB")]
    cards += [
        card("ZTABLE", "T"),
        card("ZTILELEN", tile),
        card("ZNAXIS1", rows.shape[1]),
        card("ZNAXIS2", n),
        card("ZPCOUNT", 0),
    ]
    for i, ((name, form, _w, _s), codec) in enumerate(zip(ncols_forms, codecs), 1):
        cards += [scard(f"ZFORM{i}", form), scard(f"ZCTYP{i}", codec)]
    table = b"".join(
        b"".join(int(v).to_bytes(8, "big") for pair in desc for v in pair)
        for desc in blocks
    )
    data = table + heap
    with open(path, "wb") as f:
        f.write(ztable._PRIMARY)
        f.write(ztable.header_block(cards))
        f.write(data + b"\0" * (-len(data) % 2880))


def _plain_rows(n=40):
    rng = np.random.default_rng(3)
    rec = np.zeros(
        n, dtype=[("a", ">i2"), ("b", ">f8", (2,)), ("c", "S5"), ("d", ">i4")]
    )
    rec["a"] = rng.integers(-500, 500, n)
    rec["b"] = rng.normal(size=(n, 2))
    rec["c"] = [b"s%03d" % i for i in range(n)]
    rec["d"] = rng.integers(-(10**8), 10**8, n)
    forms = [("a", "I", 2, 2), ("b", "2D", 16, 8), ("c", "5A", 5, 0), ("d", "J", 4, 4)]
    return rec, np.frombuffer(rec.tobytes(), np.uint8).reshape(n, rec.itemsize), forms


def test_handmade_ztable_decodes(tmp_path):
    rec, rows, forms = _plain_rows()
    path = str(tmp_path / "hand.fits")
    _handmade(path, rows, forms, ["GZIP_2", "GZIP_2", "GZIP_1", "GZIP_1"], tile=9)
    got = torchfits.table.read(path, 1)
    assert got.column("a").to_pylist() == rec["a"].tolist()
    assert np.array_equal(np.array(got.column("b").to_pylist()), rec["b"])
    assert got.column("c").to_pylist() == [s.decode() for s in rec["c"]]
    assert got.column("d").to_pylist() == rec["d"].tolist()


def test_handmade_empty_ztable(tmp_path):
    _rec, rows, forms = _plain_rows(0)
    path = str(tmp_path / "hand0.fits")
    _handmade(path, rows, forms, ["GZIP_1"] * 4, tile=9)
    got = torchfits.table.read(path, 1)
    assert got.num_rows == 0 and got.column_names == ["a", "b", "c", "d"]
    assert torchfits.table.read_torch(path, 1)["a"].shape[0] == 0
    with torchfits.open(path) as hdul:
        assert hdul[1].num_rows == 0


def test_codec_choices(tmp_path):
    data = {
        "i": np.arange(100, dtype=np.int32),
        "f": np.linspace(0, 1, 100),
        "s": np.array(["ab"] * 100),
        "c": np.ones(100, dtype=np.complex64),
    }
    path = str(tmp_path / "c.fits")

    def codecs():
        h = torchfits.read_header(path, 1, decompress=False)
        return [h[f"ZCTYP{i}"] for i in range(1, 5)]

    torchfits.table.write(path, data, compress="GZIP_2", overwrite=True)
    assert codecs() == ["GZIP_2", "GZIP_2", "GZIP_1", "GZIP_1"]
    torchfits.table.write(path, data, compress="RICE_1", overwrite=True)
    assert codecs() == ["RICE_1", "GZIP_2", "GZIP_1", "GZIP_1"]
    torchfits.table.write(path, data, compress={"i": "GZIP_1"}, overwrite=True)
    assert codecs() == ["GZIP_1", "GZIP_2", "GZIP_1", "GZIP_1"]
    for c in ("GZIP_1", "GZIP_2", "RICE_1"):
        torchfits.table.write(path, data, compress=c, tile_rows=13, overwrite=True)
        _same_torch(torchfits.table.read_torch(path, 1), _plain_torch(data, tmp_path))
    with pytest.raises(ValueError, match="RICE_1 cannot compress column 'f'"):
        torchfits.table.write(path, data, compress={"f": "RICE_1"}, overwrite=True)
    with pytest.raises(KeyError):
        torchfits.table.write(path, data, compress={"nope": "GZIP_1"}, overwrite=True)
    with pytest.raises(ValueError, match="unsupported table compression"):
        torchfits.table.write(path, data, compress="HCOMPRESS_1", overwrite=True)
    with pytest.raises(ValueError, match="tile_rows"):
        torchfits.table.write(path, data, compress=True, tile_rows=0, overwrite=True)
    with pytest.raises(ValueError, match="tile_rows= applies only"):
        torchfits.table.write(path, data, tile_rows=10, overwrite=True)
    with pytest.raises(FileExistsError):
        torchfits.table.write(path, data, compress=True)


def _plain_torch(data, tmp_path):
    path = str(tmp_path / "plain_ref.fits")
    torchfits.table.write(path, data, overwrite=True)
    return torchfits.table.read_torch(path, 1)


def test_streaming_writer_compresses(tmp_path):
    pa = pytest.importorskip("pyarrow")
    path = str(tmp_path / "s.fits")
    with torchfits.table.writer(path, compress=True, tile_rows=4, extname="S") as w:
        for start in range(0, 30, 7):
            w.write(pa.table({"x": np.arange(start, start + 7, dtype=np.int32)}))
        assert w.num_rows == 35
    assert torchfits.read_header(path, 1, decompress=False)["ZTABLE"] is True
    assert torchfits.table.read(path, "S").column("x").to_pylist() == list(range(35))
    # The documented TableWriter attributes, compressed or not, on one
    # public type that both writers share.
    assert isinstance(w, torchfits.table.TableWriter)
    with torchfits.table.writer(str(tmp_path / "plain.fits")) as plain:
        plain.write({"x": np.arange(2)})
    assert isinstance(plain, torchfits.table.TableWriter)
    assert plain.closed and plain.num_rows == 2
    assert (w.path, w.num_rows, w.hdu, w.closed) == (path, 35, 1, True)
    assert torchfits.read_header(path, w.hdu, decompress=False)["ZTABLE"] is True
    leftovers = [f for f in os.listdir(tmp_path) if f.startswith(".torchfits")]
    assert leftovers == []
    w = torchfits.table.writer(str(tmp_path / "a.fits"), compress=True)
    w.write({"x": np.arange(3)})
    w.abort()
    assert not os.path.exists(tmp_path / "a.fits")
    assert [f for f in os.listdir(tmp_path) if f.startswith(".torchfits")] == []


def test_stream_input_compresses(tmp_path):
    pa = pytest.importorskip("pyarrow")
    path = str(tmp_path / "st.fits")
    batches = (pa.record_batch({"v": np.arange(i, i + 5.0)}) for i in range(0, 20, 5))
    torchfits.table.write(path, batches, compress="GZIP_1")
    assert torchfits.read_header(path, 1, decompress=False)["ZCTYP1"] == "GZIP_1"
    assert torchfits.table.read(path, 1).column("v").to_pylist() == list(
        np.arange(20.0)
    )


def test_mutation_is_refused(pair, tmp_path):
    _plain, packed = pair
    copy = str(tmp_path / "copy.fits")
    shutil.copy(packed, copy)
    with pytest.raises(ValueError, match="tile-compressed table"):
        torchfits.table.append_rows(copy, {"i4": np.array([1], np.int32)}, hdu=2)
    with pytest.raises(ValueError, match="tile-compressed table"):
        torchfits.table.delete_rows(copy, (0, 1), hdu="CAT")


def test_bit_vla_cannot_be_compressed(tmp_path):
    # fits_compress_table would silently drop the bits of a 'PX' column.
    def card(key, value):
        return f"{key:<8}= {value:>20}".ljust(80)

    cards = [
        card("XTENSION", "'BINTABLE'"),
        card("BITPIX", 8),
        card("NAXIS", 2),
        card("NAXIS1", 8),
        card("NAXIS2", 1),
        card("PCOUNT", 1),
        card("GCOUNT", 1),
        card("TFIELDS", 1),
        card("TFORM1", "'1PX(2)'"),
    ]
    data = (2).to_bytes(4, "big") + (0).to_bytes(4, "big") + b"\x80"
    plain = str(tmp_path / "px.fits")
    with open(plain, "wb") as f:
        f.write(ztable._PRIMARY + ztable.header_block(cards))
        f.write(data + b"\0" * (-len(data) % 2880))
    with pytest.raises(ValueError, match="bit columns"):
        ztable.compress_file(plain, str(tmp_path / "pxz.fits"))


# --- interop with fpack / funpack (CFITSIO) ---------------------------------


def _tool(name):
    found = shutil.which(name)
    if found:
        return found
    for root in (
        os.environ.get("TORCHFITS_FPACK_DIR", ""),
        os.path.expanduser("~/../torchfits-harness/.pixi/envs/default/bin"),
        "/home/user/torchfits-harness/.pixi/envs/default/bin",
    ):
        candidate = os.path.join(root, name) if root else ""
        if candidate and os.access(candidate, os.X_OK):
            return candidate
    return None


@pytest.mark.parametrize("codec", [True, "GZIP_1", "RICE_1"])
def test_funpack_expands_our_output_byte_exactly(tmp_path, codec):
    funpack = _tool("funpack")
    if funpack is None:
        pytest.skip("funpack not available")
    data, schema = _kitchen_sink(300, seed=4)
    plain = str(tmp_path / "plain.fits")
    torchfits.table.write(plain, data, schema=schema)
    packed = str(tmp_path / "packed.fits")
    torchfits.table.write(packed, data, schema=schema, compress=codec, tile_rows=64)
    out = str(tmp_path / "unpacked.fits")
    subprocess.run([funpack, "-O", out, packed], check=True, capture_output=True)
    # funpack stamps fresh CHECKSUM/DATASUM cards; the table bytes must agree.
    a = torchfits._table.ztable._walk(plain)
    b = torchfits._table.ztable._walk(out)
    with open(plain, "rb") as fa, open(out, "rb") as fb:
        ra, rb = fa.read(), fb.read()
    assert ra[a[1][1] : a[1][2]] == rb[b[1][1] : b[1][2]]
    strip = {"CHECKSUM", "DATASUM"}
    cards_a = [c for c in ztable._cards(a[1][3]) if c[:8].strip() not in strip]
    cards_b = [c for c in ztable._cards(b[1][3]) if c[:8].strip() not in strip]
    assert cards_a == cards_b


def test_fpack_output_reads_identically(tmp_path):
    fpack = _tool("fpack")
    if fpack is None:
        pytest.skip("fpack not available")
    data, schema = _kitchen_sink(2000, seed=5)
    plain = str(tmp_path / "plain.fits")
    torchfits.table.write(plain, data, schema=schema)
    packed = str(tmp_path / "plain.fits.fz")
    subprocess.run([fpack, "-table", plain], check=True, capture_output=True)
    header = torchfits.read_header(packed, 1, decompress=False)
    assert header["ZTABLE"] is True
    assert torchfits.table.read(packed, 1, columns=ARROW_COLS).equals(
        torchfits.table.read(plain, 1, columns=ARROW_COLS)
    )
    _same_torch(
        torchfits.table.read_torch(plain, 1), torchfits.table.read_torch(packed, 1)
    )
    # CFITSIO writes complex columns as unshuffled GZIP_2 (which funpack then
    # refuses to expand); torchfits reads them anyway.
    assert header[f"ZCTYP{ARROW_COLS.index('nul') + 2}"] == "GZIP_2"


def _fpack_theap_layout(tmp_path, truncate=0):
    """A compressed table laid out as fpack writes one whose source had a
    THEAP card: THEAP kept (the uncompressed table's size), the heap at
    THEAP, and PCOUNT counting the heap alone, not the gap."""
    rng = np.random.default_rng(11)
    data = {
        "k": np.arange(400, dtype=np.int32),
        "v": [rng.normal(size=i % 5) for i in range(400)],
    }
    plain = str(tmp_path / "theap_plain.fits")
    torchfits.table.write(plain, data)
    packed = str(tmp_path / "theap_packed.fits")
    ztable.compress_file(plain, packed, tile_rows=50)
    hstart, dstart, _end, raw = ztable._walk(packed)[1]
    cards = ztable._cards(raw)
    theap = ztable._int_value(cards, "ZNAXIS1") * ztable._int_value(cards, "ZNAXIS2")
    table = ztable._int_value(cards, "NAXIS1") * ztable._int_value(cards, "NAXIS2")
    heap = ztable._int_value(cards, "PCOUNT")
    assert theap > table
    with open(packed, "rb") as f:
        blob = f.read()
    body = blob[dstart : dstart + table] + bytes(theap - table)
    body += blob[dstart + table : dstart + table + heap]
    body = body[: len(body) - truncate]
    out = str(tmp_path / "theap_fpack.fits")
    with open(out, "wb") as f:
        f.write(blob[:hstart])
        f.write(ztable.header_block([*cards, ztable._int_card("THEAP", theap)]))
        f.write(body + bytes(-len(body) % 2880))
    return plain, out


def test_a_keyword_that_begins_like_theap_is_not_compressed(tmp_path):
    # CFITSIO takes all of them for THEAP, and so do the readers here. A
    # compressed table with one could be read, but not expanded again.
    plain, packed = str(tmp_path / "plain.fits"), str(tmp_path / "packed.fits")
    torchfits.table.write(plain, {"k": np.arange(100, dtype=np.int32)})
    raw = Path(plain).read_bytes()
    at = raw.rindex(b"END" + b" " * 77)
    end = (at // 2880 + 1) * 2880

    def with_card(card):
        return raw[:at] + card.ljust(80) + raw[at : end - 80] + raw[end:]

    for card in (b"THEAPS  =                    5", b"THEAPS"):
        Path(plain).write_bytes(with_card(card))
        with pytest.raises(ValueError, match="THEAP"):
            ztable.compress_file(plain, packed)
    Path(plain).write_bytes(with_card(b"THEAPS  =                  400"))
    ztable.compress_file(plain, packed)
    ztable.decompress_file(packed, plain)
    assert torchfits.table.read(plain, 1)["k"].to_pylist() == list(range(100))


def test_row_window_reads_only_its_tiles_variable_length_arrays(tmp_path):
    # A read of some tiles with a VLA column reads the heap ranges of their
    # arrays, not the whole heap: a file cut short in the last tile's bytes
    # still serves the first tiles (the whole-heap read refused it).
    data = {"k": np.arange(400, dtype=np.int32)}
    data["v"] = [np.arange(i % 7, dtype=np.float64) * i for i in range(400)]
    packed = str(tmp_path / "vla.fits")
    torchfits.table.write(packed, data, compress=True, tile_rows=50)
    _hstart, dstart, _end, raw = ztable._walk(packed)[1]
    cards = ztable._cards(raw)
    used = dstart + ztable._int_value(cards, "NAXIS1") * ztable._int_value(
        cards, "NAXIS2"
    )
    used += ztable._int_value(cards, "PCOUNT")
    cut = str(tmp_path / "cut.fits")
    with open(packed, "rb") as f:
        blob = f.read()
    with open(cut, "wb") as f:
        f.write(blob[: used - 8])
    got = torchfits.table.read_torch(cut, 1, start_row=1, num_rows=60)
    want = torchfits.table.read_torch(packed, 1, start_row=1, num_rows=60)
    _same_torch(got, want)
    with pytest.raises(ValueError):
        torchfits.table.read_torch(cut, 1)


def test_theap_at_the_compressed_rows_end_reads(tmp_path):
    # THEAP equal to the compressed NAXIS1 * NAXIS2 (no gap, standard) was
    # compared with the uncompressed rows and refused as invalid ZNAXISn.
    rng = np.random.default_rng(5)
    data = {
        "a": rng.integers(-100, 100, (85, 40)).astype(np.int32),
        "v": [np.arange(i % 9, dtype=np.int32) for i in range(85)],
    }
    plain = str(tmp_path / "plain.fits")
    torchfits.table.write(plain, data)
    packed = str(tmp_path / "packed.fits")
    torchfits.table.write(packed, data, compress="GZIP_1", tile_rows=40)
    hstart, dstart, _end, raw = ztable._walk(packed)[1]
    cards = ztable._cards(raw)
    theap = ztable._int_value(cards, "NAXIS1") * ztable._int_value(cards, "NAXIS2")
    block = ztable.header_block([*cards, ztable._int_card("THEAP", theap)])
    assert len(block) == dstart - hstart
    blob = bytearray(open(packed, "rb").read())
    blob[hstart:dstart] = block
    out = str(tmp_path / "theap.fits")
    with open(out, "wb") as f:
        f.write(blob)
    _same_torch(
        torchfits.table.read_torch(plain, 1), torchfits.table.read_torch(out, 1)
    )


def test_a_cut_heap_serves_a_tile_that_is_most_of_it(tmp_path):
    # 85 rows of 4000 random bytes (ZTILELEN 80): the first tile's block is
    # 94% of the heap, so the read took the whole heap at once and refused
    # a file cut 40 bytes before the heap end ("heap extends past the end
    # of the file"), although that block is in the file and inflates.
    rows = np.random.default_rng(7).integers(0, 256, (85, 4000)).astype(np.uint8)
    packed = str(tmp_path / "rand.fits")
    torchfits.table.write(packed, {"a": rows}, compress="GZIP_1", tile_rows=80)
    _hstart, dstart, _end, raw = ztable._walk(packed)[1]
    cards = ztable._cards(raw)
    end = dstart + ztable._int_value(cards, "NAXIS1") * ztable._int_value(
        cards, "NAXIS2"
    )
    end += ztable._int_value(cards, "PCOUNT")
    cut = str(tmp_path / "cut.fits")
    with open(packed, "rb") as f:
        blob = f.read(end - 40)
    with open(cut, "wb") as f:
        f.write(blob)
    got = torchfits.table.read_torch(cut, 1, start_row=1, num_rows=80)["a"]
    assert np.array_equal(got.numpy(), rows[:80])
    with pytest.raises(ValueError):
        torchfits.table.read_torch(cut, 1)


def test_fpack_theap_gap_layout_reads(tmp_path):
    # Not counting the gap in PCOUNT is not standard, but it is what CFITSIO
    # writes and funpack reads; the heap is bounded by the file instead.
    plain, packed = _fpack_theap_layout(tmp_path)
    _same_torch(
        torchfits.table.read_torch(plain, 1), torchfits.table.read_torch(packed, 1)
    )


def test_fpack_theap_gap_past_the_file_end_names_the_cause(tmp_path):
    _plain, packed = _fpack_theap_layout(tmp_path, truncate=3000)
    with pytest.raises(ValueError, match="THEAP gap that PCOUNT does not count"):
        torchfits.table.read_torch(packed, 1)


def test_fpack_output_of_a_table_with_theap_reads(tmp_path):
    fpack = _tool("fpack")
    if fpack is None:
        pytest.skip("fpack not available")
    data, schema = _kitchen_sink(2000, seed=9)
    plain = str(tmp_path / "plain.fits")
    torchfits.table.write(plain, data, schema=schema)
    nbytes = (
        torchfits.read_header(plain, 1)["NAXIS1"]
        * torchfits.read_header(plain, 1)["NAXIS2"]
    )
    hstart, dstart, end, raw = ztable._walk(plain)[1]
    with open(plain, "rb") as f:
        blob = f.read()
    head = ztable.header_block([*ztable._cards(raw), ztable._int_card("THEAP", nbytes)])
    with open(plain, "wb") as f:
        f.write(blob[:hstart] + head + blob[dstart:end])
    packed = str(tmp_path / "plain.fits.fz")
    subprocess.run([fpack, "-table", plain], check=True, capture_output=True)
    assert torchfits.read_header(packed, 1, decompress=False)["THEAP"] == nbytes
    _same_torch(
        torchfits.table.read_torch(plain, 1), torchfits.table.read_torch(packed, 1)
    )


# --- corrupt input -----------------------------------------------------------

_FUZZ_SCRIPT = textwrap.dedent(
    """
    import random, sys
    import torchfits
    src, out, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    blob = bytearray(open(src, "rb").read())
    rng = random.Random(seed)
    start = int(sys.argv[4])
    outcomes = []
    for trial in range(40):
        data = bytearray(blob)
        for _ in range(rng.randint(1, 8)):
            pos = rng.randrange(start, len(data))
            data[pos] = rng.randrange(256)
        if trial % 5 == 0:  # header damage: geometry and codec cards
            text = data[:start].decode("ascii", "replace")
            for key, bad in (("ZNAXIS2", "99999999"), ("ZTILELEN", "0"),
                             ("ZCTYP1", "'BOGUS'"), ("ZNAXIS1", "3")):
                if rng.random() < 0.3:
                    text = text.replace(key, key)  # keep layout
                    i = text.find(key + " ")
                    if i >= 0:
                        card = (key.ljust(8) + "= " + bad.rjust(20)).ljust(80)
                        text = text[:i] + card + text[i + 80:]
            data[:start] = text.encode("ascii")
        open(out, "wb").write(data)
        try:
            torchfits.table.read(out, 1)
            torchfits.table.read(out, 1, row_slice=(3, 9))
            torchfits.table.read_torch(out, 1)
            outcomes.append("ok")
        except (ValueError, RuntimeError, OSError, KeyError, IndexError) as exc:
            outcomes.append(type(exc).__name__)
    print(",".join(outcomes))
    """
)


def test_corrupt_compressed_tables_raise_typed_errors(tmp_path):
    rng = np.random.default_rng(7)
    data = {
        "i": rng.integers(0, 1000, 200).astype(np.int32),
        "f": rng.normal(size=200),
        "s": np.array(["xyz"] * 200),
        "v": [rng.normal(size=i % 6) for i in range(200)],
        "h": rng.integers(0, 100, 200).astype(np.int16),
    }
    src = str(tmp_path / "src.fits")
    torchfits.table.write(src, data, compress={"h": "RICE_1"}, tile_rows=30)
    start = ztable._walk(src)[1][0]  # damage the compressed HDU only
    script = tmp_path / "fuzz.py"
    script.write_text(_FUZZ_SCRIPT)
    for seed in range(3):
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                src,
                str(tmp_path / "bad.fits"),
                str(seed),
                str(start),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert proc.returncode == 0, proc.stderr[-2000:]
        outcomes = proc.stdout.strip().split(",")
        assert len(outcomes) == 40
        assert any(o != "ok" for o in outcomes)


def _lying_header(tmp_path, nbytes, pcount):
    """A tiny compressed table whose header claims one ``nbytes``-byte row."""
    src = str(tmp_path / "small.fits")
    torchfits.table.write(
        src, {"b": np.zeros(10, np.uint8)}, compress="GZIP_1", tile_rows=10
    )
    raw = bytearray(open(src, "rb").read())
    hstart, dstart = ztable._walk(src)[1][:2]
    cards = ztable._cards(raw[hstart:dstart])
    values = {
        "ZNAXIS1": str(nbytes),
        "ZNAXIS2": "1",
        "ZTILELEN": "1",
        "ZFORM1": f"'{nbytes}B'",
        "PCOUNT": str(pcount),
    }
    cards = [
        ztable._card(ztable._key(c), values[ztable._key(c)])
        if ztable._key(c) in values
        else c
        for c in cards
    ]
    block = ztable.header_block(cards)
    assert len(block) == dstart - hstart
    raw[hstart:dstart] = block
    bad = str(tmp_path / "lying.fits")
    with open(bad, "wb") as f:
        f.write(raw)
    return bad


def test_header_sizes_the_file_cannot_hold_are_refused(tmp_path):
    # A heap (PCOUNT) larger than the file must not vouch for a 1 GB row.
    bad = _lying_header(tmp_path, 10**9, 10**9)
    with pytest.raises(ValueError, match="cannot come from"):
        torchfits.table.read_torch(bad, 1)


def test_a_cut_file_serves_the_tiles_it_holds(tmp_path):
    # 49152 rows of 2048 zeros (ZTILELEN 1024) cut to 17280 bytes, inside
    # the second tile: the whole table's 100663296 bytes "cannot come from"
    # 17280 bytes, but the first tile's 9180-byte block is in the file and
    # inflates to its 2097152 bytes.
    packed = str(tmp_path / "zeros.fits")
    torchfits.table.write(
        packed,
        {"z": np.zeros((49152, 2048), np.uint8)},
        compress="GZIP_1",
        tile_rows=1024,
    )
    cut = str(tmp_path / "cut.fits")
    with open(packed, "rb") as f:
        blob = f.read(17280)
    with open(cut, "wb") as f:
        f.write(blob)
    got = torchfits.table.read_torch(cut, 1, start_row=1, num_rows=1024)["z"]
    assert got.shape == (1024, 2048) and int(got.sum()) == 0
    with pytest.raises(ValueError, match="cannot come from 17280"):
        torchfits.table.read_torch(cut, 1)


def test_p_descriptors_past_2_gib_are_unsigned(tmp_path):
    # A 'P' heap between 2 and 4 GiB is valid (CFITSIO writes the 32-bit
    # descriptors unsigned and the table readers read them so); the codec
    # read them signed and refused the table as "negative array descriptor".
    off = 3 << 30
    be = lambda v, dt: np.array(v, dtype=dt).tobytes()  # noqa: E731
    rows = b"".join(
        be([5, off if i % 2 else 0], ">u4") + be(i, ">i4") for i in range(4)
    )
    cards = [
        ztable._str_card("XTENSION", "BINTABLE"),
        ztable._int_card("BITPIX", 8),
        ztable._int_card("NAXIS", 2),
        ztable._int_card("NAXIS1", 12),
        ztable._int_card("NAXIS2", 4),
        ztable._int_card("PCOUNT", off + 5),
        ztable._int_card("GCOUNT", 1),
        ztable._int_card("TFIELDS", 2),
        ztable._str_card("TTYPE1", "v"),
        ztable._str_card("TFORM1", "1PB(5)"),
        ztable._str_card("TTYPE2", "k"),
        ztable._str_card("TFORM2", "J"),
    ]
    plain = str(tmp_path / "bigheap.fits")
    with open(plain, "wb") as f:  # sparse: only the arrays are written
        f.write(ztable._PRIMARY + ztable.header_block(cards))
        start = f.tell()
        f.write(rows + b"hello")
        f.seek(start + len(rows) + off)
        f.write(b"world")
        end = start + len(rows) + off + 5
        f.truncate(end + (-end % 2880))
    if os.stat(plain).st_blocks * 512 > (1 << 30):
        pytest.skip("no sparse files on this filesystem")
    packed = str(tmp_path / "bigheap_z.fits")
    ztable.compress_file(plain, packed)
    got = torchfits.table.read_torch(packed, 1)["v"]
    assert [bytes(t.tolist()) for t in got] == [b"hello", b"world"] * 2


def test_table_info_names_a_missing_zform(pair, tmp_path):
    _plain, packed = pair
    raw = bytearray(open(packed, "rb").read())
    hstart, dstart = ztable._walk(packed)[2][:2]
    head = raw[hstart:dstart]
    at = next(i for i in range(0, len(head), 80) if head[i : i + 8] == b"ZFORM2  ")
    head[at : at + 8] = b"XFORM2  "
    raw[hstart:dstart] = head
    bad = str(tmp_path / "nozform.fits")
    with open(bad, "wb") as f:
        f.write(raw)
    name = torchfits.read_table_info(packed, 2)["colnames"][1]
    with pytest.raises(ValueError, match=f"no ZFORM2 card .*{name}"):
        torchfits.read_table_info(bad, 2)


def test_gzip_wrapped_compressed_table_still_reads(pair, tmp_path):
    # The size cap allows for the wrapper's own ratio: a .gz file is smaller
    # than the FITS bytes CFITSIO expands it to.
    plain, packed = pair
    wrapped = str(tmp_path / "packed.fits.gz")
    with open(packed, "rb") as src, gzip.open(wrapped, "wb") as dst:
        dst.write(src.read())
    _same_torch(
        torchfits.table.read_torch(plain, 2), torchfits.table.read_torch(wrapped, 2)
    )


def test_block_expanding_past_any_codec_ratio_is_refused(tmp_path):
    # Plausible for the file size, but a ~30-byte gzip block cannot expand
    # to 20 MB: refused before the tile buffers are allocated.
    bad = _lying_header(tmp_path, 20_000_000, 5000)
    with pytest.raises(ValueError, match="more bytes than its compressed size"):
        torchfits.table.read_torch(bad, 1)


# --- CLI -----------------------------------------------------------------------


def _cli(*argv):
    from torchfits.cli.main import main

    return main([str(a) for a in argv])


@pytest.fixture()
def mixed(tmp_path):
    """Image primary, a table, an int16 image."""
    rng = np.random.default_rng(2)
    table_path = str(tmp_path / "tab.fits")
    torchfits.table.write(
        table_path,
        {
            "a": np.arange(3000, dtype=np.int32),
            "b": rng.normal(size=3000),
            "s": np.array([f"q{i}" for i in range(3000)]),
            "v": [np.arange(i % 4, dtype=np.int16) for i in range(3000)],
        },
        extname="T",
    )
    with torchfits.open(table_path) as hdul:
        table = hdul[1].materialize()
    path = str(tmp_path / "mix.fits")
    torchfits.write(
        path,
        torchfits.HDUList(
            [
                torchfits.TensorHDU(data=torch.arange(64 * 64.0).reshape(64, 64)),
                table,
                torchfits.TensorHDU(data=torch.ones(32, 32, dtype=torch.int16)),
            ]
        ),
        overwrite=True,
    )
    return path


def test_cli_compress_table_only_round_trips_byte_exactly(mixed, tmp_path, capsys):
    packed = tmp_path / "packed.fits"
    assert _cli("compress", "--table-only", "--table-rows", "500", mixed, packed) == 0
    assert torchfits.read_header(str(packed), 1, decompress=False)["ZTABLE"] is True
    assert torchfits.read_header(str(packed), 1, decompress=False)["ZTILELEN"] == 500
    assert "ZIMAGE" not in torchfits.read_header(str(packed), 2, decompress=False)
    capsys.readouterr()
    assert _cli("info", "--json", packed) == 0
    assert '"nrows": 3000' in capsys.readouterr().out
    assert _cli("header", "-e", "1", packed) == 0
    shown = capsys.readouterr().out
    assert "ZTABLE  =" not in shown and ["NAXIS2", "=", "3000"] in [
        line.split()[:3] for line in shown.splitlines()
    ]
    for option in ("-c", "--compressed"):
        assert _cli("header", "-e", "1", option, packed) == 0
        assert "ZTABLE  =" in capsys.readouterr().out
    out = tmp_path / "out.fits"
    assert _cli("decompress", packed, out) == 0
    with open(mixed, "rb") as a, open(out, "rb") as b:
        assert a.read() == b.read()
    gz = tmp_path / "packed.fits.gz"
    with open(packed, "rb") as src, gzip.open(gz, "wb") as dst:
        dst.write(src.read())
    out_gz = tmp_path / "out_gz.fits"
    assert _cli("decompress", gz, out_gz) == 0
    with open(mixed, "rb") as a, open(out_gz, "rb") as b:
        assert a.read() == b.read()


def test_cli_compress_table_with_images(mixed, tmp_path):
    packed = tmp_path / "both.fits"
    assert _cli("compress", "--table", mixed, packed) == 0
    assert torchfits.read_header(str(packed), 1, decompress=False).get("ZIMAGE") is True
    assert torchfits.read_header(str(packed), 2, decompress=False)["ZTABLE"] is True
    assert torchfits.read_header(str(packed), 3, decompress=False).get("ZIMAGE") is True
    out = tmp_path / "back.fits"
    assert _cli("decompress", packed, out) == 0
    assert _cli("diff", mixed, out) == 0
    # Without --table, an already compressed table stays compressed.
    again = tmp_path / "again.fits"
    assert _cli("compress", packed, again) == 0
    assert torchfits.read_header(str(again), 2, decompress=False)["ZTABLE"] is True
    assert torchfits.table.read(str(again), "T").equals(
        torchfits.table.read(mixed, "T")
    )
    with pytest.raises(SystemExit):
        _cli("compress", "--table", "--table-only", mixed, tmp_path / "x.fits")


def test_cli_table_and_convert_read_compressed(mixed, tmp_path, capsys):
    packed = tmp_path / "packed.fits"
    assert _cli("compress", "--table-only", "--table-rows", "64", mixed, packed) == 0
    for args in (("-c", "a,s", "-w", "a > 2500"), ("-c", "v,b"), ()):
        a, b = tmp_path / "a.fits", tmp_path / "b.fits"
        assert _cli("convert", "-e", "1", *args, mixed, a) == 0
        assert _cli("convert", "-e", "1", *args, packed, b) == 0
        with open(a, "rb") as fa, open(b, "rb") as fb:
            assert fa.read() == fb.read(), args
    pq = tmp_path / "p.parquet"
    assert _cli("convert", "-e", "1", "-c", "a,b", packed, pq) == 0
    pa_parquet = pytest.importorskip("pyarrow.parquet")
    assert pa_parquet.read_table(pq).equals(
        torchfits.table.read(mixed, 1, columns=["a", "b"])
    )
    capsys.readouterr()
    assert _cli("table", "-n", "2", packed) == 0
    assert "nrows=3000" in capsys.readouterr().out


# --- remote (partial HTTP reads) ---------------------------------------------


def test_remote_compressed_table_reads_match(tmp_path, monkeypatch):
    import _range_http_server as range_server
    from torchfits import http_util
    from torchfits._io_engine import range_fetch

    monkeypatch.setattr(http_util, "_resolve_public_addrs", lambda url: ("127.0.0.1",))
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE", str(tmp_path / "rcache"))
    monkeypatch.delenv("TORCHFITS_HTTP_PARTIAL", raising=False)
    www = tmp_path / "www"
    www.mkdir()
    data = {
        "a": np.arange(4000, dtype=np.int32),
        "f": np.linspace(0, 1, 4000),
        "v": [np.arange(i % 5, dtype=np.float32) for i in range(4000)],
    }
    plain = str(tmp_path / "plain.fits")
    torchfits.table.write(plain, data, extname="CAT")
    torchfits.table.write(
        str(www / "z.fits"), data, extname="CAT", compress=True, tile_rows=300
    )
    (tmp_path / "srv").mkdir()
    proc, port, _log = range_server.start(www, tmp_path / "srv")
    range_fetch.close_connection_pools()
    try:
        url = f"http://127.0.0.1:{port}/z.fits"
        assert torchfits.table.read(url, "CAT", row_slice=(250, 1250)).equals(
            torchfits.table.read(plain, "CAT", row_slice=(250, 1250))
        )
        got = list(torchfits.table.scan(url, 1, columns=["a", "v"], batch_size=700))
        want = list(torchfits.table.scan(plain, 1, columns=["a", "v"], batch_size=700))
        assert len(got) == len(want) and all(x.equals(y) for x, y in zip(got, want))
        _same_torch(
            torchfits.table.read_torch(url, 1, start_row=10, num_rows=900),
            torchfits.table.read_torch(plain, 1, start_row=10, num_rows=900),
        )
        assert torchfits.read_nrows(url, 1) == 4000
    finally:
        range_fetch.close_connection_pools()
        proc.kill()
        proc.wait()


def test_metadata_helpers_report_the_stored_table(pair):
    plain, packed = pair
    assert torchfits.read_nrows(packed, 2) == N == torchfits.read_nrows(plain, 2)
    assert torchfits.read_table_info(packed, "CAT") == torchfits.read_table_info(
        plain, "CAT"
    )
    assert torchfits.read_colnames(packed, 2) == torchfits.read_colnames(plain, 2)


def test_datasets_serve_compressed_tables(pair):
    from torchfits.data import FitsTableDataset, FitsTableIterableDataset

    plain, packed = pair
    cols = ["i4", "f8", "vec"]
    for lazy in (False, True):
        a = FitsTableDataset(plain, hdu=2, columns=cols, lazy=lazy, return_label=False)
        b = FitsTableDataset(packed, hdu=2, columns=cols, lazy=lazy, return_label=False)
        assert len(a) == len(b) == N
        for i in (0, 7, 33, N - 1):
            _same_torch(a[i], b[i])
    a = list(FitsTableIterableDataset(plain, hdu=2, columns=cols, batch_size=8))
    b = list(FitsTableIterableDataset(packed, hdu=2, columns=cols, batch_size=8))
    assert len(a) == len(b)
    for x, y in zip(a, b):
        _same_torch(x, y)


def test_rewritten_file_is_not_read_stale(tmp_path):
    path = str(tmp_path / "re.fits")
    for value in (1, 2, 3):  # same size, rewritten within one timestamp tick
        torchfits.table.write(
            path,
            {"a": np.full(500, value, dtype=np.int32)},
            compress=True,
            overwrite=True,
        )
        assert torchfits.table.read(path, 1).column("a").to_pylist() == [value] * 500
        assert torchfits.table.read_torch(path, 1)["a"][0].item() == value


_WORKER_SCRIPT = textwrap.dedent(
    """
    import sys
    import numpy as np
    import torch
    import torchfits
    from torchfits.data import FitsTableIterableDataset

    # The platform's default start method: fork on Linux, spawn on macOS
    # (where forking a process that already runs torch's threads can hang).
    if __name__ == "__main__":
        path = sys.argv[1]
        ds = FitsTableIterableDataset(path, hdu=1, columns=["a"], batch_size=100)
        loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=2)
        total = sum(int(batch["a"].sum()) for batch in loader)
        assert total == int(np.arange(1000).sum()), total
        print("ok")
    """
)


def test_worker_processes_read_and_leave_no_files(tmp_path):
    path = str(tmp_path / "w.fits")
    torchfits.table.write(
        path, {"a": np.arange(1000, dtype=np.int64)}, compress=True, tile_rows=128
    )
    script = tmp_path / "workers.py"
    script.write_text(_WORKER_SCRIPT)
    # Worker resource sharing uses Unix sockets under TMPDIR. A nested
    # pytest path can overrun sun_path on Linux and macOS.
    parent = "/tmp" if os.name == "posix" else tmp_path
    with tempfile.TemporaryDirectory(prefix="tf-ztable-", dir=parent) as tmp:
        proc = subprocess.run(
            [sys.executable, str(script), path],
            capture_output=True,
            text=True,
            timeout=300,
            env={**os.environ, "TMPDIR": tmp},
        )
        assert proc.returncode == 0, proc.stderr[-2000:]
        assert proc.stdout.strip().endswith("ok")
        assert list(Path(tmp).glob("torchfits*")) == []


def test_streaming_writer_compress_keeps_quantize_and_refuses_append(tmp_path):
    """compress= must not silently drop the stream writer's other options."""
    import numpy as np
    import pytest

    import torchfits

    path = tmp_path / "q.fits"
    rng = np.random.default_rng(0)
    vals = rng.normal(size=4000).astype(np.float32)
    with torchfits.table.writer(
        str(path), compress=True, quantize={"f": "robust"}
    ) as w:
        w.write({"f": vals[:2000]})
        w.write({"f": vals[2000:]})
    plain = tmp_path / "plain.fits"
    with torchfits.table.writer(str(plain), quantize={"f": "robust"}) as w:
        w.write({"f": vals[:2000]})
        w.write({"f": vals[2000:]})
    got = torchfits.table.read(str(path)).column("f").to_numpy()
    want = torchfits.table.read(str(plain)).column("f").to_numpy()
    np.testing.assert_array_equal(got, want)

    with pytest.raises(ValueError, match="append= cannot be combined"):
        torchfits.table.writer(str(tmp_path / "a.fits"), compress=True, append=True)
