"""``cache_layout=`` on the table datasets (decoded cache entries for tables).

``"blocks"`` stores each fixed-width column of a table HDU as a page-aligned
array in the blocks entry; the datasets map the columns they need instead of
reading the file. Rows must be exactly those of a plain read -- eager, lazy
and streaming, with ``columns=``, ``where=`` and ``row_slice=`` -- and a read
needing a column the entry does not hold falls back to the file.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits import _decoded
from torchfits.data import FitsTableDataset, FitsTableIterableDataset


@pytest.fixture
def table(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    rng = np.random.default_rng(1)
    n = 500
    path = tmp_path / "cat.fits"
    torchfits.table.write(
        str(path),
        {
            "ID": np.arange(n, dtype=np.int64),
            "MAG": rng.uniform(15, 25, n).astype(np.float32),
            "VEC": rng.normal(size=(n, 3)),
            "FLAG": rng.integers(0, 2, n).astype(bool),
            "NAME": np.array([f"s{i}".encode() for i in range(n)]),
        },
        compress=True,  # tile-compressed: the decoded layout saves the decode
    )
    return str(path)


def _same(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    return a == b


CASES = [
    {},
    {"columns": ["ID", "VEC"]},
    {"where": "MAG < 18"},
    {"columns": ["ID"], "where": "MAG < 18", "row_slice": (100, 400)},
    {"where": "NAME == 's7' OR ID > 490"},
]


@pytest.mark.parametrize("layout", ["blocks", "fits"])
@pytest.mark.parametrize(
    "kwargs", CASES, ids=["all", "columns", "where", "mixed", "string-where"]
)
def test_table_datasets_with_cache_layout_match_plain_reads(table, layout, kwargs):
    for lazy in (False, True):
        plain = FitsTableDataset(table, return_label=False, lazy=lazy, **kwargs)
        decoded = FitsTableDataset(
            table, return_label=False, lazy=lazy, cache_layout=layout, **kwargs
        )
        assert len(plain) == len(decoded) > 0
        assert all(_same(plain[i], decoded[i]) for i in range(0, len(plain), 7))
    for as_batches in (False, True):
        it_plain = list(
            FitsTableIterableDataset(
                table, batch_size=64, as_batches=as_batches, **kwargs
            )
        )
        it_dec = list(
            FitsTableIterableDataset(
                table,
                batch_size=64,
                as_batches=as_batches,
                cache_layout=layout,
                **kwargs,
            )
        )
        assert _same(it_plain, it_dec)


def test_blocks_entry_holds_the_columns_and_is_used(table, monkeypatch):
    ds = FitsTableDataset(table, return_label=False, cache_layout="blocks")
    entry = _decoded.derived_path(_decoded.origin_of(table), "blocks")
    stored = _decoded.open_blocks(entry).table(1)
    assert set(stored["columns"]) == {"ID", "MAG", "VEC", "FLAG", "NAME"}
    # A second dataset reads the mapped columns: the file's table reader is
    # never called.
    import torchfits.data as data

    def boom(*args, **kwargs):
        raise AssertionError("read the file instead of the blocks entry")

    monkeypatch.setattr(data, "_native_table_read", boom)
    again = FitsTableDataset(table, return_label=False, cache_layout="blocks")
    assert _same(ds[3], again[3])


def test_blocks_entry_spares_the_ztable_decode(table, monkeypatch):
    """With every needed column in the blocks entry, no dataset decodes the
    tile-compressed table (eager, lazy, where=, streaming)."""
    FitsTableDataset(table, return_label=False, cache_layout="blocks")  # derive
    from torchfits._table import ztable

    def boom(*args, **kwargs):
        raise AssertionError("decoded the ZTABLE despite the blocks entry")

    monkeypatch.setattr(ztable, "localize", boom)
    for lazy in (False, True):
        ds = FitsTableDataset(
            table,
            return_label=False,
            lazy=lazy,
            where="NAME == 's7' OR ID > 490",
            cache_layout="blocks",
        )
        assert [int(ds[i]["ID"]) for i in range(len(ds))] == [7, *range(491, 500)]
    rows = FitsTableIterableDataset(
        table, batch_size=64, where="ID < 3", cache_layout="blocks"
    )
    assert [int(r["ID"]) for r in rows] == [0, 1, 2]


def test_unstored_columns_fall_back_to_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    path = str(tmp_path / "vla.fits")
    torchfits.table.write(
        path, {"ID": np.arange(5), "VL": [np.arange(i) for i in range(5)]}
    )
    plain = FitsTableDataset(path, return_label=False)
    decoded = FitsTableDataset(path, return_label=False, cache_layout="blocks")
    assert all(_same(plain[i], decoded[i]) for i in range(5))
    only_id = FitsTableDataset(
        path, columns=["ID"], return_label=False, cache_layout="blocks"
    )
    assert [int(r["ID"]) for r in only_id] == list(range(5))
    with pytest.raises(ValueError, match="cache layout"):
        FitsTableDataset(path, cache_layout="zarr")


def test_lazy_where_falls_back_with_the_predicate_columns(table, monkeypatch):
    """A predicate the blocks entry cannot serve decodes the ZTABLE with the
    predicate's columns too (a decoded copy holds only what it decoded)."""
    plain = FitsTableDataset(
        table, return_label=False, lazy=True, columns=["ID"], where="MAG < 18"
    )
    real = _decoded.read_blocks_columns

    def without_mag(path, hdu, names=None, **kwargs):
        return None if names and "MAG" in names else real(path, hdu, names, **kwargs)

    monkeypatch.setattr(_decoded, "read_blocks_columns", without_mag)
    decoded = FitsTableDataset(
        table,
        return_label=False,
        lazy=True,
        columns=["ID"],
        where="MAG < 18",
        cache_layout="blocks",
    )
    assert len(plain) == len(decoded) > 0
    assert all(_same(plain[i], decoded[i]) for i in range(len(plain)))


def _entry_of(table):
    return _decoded.derived_path(_decoded.origin_of(table), "blocks")


@pytest.mark.parametrize("damage", ["delete", "truncate", "corrupt"])
def test_a_lost_or_damaged_entry_falls_back_to_the_source(table, damage):
    """An entry evicted, pruned or damaged after construction is read from
    the source (a damaged one is dropped and derived again next time)."""
    plain = FitsTableDataset(table, return_label=False, lazy=True)
    lazy = FitsTableDataset(table, return_label=False, lazy=True, cache_layout="blocks")
    stream = FitsTableIterableDataset(table, batch_size=64, cache_layout="blocks")
    entry = _entry_of(table)
    if damage == "delete":
        entry.unlink()
    elif damage == "truncate":
        with open(entry, "r+b") as handle:
            handle.truncate(entry.stat().st_size // 2)
    else:
        raw = bytearray(entry.read_bytes())
        raw[-100] ^= 0xFF
        entry.write_bytes(bytes(raw))
    _decoded._index_memo.clear()
    _decoded._verified_memo.clear()
    assert _same(lazy[3], plain[3])
    assert len(list(stream)) == 500
    eager = FitsTableDataset(table, return_label=False, cache_layout="blocks")
    assert _same(eager[3], plain[3])


def test_items_never_carry_the_whole_mapped_column(table):
    lazy = FitsTableDataset(table, return_label=False, lazy=True, cache_layout="blocks")
    row = lazy[3]
    assert row["MAG"].untyped_storage().nbytes() < 500 * 4
    batch = next(
        iter(
            FitsTableIterableDataset(
                table, batch_size=64, as_batches=True, cache_layout="blocks"
            )
        )
    )
    assert batch["MAG"].untyped_storage().nbytes() == 64 * 4
    # An in-place transform of one read does not leak into the next.
    lazy[5]["MAG"].sub_(100)
    lazy._lazy_blocks._blocks.clear()
    assert float(lazy[5]["MAG"]) > 0


def test_the_stream_re_resolves_its_entry_every_epoch(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    path = str(tmp_path / "t.fits")
    torchfits.table.write(path, {"X": np.arange(100)})
    for layout in ("blocks", "fits"):
        ds = FitsTableIterableDataset(path, batch_size=32, cache_layout=layout)
        assert [int(r["X"]) for r in ds][:2] == [0, 1]
        torchfits.table.write(path, {"X": np.arange(1000, 1150)}, overwrite=True)
        rows = [int(r["X"]) for r in ds]
        assert len(rows) == 150 and rows[0] == 1000, layout
        torchfits.table.write(path, {"X": np.arange(100)}, overwrite=True)


def test_a_row_window_decodes_only_its_tiles(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    from torchfits._table import ztable

    path = str(tmp_path / "z.fits")
    torchfits.table.write(path, {"X": np.arange(10_000)}, compress=True, tile_rows=100)
    seen = []
    real = ztable.localize

    def spy(*args, **kwargs):
        seen.append(kwargs.get("row_slice"))
        return real(*args, **kwargs)

    monkeypatch.setattr(ztable, "localize", spy)
    for lazy in (False, True):
        ds = FitsTableDataset(path, return_label=False, lazy=lazy, row_slice=(0, 10))
        assert [int(ds[i]["X"]) for i in range(len(ds))] == list(range(10))
    assert seen and all(rs == (0, 10) for rs in seen)


def test_a_numpy_integer_hdu_uses_the_entry(table, monkeypatch):
    FitsTableDataset(table, return_label=False, cache_layout="blocks")  # derive
    index = _decoded.open_blocks(_entry_of(table))
    assert index.table(np.int64(1)) is index.table(1) is not None


def test_a_table_entry_is_derived_a_window_at_a_time(tmp_path, monkeypatch):
    """Deriving a table's blocks entry reads a bounded window of rows at a
    time (it used to read the whole table into memory)."""
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    monkeypatch.setattr(_decoded, "_TABLE_WINDOW_BYTES", 1000)
    path = str(tmp_path / "w.fits")
    rng = np.random.default_rng(3)
    torchfits.table.write(
        path,
        {
            "A": np.arange(997, dtype=np.int64),
            "V": rng.normal(size=(997, 3)).astype(np.float32),
            "S": np.array([f"r{i}".encode() for i in range(997)]),
        },
    )
    import torchfits.data as data

    windows = []
    real = data._native_table_read

    def spy(*args, **kwargs):
        windows.append(kwargs.get("window"))
        return real(*args, **kwargs)

    monkeypatch.setattr(data, "_native_table_read", spy)
    ds = FitsTableDataset(path, return_label=False, cache_layout="blocks")
    monkeypatch.setattr(data, "_native_table_read", real)
    assert len([w for w in windows if w is not None]) > 10
    assert all(w is None or w[1] <= 1000 for w in windows)
    plain = FitsTableDataset(path, return_label=False)
    assert all(_same(plain[i], ds[i]) for i in range(0, 997, 13))
    stored = _decoded.open_blocks(_entry_of(path)).table(1)
    assert len(stored["columns"]["A"]["blocks"]) > 10
    _decoded.verify_blocks(_entry_of(path))


def test_the_fits_layout_expands_compressed_tables(table, monkeypatch):
    """A 'fits' entry holds the table a ZTABLE stores: no process decodes it
    again (it used to be a byte copy of the compressed HDU)."""
    FitsTableDataset(table, return_label=False, cache_layout="fits")  # derive
    entry = _decoded.derived_path(_decoded.origin_of(table), "fits")
    header = torchfits.read_header(str(entry), 1)
    assert not header.get("ZTABLE") and header["NAXIS2"] == 500
    from torchfits._table import ztable

    plain = torchfits.table.read(table)

    def boom(*args, **kwargs):
        raise AssertionError("decoded the ZTABLE despite the fits entry")

    monkeypatch.setattr(ztable, "_write_decoded", boom)
    ds = FitsTableDataset(table, return_label=False, cache_layout="fits")
    assert [int(ds[i]["ID"]) for i in range(5)] == plain.column("ID").to_pylist()[:5]


def test_read_row_slice_clips_like_table_read_and_refuses_images(tmp_path):
    path = str(tmp_path / "t.fits")
    torchfits.write(path, {"X": np.arange(10)})
    assert torchfits.read(path, hdu=1, row_slice=(8, 20))["X"].tolist() == [8, 9]
    assert torchfits.read(path, hdu=1, row_slice=(10, 12))["X"].numel() == 0
    assert torchfits.read(path, hdu=1, row_slice=(30, 40))["X"].numel() == 0
    image = str(tmp_path / "i.fits")
    torchfits.write(image, torch.zeros(4, 5))
    with pytest.raises(ValueError, match="table rows"):
        torchfits.read(image, row_slice=(0, 2))
    with pytest.raises(ValueError, match="one table HDU"):
        torchfits.read(path, hdu=[1, 1], row_slice=(0, 2))


@pytest.mark.parametrize(
    "hdu,row_slice",
    [("auto", slice(0, 1)), (None, slice(1, 3)), ("auto", slice(5, 5))],
)
def test_read_row_slice_refuses_an_autodetected_image(tmp_path, hdu, row_slice):
    # hdu="auto"/None skipped the image check and returned the whole 4x4
    # image (sum 120); the default hdu already raised.
    image = str(tmp_path / "i.fits")
    torchfits.write(image, torch.arange(16, dtype=torch.float32).reshape(4, 4))
    with pytest.raises(ValueError, match="table rows"):
        torchfits.read(image, hdu=hdu, row_slice=row_slice)


def test_read_row_slice_with_autodetected_table(tmp_path):
    path = str(tmp_path / "t.fits")
    torchfits.write(path, {"X": np.arange(10)})
    assert torchfits.read(path, hdu="auto", row_slice=(8, 20))["X"].tolist() == [8, 9]
    assert torchfits.read(path, hdu=None, row_slice=(30, 40))["X"].numel() == 0


def _all_rows(ds) -> list:
    return [ds[i] for i in range(len(ds))]


@pytest.mark.parametrize(
    "kwargs", CASES, ids=["all", "columns", "where", "mixed", "string-where"]
)
def test_a_table_blocks_entry_serves_without_the_download(
    tmp_path, monkeypatch, kwargs
):
    """The blocks entry keeps the table's header (the stored one of a
    ZTABLE): with the raw download pruned, every table dataset -- eager,
    lazy, streaming, by HDU name -- is served from the entry alone,
    offline included, and online nothing is fetched again."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from test_staging import _serve

    from torchfits import _cache_store as store
    from torchfits.data import remote

    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    monkeypatch.delenv("TORCHFITS_OFFLINE", raising=False)
    rng = np.random.default_rng(3)
    n = 300
    src = tmp_path / "cat.fits"
    torchfits.table.write(
        str(src),
        {
            "ID": np.arange(n, dtype=np.int64),
            "MAG": rng.uniform(15, 25, n).astype(np.float32),
            "VEC": rng.normal(size=(n, 3)),
            "NAME": np.array([f"s{i}".encode() for i in range(n)]),
        },
        extname="CAT",
        compress=True,
    )
    url = "https://example.test/cat.fits"
    blobs = {"cat.fits": src.read_bytes()}
    hits: list[str] = []
    makers = {
        "eager": lambda p: _all_rows(
            FitsTableDataset(
                p, hdu="CAT", cache_layout="blocks", return_label=False, **kwargs
            )
        ),
        "lazy": lambda p: _all_rows(
            FitsTableDataset(
                p,
                hdu="CAT",
                cache_layout="blocks",
                return_label=False,
                lazy=True,
                block_rows=64,
                **kwargs,
            )
        ),
        "stream": lambda p: list(
            FitsTableIterableDataset(
                p, hdu="CAT", cache_layout="blocks", batch_size=50, **kwargs
            )
        ),
        "batches": lambda p: list(
            FitsTableIterableDataset(
                p,
                hdu="CAT",
                cache_layout="blocks",
                batch_size=50,
                as_batches=True,
                **kwargs,
            )
        ),
    }
    plain = {
        name: (
            _all_rows(
                FitsTableDataset(
                    str(src),
                    hdu="CAT",
                    return_label=False,
                    lazy=name == "lazy",
                    **kwargs,
                )
            )
            if name in ("eager", "lazy")
            else list(
                FitsTableIterableDataset(
                    str(src),
                    hdu="CAT",
                    batch_size=50,
                    as_batches=name == "batches",
                    **kwargs,
                )
            )
        )
        for name in makers
    }
    with _serve(blobs, hits):
        raw = remote.resolve_local_path(url)
        for make in makers.values():
            make(url)  # derives the entry (once)
    store.remove_entry(Path(raw))
    hits.clear()
    with _serve(blobs, hits):
        for name, make in makers.items():
            assert _same(make(url), plain[name]), name
    assert hits == [], "the pruned download was fetched again"
    monkeypatch.setenv("TORCHFITS_OFFLINE", "1")
    for name, make in makers.items():
        assert _same(make(url), plain[name]), name


def test_an_entry_without_a_header_reads_it_from_the_source(table, monkeypatch):
    """An entry written before the index kept the table header still serves
    the columns; the header comes from the source's copy, as before."""
    want = _all_rows(FitsTableDataset(table, where="MAG < 18", return_label=False))
    FitsTableDataset(table, cache_layout="blocks")
    monkeypatch.setattr(_decoded, "blocks_table_meta", lambda path, hdu: None)
    for lazy in (False, True):
        got = FitsTableDataset(
            table,
            where="MAG < 18",
            cache_layout="blocks",
            lazy=lazy,
            return_label=False,
        )
        assert _same(_all_rows(got), want)
    rows = list(
        FitsTableIterableDataset(table, where="MAG < 18", cache_layout="blocks")
    )
    assert len(rows) == len(want)
