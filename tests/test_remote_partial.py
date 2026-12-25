"""Partial remote reads: parity with full reads, bytes fetched.

Every read of an ``http(s)://`` URL here is compared bit for bit with the
same read of the local file, against an out-of-process loopback server with
Range support, and the server log proves how much was actually fetched.
"""

from __future__ import annotations

import errno
import gzip
import shutil
import socket
from pathlib import Path

import numpy as np
import pytest
import torch

import _range_http_server as range_server
import torchfits
from torchfits import http_util
from torchfits._errors import HDUNotFoundError
from torchfits._io_engine import range_cache, range_fetch


def _card(key: str, value: object = None) -> str:
    if value is None:
        return key.ljust(80)
    if isinstance(value, bool):
        text = ("T" if value else "F").rjust(20)
    elif isinstance(value, str):
        text = ("'" + value.ljust(8) + "'").ljust(20)
    else:
        text = (
            repr(value).rjust(20) if isinstance(value, float) else str(value).rjust(20)
        )
    return (key.ljust(8) + "= " + text).ljust(80)


def _hdu_bytes(cards: list[str], data: bytes) -> bytes:
    header = ("".join(cards) + "END".ljust(80)).encode("ascii")
    header += b" " * (-len(header) % 2880)
    return header + data + b"\0" * (-len(data) % 2880)


_BITPIX_DTYPE = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}


def image_hdu(
    array: np.ndarray, *, primary: bool, extname: str | None = None, **keys: object
) -> bytes:
    """One uncompressed image HDU; *array* is stored with its own BITPIX."""
    bitpix = {np.dtype(v).str: k for k, v in _BITPIX_DTYPE.items()}[
        array.dtype.newbyteorder(">").str
    ]
    cards = [_card("SIMPLE", True)] if primary else [_card("XTENSION", "IMAGE")]
    cards += [_card("BITPIX", bitpix), _card("NAXIS", array.ndim)]
    cards += [_card(f"NAXIS{i + 1}", n) for i, n in enumerate(reversed(array.shape))]
    cards += (
        [_card("EXTEND", True)] if primary else [_card("PCOUNT", 0), _card("GCOUNT", 1)]
    )
    if extname:
        cards.append(_card("EXTNAME", extname))
    cards += [_card(k, v) for k, v in keys.items()]
    return _hdu_bytes(cards, array.astype(array.dtype.newbyteorder(">")).tobytes())


@pytest.fixture(scope="module")
def www(tmp_path_factory):
    return tmp_path_factory.mktemp("www")


@pytest.fixture(scope="module")
def server(www, tmp_path_factory):
    proc, port, log = range_server.start(www, tmp_path_factory.mktemp("srv"))
    try:
        yield f"http://127.0.0.1:{port}", log
    finally:
        proc.kill()
        proc.wait()


@pytest.fixture(autouse=True)
def _loopback_allowed(monkeypatch, tmp_path):
    monkeypatch.setattr(http_util, "_resolve_public_addrs", lambda url: ("127.0.0.1",))
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE", str(tmp_path / "rcache"))
    monkeypatch.delenv("TORCHFITS_HTTP_PARTIAL", raising=False)
    range_fetch.close_connection_pools()
    yield
    range_fetch.close_connection_pools()


def _hits(log: Path, name: str, since: int = 0) -> list[tuple[str, int, int, int, str]]:
    # The server logs a request after answering it: let the lines land before
    # counting (a count read at once could miss the last request).
    return [h for h in range_server.settled_log(log)[since:] if h[0].endswith(name)]


def _mark(log: Path) -> int:
    return len(range_server.read_log(log))


@pytest.fixture(scope="module")
def mef(www) -> Path:
    """Primary int16 image, a float32 cube, a uint16 image, a 3-HDU tail."""
    rng = np.random.default_rng(7)
    blob = image_hdu(np.arange(60 * 80, dtype=np.int16).reshape(60, 80), primary=True)
    blob += image_hdu(
        rng.standard_normal((4, 300, 500)).astype(np.float32),
        primary=False,
        extname="CUBE",
    )
    blob += image_hdu(
        rng.integers(-32768, 32767, (200, 300), dtype=np.int16),
        primary=False,
        extname="U16",
        BZERO=32768,
        BSCALE=1,
    )
    for i in range(3):
        blob += image_hdu(
            np.full((10, 10), i, dtype=np.int32), primary=False, extname=f"SMALL{i}"
        )
    path = www / "mef.fits"
    path.write_bytes(blob)
    return path


def test_headers_of_every_hdu_come_from_ranged_fetches(server, mef):
    base, log = server
    url = f"{base}/mef.fits"
    since = _mark(log)
    n = torchfits.read_num_hdus(str(mef))
    assert torchfits.read_num_hdus(url) == n == 6
    for i in range(n):
        assert dict(torchfits.read_header(url, i)) == dict(
            torchfits.read_header(str(mef), i)
        )
    assert torchfits.read_shape(url, "U16") == torchfits.read_shape(str(mef), "U16")
    assert torchfits.read_extname(url, 1) == "CUBE"
    assert torchfits.read_keys(url, ["NAXIS3"], hdu="CUBE") == {"NAXIS3": 4}
    hits = _hits(log, "/mef.fits", since)
    assert all(status == 206 for _p, status, *_ in hits)
    fetched = sum(h[2] for h in hits)
    # Headers only: a few read-ahead windows, nowhere near the 2.6 MB file.
    assert fetched <= 4 * 64 * 1024 < mef.stat().st_size / 8
    assert len(hits) <= 4


def test_missing_hdu_error_names_the_url(server, mef):
    base, _log = server
    url = f"{base}/mef.fits"
    with pytest.raises(HDUNotFoundError) as info:
        torchfits.read_header(url, 9)
    assert url in str(info.value)
    with pytest.raises(HDUNotFoundError) as info:
        torchfits.read_header(url, "NOPE")
    assert url in str(info.value)


def test_gzip_remote_falls_back_to_full_download(server, mef, www):
    base, log = server
    (www / "mef.fits.gz").write_bytes(gzip.compress(mef.read_bytes()))
    since = _mark(log)
    header = torchfits.read_header(f"{base}/mef.fits.gz", 1)
    assert header["EXTNAME"] == "CUBE"
    # One validating range probe, then CFITSIO's own whole-file GET.
    assert any(h[1] == 200 for h in _hits(log, "/mef.fits.gz", since))


def test_partial_reads_can_be_turned_off(server, mef, www, monkeypatch):
    base, log = server
    shutil.copy(mef, www / "mef_off.fits")
    monkeypatch.setenv("TORCHFITS_HTTP_PARTIAL", "0")
    since = _mark(log)
    assert torchfits.read_header(f"{base}/mef_off.fits", 2)["EXTNAME"] == "U16"
    hits = _hits(log, "/mef_off.fits", since)
    assert hits and all(h[4] == "-" for h in hits)


def test_iter_fits_hdus_reports_extents():
    import io

    from torchfits._fits_structure import iter_fits_hdus

    blob = image_hdu(np.zeros((2, 3), np.int16), primary=True)
    blob += image_hdu(np.zeros((4,), np.float64), primary=False)
    extents = list(iter_fits_hdus(io.BytesIO(blob), len(blob)))
    assert [e.data_size for e in extents] == [12, 32]
    assert extents[1].header_start == 5760
    assert extents[1].data_start == 8640
    assert extents[1].end == len(blob)


# ---------------------------------------------------------------------------
# images
# ---------------------------------------------------------------------------


def _same(a, b) -> None:
    assert a.dtype == b.dtype
    assert tuple(a.shape) == tuple(b.shape)
    if a.dtype.is_floating_point:
        assert bool(((a == b) | (a.isnan() & b.isnan())).all())
    else:
        assert bool((a == b).all())


_U8 = np.arange(240 * 330, dtype=np.int64).reshape(240, 330)
_IMAGES: dict[str, tuple[np.ndarray, dict[str, object]]] = {
    "U8": ((_U8 % 251).astype(np.uint8), {}),
    "I8": ((_U8 % 251).astype(np.uint8), {"BZERO": -128, "BSCALE": 1}),
    "I16": ((_U8 * 37 % 60000 - 30000).astype(np.int16), {}),
    "U16": ((_U8 * 37 % 60000 - 30000).astype(np.int16), {"BZERO": 32768, "BSCALE": 1}),
    "I16S": ((_U8 % 2000 - 1000).astype(np.int16), {"BSCALE": 0.25, "BZERO": 3.5}),
    "I16B": (
        np.where(_U8 % 17 == 0, -32768, _U8 % 3000).astype(np.int16),
        {"BLANK": -32768},
    ),
    "I32": ((_U8 * 99991 - 2**30).astype(np.int32), {}),
    "U32": ((_U8 * 99991 - 2**30).astype(np.int32), {"BZERO": 2147483648, "BSCALE": 1}),
    "I32S": ((_U8 * 7).astype(np.int32), {"BSCALE": 1.5e-3, "BZERO": -2.0}),
    "I64": ((_U8 * 2**33 + 5).astype(np.int64), {}),
    "U64": (
        (_U8 * 2**33 + 5).astype(np.int64),
        {"BZERO": 9223372036854775808, "BSCALE": 1},
    ),
    "F32": ((_U8 / 7.0).astype(np.float32), {}),
    "F32N": (np.where(_U8 % 13 == 0, np.nan, _U8 / 3.0).astype(np.float32), {}),
    "F64": ((_U8 / 11.0).astype(np.float64), {}),
    "CUBE": (
        (np.arange(5 * 120 * 160) % 1000).astype(np.float32).reshape(5, 120, 160),
        {},
    ),
    "HYPER": (
        (np.arange(2 * 3 * 60 * 70) % 77).astype(np.int16).reshape(2, 3, 60, 70),
        {"BSCALE": 2.0, "BZERO": 1.0},
    ),
}


@pytest.fixture(scope="module")
def images(www) -> Path:
    blob = image_hdu(np.zeros((0,), np.int16), primary=True)
    for name, (array, keys) in _IMAGES.items():
        blob += image_hdu(array, primary=False, extname=name, **keys)
    path = www / "images.fits"
    path.write_bytes(blob)
    return path


_WINDOWS = [
    (0, 0, 1, 1),
    (10, 20, 50, 70),
    (300, 200, 400, 300),  # clipped at the far edges
    (-5, -5, 3, 4),  # clipped at the near edges
    (50, 50, 50, 60),  # empty width
    (0, 0, 10_000, 10_000),
]


@pytest.mark.parametrize("name", list(_IMAGES))
def test_image_cutouts_match_the_local_read(server, images, name):
    base, _log = server
    url = f"{base}/images.fits"
    for box in _WINDOWS:
        _same(
            torchfits.read_subset(url, name, *box),
            torchfits.read_subset(str(images), name, *box),
        )
    with (
        torchfits.open_subset_reader(url, hdu=name) as remote,
        torchfits.open_subset_reader(str(images), hdu=name) as local,
    ):
        assert remote.shape == local.shape
        assert remote.hdu == local.hdu
        for box in reversed(_WINDOWS):
            _same(remote(*box), local(*box))


@pytest.mark.parametrize("name", ["I16S", "U32", "F32N", "CUBE", "HYPER"])
def test_whole_hdu_read_matches_and_fetches_only_that_hdu(server, images, name):
    base, log = server
    url = f"{base}/images.fits"
    since = _mark(log)
    _same(torchfits.read(url, hdu=name), torchfits.read(str(images), hdu=name))
    _same(
        torchfits.read_tensor(url, hdu=name),
        torchfits.read_tensor(str(images), hdu=name),
    )
    fetched = sum(h[2] for h in _hits(log, "/images.fits", since))
    hdu_bytes = np.asarray(_IMAGES[name][0]).nbytes
    # The HDU itself plus header read-ahead windows, not the 7 MB file.
    assert fetched < hdu_bytes + 1_200_000 < images.stat().st_size


def test_lists_of_urls_are_read_partially(server, images):
    # read([urls], mmap=True) and read_batch([urls]) took CFITSIO's batch
    # reader, which downloads every file whole; they now read each URL
    # partially, like a single read.
    # The bytes are counted where they are received. The server logs a
    # streamed body (``bytes=0-``) the reader closes early only when the
    # kernel took all of it: never on a host with small loopback socket
    # buffers, and as the whole file on one with large ones.
    base, log = server
    local = torchfits.read(str(images), hdu=1)
    for tag, call in (
        ("list", lambda urls: torchfits.read(urls, hdu=1, mmap=True)),
        ("batch", lambda urls: torchfits.read_batch(urls, hdu=1)),
    ):
        # URLs of their own: the range cache holds what the other call read.
        urls = [f"{base}/images.fits?k={tag}{i}" for i in range(2)]
        since = _mark(log)
        before = range_cache.range_cache_stats()["bytes_fetched"]
        for got in call(urls):
            _same(got, local)
        fetched = range_cache.range_cache_stats()["bytes_fetched"] - before
        hits = range_server.settled_log(log)[since:]
        assert all(h[4] != "-" for h in hits)  # no whole-file GET
        assert 0 < fetched < 2 * images.stat().st_size // 3


def test_range_read_when_tcp_nodelay_is_refused(server, images, monkeypatch):
    base, _log = server
    set_option = socket.socket.setsockopt

    def refuse_nodelay(sock, level, option, value):
        if level == socket.IPPROTO_TCP and option == socket.TCP_NODELAY:
            raise OSError(errno.EINVAL, "TCP_NODELAY was refused")
        return set_option(sock, level, option, value)

    monkeypatch.setattr(socket.socket, "setsockopt", refuse_nodelay)
    got = torchfits.read(f"{base}/images.fits", hdu="CUBE")
    _same(got, torchfits.read(str(images), hdu="CUBE"))


def test_cutout_of_a_large_image_fetches_only_its_rows(server, www):
    base, log = server
    array = (np.arange(1500 * 2000) % 65521).astype(np.float32).reshape(1500, 2000)
    path = www / "big.fits"
    path.write_bytes(image_hdu(array, primary=True))
    url = f"{base}/big.fits"
    since = _mark(log)
    _same(
        torchfits.read_subset(url, 0, 900, 700, 1000, 800),
        torchfits.read_subset(str(path), 0, 900, 700, 1000, 800),
    )
    hits = _hits(log, "/big.fits", since)
    fetched = sum(h[2] for h in hits)
    # 100 rows of 8000 bytes (+ the 64 KiB opening probe) of a 12 MB file.
    assert fetched <= 100 * 8000 + 64 * 1024
    assert len(hits) == 2
    # Wide rows: only the row segments, not whole rows.
    wide = np.zeros((40, 100_000), np.float32)
    wide[:, 5000:5010] = np.arange(400, dtype=np.float32).reshape(40, 10)
    (www / "wide.fits").write_bytes(image_hdu(wide, primary=True))
    since = _mark(log)
    _same(
        torchfits.read_subset(f"{base}/wide.fits", 0, 5000, 10, 5010, 30),
        torchfits.read_subset(str(www / "wide.fits"), 0, 5000, 10, 5010, 30),
    )
    assert (
        sum(h[2] for h in _hits(log, "/wide.fits", since))
        < 64 * 1024 + 20 * 400_000 / 4
    )


def test_many_cutouts_fetch_only_their_rows(server, www):
    base, log = server
    array = (np.arange(1500 * 2000) % 65521).astype(np.float32).reshape(1500, 2000)
    path = www / "many.fits"
    path.write_bytes(image_hdu(array, primary=True))
    url = f"{base}/many.fits"
    corners = [(900, 700), (0, 1400), (1900, 710)]
    since = _mark(log)
    got = torchfits.read_cutouts(url, 0, corners, 100)
    _same(got, torchfits.read_cutouts(str(path), 0, corners, 100))
    fetched = sum(h[2] for h in _hits(log, "/many.fits", since))
    assert fetched <= 210 * 8000 + 2 * 64 * 1024
    with torchfits.open_subset_reader(url) as remote:
        _same(remote.read_cutouts(corners, 100), got)
    corners = [(1950, 0), (3, 1490)]
    _same(
        torchfits.read_cutouts(url, 0, corners, 100, fill=0),
        torchfits.read_cutouts(str(path), 0, corners, 100, fill=0),
    )


def test_cutout_of_an_image_after_pcount_parameters(server, www):
    # CFITSIO reads an image from after its PCOUNT parameter values; the
    # range plan started at the data unit, so a cutout fetched rows short
    # of its own and read zeros where nothing was fetched.
    base, _log = server
    array = (np.arange(300 * 400) % 30011).astype(np.int16).reshape(300, 400)
    params = np.arange(50_000, dtype=">i2").tobytes()

    def hdu(primary: bool) -> bytes:
        cards = [_card("SIMPLE", True)] if primary else [_card("XTENSION", "IMAGE")]
        cards += [_card("BITPIX", 16), _card("NAXIS", 2)]
        cards += [_card("NAXIS1", 400), _card("NAXIS2", 300)]
        cards += [_card("PCOUNT", 50_000), _card("GCOUNT", 1)]
        return _hdu_bytes(cards, params + array.astype(">i2").tobytes())

    path = www / "pcount.fits"
    path.write_bytes(hdu(True) + hdu(False))
    url = f"{base}/pcount.fits"
    for index in (0, 1):
        for x1, y1, x2, y2 in [(3, 200, 40, 230), (390, 290, 400, 300)]:
            want = torch.from_numpy(array[y1:y2, x1:x2].copy())
            _same(torchfits.read_subset(str(path), index, x1, y1, x2, y2), want)
            _same(torchfits.read_subset(url, index, x1, y1, x2, y2), want)
            with torchfits.open_subset_reader(url, hdu=index) as remote:
                _same(remote(x1, y1, x2, y2), want)


def test_cutout_of_a_wide_image_coalesces_its_rows(server, www):
    """Rows of a wide image are fetched as one range, not one request each.

    Rows of 80 KB leave more than the cache's 64 KiB gap between two row
    segments, so a 64-row cutout cost 65 requests (the opening probe plus
    one per row). It is now the probe plus one request for the row block.
    """
    base, log = server
    array = (np.arange(160 * 20_000) % 65521).astype(np.float32).reshape(160, 20_000)
    path = www / "wide_rows.fits"
    path.write_bytes(image_hdu(array, primary=True))
    since = _mark(log)
    _same(
        torchfits.read_subset(f"{base}/wide_rows.fits", 0, 7000, 80, 7064, 144),
        torchfits.read_subset(str(path), 0, 7000, 80, 7064, 144),
    )
    hits = _hits(log, "/wide_rows.fits", since)
    assert len(hits) == 2
    # The rows' block, not the whole 12.8 MB image.
    assert sum(h[2] for h in hits) <= 64 * 80_000 + 64 * 1024


def test_cli_cutout_of_a_url_reads_partially(server, images, tmp_path):
    from torchfits.cli.main import main

    base, log = server
    out = tmp_path / "cut.fits"
    since = _mark(log)
    assert (
        main(
            [
                "cutout",
                f"{base}/images.fits",
                str(out),
                "-e",
                "3",
                "--box",
                "10,20,50,70",
            ]
        )
        == 0
    )
    _same(
        torchfits.read(str(out)), torchfits.read_subset(str(images), 3, 10, 20, 50, 70)
    )
    assert (
        sum(h[2] for h in _hits(log, "/images.fits", since)) < images.stat().st_size / 2
    )


def test_table_hdu_is_refused_by_the_cutout_reader(server, www):
    import torchfits.table as T

    base, _log = server
    T.write(str(www / "tab.fits"), {"a": np.arange(10, dtype=np.int32)}, overwrite=True)
    with pytest.raises(ValueError, match="not an image"):
        torchfits.open_subset_reader(f"{base}/tab.fits", hdu=1)


# ---------------------------------------------------------------------------
# tile-compressed images
# ---------------------------------------------------------------------------

_COMPRESSED = {
    # name: (array, algorithm, tile_shape)
    "RICE16": ((_U8 * 37 % 6000 - 3000).astype(np.int16), "RICE_1", (32, 32)),
    "RICE32": ((_U8 * 99991 % 2**20).astype(np.int32), "RICE_1", (16, 50)),
    "RICEU8": ((_U8 % 251).astype(np.uint8), "RICE_1", (40, 40)),
    "GZIP1F": ((np.sin(_U8 / 50.0) * 100).astype(np.float32), "GZIP_1", (30, 64)),
    "GZIP2D": ((_U8 / 7.0).astype(np.float64), "GZIP_2", (24, 330)),
    "HCOMP": ((_U8 * 13 % 5000).astype(np.int32), "HCOMPRESS_1", (32, 32)),
    "PLIO": ((_U8 % 1000).astype(np.int32), "PLIO_1", (1, 330)),
    "RICEF": ((np.cos(_U8 / 33.0) * 1000).astype(np.float32), "RICE_1", (64, 64)),
    "CUBE": (
        (np.arange(4 * 90 * 110) % 3000).astype(np.int16).reshape(4, 90, 110),
        "RICE_1",
        (1, 32, 32),
    ),
}

_TILE_WINDOWS = [
    (0, 0, 1, 1),
    (31, 31, 33, 33),  # straddles four tiles
    (32, 32, 64, 64),  # exactly one tile
    (64, 0, 65, 240),  # one column, every tile row
    (10, 20, 300, 230),
    (320, 230, 330, 240),  # partial tiles at the far edges
    (0, 0, 10_000, 10_000),
]


@pytest.fixture(scope="module")
def compressed(www) -> Path:
    import torch

    path = www / "compressed.fits"
    torchfits.write(str(path), torch.zeros(1, dtype=torch.int16), overwrite=True)
    for name, (array, algorithm, tile) in _COMPRESSED.items():
        torchfits.insert_hdu(
            str(path),
            torch.from_numpy(array),
            index=torchfits.read_num_hdus(str(path)),
            header={"EXTNAME": name},
            compress=algorithm,
            tile_shape=tile,
        )
    return path


@pytest.mark.parametrize("name", list(_COMPRESSED))
def test_compressed_cutouts_match_the_local_read(server, compressed, name):
    base, _log = server
    url = f"{base}/compressed.fits"
    for box in _TILE_WINDOWS:
        _same(
            torchfits.read_subset(url, name, *box),
            torchfits.read_subset(str(compressed), name, *box),
        )
    with torchfits.open_subset_reader(url, hdu=name) as remote:
        assert (
            remote.shape
            == torchfits.open_subset_reader(str(compressed), hdu=name).shape
        )
        for box in _TILE_WINDOWS:
            _same(remote(*box), torchfits.read_subset(str(compressed), name, *box))
    _same(torchfits.read(url, hdu=name), torchfits.read(str(compressed), hdu=name))


def test_compressed_cutout_fetches_only_the_tiles_it_needs(server, www):
    import torch

    base, log = server
    rng = np.random.default_rng(3)
    array = rng.integers(0, 60000, (2048, 2048)).astype(np.int32)
    path = www / "bigrice.fits"
    torchfits.write(
        str(path),
        torch.from_numpy(array),
        compress="RICE_1",
        tile_shape=(64, 64),
        overwrite=True,
    )
    url = f"{base}/bigrice.fits"
    since = _mark(log)
    box = (1000, 1000, 1100, 1100)  # 3 x 3 tiles of 32 x 32
    _same(
        torchfits.read_subset(url, 1, *box), torchfits.read_subset(str(path), 1, *box)
    )
    fetched = sum(h[2] for h in _hits(log, "/bigrice.fits", since))
    tile_bytes = path.stat().st_size / 1024  # 1024 tiles
    # Opening probe + one tile-row window + the heap spans of 9 tiles (each
    # coalesced with its neighbours across small gaps): far below the file.
    assert fetched < 64 * 1024 + 3 * 256 * 1024 + 30 * tile_bytes
    assert fetched < path.stat().st_size / 5


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------


def bintable_hdu(
    nrows: int,
    columns: list[tuple[str, str, object]],
    extname: str = "CAT",
    **keys: object,
) -> bytes:
    """A BINTABLE HDU. Each column is ``(name, tform, values)``.

    Fixed columns take a big-endian numpy array of ``nrows`` cells; ``P``/``Q``
    columns take a list of per-row numpy arrays (their heap cells).
    """
    rows = []
    heap = bytearray()
    for name, tform, values in columns:
        code = tform.lstrip("0123456789")[0]
        if code in "PQ":
            desc = []
            for cell in values:  # type: ignore[union-attr]
                cell = np.asarray(cell)
                desc.append((len(cell), len(heap)))
                heap += cell.tobytes()
            dt = ">i4" if code == "P" else ">i8"
            rows.append(np.asarray(desc, dtype=dt).reshape(nrows, 2).view(np.uint8))
        else:
            arr = np.ascontiguousarray(values).reshape(nrows, -1)
            rows.append(arr.view(np.uint8).reshape(nrows, -1))
    table = np.concatenate(rows, axis=1)
    cards = [
        _card("XTENSION", "BINTABLE"),
        _card("BITPIX", 8),
        _card("NAXIS", 2),
        _card("NAXIS1", table.shape[1]),
        _card("NAXIS2", nrows),
        _card("PCOUNT", len(heap)),
        _card("GCOUNT", 1),
        _card("TFIELDS", len(columns)),
    ]
    for i, (name, tform, _v) in enumerate(columns, start=1):
        cards += [_card(f"TTYPE{i}", name), _card(f"TFORM{i}", tform)]
    cards.append(_card("EXTNAME", extname))
    for key, value in keys.items():
        cards.append(_card(key, value))
    return _hdu_bytes(cards, table.tobytes() + bytes(heap))


def _catalog_columns(n: int) -> tuple[list[tuple[str, str, object]], dict[str, object]]:
    rng = np.random.default_rng(11)
    idx = np.arange(n)
    names = np.array([f"src{i:07d}".encode() for i in idx], dtype="S12")
    cols: list[tuple[str, str, object]] = [
        ("FLAG", "1L", np.where(idx % 3 == 0, b"T", b"F").astype("S1")),
        ("BITS", "12X", rng.integers(0, 256, (n, 2)).astype(np.uint8)),
        ("BYTE", "1B", (idx % 256).astype(np.uint8)),
        ("SHORT", "1I", (idx % 30000 - 15000).astype(">i2")),
        ("USHORT", "1I", (idx % 60000 - 30000).astype(">i2")),
        ("INT", "1J", np.where(idx % 50 == 0, -999, idx * 3).astype(">i4")),
        ("LONG", "1K", (idx * 2**35).astype(">i8")),
        ("FLT", "1E", (idx / 7.0).astype(">f4")),
        ("DBL", "1D", np.where(idx % 41 == 0, np.nan, idx / 3.0).astype(">f8")),
        ("SCALED", "1J", (idx % 10000).astype(">i4")),
        ("VEC", "6E", (np.arange(n * 6) / 5.0).astype(">f4").reshape(n, 6)),
        ("NAME", "12A", names),
        ("VJ", "1PJ(9)", [np.arange(i % 10, dtype=">i4") * i for i in idx]),
        ("VE", "1PE(5)", [(np.arange(i % 6) / (i + 1)).astype(">f4") for i in idx]),
        ("VA", "1PA(7)", [np.frombuffer(b"abcdefg"[: i % 8], dtype="u1") for i in idx]),
        ("QD", "1QD(4)", [np.full(i % 5, i / 9.0, dtype=">f8") for i in idx]),
    ]
    keys = {
        "TZERO5": 32768,
        "TSCAL5": 1,
        "TNULL6": -999,
        "TSCAL10": 0.01,
        "TZERO10": 5.0,
        "TDIM11": "(3,2)",
    }
    return cols, keys


@pytest.fixture(scope="module")
def catalog(www) -> Path:
    n = 30_000
    cols, keys = _catalog_columns(n)
    blob = image_hdu(np.zeros((0,), np.int16), primary=True)
    blob += bintable_hdu(n, cols, **keys)
    path = www / "catalog.fits"
    path.write_bytes(blob)
    return path


def _nan_safe(value: object) -> object:
    if isinstance(value, float) and value != value:
        return "NaN"
    if isinstance(value, list):
        return [_nan_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: _nan_safe(v) for k, v in value.items()}
    return value


def _same_table(a, b) -> None:
    """Arrow tables equal, NaN matching NaN (``Table.equals`` says NaN != NaN)."""
    assert a.schema.equals(b.schema, check_metadata=True)
    assert a.num_rows == b.num_rows
    assert _nan_safe(a.to_pydict()) == _nan_safe(b.to_pydict())


_FIXED = [
    "FLAG",
    "BITS",
    "BYTE",
    "SHORT",
    "USHORT",
    "INT",
    "LONG",
    "FLT",
    "DBL",
    "SCALED",
    "VEC",
    "NAME",
]
_VLA = ["VJ", "VE", "VA", "QD"]


def _same_columns(a: dict, b: dict) -> None:
    import torch

    assert list(a) == list(b)
    for key in a:
        x, y = a[key], b[key]
        if isinstance(x, torch.Tensor):
            _same(x, y)
        elif isinstance(x, (list, tuple)):
            assert len(x) == len(y)
            for p, q in zip(x, y):
                if isinstance(p, torch.Tensor):
                    _same(p, q)
                else:
                    assert p == q
        else:
            assert x == y, key


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"columns": ["INT", "NAME"], "row_slice": (1000, 1300)},
        {"columns": _FIXED, "row_slice": (29_990, 40_000)},
        {"columns": ["VJ", "VA", "SCALED"], "row_slice": (5, 600)},
        {"columns": ["QD", "VE"], "rows": [3, 4, 5, 20_000, 7, 29_999]},
        {"columns": ["NAME", "DBL"], "where": "INT > 600 AND SHORT < 0"},
        {"columns": ["FLT"], "where": "USHORT >= 40000", "row_slice": (100, 9000)},
        {
            "columns": ["VJ"],
            "where": "SCALED BETWEEN 10 AND 20",
            "row_slice": (0, 5000),
        },
        {"where": "INT IS NULL", "row_slice": (0, 2000)},
    ],
)
def test_table_read_matches_the_local_read(server, catalog, kwargs):
    import torchfits.table as T

    base, _log = server
    url = f"{base}/catalog.fits"
    remote = T.read(url, hdu=1, **kwargs)
    local = T.read(str(catalog), hdu=1, **kwargs)
    _same_table(remote, local)
    # By EXTNAME too.
    _same_table(T.read(url, hdu="CAT", **kwargs), local)


def test_table_row_window_fetches_about_its_share(server, catalog):
    import torchfits.table as T

    base, log = server
    url = f"{base}/catalog.fits"
    since = _mark(log)
    window = (12_000, 12_300)  # 1 % of the rows
    got = T.read(url, hdu=1, columns=["INT", "VJ"], row_slice=window)
    assert got.equals(
        T.read(str(catalog), hdu=1, columns=["INT", "VJ"], row_slice=window)
    )
    fetched = sum(h[2] for h in _hits(log, "/catalog.fits", since))
    # Headers (opening probe) + 300 rows + their VJ heap cells, with
    # coalescing slack -- not the 4 MB file.
    assert fetched < 64 * 1024 + 3 * 64 * 1024 + 300 * 200
    assert fetched < catalog.stat().st_size / 10


def test_table_torch_reads_match(server, catalog):
    import torchfits.table as T

    base, _log = server
    url = f"{base}/catalog.fits"
    for kwargs in (
        {"columns": _FIXED + _VLA, "start_row": 501, "num_rows": 250},
        {
            "columns": ["INT", "FLT", "VEC"],
            "where": "INT > 9000",
            "start_row": 2000,
            "num_rows": 3000,
        },
        {},
    ):
        _same_columns(
            T.read_torch(url, hdu=1, **kwargs),
            T.read_torch(str(catalog), hdu=1, **kwargs),
        )
    _same_columns(
        torchfits.read(url, hdu=1, columns=["SHORT", "VE"], start_row=10, num_rows=40),
        torchfits.read(
            str(catalog), hdu=1, columns=["SHORT", "VE"], start_row=10, num_rows=40
        ),
    )


def test_table_scans_match(server, catalog):
    import pyarrow as pa
    import torchfits.table as T

    base, _log = server
    url = f"{base}/catalog.fits"
    kwargs = {
        "columns": ["INT", "NAME", "VA"],
        "row_slice": (100, 7100),
        "batch_size": 2048,
    }
    remote = pa.Table.from_batches(list(T.scan(url, hdu=1, **kwargs)))
    local = pa.Table.from_batches(list(T.scan(str(catalog), hdu=1, **kwargs)))
    _same_table(remote, local)
    filtered = {"columns": ["DBL"], "where": "BYTE < 3", "batch_size": 4096}
    _same_table(
        pa.Table.from_batches(list(T.scan(url, hdu=1, **filtered))),
        pa.Table.from_batches(list(T.scan(str(catalog), hdu=1, **filtered))),
    )
    torch_kwargs = {
        "columns": ["LONG", "VEC"],
        "row_slice": (0, 5000),
        "batch_size": 1000,
    }
    for got, want in zip(
        T.scan_torch(url, hdu=1, **torch_kwargs),
        T.scan_torch(str(catalog), hdu=1, **torch_kwargs),
        strict=True,
    ):
        _same_columns(got, want)


def test_narrow_projection_of_wide_rows_fetches_only_that_column(server, www):
    import torchfits.table as T

    base, log = server
    n = 300
    cols: list[tuple[str, str, object]] = [
        ("BLOB", "70000B", np.zeros((n, 70000), np.uint8)),
        ("ID", "1J", np.arange(n, dtype=">i4") * 7),
    ]
    path = www / "wide_table.fits"
    path.write_bytes(
        image_hdu(np.zeros((0,), np.int16), primary=True) + bintable_hdu(n, cols)
    )
    url = f"{base}/wide_table.fits"
    since = _mark(log)
    got = T.read(url, hdu=1, columns=["ID"], row_slice=(100, 200))
    _same_table(got, T.read(str(path), hdu=1, columns=["ID"], row_slice=(100, 200)))
    fetched = sum(h[2] for h in _hits(log, "/wide_table.fits", since))
    # 100 cells of 4 bytes (one request each) instead of 7 MB of rows.
    assert fetched < 2 * 64 * 1024 + 100 * 4


def test_legacy_a3dtable_is_read_partially(server, www):
    """XTENSION='A3DTABLE' is a binary table to the partial planner too."""
    import torchfits.table as T

    base, log = server
    n = 300
    cols: list[tuple[str, str, object]] = [
        ("BLOB", "70000B", np.zeros((n, 70000), np.uint8)),
        ("ID", "1J", (np.arange(n) * 7).astype(">i4")),
    ]
    blob = image_hdu(np.zeros((0,), np.int16), primary=True) + bintable_hdu(n, cols)
    blob = blob.replace(b"XTENSION= 'BINTABLE'", b"XTENSION= 'A3DTABLE'", 1)
    path = www / "a3d_table.fits"
    path.write_bytes(blob)
    url = f"{base}/a3d_table.fits"
    since = _mark(log)
    got = T.read(url, hdu=1, columns=["ID"], row_slice=(100, 200))
    assert got.column("ID").to_pylist() == [7 * i for i in range(100, 200)]
    fetched = sum(h[2] for h in _hits(log, "/a3d_table.fits", since))
    assert fetched < 2 * 64 * 1024 + 100 * 4


def test_random_groups_read_matches_the_local_read(server, www):
    """A random-groups primary read over HTTP is the local read."""
    from test_random_groups import groups_file

    rng = np.random.default_rng(3)
    params = rng.standard_normal((40, 3)).astype(np.float32)
    data = rng.standard_normal((40, 2, 5)).astype(np.float32)
    path = www / "groups.fits"
    path.write_bytes(
        groups_file(params, data, ["UU", "VV", "DATE"], PZERO3=2450000.5)
        + image_hdu(np.zeros((30, 30), np.float32), primary=False, extname="EXT")
    )
    base, _log = server
    remote = torchfits.read(f"{base}/groups.fits", hdu=0)
    local = torchfits.read(str(path), hdu=0)
    assert remote.parnames == local.parnames
    assert np.array_equal(remote.data.numpy(), local.data.numpy())
    assert np.array_equal(remote.par_array.numpy(), local.par_array.numpy())
    assert torchfits.read_hdu_type(f"{base}/groups.fits", 0) == "RANDOM_GROUPS"


def test_ascii_table_read_matches(server, www):
    import torchfits.table as T

    base, _log = server
    path = www / "ascii.fits"
    T.write(
        str(path),
        {"a": np.arange(5000, dtype=np.int32), "b": np.arange(5000) / 4.0},
        table_type="ascii",
        overwrite=True,
    )
    url = f"{base}/ascii.fits"
    for kwargs in (
        {},
        {"row_slice": (100, 200)},
        {"columns": ["b"], "where": "a < 10"},
    ):
        _same_table(T.read(url, hdu=1, **kwargs), T.read(str(path), hdu=1, **kwargs))


# ---------------------------------------------------------------------------
# errors and edge cases
# ---------------------------------------------------------------------------


def test_missing_remote_file_error_names_url_and_status(server):
    base, _log = server
    url = f"{base}/nope.fits"
    for call in (
        lambda: torchfits.read_header(url),
        lambda: torchfits.read(url),
        lambda: torchfits.read_subset(url, 0, 0, 0, 2, 2),
    ):
        with pytest.raises(OSError) as info:
            call()
        assert url in str(info.value) and "404" in str(info.value)


def test_non_ascii_url_is_percent_encoded(server, www, mef):
    base, _log = server
    shutil.copy(mef, www / "ünïcode é.fits")
    url = f"{base}/ünïcode é.fits"
    _same(
        torchfits.read_subset(url, 0, 1, 2, 30, 40),
        torchfits.read_subset(str(mef), 0, 1, 2, 30, 40),
    )


def test_remote_rewrite_is_read_as_the_new_file(server, www, monkeypatch):
    base, _log = server
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    path = www / "changing.fits"
    first = np.arange(300 * 400, dtype=np.int32).reshape(300, 400)
    path.write_bytes(image_hdu(first, primary=True))
    url = f"{base}/changing.fits"
    _same(
        torchfits.read_subset(url, 0, 0, 250, 10, 260),
        torchfits.read_subset(str(path), 0, 0, 250, 10, 260),
    )
    reader = torchfits.open_subset_reader(url, hdu=0)
    _same(reader(0, 0, 5, 5), torchfits.read_subset(str(path), 0, 0, 0, 5, 5))
    second = first[::-1].copy() * 3
    path.write_bytes(image_hdu(second, primary=True))
    got = torchfits.read_subset(url, 0, 0, 250, 10, 260)
    _same(got, torchfits.read_subset(str(path), 0, 0, 250, 10, 260))
    # A long-lived reader sees the change on its next fetch (If-Range) and
    # reads the new version, never a mix of the two.
    _same(
        reader(0, 100, 400, 140), torchfits.read_subset(str(path), 0, 0, 100, 400, 140)
    )
    reader.close()


def test_server_without_range_support_falls_back(server, www, mef):
    base, log = server
    shutil.copy(mef, www / "plain.fits")
    since = _mark(log)
    url = f"{base}/norange/plain.fits"
    _same(
        torchfits.read_subset(url, 1, 0, 0, 20, 20),
        torchfits.read_subset(str(mef), 1, 0, 0, 20, 20),
    )
    statuses = [h[1] for h in _hits(log, "/plain.fits", since)]
    assert 200 in statuses


def test_remote_scan_fetches_window_by_window(server, catalog, monkeypatch):
    import pyarrow as pa
    import torchfits.table as T
    from torchfits._io_engine import remote_partial

    base, log = server
    url = f"{base}/catalog.fits"
    # One batch per window, so the scan crosses many windows.
    monkeypatch.setattr(remote_partial, "SCAN_WINDOW_BYTES", 1)
    kwargs = {"columns": ["INT", "VJ"], "row_slice": (50, 20_050), "batch_size": 1500}
    since = _mark(log)
    batches = T.scan(url, hdu=1, **kwargs)
    first = next(batches)
    early = sum(h[2] for h in _hits(log, "/catalog.fits", since))
    rest = list(batches)
    total = sum(h[2] for h in _hits(log, "/catalog.fits", since))
    # The first batch needed the headers and (at most) two windows of rows.
    assert early < total / 3
    local = list(T.scan(str(catalog), hdu=1, **kwargs))
    assert len(local) == 1 + len(rest)
    for got, want in zip([first, *rest], local, strict=True):
        _same_table(pa.Table.from_batches([got]), pa.Table.from_batches([want]))
    torch_kwargs = {
        "columns": ["LONG", "VE"],
        "row_slice": (7, 9_000),
        "batch_size": 1000,
    }
    for got, want in zip(
        T.scan_torch(url, hdu=1, **torch_kwargs),
        T.scan_torch(str(catalog), hdu=1, **torch_kwargs),
        strict=True,
    ):
        _same_columns(got, want)


def test_read_variants_match(server, images, mef):
    base, log = server
    url = f"{base}/images.fits"
    _same(torchfits.read(url, hdu=None), torchfits.read(str(images), hdu=None))
    for got, want in zip(
        torchfits.read(url, hdu=["U16", 5]),
        torchfits.read(str(images), hdu=["U16", 5]),
        strict=True,
    ):
        _same(got, want)
    for got, want in zip(
        torchfits.read_hdus(url, ["I8", 9]),
        torchfits.read_hdus(str(images), ["I8", 9]),
        strict=True,
    ):
        _same(got, want)
    data, header = torchfits.read(url, hdu="F64", return_header=True)
    ref, ref_header = torchfits.read(str(images), hdu="F64", return_header=True)
    _same(data, ref)
    assert dict(header) == dict(ref_header)
    _same(torchfits.read(f"{base}/mef.fits"), torchfits.read(str(mef)))


def test_concurrent_cutouts_from_threads_match(server, compressed):
    from concurrent.futures import ThreadPoolExecutor

    base, _log = server
    url = f"{base}/compressed.fits"
    boxes = [
        (x, y, x + 37, y + 29) for x in range(0, 300, 60) for y in range(0, 220, 50)
    ]
    with torchfits.open_subset_reader(url, hdu="RICE16") as reader:
        with ThreadPoolExecutor(6) as pool:
            shared = list(pool.map(lambda b: reader(*b), boxes))
            single = list(
                pool.map(lambda b: torchfits.read_subset(url, "HCOMP", *b), boxes)
            )
    for box, got in zip(boxes, shared, strict=True):
        _same(got, torchfits.read_subset(str(compressed), "RICE16", *box))
    for box, got in zip(boxes, single, strict=True):
        _same(got, torchfits.read_subset(str(compressed), "HCOMP", *box))


_CHILD = """
import sys
import torchfits
from torchfits import http_util
http_util._resolve_public_addrs = lambda url: ("127.0.0.1",)
url, local, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
for i in range(12):
    x = (seed * 37 + i * 53) % 300
    y = (seed * 11 + i * 41) % 220
    got = torchfits.read_subset(url, "RICE32", x, y, x + 25, y + 21)
    want = torchfits.read_subset(local, "RICE32", x, y, x + 25, y + 21)
    assert got.dtype == want.dtype and bool((got == want).all()), (x, y)
print("ok")
"""


def test_processes_sharing_one_cache_read_correctly(server, compressed, tmp_path):
    import os
    import subprocess
    import sys

    base, _log = server
    url = f"{base}/compressed.fits"
    env = {**os.environ, "TORCHFITS_RANGE_CACHE": str(tmp_path / "shared")}
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _CHILD, url, str(compressed), str(seed)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for seed in range(3)
    ]
    for proc in procs:
        out, err = proc.communicate(timeout=300)
        assert proc.returncode == 0, err[-2000:]
        assert out.strip() == "ok"


def test_early_hdu_reads_do_not_walk_the_whole_file(server, www):
    base, log = server
    blob = image_hdu(np.arange(100, dtype=np.int16).reshape(10, 10), primary=True)
    for i in range(12):
        # 200 kB per extension: each header is its own read-ahead window.
        blob += image_hdu(
            np.full((250, 200), i, dtype=np.float32), primary=False, extname=f"E{i}"
        )
    path = www / "many.fits"
    path.write_bytes(blob)
    url = f"{base}/many.fits"
    since = _mark(log)
    _same(torchfits.read(url, hdu=1), torchfits.read(str(path), hdu=1))
    assert dict(torchfits.read_header(url, 2)) == dict(
        torchfits.read_header(str(path), 2)
    )
    early = len(_hits(log, "/many.fits", since))
    assert early <= 4
    # Counting HDUs, or finding a name, walks the rest.
    assert torchfits.read_num_hdus(url) == 13
    _same(torchfits.read(url, hdu="E11"), torchfits.read(str(path), hdu="E11"))
    assert len(_hits(log, "/many.fits", since)) > early


def test_cold_primary_read_is_one_request(server, www):
    import torchfits.table as T

    base, log = server
    array = (np.arange(1200 * 1500) % 9973).astype(np.float32).reshape(1200, 1500)
    path = www / "primary_big.fits"
    path.write_bytes(image_hdu(array, primary=True))
    url = f"{base}/primary_big.fits"
    since = _mark(log)
    _same(torchfits.read(url), torchfits.read(str(path)))
    hits = _hits(log, "/primary_big.fits", since)
    # The opening request streams the whole HDU: one round trip.
    assert len(hits) == 1
    assert hits[0][4] == "bytes=0-"
    # A table behind an empty primary, read whole, streams too.
    n = 50_000
    cols: list[tuple[str, str, object]] = [
        ("A", "1D", np.arange(n, dtype=">f8")),
        ("B", "1J", np.arange(n, dtype=">i4")),
    ]
    tpath = www / "stream_table.fits"
    tpath.write_bytes(
        image_hdu(np.zeros((0,), np.int16), primary=True) + bintable_hdu(n, cols)
    )
    since = _mark(log)
    _same_table(T.read(f"{base}/stream_table.fits", hdu=1), T.read(str(tpath), hdu=1))
    assert len(_hits(log, "/stream_table.fits", since)) == 1
    # A cutout does not stream: it never reads past what it needs.
    since = _mark(log)
    _same(
        torchfits.read_subset(url, 0, 0, 0, 5, 5),
        torchfits.read_subset(str(path), 0, 0, 0, 5, 5),
    )


def test_remote_scan_survives_concurrent_fills_of_the_same_file(
    server, catalog, monkeypatch
):
    import threading

    import pyarrow as pa
    import torchfits.table as T
    from torchfits._io_engine import remote_partial

    base, _log = server
    url = f"{base}/catalog.fits"
    monkeypatch.setattr(remote_partial, "SCAN_WINDOW_BYTES", 1)
    stop = threading.Event()
    errors: list[BaseException] = []

    def filler() -> None:
        start = 20_000
        while not stop.is_set() and start < 29_900:
            try:
                T.read(url, hdu=1, columns=["SHORT"], row_slice=(start, start + 50))
            except BaseException as exc:  # noqa: BLE001 - reported below
                errors.append(exc)
                return
            start += 97

    thread = threading.Thread(target=filler)
    thread.start()
    try:
        kwargs = {
            "columns": ["INT", "NAME"],
            "row_slice": (0, 15_000),
            "batch_size": 500,
        }
        got = list(T.scan(url, hdu=1, **kwargs))
    finally:
        stop.set()
        thread.join()
    assert not errors
    want = list(T.scan(str(catalog), hdu=1, **kwargs))
    assert len(got) == len(want)
    _same_table(pa.Table.from_batches(got), pa.Table.from_batches(want))


def test_remote_scan_never_reads_a_window_its_prefetch_only_staged(
    server, catalog, monkeypatch
):
    # The prefetch of window i runs on its own thread and may stage (in
    # memory) window i's bytes right after the consumer's commit_staged()
    # and before its ensure(); that ensure must still write them to the
    # sparse file the native reader opens, or the window reads as holes
    # (zeros) -- silently. Injected here deterministically, every window.
    import pyarrow as pa
    import torchfits.table as T
    from torchfits._io_engine import remote_partial

    base, _log = server
    url = f"{base}/catalog.fits"
    monkeypatch.setattr(remote_partial, "SCAN_WINDOW_BYTES", 1)
    real_prefetch = remote_partial.RemoteScan._prefetch
    real_ensure = remote_partial.ensure_table_rows
    pending: dict[tuple[int, int], remote_partial.RemoteScan] = {}
    raced: list[tuple[int, int]] = []

    def record_prefetch(self, a: int, b: int) -> None:
        pending[(a, b)] = self

    def ensure_after_late_prefetch(local, index, **kwargs):
        rows = kwargs.get("row_ranges")
        if not kwargs.get("defer") and rows is not None and len(rows) == 1:
            scan = pending.pop(tuple(rows[0]), None)
            if scan is not None:
                real_prefetch(scan, *rows[0])  # lands after commit_staged()
                raced.append(tuple(rows[0]))
        return real_ensure(local, index, **kwargs)

    monkeypatch.setattr(remote_partial.RemoteScan, "_prefetch", record_prefetch)
    monkeypatch.setattr(remote_partial, "ensure_table_rows", ensure_after_late_prefetch)
    kwargs = {
        "columns": ["INT", "NAME", "VJ", "QD"],
        "row_slice": (0, 2000),
        "batch_size": 500,
    }
    got = list(T.scan(url, hdu=1, **kwargs))
    assert raced  # the race was injected
    want = list(T.scan(str(catalog), hdu=1, **kwargs))
    _same_table(pa.Table.from_batches(got), pa.Table.from_batches(want))


def test_remote_scan_is_exact_with_a_fill_between_every_batch(
    server, catalog, monkeypatch
):
    # Deterministic form of the concurrent-fill test: between two batches of
    # a window another read of the same URL fills other ranges of the cache
    # file under the scan's open native reader (and its staged prefetch).
    import pyarrow as pa
    import torchfits.table as T
    from torchfits._io_engine import remote_partial

    base, _log = server
    url = f"{base}/catalog.fits"
    monkeypatch.setattr(remote_partial, "SCAN_WINDOW_BYTES", 400 * 1024)
    kwargs = {
        "columns": ["INT", "NAME", "VJ", "QD"],
        "row_slice": (0, 6000),
        "batch_size": 500,
    }
    got = []
    fill = 20_000
    for batch in T.scan(url, hdu=1, **kwargs):
        got.append(batch)
        T.read(url, hdu=1, columns=["SHORT", "VE"], row_slice=(fill, fill + 40))
        fill += 211
    want = list(T.scan(str(catalog), hdu=1, **kwargs))
    assert [b.num_rows for b in got] == [b.num_rows for b in want]
    _same_table(pa.Table.from_batches(got), pa.Table.from_batches(want))


@pytest.mark.parametrize("backend", ["auto", "torch"])
@pytest.mark.parametrize("where", [None, "INT > 300"])
def test_eager_remote_scans_survive_a_fill_between_batches(
    server, catalog, backend, where
):
    # where= scans (and backend="torch") localize their rows up front and run
    # the handle readers over the cache file: a fill by another read of the
    # URL between two batches must be retried there, not raised.
    import pyarrow as pa
    import torchfits.table as T

    base, _log = server
    url = f"{base}/catalog.fits"
    kwargs = {
        "columns": ["INT", "NAME", "VJ", "QD"],
        "row_slice": (0, 6000),
        "batch_size": 500,
        "where": where,
        "backend": backend,
    }
    got = []
    fill = 20_000
    for batch in T.scan(url, hdu=1, **kwargs):
        got.append(batch)
        T.read(url, hdu=1, columns=["SHORT", "VE"], row_slice=(fill, fill + 40))
        fill += 211
    want = list(T.scan(str(catalog), hdu=1, **kwargs))
    assert len(got) == len(want) > 1
    _same_table(pa.Table.from_batches(got), pa.Table.from_batches(want))


def test_remote_scan_resumes_a_window_after_a_fill_race(server, catalog):
    from torchfits._io_engine import remote_partial

    base, _log = server
    scan = remote_partial.remote_scan(
        f"{base}/catalog.fits", 1, columns=["INT"], row_slice=(0, 3000), batch_size=1000
    )
    assert scan is not None and scan.window >= 3000  # one window
    calls: list[tuple[int, int]] = []

    def run(rows: tuple[int, int]):
        calls.append(rows)
        a, b = rows
        for start in range(a, b, 1000):
            if len(calls) == 1 and start == 2000:
                raise RuntimeError(
                    "FITS file was replaced on disk after this handle was opened"
                )
            yield {"rows": list(range(start, min(b, start + 1000)))}

    batches = list(scan.iterate(run, (0, 3000)))
    assert [b["rows"][0] for b in batches] == [0, 1000, 2000]
    # Resumed after the two batches already yielded, not from the start.
    assert calls == [(0, 3000), (2000, 3000)]


@pytest.mark.parametrize("fn", ["read", "read_subset", "read_header", "table"])
def test_partial_read_errors_never_carry_url_signatures(server, fn):
    """Errors of partial reads name the URL redacted (review M1)."""
    import traceback

    base, _log = server
    url = (
        f"{base}/missing.fits?X-Amz-Credential=AKIDSECRET&X-Amz-Signature=TOPSECRETSIG"
    )
    calls = {
        "read": lambda: torchfits.read(url),
        "read_subset": lambda: torchfits.read_subset(url, 0, 0, 0, 2, 2),
        "read_header": lambda: torchfits.read_header(url),
        "table": lambda: torchfits.table.read(url, hdu=1),
    }
    with pytest.raises(OSError) as info:
        calls[fn]()
    text = "".join(traceback.format_exception(info.value))
    assert "TOPSECRETSIG" not in text and "AKIDSECRET" not in text
    assert "missing.fits" in str(info.value)


def test_p_descriptors_are_unsigned_heap_offsets():
    """A 'P' descriptor's heap offset beyond 2**31 is unsigned (review LOW)."""
    import struct

    from torchfits._fits_structure import HduExtent
    from torchfits._io_engine import remote_partial as rp

    rowbytes, data_start = 8, 2880
    rows = struct.pack(">II", 3, 0x8000_0000)  # 3 int32 at heap + 2 GiB

    class _Entry:
        size = 1 << 34

        def read(self, offset, n):
            assert offset == data_start
            return rows[:n]

    cards = {
        "NAXIS1": b"8",
        "NAXIS2": b"1",
        "TFIELDS": b"1",
        "TFORM1": b"'1PJ(3)  '",
        "TTYPE1": b"'V       '",
        "XTENSION": b"'BINTABLE'",
    }
    hdu = rp.Hdu(HduExtent(1, 0, data_start, rowbytes, cards))
    spans = rp.heap_spans(_Entry(), hdu, rp.binary_columns(hdu), [(0, 1)])
    heap = data_start + rowbytes
    assert spans == [(heap + 0x8000_0000, heap + 0x8000_0000 + 12)]


# ---------------------------------------------------------------------------
# On the read path: retries with backoff, typed errors
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def faulty(www) -> tuple[Path, np.ndarray]:
    data = np.random.default_rng(11).standard_normal((512, 1024)).astype(np.float32)
    path = www / "faulty.fits"
    path.write_bytes(image_hdu(data, primary=True))
    return path, data


@pytest.fixture
def no_backoff(monkeypatch):
    from torchfits._sources import base as source_base

    delays: list[float] = []
    monkeypatch.setattr(source_base, "sleep", delays.append)
    return delays


@pytest.mark.parametrize(
    "fault",
    [
        "status=503&times=1",
        "status=429&retry_after=0.2&times=1",
        "status=503&times=2",
        "drop=100000&times=1",
        "drop=1000&times=1",
    ],
)
@pytest.mark.parametrize("op", ["read", "cutout"])
def test_transient_failures_of_partial_reads_are_retried(
    server, faulty, no_backoff, fault, op
):
    base, log = server
    path, data = faulty
    url = f"{base}/faulty.fits?k={op}-{fault}&{fault}"
    if op == "read":
        got = torchfits.read(url)
        np.testing.assert_array_equal(np.asarray(got), data)
    else:
        got = torchfits.read_subset(url, 0, 100, 50, 300, 250)
        np.testing.assert_array_equal(np.asarray(got), data[50:250, 100:300])
    if "retry_after" in fault:
        assert no_backoff[:1] == [0.2]  # the server's Retry-After wins
    if "status" in fault:
        assert len(no_backoff) == int(fault.rsplit("times=", 1)[1])
    # Never a fallback to the whole-file path: every request was ranged.
    assert all(h[4] != "-" for h in _hits(log, "faulty.fits") if "k=" + op in h[0])


def test_a_stalled_partial_read_times_out_and_is_retried(
    server, faulty, no_backoff, monkeypatch
):
    base, _log = server
    path, data = faulty
    monkeypatch.setenv("TORCHFITS_HTTP_TIMEOUT", "1")
    url = f"{base}/faulty.fits?k=stall&stall=3&times=1"
    np.testing.assert_array_equal(np.asarray(torchfits.read(url)), data)
    assert len(no_backoff) == 1


def test_persistent_partial_read_failures_are_typed_errors(server, faulty, no_backoff):
    from torchfits._sources.base import TransientFetchError

    base, log = server
    url = f"{base}/faulty.fits?k=always&status=500&times=-1"
    with pytest.raises(TransientFetchError, match="HTTP 500"):
        torchfits.read(url)
    assert len(no_backoff) == 3  # TORCHFITS_FETCH_RETRIES default
    with pytest.raises(FileNotFoundError, match="404"):
        torchfits.read(f"{base}/absent.fits")
    for code in (401, 403):
        with pytest.raises(PermissionError, match=str(code)):
            torchfits.read_subset(
                f"{base}/faulty.fits?k=auth{code}&status={code}&times=-1",
                0,
                0,
                0,
                2,
                2,
            )


def test_cold_primary_header_is_one_small_pooled_request(server, faulty, monkeypatch):
    """A header-only read of HDU 0 is one ranged GET of at most eight blocks,
    sent on a keep-alive connection (no urllib opener), and a redirected
    URL is still followed (item 5)."""
    from torchfits._io_engine import remote_partial

    base, log = server

    def no_opener():
        raise AssertionError("the first ranged GET went through urllib")

    monkeypatch.setattr(range_fetch, "build_http_opener", no_opener)
    mark = _mark(log)
    header = torchfits.read_header(f"{base}/faulty.fits?k=hdr", 0)
    assert header["NAXIS1"] == 1024
    # The server logs a request after answering it: wait for the line.
    range_server.wait_log(log, mark + 1)
    hits = _hits(log, "faulty.fits?k=hdr", mark)
    assert len(hits) == 1 and hits[0][2] <= remote_partial.HEADER_PROBE_BYTES
    monkeypatch.undo()
    monkeypatch.setattr(http_util, "_resolve_public_addrs", lambda url: ("127.0.0.1",))
    path, data = faulty
    got = torchfits.read_subset(f"{base}/redirect/faulty.fits?k=redir", 0, 0, 0, 4, 4)
    np.testing.assert_array_equal(np.asarray(got), data[:4, :4])


@pytest.fixture(scope="module")
def ztable(www) -> Path:
    """A tile-compressed table (ZTABLE): 200 tiles of 500 rows, three columns."""
    rng = np.random.default_rng(11)
    n = 100_000
    path = www / "ztable.fits"
    torchfits.table.write(
        str(path),
        {
            "ID": np.arange(n, dtype=np.int64),
            "FLUX": rng.normal(size=n).astype(np.float32),
            "MAG": rng.uniform(10, 25, n).astype(np.float64),
        },
        compress="GZIP_1",
        tile_rows=500,
        overwrite=True,
    )
    return path


def test_compressed_table_window_fetches_only_its_tiles(server, ztable):
    """A row window of a remote ZTABLE fetches the descriptor rows and the
    heap blocks of the tiles and columns it needs, not the whole file."""
    import torchfits.table as T

    base, log = server
    url = f"{base}/ztable.fits"
    window = (40_250, 41_250)  # rows of 3 tiles
    since = _mark(log)
    got = T.read(url, hdu=1, columns=["FLUX"], row_slice=window)
    assert got.equals(T.read(str(ztable), hdu=1, columns=["FLUX"], row_slice=window))
    fetched = sum(h[2] for h in _hits(log, "/ztable.fits", since))
    assert fetched < ztable.stat().st_size / 10, (fetched, ztable.stat().st_size)

    # The other read paths decode the same rows from the sparse copy.
    torch_cols = T.read_torch(url, hdu=1, columns=["ID", "MAG"], row_slice=window)
    local_cols = T.read_torch(
        str(ztable), hdu=1, columns=["ID", "MAG"], row_slice=window
    )
    for name in ("ID", "MAG"):
        assert torch_cols[name].equal(local_cols[name])
    scanned = [
        b.column("ID").to_pylist()
        for b in T.scan(url, hdu=1, columns=["ID"], row_slice=window, batch_size=300)
    ]
    assert sum(scanned, []) == list(range(*window))
    root = torchfits.read(url, hdu=1, columns=["ID"], row_slice=window)
    assert root["ID"].tolist() == list(range(*window))
    where = T.read(url, hdu=1, columns=["ID"], where="MAG < 12", row_slice=window)
    assert where.equals(
        T.read(str(ztable), hdu=1, columns=["ID"], where="MAG < 12", row_slice=window)
    )
    # A whole-table read still matches.
    assert T.read(url, hdu=1).equals(T.read(str(ztable), hdu=1))


def test_where_scan_with_shape_cells_survives_fill_races(server, catalog, monkeypatch):
    """A remote ``scan(where=, shape_cells=True)`` whose native filter is
    refused by a range-cache fill race (another reader filling the same
    cache file) resumes and yields exactly the rows of a local scan: it falls
    back to the evaluator at the refused window."""
    import pyarrow as pa

    import torchfits._C as cpp
    import torchfits.table as T

    base, _log = server
    url = f"{base}/catalog.fits"
    kwargs = dict(
        hdu=1,
        columns=["INT", "VEC"],
        where="INT > 3000",
        row_slice=(0, 9000),
        batch_size=2000,
        shape_cells=True,
    )

    def table(batches):
        return pa.Table.from_batches(list(batches)).combine_chunks()

    expected = table(T.scan(str(catalog), **kwargs))
    assert expected.column("VEC").type.list_size == 2  # TDIM (3,2): shaped
    race = RuntimeError("FITS file was replaced on disk after this handle was opened")
    calls = []
    real = cpp.read_fits_table_filtered_raw

    def flaky(*args, **kw):
        calls.append(args)
        if len(calls) == 2:
            raise race
        return real(*args, **kw)

    monkeypatch.setattr(cpp, "read_fits_table_filtered_raw", flaky)
    got = table(T.scan(url, **kwargs))
    assert got.equals(expected)
    assert len(calls) == 2
