"""Crafted inputs for the CFITSIO fixes carried in extern/patches/.

Each case below is a file that crashed or read out of bounds in the vendored
cfitsio-4.7.0 (SIGFPE, SIGSEGV, stack smashing, or an AddressSanitizer
report) and now fails with a Python exception, or reads correctly. The
crafted reads run in a child interpreter so that a regression shows up as a
failed test with the child's signal instead of killing the test session.
Under the sanitizer workflow the child inherits LD_PRELOAD, so an
out-of-bounds read that happens to return garbage still fails there.

Each test names the extern/patches/ file whose fix it covers.
"""

from __future__ import annotations

import struct
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch

import torchfits

# --------------------------------------------------------------------------
# FITS building blocks


def _card(key: str, value: str | int | bool | None = None) -> bytes:
    if value is None:
        text = key
    elif isinstance(value, bool):
        text = f"{key:<8}= {'T' if value else 'F':>20}"
    elif isinstance(value, str):
        text = f"{key:<8}= {value!r:<20}"
    else:
        text = f"{key:<8}= {value:>20}"
    return text.ljust(80).encode("ascii")


def _header(cards: list[bytes]) -> bytes:
    payload = b"".join([*cards, _card("END")])
    return payload.ljust((len(payload) + 2879) // 2880 * 2880, b" ")


def _pad(data: bytes, fill: bytes = b"\0") -> bytes:
    return data.ljust((len(data) + 2879) // 2880 * 2880, fill)


_PRIMARY_NULL = _header(
    [
        _card("SIMPLE", True),
        _card("BITPIX", 8),
        _card("NAXIS", 0),
        _card("EXTEND", True),
    ]
)


def _parse_hdus(buf: bytes) -> list[tuple[int, dict[str, str]]]:
    """(data start, cards) for every HDU."""
    hdus = []
    pos = 0
    while pos < len(buf):
        cards: dict[str, str] = {}
        done = False
        while not done:
            block = buf[pos : pos + 2880]
            pos += 2880
            for i in range(36):
                card = block[i * 80 : (i + 1) * 80].decode("ascii")
                key = card[:8].strip()
                if key == "END":
                    done = True
                    break
                if card[8:10] == "= ":
                    value = card[10:].split("/")[0].strip()
                    cards[key] = value.strip("'").strip()
        hdus.append((pos, cards))
        naxis = int(cards.get("NAXIS", 0))
        size = 0
        if naxis:
            count = 1
            for i in range(1, naxis + 1):
                count *= int(cards[f"NAXIS{i}"])
            size = (
                abs(int(cards["BITPIX"])) // 8 * (int(cards.get("PCOUNT", 0)) + count)
            )
        pos += (size + 2879) // 2880 * 2880
    return hdus


def _run_child(code: str, *args: str, cwd: Path | None = None) -> str:
    """Run `code` in a fresh interpreter; fail on any signal or traceback."""
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), *args],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=cwd,
    )
    assert result.returncode == 0, (
        f"child exited with {result.returncode} "
        f"(negative = killed by that signal)\n{result.stdout}\n{result.stderr}"
    )
    return result.stdout


# A read that must fail with an exception, not a crash or a silent result.
_EXPECT_ERROR = """
import sys
import torchfits
try:
    result = torchfits.read(sys.argv[1], hdu=int(sys.argv[2]))
except (RuntimeError, OSError, ValueError) as exc:
    print("RAISED", type(exc).__name__, exc)
else:
    print("READ", tuple(result.shape))
"""


def _assert_read_raises(target: str, hdu: int = 0, cwd: Path | None = None) -> str:
    out = _run_child(_EXPECT_ERROR, target, str(hdu), cwd=cwd)
    assert out.startswith("RAISED"), out
    return out


# --------------------------------------------------------------------------
# Tile-compressed images (RICE_1, HCOMPRESS_1)


def _compressed_tile(path: Path) -> tuple[int, int, int, str]:
    """(descriptor position, tile length, tile heap position, TFORM)."""
    buf = path.read_bytes()
    data_start, cards = next(h for h in _parse_hdus(buf) if h[1].get("ZIMAGE") == "T")
    assert cards["TTYPE1"] == "COMPRESSED_DATA", cards
    tform = cards["TFORM1"]
    code = ">qq" if "Q" in tform else ">ii"
    length, offset = struct.unpack_from(code, buf, data_start)
    heap = data_start + int(
        cards.get("THEAP", int(cards["NAXIS1"]) * int(cards["NAXIS2"]))
    )
    return data_start, length, heap + offset, tform


def _write_compressed(path: Path, dtype: torch.dtype, algorithm: str) -> Path:
    data = (torch.arange(64 * 64) % 97 * 3).reshape(64, 64).to(dtype)
    torchfits.write(str(path), data, compress=algorithm, tile_shape=(64, 64))
    return path


def _truncate_tile(path: Path) -> None:
    descriptor, length, _, tform = _compressed_tile(path)
    code = ">qq" if "Q" in tform else ">ii"
    buf = bytearray(path.read_bytes())
    _, offset = struct.unpack_from(code, buf, descriptor)
    # Half the compressed bytes: the decoder needs the rest and, unpatched,
    # read on past the end of the tile buffer to find them.
    struct.pack_into(code, buf, descriptor, length // 2, offset)
    path.write_bytes(bytes(buf))


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int16, torch.int32])
def test_truncated_rice_tile_raises(tmp_path: Path, dtype: torch.dtype) -> None:
    """ricecomp-input-bounds: uint8/int16/int32 exercise fits_rdecomp_byte,
    fits_rdecomp_short and fits_rdecomp."""
    path = _write_compressed(tmp_path / "rice.fits", dtype, "RICE_1")
    _truncate_tile(path)
    _assert_read_raises(str(path), hdu=1)


@pytest.mark.parametrize("dtype", [torch.int16, torch.int32])
def test_truncated_hcompress_tile_raises(tmp_path: Path, dtype: torch.dtype) -> None:
    """hdecompress-input-bounds: int16 -> fits_hdecompress, int32 ->
    fits_hdecompress64."""
    path = _write_compressed(tmp_path / "hcomp.fits", dtype, "HCOMPRESS_1")
    _truncate_tile(path)
    _assert_read_raises(str(path), hdu=1)


@pytest.mark.parametrize("dtype", [torch.int16, torch.int32])
def test_hcompress_tile_with_zero_ny_raises(tmp_path: Path, dtype: torch.dtype) -> None:
    """hdecompress-input-bounds: an H-compress stream is magic(2) nx(4) ny(4)
    ...; ny == 0 divided by zero in decode() (SIGFPE on x86)."""
    path = _write_compressed(tmp_path / "hcomp-ny0.fits", dtype, "HCOMPRESS_1")
    _, _, tile, _ = _compressed_tile(path)
    buf = bytearray(path.read_bytes())
    assert buf[tile : tile + 2] == b"\xdd\x99"
    buf[tile + 6 : tile + 10] = b"\0\0\0\0"
    path.write_bytes(bytes(buf))
    _assert_read_raises(str(path), hdu=1)


@pytest.mark.parametrize("algorithm", ["GZIP_1", "GZIP_2"])
def test_truncated_gzip_tile_raises(tmp_path: Path, algorithm: str) -> None:
    """zcompress-truncated-input: uncompress2mem_from_mem grew its output
    buffer forever once a truncated tile ran out of input (the read hung)."""
    path = _write_compressed(tmp_path / "gzip.fits", torch.int32, algorithm)
    _truncate_tile(path)
    _assert_read_raises(str(path), hdu=1)


_EXPECT_NUM_HDUS_ERROR = """
import sys
import torchfits
try:
    n = torchfits.read_num_hdus(sys.argv[1])
except (RuntimeError, OSError, ValueError) as exc:
    print("RAISED", type(exc).__name__, exc)
else:
    print("COUNTED", n)
"""


@pytest.mark.parametrize(("znaxis1", "ztile1"), [(0, 1), (-5, 1), (48, -16)])
def test_compressed_image_without_tiles_raises(
    tmp_path: Path, znaxis1: int, ztile1: int
) -> None:
    """znaxis-zero-tiles: ZNAXIS1 = 0 with ZTILE1 = 1 made the tile count 0 and
    imcomp_get_compressed_image_par divided LONG_MAX by it (SIGFPE) as soon as
    the HDU was opened -- even counting HDUs crashed (found by the fuzz lane)."""
    path = _write_compressed(tmp_path / "ztiles.fits", torch.int16, "RICE_1")
    buf = bytearray(path.read_bytes())
    for key, value in (("ZNAXIS1", znaxis1), ("ZTILE1", ztile1)):
        at = buf.index(f"{key:<8}=".encode())
        buf[at : at + 80] = _card(key, value).ljust(80)
    path.write_bytes(bytes(buf))
    out = _run_child(_EXPECT_NUM_HDUS_ERROR, str(path))
    assert out.startswith("RAISED"), out
    _assert_read_raises(str(path), hdu=1)


def test_intact_compressed_tiles_still_read(tmp_path: Path) -> None:
    """The decoder checks must not reject valid tiles."""
    for algorithm in ("RICE_1", "HCOMPRESS_1", "GZIP_1", "GZIP_2"):
        for dtype in (torch.int16, torch.int32):
            path = _write_compressed(
                tmp_path / f"{algorithm}-{dtype}.fits", dtype, algorithm
            )
            expected = (torch.arange(64 * 64) % 97 * 3).reshape(64, 64).to(dtype)
            assert torch.equal(torchfits.read(str(path), hdu=1), expected)


# --------------------------------------------------------------------------
# Images with many axes


def _write_many_axis_image(path: Path, naxis: int) -> Path:
    cards = [_card("SIMPLE", True), _card("BITPIX", 16), _card("NAXIS", naxis)]
    cards += [_card(f"NAXIS{i}", 1) for i in range(1, naxis + 1)]
    path.write_bytes(_header(cards) + _pad(b"\0\1"))
    return path


def test_image_section_of_many_axis_image_raises(tmp_path: Path) -> None:
    """copy-image-section-naxis: fits_copy_image_section (extended syntax
    "[a:b,c:d]") read all NAXISn into a 9-element stack array before
    rejecting NAXIS > 4."""
    path = _write_many_axis_image(tmp_path / "axes60.fits", 60)
    out = _assert_read_raises(f"{path}[1:1,1:1]")
    assert "dimensions" in out


@pytest.mark.parametrize("naxis", [100, 999])
def test_image_with_more_axes_than_cfitsio_caches_raises(
    tmp_path: Path, naxis: int
) -> None:
    """image-naxis-cache: ffpinit cached every NAXISn in
    FITSfile.imgnaxis[99]."""
    path = _write_many_axis_image(tmp_path / f"axes{naxis}.fits", naxis)
    out = _assert_read_raises(str(path))
    assert "NAXIS > 99" in out


def test_ten_axis_image_reads_raise(tmp_path: Path) -> None:
    """getcol-ndim: fits_read_subset/fits_read_pix walked NAXIS > 9 past a
    naxes[9] array; torchfits also refuses such images before calling them."""
    path = _write_many_axis_image(tmp_path / "axes10.fits", 10)
    with pytest.raises(RuntimeError, match="at most 9 axes"):
        torchfits.read(str(path))
    with pytest.raises(RuntimeError):
        torchfits.read_subset(str(path), 0, 0, 0, 1, 1)


# --------------------------------------------------------------------------
# Tables


@pytest.mark.parametrize(
    ("xtension", "naxis1", "naxis2"),
    [("BINTABLE", 8, "-1J"), ("BINTABLE", "x", 4), ("TABLE", 8, "abc")],
)
def test_table_with_a_non_integer_naxis_raises(
    tmp_path: Path, xtension: str, naxis1: object, naxis2: object
) -> None:
    """getkey-naxes-status: ffgttb returned `*status == BAD_NAXES` (0) for a
    NAXIS1/NAXIS2 that is not an integer, so ffbinit/ffainit went on with
    TFIELDS, PCOUNT and NAXIS2 never read and calloc'd column descriptors
    for an uninitialised TFIELDS -- petabyte requests (AddressSanitizer
    aborts on them in the sanitizer workflow) or gigabytes it then
    initialised. Found by the fuzz lane under ASan."""
    cards = [
        _card("XTENSION", xtension),
        _card("BITPIX", 8),
        _card("NAXIS", 2),
        _card("NAXIS1", naxis1),
        _card("NAXIS2", naxis2),
        _card("PCOUNT", 0),
        _card("GCOUNT", 1),
        _card("TFIELDS", 2),
        _card("TFORM1", "J" if xtension == "BINTABLE" else "I4"),
        _card("TFORM2", "J" if xtension == "BINTABLE" else "I4"),
    ]
    if xtension == "TABLE":
        cards += [_card("TBCOL1", 1), _card("TBCOL2", 5)]
    path = tmp_path / "naxes.fits"
    path.write_bytes(_PRIMARY_NULL + _header(cards) + _pad(b"\0" * 64))
    out = _run_child(_EXPECT_NUM_HDUS_ERROR, str(path))
    assert out.startswith(("RAISED", "COUNTED")), out
    _assert_read_raises(str(path), hdu=1)


def test_ascii_table_with_too_many_fields_raises(tmp_path: Path) -> None:
    """getkey-tfields: ffgttb compared instead of assigning BAD_TFIELDS, so
    TFIELDS > 999 opened as a valid ASCII table."""
    fields = 1000
    cards = [
        _card("XTENSION", "TABLE"),
        _card("BITPIX", 8),
        _card("NAXIS", 2),
        _card("NAXIS1", fields),
        _card("NAXIS2", 1),
        _card("PCOUNT", 0),
        _card("GCOUNT", 1),
        _card("TFIELDS", fields),
    ]
    for i in range(1, fields + 1):
        cards += [_card(f"TBCOL{i}", i), _card(f"TFORM{i}", "A1")]
    path = tmp_path / "tfields.fits"
    path.write_bytes(_PRIMARY_NULL + _header(cards) + _pad(b"x" * fields, b" "))
    with pytest.raises((RuntimeError, OSError)):
        torchfits.table.read(str(path), hdu=1)


@pytest.mark.parametrize("mmap", [True, False])
def test_ascii_string_column_ignores_narrower_tdisp(tmp_path: Path, mmap: bool) -> None:
    """getcols-vla-strings: upstream 113781d cuts ffgcls2 strings to the
    TDISPn width; the vendored patch keeps whole fields (a display hint must
    not truncate data)."""
    cards = [
        _card("XTENSION", "TABLE"),
        _card("BITPIX", 8),
        _card("NAXIS", 2),
        _card("NAXIS1", 14),
        _card("NAXIS2", 2),
        _card("PCOUNT", 0),
        _card("GCOUNT", 1),
        _card("TFIELDS", 2),
        _card("TTYPE1", "NAME"),
        _card("TBCOL1", 1),
        _card("TFORM1", "A10"),
        _card("TDISP1", "A5"),
        _card("TTYPE2", "N"),
        _card("TBCOL2", 11),
        _card("TFORM2", "I4"),
    ]
    path = tmp_path / "tdisp.fits"
    rows = b"abcdefghij   1" + b"klmnopqrst   2"
    path.write_bytes(_PRIMARY_NULL + _header(cards) + _pad(rows, b" "))
    table = torchfits.table.read(str(path), hdu=1, mmap=mmap)
    assert table.column("NAME").to_pylist() == ["abcdefghij", "klmnopqrst"]
    tensors = torchfits.table.read_torch(str(path), hdu=1, mmap=mmap)
    assert bytes(tensors["NAME"][1].tolist()) == b"klmnopqrst"


def test_vla_string_descriptor_past_heap_raises(tmp_path: Path) -> None:
    """getcols-vla-strings: a 1PA string whose descriptor points past the
    heap. torchfits reads it as bytes through its own descriptor checks, not
    through the ffgcls2 path the patch hardens."""
    heap = b"abcdefgh"
    cards = [
        _card("XTENSION", "BINTABLE"),
        _card("BITPIX", 8),
        _card("NAXIS", 2),
        _card("NAXIS1", 8),
        _card("NAXIS2", 2),
        _card("PCOUNT", len(heap)),
        _card("GCOUNT", 1),
        _card("TFIELDS", 1),
        _card("TTYPE1", "S"),
        _card("TFORM1", "1PA(8)"),
    ]
    rows = struct.pack(">ii", 3, 0) + struct.pack(">ii", 5, 4096)
    path = tmp_path / "vla-string.fits"
    path.write_bytes(_PRIMARY_NULL + _header(cards) + _pad(rows + heap))
    script = """
    import sys
    import torchfits
    for kwargs in ({}, {"mmap": False}):
        try:
            torchfits.table.read(sys.argv[1], hdu=1, **kwargs)
        except (RuntimeError, OSError, ValueError) as exc:
            print("RAISED", type(exc).__name__, exc)
        else:
            print("READ")
    """
    out = _run_child(script, str(path))
    assert out.count("RAISED") == 2, out


# --------------------------------------------------------------------------
# cfitsio-4.7.0-flush-write-error.patch: a write that fails at the stdio
# flush (here EFBIG from RLIMIT_FSIZE) used to be dropped by ffflsh(), so
# closing the file reported success with its last block never written.

_FLUSH_FAILURE = """
import atexit, os, resource, signal, sys
import numpy as np
import torchfits.table as T

path = sys.argv[1]
limit = os.path.getsize(path) + 100
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (limit, resource.RLIM_INFINITY))
# Lift the limit again before exit: a coverage build dumps its .gcda
# files then, and a file cut short at the limit corrupts them.
atexit.register(
    resource.setrlimit,
    resource.RLIMIT_FSIZE,
    (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
)
try:
    T.append_rows(path, {"ID": np.arange(1)})  # one block, below stdio's buffer
except RuntimeError as exc:
    print("raised:", exc)
    sys.exit(0)
print("append reported success")
sys.exit(3)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_FSIZE")
def test_write_error_at_flush_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "full.fits"
    torchfits.table.write(str(path), {"ID": np.arange(360, dtype=np.int64)})
    result = subprocess.run(
        [sys.executable, "-c", _FLUSH_FAILURE, str(path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Failed to close" in result.stdout


@pytest.mark.parametrize(
    ("stored", "equivalent"),
    [(2147483647, 3647), (-5, 9995)],
    ids=["int32-max", "negative"],
)
def test_any_zdither0_decodes_inside_the_dither_table(tmp_path, stored, equivalent):
    """zdither0-range: a tile's dither offsets start at table index (tile + ZDITHER0 - 2) mod
    10000. CFITSIO summed the tile and ZDITHER0 in int: ZDITHER0 = 2**31 - 1
    (a fuzzed file) overflowed to a negative index and read before the table
    (a segfault about one read in twenty), as did a negative ZDITHER0. Any
    value now decodes exactly as the in-range seed with the same index."""
    rng = np.random.default_rng(3)
    image = torch.from_numpy(rng.normal(size=(64, 80)).astype(np.float32))
    ref = tmp_path / "ref.fits"
    torchfits.write(
        str(ref), image, compress="GZIP_2", quantize_level=4, dither_seed=equivalent
    )
    raw = bytearray(ref.read_bytes())
    at = raw.index(b"ZDITHER0= ")
    raw[at + 10 : at + 30] = f"{stored:>20d}".encode()
    hostile = tmp_path / "hostile.fits"
    hostile.write_bytes(bytes(raw))
    assert torchfits.read_header(str(hostile), 1)["ZDITHER0"] == stored
    for _ in range(20):  # the overflow crashed intermittently
        assert torch.equal(
            torchfits.read(str(hostile), hdu=1), torchfits.read(str(ref), hdu=1)
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("value", [float("nan"), 1e30])
def test_absolute_quantization_handles_empty_and_extreme_tiles(tmp_path, dtype, value):
    """quantize-tile-extrema keeps null extrema and integer casts in range."""
    image = torch.full((12, 16), value, dtype=dtype)
    path = tmp_path / "absolute.fits"
    torchfits.write(path, image, compress="RICE_1", quantize_level=-0.5, dither_seed=9)
    restored = torchfits.read(path, hdu=1)
    assert restored.dtype == image.dtype
    assert torch.allclose(restored, image, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("quantize_level", [-1.0, 4.0])
def test_quantized_tile_with_few_good_pixels_keeps_them(
    tmp_path, dtype, quantize_level
):
    """quantize-tile-ngood: a 5-pixel tile with 3 good pixels keeps all 3.

    FnNoise3 used to report no good pixels for such a row, so the tile was
    quantized from dummy extrema and finite pixels read back as NaN.
    """
    nan = float("nan")
    image = torch.tensor(
        [
            [-10.8096, nan, -9.4954, nan, nan],
            [-9.5455, -8.5650, nan, nan, -13.6726],
            [13.1786, nan, nan, -9.8938, -1.9341],
            [nan, 2.0, nan, nan, nan],
        ],
        dtype=dtype,
    )
    path = tmp_path / "few.fits"
    torchfits.write(
        path,
        image,
        compress="GZIP_1",
        quantize_level=quantize_level,
        tile_shape=(1, 5),
    )
    restored = torchfits.read(path, hdu=1)
    assert torch.equal(torch.isnan(restored), torch.isnan(image))
    finite = ~torch.isnan(image)
    assert torch.allclose(restored[finite], image[finite], rtol=0, atol=1.0)
