"""Decoded cache layouts (internal).

A *derived* cache entry holds a decoded copy of a FITS file so that a warm
read does no tile decompression, scaling or byte swapping. Two layouts:

``fits``
    An uncompressed FITS copy: every tile-compressed image HDU is written as
    a plain IMAGE extension at the same HDU index (``BITPIX``/``BSCALE``/
    ``BZERO``/``BLANK`` of the original image, big-endian stored values, the
    header translated the way CFITSIO/funpack do it, a fresh ``DATASUM``);
    a tile-compressed table (``ZTABLE``) of a plain source becomes the table
    it stores, as funpack restores it; every other HDU is copied byte for
    byte. Any FITS tool reads it and it mmaps. A gzip-wrapped source becomes
    its plain FITS body.

``blocks``
    A torchfits-specific file of native-endian arrays (the layout 2.0's
    GPU-direct path reads)::

        0   b"TFBLOCKS"            magic
        8   u32 LE                 format version (1)
        12  u32 LE                 index length (bytes)
        16  u64 LE                 total file size
        24  u32 LE                 CRC-32 of the index
        28  u32                    reserved (0)
        32  u64 LE                 index offset
        ... zero padding to 4096: the arrays follow, then the index
            (UTF-8 JSON) on the page after the last array

    Each stored image HDU is one C-contiguous array starting on a 4096-byte
    boundary (2 MiB for arrays of 64 MiB or more), split into row bands
    (slices along the leading axis) of about 4 MiB, each with its own CRC-32;
    the file is padded to a multiple of 4096 bytes. The index records the
    source key and version, byte order, value kind, and per HDU its index,
    names, ``EXTNAME`` / ``EXTVER``, dtype, shape, offset, size and
    ``blocks`` (``[offset, nbytes, crc32]``). Values are *physical* by
    default -- exactly what ``torchfits.read(path, hdu)`` returns (scaled
    ``int16`` -> ``float32``, ``BLANK`` -> NaN, ``BZERO = 32768`` ->
    ``uint16``) -- or *stored* (``raw_scale=True``).

    A table HDU stores its fixed-width columns the same way, one array per
    column holding what the table datasets read (stored ``TNULL`` values,
    character columns as ``uint8`` bytes; a tile-compressed table decoded
    first), with one CRC-32 block per window of rows, and the table's header
    (the uncompressed one of a ZTABLE) in the index, so the table datasets
    need no copy of the source. Variable-length columns are not stored: a
    read that needs one reads the source.

Both are entries of the cache tier (or explicit cache directory) holding
the source's raw entry: named ``<sha256(key)[:32]>.decoded.fits`` /
``.<values>.tfblocks`` beside their sidecar, created under the entry lock
(one derivation per node), published by an atomic rename, counted in the
budget and evicted like any entry. The sidecar records the source version
(and the raw entry's fetch time) the entry was derived from; a changed
source makes it stale and the next use derives it again.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import math
import mmap
import os
import struct
import sys
import time
import zlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from torchfits import _posix
from torchfits import _cache_store as store
from torchfits._compression import STREAMED, wrapper_of
from torchfits._fits_structure import axis_count
from torchfits._sources.base import (
    CacheFullError,
    IntegrityError,
    SourceVersion,
    durable,
    is_disk_full,
    redact_uri,
)
from ._io_engine.one_version import Watch, until_same
from ._numpy import np, tensor_array, tensor_memory

if TYPE_CHECKING:
    import torch

_log = logging.getLogger("torchfits.cache")

LAYOUTS = ("fits", "blocks")
VALUES = ("physical", "stored")
BLOCKS_MAGIC = b"TFBLOCKS"
BLOCKS_VERSION = 1
PAGE = 4096
_HUGE_ALIGN = 2 << 20
_HUGE_ARRAY = 64 << 20
BLOCK_TARGET = 4 << 20
# magic, version, index length, file size, index CRC-32, 0, index offset
_HEAD = struct.Struct("<8sIIQIIQ")
FITS_BLOCK = 2880


def check_layout(layout: Any, *, allow_none: bool = True) -> str | None:
    """Normalise a user-facing layout name (``None``/``False``/``"raw"`` = none)."""
    if layout is None or layout is False or layout == "raw":
        if allow_none:
            return None
    if isinstance(layout, str) and layout in LAYOUTS:
        return layout
    raise ValueError(
        f"cache layout must be one of {', '.join(map(repr, LAYOUTS))}"
        + (" or None" if allow_none else "")
        + f"; got {layout!r}"
    )


def derived_name(key: str, layout: str, values: str = "physical") -> str:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
    if layout == "fits":
        return f"{digest}.decoded.fits"
    tag = "phys" if values == "physical" else "stored"
    return f"{digest}.{tag}.tfblocks"


def layout_of_name(name: str) -> str:
    """``"raw"``, ``"fits"`` or ``"blocks"`` for a cache entry file name."""
    if name.endswith(".tfblocks"):
        return "blocks"
    if name.endswith(".decoded.fits"):
        return "fits"
    return "raw"


# --------------------------------------------------------------------------
# Where a derived entry comes from.


def _stat_version(st: os.stat_result) -> SourceVersion:
    from torchfits._sources.fs import _version_of

    return _version_of(st)


@dataclass(frozen=True)
class Origin:
    """The source a derived entry is keyed by and derived from.

    ``key`` is the source's cache key (the canonical URL, or ``file://`` plus
    the absolute path of a plain file); ``local`` the readable FITS file to
    derive from (the raw cache entry or the file itself) when it exists;
    ``token`` what identifies its current version (``None``: unknown, so an
    existing derived entry is trusted, as remote raw entries are).
    """

    key: str
    local: Path | None
    token: dict[str, Any] | None
    entry_dir: Path | None  # directory of the raw cache entry, if one


def _cache_entry_key(path: Path) -> tuple[str, dict[str, Any]] | None:
    """``(key, token)`` when *path* is a raw cache entry (sidecar names it)."""
    if not store.is_entry_name(path.name) or layout_of_name(path.name) != "raw":
        return None
    meta = store.read_sidecar(path)
    uri = meta.get("uri")
    if not isinstance(uri, str) or store.entry_name(uri) != path.name:
        return None
    if uri.startswith("file://"):
        # A filesystem version (device, inode, size, mtime) names the content:
        # the same token as reading the original path in place.
        return uri, {"version": meta.get("version")}
    # Remote validators can be missing: the fetch time tells two downloads
    # apart.
    return uri, {"version": meta.get("version"), "fetched": meta.get("fetched")}


def origin_of(item: str | os.PathLike[str], *, cache_dir: Path | None = None) -> Origin:
    """Identify *item* (a URL or a local path) without fetching anything."""
    from torchfits._sources import is_fetchable_url, open_source

    text = os.fspath(item)
    if is_fetchable_url(text):
        key = open_source(text).cache_key
        roots = (
            [cache_dir] if cache_dir is not None else [t.root for t in store.tiers()]
        )
        for root in roots:
            raw = store.entry_path(key, root)
            if raw.is_file():
                hit = _cache_entry_key(raw)
                return Origin(key, raw, hit[1] if hit else None, raw.parent)
        return Origin(key, None, None, None)
    path = Path(text.removeprefix("file://")).expanduser()
    hit = _cache_entry_key(path) if path.is_file() else None
    if hit is not None:
        return Origin(hit[0], path, hit[1], path.parent)
    absolute = Path(os.path.abspath(path))
    try:
        token: dict[str, Any] | None = {
            "version": _stat_version(os.stat(absolute)).to_json()
        }
        local: Path | None = absolute
    except OSError:
        token, local = None, None
    return Origin("file://" + str(absolute), local, token, None)


def derived_root(origin: Origin, cache_dir: Path | None) -> Path:
    if origin.entry_dir is not None:
        return origin.entry_dir
    if cache_dir is not None:
        return cache_dir
    return store.tiers()[0].root


def derived_path(
    origin: Origin, layout: str, values: str = "physical", cache_dir: Path | None = None
) -> Path:
    return derived_root(origin, cache_dir) / derived_name(origin.key, layout, values)


# --------------------------------------------------------------------------
# Validity (memoised per process by the entry's and its sidecar's stamps).

_valid_memo: dict[str, tuple[Any, ...]] = {}


def _stamp(st: os.stat_result) -> tuple[int, int, int]:
    return (st.st_size, st.st_mtime_ns, st.st_ino)


def is_current(dest: Path, origin: Origin, layout: str, values: str) -> bool:
    """*dest* exists, is a complete entry of this layout and matches *origin*."""
    try:
        st = dest.stat()
    except OSError:
        return False
    token_key = json.dumps(origin.token, sort_keys=True)
    memo_key = (_stamp(st), token_key)
    if _valid_memo.get(str(dest)) == memo_key:
        return True
    meta = store.read_sidecar(dest)
    if meta.get("layout") != layout or (
        layout == "blocks" and meta.get("values") != values
    ):
        return False
    if meta.get("key") != origin.key:
        return False
    if origin.token is not None and meta.get("origin") != origin.token:
        return False
    if layout == "blocks":
        try:
            open_blocks(dest)
        except (OSError, ValueError):
            return False
    elif not store.entry_is_complete(dest):
        return False
    _valid_memo[str(dest)] = memo_key
    return True


# --------------------------------------------------------------------------
# Derivation.


def ensure_derived(
    origin: Origin,
    layout: str,
    *,
    values: str = "physical",
    cache_dir: Path | None = None,
    pin: bool = False,
    refresh: bool = False,
) -> tuple[Path, bool]:
    """``(path, derived)``: a current derived entry for *origin*.

    Derives it from ``origin.local`` under the entry lock when it is missing
    or stale (another process deriving the same entry is waited for, and its
    result reused). Raises :class:`FileNotFoundError` when there is nothing to
    derive from.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"unknown cache layout {layout!r}")
    if values not in VALUES:
        raise ValueError(f"values must be 'physical' or 'stored', got {values!r}")
    dest = derived_path(origin, layout, values, cache_dir)
    if not refresh and is_current(dest, origin, layout, values):
        store.touch(dest)
        store.count("decoded_hits")
        if pin:
            store.set_pinned(dest, True)
        return dest, False
    made = store.begin_again_if_removed(
        dest,
        lambda: _derive_locked(origin, dest, layout, values, pin=pin, refresh=refresh),
    )
    if not made:
        return dest, False
    store.count("decoded_derivations")
    store.enforce_budget(dest)
    return dest, True


def _derive_locked(
    origin: Origin, dest: Path, layout: str, values: str, *, pin: bool, refresh: bool
) -> bool:
    """Whether the entry *dest* was made now; it is there in any case."""
    with store.entry_lock(dest):
        if not refresh and is_current(dest, origin, layout, values):
            store.touch(dest)
            store.count("decoded_hits")
            if pin:
                store.set_pinned_locked(dest, True)
            return False
        if origin.local is None or not origin.local.is_file():
            raise FileNotFoundError(
                errno.ENOENT,
                f"no local copy of {redact_uri(origin.key)} to derive "
                f"the {layout!r} cache layout from",
            )
        if dest.exists():
            store.remove_entry_locked(dest)
        _valid_memo.pop(str(dest), None)
        local = str(origin.local)

        def derive() -> Origin:
            """The entry, and the version of the source that it was made from."""
            with Watch(local):
                now = origin_of(local)
                if now.key == origin.key:
                    now = replace(origin, token=now.token)
                else:
                    now = origin
                _derive_with_eviction(now, dest, layout, values)
                return now

        origin = until_same(local, derive)
        store.write_sidecar(
            dest,
            {
                "uri": redact_uri(origin.key),
                "key": origin.key,
                "layout": layout,
                "values": values if layout == "blocks" else None,
                "origin": origin.token,
                "version": (origin.token or {}).get("version"),
                "derived": time.time(),
                "size": dest.stat().st_size,
                "pinned": bool(pin) or store.is_pinned(dest),
            },
        )
    return True


def _derive_with_eviction(origin: Origin, dest: Path, layout: str, values: str) -> None:
    assert origin.local is not None
    times_full = 0
    started = time.perf_counter()
    while True:
        tmp = store.partial_path(dest)
        try:
            _posix.make_folder(dest.parent)
            if layout == "fits":
                write_fits_layout(origin.local, tmp)
            else:
                write_blocks_layout(
                    origin.local, tmp, values=values, key=origin.key, token=origin.token
                )
            store.check_lock(dest)
            tmp.replace(dest)
            _log.info(
                "derived %s cache entry %s from %s in %.2fs",
                layout,
                dest.name,
                redact_uri(origin.key),
                time.perf_counter() - started,
            )
            return
        except BaseException as exc:
            tmp.unlink(missing_ok=True)
            if isinstance(exc, Exception) and is_disk_full(exc):
                needed = origin.local.stat().st_size * 2
                keep = Path(origin.local)
                if store.make_room(dest, needed, times_full, keep=keep):
                    times_full += 1
                    continue
                raise CacheFullError(
                    getattr(exc, "errno", None) or errno.ENOSPC,
                    f"cache disk full at {dest.parent} while deriving the "
                    f"{layout!r} layout of {redact_uri(origin.key)}",
                ) from None
            raise


# --------------------------------------------------------------------------
# layout="fits": uncompressed FITS copy.

_ZBITPIX_DTYPE = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}
# Cards of a tile-compressed HDU that describe the table or the compression,
# not the image (CFITSIO imcomp_copy_comp2img); dropped from the image header.
_DROP_EXACT = frozenset(
    {
        "XTENSION",
        "BITPIX",
        "NAXIS",
        "PCOUNT",
        "GCOUNT",
        "TFIELDS",
        "THEAP",
        "ZIMAGE",
        "ZSIMPLE",
        "ZTENSION",
        "ZBITPIX",
        "ZNAXIS",
        "ZEXTEND",
        "ZBLOCKED",
        "ZPCOUNT",
        "ZGCOUNT",
        "ZCMPTYPE",
        "ZQUANTIZ",
        "ZDITHER0",
        "ZBLANK",
        "ZSCALE",
        "ZZERO",
        "ZHECKSUM",
        "ZDATASUM",
        "CHECKSUM",
        "DATASUM",
        "END",
    }
)
_DROP_INDEXED = (
    "NAXIS",
    "ZNAXIS",
    "ZTILE",
    "ZNAME",
    "ZVAL",
    "TTYPE",
    "TFORM",
    "TUNIT",
    "TDIM",
    "TNULL",
    "TSCAL",
    "TZERO",
    "TDISP",
)


def _dropped(key: str) -> bool:
    if key in _DROP_EXACT:
        return True
    for prefix in _DROP_INDEXED:
        if key.startswith(prefix) and key[len(prefix) :].isdigit():
            return True
    return False


def _card_value(cards: list[str], key: str) -> str | None:
    for card in cards:
        if card[:8].rstrip() == key and card[8:10] == "= ":
            return card[10:].split("/", 1)[0].strip()
    return None


def is_compressed_image(cards: list[str]) -> bool:
    return _card_value(cards, "ZIMAGE") == "T"


def _datasum(data: bytes) -> int:
    total = int(np.frombuffer(data, dtype=">u4").sum(dtype=np.uint64))
    while total >> 32:
        total = (total & 0xFFFFFFFF) + (total >> 32)
    return total


def _image_header(cards: list[str], datasum: int) -> bytes:
    from torchfits._io_engine._hdu_splice import _fixed_card, _pad_header
    from torchfits.header_parser import FastHeaderParser

    zbitpix = int(_card_value(cards, "ZBITPIX") or "0")
    znaxis = axis_count(_card_value(cards, "ZNAXIS") or "0", "ZNAXIS")
    out = [
        # Fixed format: a string value's opening quote sits in column 11.
        "XTENSION= 'IMAGE   '           / IMAGE extension".ljust(80),
        _fixed_card("BITPIX", str(zbitpix), "number of bits per data pixel"),
        _fixed_card("NAXIS", str(znaxis), "number of data axes"),
    ]
    for axis in range(1, znaxis + 1):
        value = _card_value(cards, f"ZNAXIS{axis}") or "0"
        out.append(_fixed_card(f"NAXIS{axis}", value, f"length of data axis {axis}"))
    out.append(_fixed_card("PCOUNT", "0", "required keyword; must = 0"))
    out.append(_fixed_card("GCOUNT", "1", "required keyword; must = 1"))
    # The tiles were read with the first card of a repeated BSCALE / BZERO /
    # BLANK (fits_read_key); a plain image is read with the last.
    scale_seen: set[str] = set()
    for card in cards:
        key = card[:8].rstrip()
        if _dropped(key):
            continue
        if key in ("BSCALE", "BZERO", "BLANK"):
            if key in scale_seen:
                continue
            scale_seen.add(key)
        if (
            key == "EXTNAME"
            and FastHeaderParser._parse_card(card)[1] == "COMPRESSED_IMAGE"
        ):
            continue
        out.append(card)
    out.append(_fixed_card("DATASUM", f"'{datasum}'", "data unit checksum"))
    return _pad_header(out)


def _decompressed_hdu(src: Path, index: int, cards: list[str]) -> tuple[bytes, bytes]:
    """(header, padded big-endian data) of compressed image HDU *index*."""
    import torch

    from torchfits import read

    zbitpix = int(_card_value(cards, "ZBITPIX") or "0")
    znaxis = axis_count(_card_value(cards, "ZNAXIS") or "0", "ZNAXIS")
    shape = tuple(
        int(_card_value(cards, f"ZNAXIS{axis}") or "0") for axis in range(znaxis, 0, -1)
    )
    want = _ZBITPIX_DTYPE.get(zbitpix)
    if want is None:
        raise ValueError(f"HDU {index}: unsupported ZBITPIX = {zbitpix}")
    tensor = read(str(src), hdu=index, mode="image", raw_scale=True, mmap=False)
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"HDU {index}: expected an image tensor")
    array = tensor_array(tensor.contiguous())
    if array.dtype.newbyteorder(">") != np.dtype(want) or tuple(array.shape) != shape:
        raise ValueError(
            f"HDU {index}: decoded {array.dtype}{tuple(array.shape)} does not "
            f"match ZBITPIX={zbitpix} / ZNAXIS {shape}"
        )
    data = array.astype(want, copy=False).tobytes()
    data += b"\0" * (-len(data) % FITS_BLOCK)
    return _image_header(cards, _datasum(data)), data


def write_fits_layout(src: Path, dest: Path) -> None:
    """Write the uncompressed FITS copy of *src* to *dest*."""
    from torchfits._io_engine._hdu_splice import (
        _copy_range,
        _header_cards,
        open_fits_bytes,
        scan_hdus,
    )

    with _posix.open_file(src) as probe:
        head = probe.read(9)
    plain_src = head.startswith(b"SIMPLE  =")
    if not (plain_src or wrapper_of(head) in STREAMED):
        raise ValueError(
            f"{src}: the 'fits' cache layout needs a plain, gzip or bzip2 FITS file"
        )
    spans = scan_hdus(str(src))
    if not spans:
        raise ValueError(f"{src}: no HDU found")
    from torchfits._table import ztable

    with open(dest, "wb") as out, open_fits_bytes(str(src)) as fh:
        for index, (start, _data_start, end, raw) in enumerate(spans):
            cards = _header_cards(raw)
            if index > 0 and is_compressed_image(cards):
                header, data = _decompressed_hdu(src, index, cards)
                out.write(header)
                out.write(data)
            elif index > 0 and plain_src and ztable.is_ztable_cards(ztable._cards(raw)):
                # A tile-compressed table: the table it stores, as funpack
                # restores it (a copy left compressed is decoded on every use).
                ztable.append_plain(str(src), index, out)
            else:
                _copy_range(fh, out, start, end)
        _maybe_fsync(out)


def _maybe_fsync(handle: Any) -> None:
    if durable():
        handle.flush()
        os.fsync(handle.fileno())


# --------------------------------------------------------------------------
# layout="blocks": native-endian, page-aligned arrays.


def _align(n: int, to: int) -> int:
    return -(-n // to) * to


def _hdu_names(header: Any) -> list[str]:
    names = []
    for key in ("EXTNAME", "HDUNAME"):
        value = header.get(key) if header is not None else None
        if isinstance(value, str) and value.strip():
            names.append(value.strip())
    return names


def _hdu_ids(header: Any) -> dict[str, Any]:
    """``names`` (``EXTNAME``, ``HDUNAME``), ``extname`` and ``extver`` (1
    when absent or not an integer, as CFITSIO takes it) of an HDU header."""
    name = header.get("EXTNAME") if header is not None else None
    try:
        ver = int(header.get("EXTVER", 1)) if header is not None else 1
    except (TypeError, ValueError):
        ver = 1
    return {
        "names": _hdu_names(header),
        "extname": str(name).strip() if name is not None else None,
        "extver": ver,
    }


def _image_hdus(src: Path) -> list[tuple[int, bool, dict[str, Any]]]:
    """``(index, is_image, ids)`` per HDU of *src* (see :func:`_hdu_ids`)."""
    from torchfits import open as fits_open
    from torchfits.hdu import TensorHDU

    out = []
    with fits_open(str(src)) as hdul:
        for index in range(len(hdul)):
            hdu = hdul[index]
            out.append((index, isinstance(hdu, TensorHDU), _hdu_ids(hdu.header)))
    return out


def _tensor_bytes(tensor: "torch.Tensor") -> memoryview:

    flat = tensor.contiguous().reshape(-1)
    if flat.numel() == 0:
        return memoryview(b"")
    return tensor_memory(flat)


def _write_array(
    out: Any, cursor: int, tensor: "torch.Tensor", block_target: int
) -> tuple[dict[str, Any], int]:
    """Append *tensor*'s bytes, page-aligned, in CRC-32-checked blocks.

    Returns the array's index entry (dtype, shape, offset, nbytes, blocks)
    and the new end of the file.
    """
    tensor = tensor.contiguous()
    buf = _tensor_bytes(tensor)
    nbytes = len(buf)
    shape = list(tensor.shape)
    row_bytes = nbytes // shape[0] if shape and shape[0] > 0 else nbytes
    rows = max(1, block_target // max(row_bytes, 1)) if shape else 1
    step = max(rows * row_bytes, 1)
    offset = _align(cursor, _HUGE_ALIGN if nbytes >= _HUGE_ARRAY else PAGE)
    if offset > cursor:
        out.write(b"\0" * (offset - cursor))
    blocks = []
    for start in range(0, nbytes, step):
        chunk = buf[start : start + step]
        out.write(chunk)
        blocks.append([offset + start, len(chunk), zlib.crc32(chunk)])
    entry = {
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "shape": shape,
        "offset": offset,
        "nbytes": nbytes,
        "block_rows": rows if shape else 0,
        "blocks": blocks,
    }
    return entry, offset + nbytes


# Rows of a table read at a time when its blocks entry is derived (by
# full-row bytes): memory stays bounded whatever the table's size.
_TABLE_WINDOW_BYTES = 64 << 20


def _write_table_columns(
    out: Any, cursor: int, src: Path, index: int, block_target: int
) -> tuple[dict[str, Any], int]:
    """Store the fixed-width columns of table HDU *index* of *src*.

    Each column is the tensor the table datasets hand out for it (the native
    columnar read: stored TNULL values, character columns as ``uint8`` bytes),
    one page-aligned array per column. The table is read a window of rows at
    a time (``_TABLE_WINDOW_BYTES``) and each column's window is written in
    place, with one CRC-32 block per window. Variable-length columns are not
    stored (nor read), and ``complete`` says whether every column was. The
    entry keeps the header of the table (``header``: its card text, for a
    compressed table without the compression), so a dataset reading the entry needs no copy of the
    source. Returns the table's index entry and the new cursor.
    """
    import torch

    from torchfits._table.rows import open_table
    from torchfits.fits_schema import iter_table_columns

    del block_target  # blocks follow the read windows
    try:
        table = open_table(str(src), int(index))
        header_text = table.native.header_text()
        header = table.header()
        order = list(iter_table_columns(header))
        fixed = [col.name for col in order if not col.tform_info.vla]
        nrows = int(header.get("NAXIS2", 0))
        window = max(1, _TABLE_WINDOW_BYTES // max(int(header.get("NAXIS1", 0)), 1))

        def rows(start: int) -> dict[str, Any]:
            return table.tensors(fixed, start, start + window)

        first = rows(0) if fixed else {}
    except Exception as exc:  # a table the native reader refuses: not stored
        _log.debug("blocks layout: table HDU %d of %s not stored: %s", index, src, exc)
        return {"columns": {}, "complete": False}, cursor
    columns: dict[str, Any] = {}
    row_bytes: dict[str, int] = {}
    for name, value in first.items():
        if not isinstance(value, torch.Tensor) or value.dim() == 0:
            continue
        cell = list(value.shape[1:])
        row_bytes[name] = value.element_size() * math.prod(cell)
        nbytes = row_bytes[name] * nrows
        offset = _align(cursor, _HUGE_ALIGN if nbytes >= _HUGE_ARRAY else PAGE)
        columns[name] = {
            "dtype": str(value.dtype).removeprefix("torch."),
            "shape": [nrows, *cell],
            "offset": offset,
            "nbytes": nbytes,
            "block_rows": window,
            "blocks": [],
        }
        cursor = offset + nbytes

    def store(chunk: dict[str, Any], start: int) -> None:
        for name, entry in columns.items():
            buf = _tensor_bytes(chunk[name].contiguous())
            at = entry["offset"] + start * row_bytes[name]
            out.seek(at)
            out.write(buf)
            entry["blocks"].append([at, len(buf), zlib.crc32(buf)])

    store(first, 0)
    del first
    for start in range(window, nrows, window):
        chunk = rows(start)
        if chunk is None:
            raise ValueError(f"{src}: table HDU {index} changed while it was stored")
        store(chunk, start)
        del chunk
    out.seek(cursor)
    return {
        "columns": columns,
        "nrows": nrows,
        "complete": len(columns) == len(order),
        "column_order": [col.name for col in order],
        "header": header_text,
    }, cursor


def write_blocks_layout(
    src: Path,
    dest: Path,
    *,
    values: str = "physical",
    key: str = "",
    token: dict[str, Any] | None = None,
    block_target: int = BLOCK_TARGET,
) -> None:
    """Write the ``blocks`` layout of *src* to *dest*: every image HDU, and
    the fixed-width columns of every table HDU.

    HDUs are decoded and written one at a time (peak memory: one decoded
    image, or one window of table rows); the index goes after the last array
    and the header, written last, points at it.
    """
    import torch

    from torchfits import read

    hdus: list[dict[str, Any]] = []
    with open(dest, "wb") as out:
        out.write(b"\0" * PAGE)  # header page, written at the end
        cursor = PAGE
        for index, is_image, ids in _image_hdus(src):
            if not is_image:
                table, cursor = _write_table_columns(
                    out, cursor, src, index, block_target
                )
                hdus.append({"index": index, "kind": "table", **ids, **table})
                continue
            try:
                tensor = read(
                    str(src),
                    hdu=index,
                    mode="image",
                    raw_scale=values == "stored",
                    mmap=False,
                )
            except Exception as exc:  # not readable as an image: reads fall back
                _log.debug(
                    "blocks layout: HDU %d of %s not stored: %s", index, src, exc
                )
                tensor = None
            if not isinstance(tensor, torch.Tensor):
                hdus.append({"index": index, "kind": "unreadable", **ids})
                continue
            array, cursor = _write_array(out, cursor, tensor, block_target)
            hdus.append({"index": index, "kind": "image", **ids, **array})
            del tensor
        doc = {
            "format": "torchfits-blocks",
            "version": BLOCKS_VERSION,
            "key_sha256": hashlib.sha256(key.encode("utf-8")).hexdigest(),
            "uri": redact_uri(key) if key else None,
            "origin": token,
            "byteorder": sys.byteorder,
            "values": values,
            "page": PAGE,
            "checksum": "crc32",
            "created": time.time(),
            "hdus": hdus,
        }
        raw_index = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
        index_offset = _align(cursor, PAGE)
        out.write(b"\0" * (index_offset - cursor))
        out.write(raw_index)
        total = _align(index_offset + len(raw_index), PAGE)
        out.write(b"\0" * (total - out.tell()))
        out.seek(0)
        out.write(
            _HEAD.pack(
                BLOCKS_MAGIC,
                BLOCKS_VERSION,
                len(raw_index),
                total,
                zlib.crc32(raw_index),
                0,
                index_offset,
            )
        )
        _maybe_fsync(out)


# --------------------------------------------------------------------------
# Reading blocks entries.


@dataclass(frozen=True)
class BlocksIndex:
    path: Path
    stamp: tuple[int, int, int]
    doc: dict[str, Any]

    def hdu(self, ref: Any) -> dict[str, Any] | None:
        """The stored image entry for HDU *ref* (int or name), or ``None``."""
        return self._lookup(ref, "image")

    def table(self, ref: Any) -> dict[str, Any] | None:
        """The stored table entry for HDU *ref* (int or name), or ``None``."""
        return self._lookup(ref, "table")

    def _lookup(self, ref: Any, kind: str) -> dict[str, Any] | None:
        import operator

        hdus = self.doc["hdus"]
        entry = None
        if isinstance(ref, bool):
            return None
        if not isinstance(ref, str):
            try:
                ref = operator.index(ref)  # numpy integers too
            except TypeError:
                return None
        if isinstance(ref, int):
            if 0 <= ref < len(hdus) and hdus[ref].get("index") == ref:
                entry = hdus[ref]
        elif isinstance(ref, str):
            wanted = ref.strip().upper()
            if not wanted or wanted == "AUTO" or any(c in wanted for c in ",[]"):
                return None
            entry = next(
                (e for e in hdus if wanted in (n.upper() for n in e.get("names", ()))),
                None,
            )
        return entry if entry is not None and entry.get("kind") == kind else None


_index_memo: dict[str, BlocksIndex] = {}


def blocks_table_meta(path: Path | str, hdu: Any) -> tuple[int, int, Any] | None:
    """``(index, nrows, header)`` of table HDU *hdu* (an index or a name) of a
    blocks entry: what the table datasets otherwise read from the source's
    file, the header of a compressed table being the one it has without the
    compression. ``None` when the entry
    holds no such table, or was written before its index kept the header."""
    from torchfits._hdu.header import Header

    entry = open_blocks(path).table(hdu)
    if entry is None or not isinstance(entry.get("header"), str):
        return None
    header = Header._from_text(entry["header"])
    return int(entry["index"]), int(entry.get("nrows", 0)), header


def blocks_directory(path: Path | str) -> dict[tuple[str, int], int] | None:
    """``{(EXTNAME, EXTVER): index}`` of a blocks entry's HDUs (EXTNAME upper
    case, the first HDU of each pair), as a scan of the source's headers
    gives it; ``None`` for an entry written before the index recorded them."""
    hdus = open_blocks(path).doc["hdus"]
    if any("extver" not in entry for entry in hdus):
        return None
    directory: dict[tuple[str, int], int] = {}
    for entry in hdus:
        if entry.get("extname") is not None:
            key = (str(entry["extname"]).upper(), int(entry["extver"]))
            directory.setdefault(key, int(entry["index"]))
    return directory


def open_blocks(path: Path | str) -> BlocksIndex:
    """Parse and check a blocks entry's header and index (memoised by stamp).

    Raises :class:`ValueError` for a file that is not a complete, current
    blocks entry for this host (wrong magic/version/byte order, truncated,
    index checksum mismatch).
    """
    fd = _posix.open(path, os.O_RDONLY)
    try:
        return _index_of(path, fd)
    finally:
        os.close(fd)


def _index_of(path: Path | str, fd: int) -> BlocksIndex:
    stamp = _stamp(os.fstat(fd))
    key = os.fspath(path)
    hit = _index_memo.get(key)
    if hit is not None and hit.stamp == stamp:
        return hit
    _index_memo.pop(key, None)  # so that drop_corrupt() knows which file it is about
    head = _posix.pread(fd, PAGE, 0)
    if len(head) < _HEAD.size:
        raise ValueError(f"{path}: truncated blocks entry")
    magic, version, index_len, total, crc, _, index_offset = _HEAD.unpack_from(head)
    if magic != BLOCKS_MAGIC:
        raise ValueError(f"{path}: not a torchfits blocks entry")
    if version != BLOCKS_VERSION:
        raise ValueError(f"{path}: blocks format version {version} unsupported")
    if total != stamp[0]:
        raise ValueError(
            f"{path}: blocks entry is {stamp[0]} bytes, its header says {total}"
        )
    if index_offset + index_len > total:
        raise ValueError(f"{path}: blocks index lies past the end of the file")
    raw = _posix.pread(fd, index_len, index_offset)
    if zlib.crc32(raw) != crc:
        raise ValueError(f"{path}: blocks index fails its checksum")
    doc = json.loads(raw)
    if doc.get("byteorder") != sys.byteorder:
        raise ValueError(f"{path}: blocks entry has {doc.get('byteorder')} byte order")
    index = BlocksIndex(Path(path), stamp, doc)
    _index_memo[key] = index
    return index


_verified_memo: dict[str, tuple[int, int, int]] = {}


def verify_blocks(path: Path, index: BlocksIndex | None = None) -> None:
    """Check every block's CRC-32; raise :class:`IntegrityError` on mismatch.

    Blocks are read through one bounded buffer, not mapped: a check of a
    large entry keeps no more than the buffer resident.
    """
    index = index or open_blocks(path)
    chunk = bytearray(8 << 20)
    with _posix.open_file(path) as handle:
        fd = handle.fileno()
        size = os.fstat(fd).st_size
        if size == 0:
            raise IntegrityError(errno.EIO, f"{path}: empty blocks entry")
        arrays = [
            (entry, array)
            for entry in index.doc["hdus"]
            for array in (entry, *entry.get("columns", {}).values())
        ]
        for entry, array in arrays:
            for number, (offset, length, crc) in enumerate(array.get("blocks", ())):
                value = 0
                done = 0
                while done < length and offset + length <= size:
                    view = memoryview(chunk)[: min(len(chunk), length - done)]
                    got = _posix.preadv(fd, [view], offset + done)
                    if got <= 0:
                        break
                    value = zlib.crc32(view[:got], value)
                    done += got
                if done != length or value != crc:
                    raise IntegrityError(
                        errno.EIO,
                        f"{path}: block {number} of HDU {entry['index']} "
                        "fails its checksum",
                    )


def _verify_once(path: Path, index: BlocksIndex) -> None:
    """Verify on first use: once per process, and once per entry when the
    sidecar can record it (later processes trust the mark)."""
    if not store.verify_datasum_enabled():
        return
    if _verified_memo.get(str(path)) == index.stamp:
        return
    meta = store.read_sidecar(path)
    if meta.get("verified") == list(index.stamp):
        _verified_memo[str(path)] = index.stamp
        return
    verify_blocks(path, index)
    _verified_memo[str(path)] = index.stamp
    fd = store._try_entry_lock(path)
    if fd is None:
        return
    try:
        meta = store.read_sidecar(path)
        if meta:
            meta["verified"] = list(index.stamp)
            store.write_sidecar(path, meta)
    finally:
        store._release(fd)


def _torch_dtype(name: str) -> "torch.dtype":
    import torch

    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"blocks entry: unknown dtype {name!r}")
    return dtype


_MAX_BLOCKS_NDIM = 64


def _entry_geometry(
    path: Path | str, entry: dict[str, Any], file_size: int
) -> tuple["torch.dtype", tuple[int, ...], int, int]:
    """``(dtype, shape, offset, nbytes)`` of a stored array, cross-checked.

    The index is data read from disk: its CRC catches torn writes, not a
    crafted or inconsistent entry. Before anything is allocated or mapped
    from it, the shape must be a short list of non-negative ints whose
    element count times the dtype's item size is ``nbytes``, and
    ``[offset, offset + nbytes)`` must lie inside the file past its header
    page. :class:`IntegrityError` otherwise (callers drop the entry).
    """

    def bad(why: str) -> IntegrityError:
        return IntegrityError(
            errno.EIO, f"{path}: blocks entry for HDU {entry.get('index')}: {why}"
        )

    try:
        dtype = _torch_dtype(str(entry["dtype"]))
    except (KeyError, ValueError) as exc:
        raise bad("unknown dtype") from exc
    shape = entry.get("shape")
    offset = entry.get("offset")
    nbytes = entry.get("nbytes")
    if (
        not isinstance(shape, list)
        or len(shape) > _MAX_BLOCKS_NDIM
        or not all(type(n) is int and n >= 0 for n in shape)
    ):
        raise bad(f"invalid shape {shape!r}")
    if type(offset) is not int or type(nbytes) is not int or nbytes < 0:
        raise bad(f"invalid offset/nbytes {offset!r}/{nbytes!r}")
    count = 1
    for n in shape:
        count *= n
    if count * dtype.itemsize != nbytes:
        raise bad(f"{nbytes} bytes do not hold a {dtype} array of shape {shape}")
    if nbytes and (offset < PAGE or offset + nbytes > file_size):
        raise bad(f"bytes [{offset}, {offset + nbytes}) lie outside the file")
    return dtype, tuple(shape), offset, nbytes


def read_blocks(
    path: Path | str,
    hdu: Any,
    *,
    pin_memory: bool = False,
    verify: bool | None = None,
) -> "torch.Tensor | None":
    """HDU *hdu* of a blocks entry as a tensor, or ``None`` if not stored.

    By default the tensor maps the entry's pages copy-on-write (zero copy:
    in-place edits stay private to the tensor). With *pin_memory* the array
    is read with ``pread`` straight into page-locked host memory, ready for a
    ``non_blocking`` copy to a CUDA device. Blocks are checked against their
    CRC-32 on first use (see :func:`_verify_once`); ``verify=True`` checks
    them on this read, ``False`` skips the check. A failed check raises
    :class:`IntegrityError`.
    """
    import torch

    fd = _posix.open(path, os.O_RDONLY)
    try:
        index = _index_of(path, fd)
        entry = index.hdu(hdu)
        if entry is None:
            return None
        if verify is None:
            _verify_once(index.path, index)
        elif verify:
            verify_blocks(index.path, index)
        if pin_memory:
            dtype, shape, offset, nbytes = _entry_geometry(path, entry, index.stamp[0])
            out = torch.empty(shape, dtype=dtype, pin_memory=True)
            if nbytes:
                _pread_into(fd, out, offset, nbytes)
            return out
        return _map_array(_map_entry(fd), path, entry, index.stamp[0])
    finally:
        os.close(fd)


def _map_entry(fd: int) -> mmap.mmap:
    """The whole blocks entry, mapped copy-on-write: arrays are views of it
    (zero copy; in-place edits stay private), one mapping for them all."""
    return mmap.mmap(fd, 0, access=mmap.ACCESS_COPY)


def _map_array(
    view: mmap.mmap, path: Path | str, entry: dict[str, Any], file_size: int
) -> "torch.Tensor":
    """The stored array *entry* as a view of the mapped entry *view*."""
    import torch

    dtype, shape, offset, nbytes = _entry_geometry(path, entry, file_size)
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype)
    count = nbytes // dtype.itemsize
    return torch.frombuffer(view, dtype=dtype, count=count, offset=offset).view(shape)


def read_blocks_columns(
    path: Path | str, hdu: Any, names: list[str] | None = None
) -> "dict[str, torch.Tensor] | None":
    """Columns *names* (``None``: every column) of table HDU *hdu* of a blocks
    entry, mapped copy-on-write (zero copy), in the table's column order;
    ``None`` when the entry does not hold all of them (read the source).
    Blocks are checked on first use, as :func:`read_blocks` does."""
    fd = _posix.open(path, os.O_RDONLY)
    try:
        index = _index_of(path, fd)
        entry = index.table(hdu)
        if entry is None:
            return None
        stored = entry.get("columns") or {}
        if names is None:
            if not entry.get("complete"):
                return None
            names = list(entry.get("column_order") or stored)
        if any(name not in stored for name in names):
            return None
        _verify_once(index.path, index)
        view = _map_entry(fd)
        return {
            name: _map_array(
                view,
                path,
                {**stored[name], "index": entry.get("index")},
                index.stamp[0],
            )
            for name in names
        }
    finally:
        os.close(fd)


def _pread_into(fd: int, out: "torch.Tensor", offset: int, nbytes: int) -> None:

    buf = tensor_memory(out)
    done = 0
    while done < nbytes:
        got = _posix.preadv(fd, [buf[done:]], offset + done)
        if got <= 0:
            raise IntegrityError(errno.EIO, "blocks entry ends early")
        done += got


def read_blocks_into(path: Path, hdu: Any, out: "torch.Tensor") -> bool:
    """``pread`` HDU *hdu* into the contiguous tensor *out* (same dtype/shape).

    Returns ``False`` when the HDU is not stored. Used to fill a caller's
    (pinned or shared) buffer without an intermediate copy.
    """
    index = open_blocks(path)
    entry = index.hdu(hdu)
    if entry is None:
        return False
    _verify_once(path, index)
    dtype, shape, offset, nbytes = _entry_geometry(path, entry, index.stamp[0])
    if tuple(out.shape) != shape or out.dtype != dtype or not out.is_contiguous():
        raise ValueError("read_blocks_into: out does not match the stored array")
    if nbytes:
        fd = _posix.open(path, os.O_RDONLY)
        try:
            _pread_into(fd, out, offset, nbytes)
        finally:
            os.close(fd)
    return True


def drop_corrupt(path: Path, exc: BaseException) -> None:
    """Remove a derived entry that failed a check (the next use derives it), unless it is
    gone, or another file by now: another process can evict it or make it again."""
    index = _index_memo.get(str(path))
    for key, value in list(_resolve_memo.items()):
        if value[0] == path:
            _resolve_memo.pop(key, None)
    _index_memo.pop(str(path), None)
    _verified_memo.pop(str(path), None)
    _valid_memo.pop(str(path), None)
    try:
        stamp = _stamp(os.stat(path))
    except FileNotFoundError:
        return
    if index is None or index.stamp == stamp:
        _log.warning("dropping corrupt decoded cache entry %s: %s", path, exc)
        store.remove_entry(path, keep_pin=True)


# --------------------------------------------------------------------------
# Dataset-facing resolution.


def resolve(
    item: str,
    layout: str,
    *,
    cache_dir: Path | None = None,
    fetch: Callable[[str], str] | None = None,
    values: str = "physical",
) -> Path:
    """Path of a current derived entry for *item*, deriving it if needed.

    *fetch(item)* returns a local path for a remote *item* whose raw entry is
    not cached (the dataset's own resolve, with its prefetch bookkeeping).
    """
    memo_key = _memo_key(item, layout, values, cache_dir)
    hit = _resolve_memo.get(memo_key)
    if hit is not None:
        dest, watch, watch_stamp, dest_stamp = hit
        try:
            fresh = (
                _stamp(os.stat(dest)) == dest_stamp
                and _stamp_or_none(watch) == watch_stamp
            )
        except OSError:
            fresh = False
        if fresh:
            store.touch(dest)
            store.count("decoded_hits")
            return dest
        _resolve_memo.pop(memo_key, None)
    origin = origin_of(item, cache_dir=cache_dir)
    dest = derived_path(origin, layout, values, cache_dir)
    if not is_current(dest, origin, layout, values):
        if origin.local is None and fetch is not None:
            origin = origin_of(fetch(item), cache_dir=cache_dir)
        dest, _ = ensure_derived(origin, layout, values=values, cache_dir=cache_dir)
    else:
        store.touch(dest)
        store.count("decoded_hits")
    _remember(memo_key, dest, origin, cache_dir)
    return dest


def probably_derived(
    item: str, layout: str, *, cache_dir: Path | None = None, values: str = "physical"
) -> bool:
    """Cheap hint that *item* has a derived entry, for what to fetch ahead."""
    if _memo_key(item, layout, values, cache_dir) in _resolve_memo:
        return True
    origin = origin_of(item, cache_dir=cache_dir)
    return derived_path(origin, layout, values, cache_dir).is_file()


# item -> (entry, watched file, its stamp, entry stamp): a warm read re-checks
# the two stamps (two ``stat`` calls) instead of re-deriving the identity.
_resolve_memo: dict[tuple[Any, ...], tuple[Path, str, Any, Any]] = {}


def _memo_key(
    item: str, layout: str, values: str, cache_dir: Path | None
) -> tuple[Any, ...]:
    """What the entry of *item* depends on: an object is on the server that the
    environment names, a relative path in the current folder."""
    from torchfits._sources import is_fetchable_url
    from torchfits._sources.objstore import server_env

    where = server_env(item) if is_fetchable_url(item) else os.path.abspath(item)
    root = None if cache_dir is None else os.path.abspath(cache_dir)
    return (item, where, layout, values, root)


def _stamp_or_none(path: str) -> tuple[int, int, int] | None:
    try:
        return _stamp(os.stat(path))
    except FileNotFoundError:
        return None


def _remember(
    memo_key: tuple[Any, ...], dest: Path, origin: Origin, cache_dir: Path | None
) -> None:
    # Watch the file the entry was derived from: a changed source file, or a
    # re-fetched raw entry (a new file), changes its stamp. With no raw entry
    # (a remote source whose download was dropped), watch where one would
    # land, so a later fetch is noticed. An evicted or re-derived entry
    # changes its own stamp.
    if origin.local is not None:
        watch = str(origin.local)
    else:
        watch = str(store.entry_path(origin.key, derived_root(origin, cache_dir)))
    try:
        _resolve_memo[memo_key] = (
            dest,
            watch,
            _stamp_or_none(watch),
            _stamp(os.stat(dest)),
        )
    except OSError:
        pass


__all__ = [
    "LAYOUTS",
    "BlocksIndex",
    "Origin",
    "check_layout",
    "derived_name",
    "drop_corrupt",
    "ensure_derived",
    "is_current",
    "layout_of_name",
    "open_blocks",
    "origin_of",
    "read_blocks",
    "read_blocks_into",
    "resolve",
    "verify_blocks",
    "write_blocks_layout",
    "write_fits_layout",
]
