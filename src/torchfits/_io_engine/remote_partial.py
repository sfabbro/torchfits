"""Partial remote reads: fetch only the bytes a read needs.

A read of an ``http(s)://`` or object-store (``s3://``, ``gs://``,
``az://``) URL is turned into a read of a *sparse local copy* (:mod:`.range_cache`): this module plans which byte ranges the local
reader will touch, makes sure they are cached, and hands back the local path.
Everything after that -- the native readers, scaling, null
handling, ``where=`` evaluation -- is the ordinary local read, so results are
identical to a read of the fully downloaded file.

What is fetched:

* every HDU header (walked by ranges with read-ahead; :func:`hdu_index`);
* image cutouts (``read_subset``): only the image rows -- or row segments,
  when rows are wide -- that the window covers, in every plane of a cube;
* tile-compressed image cutouts: the binary-table rows of the tiles the
  window intersects, then the heap bytes their descriptors point to;
* whole-HDU reads (``read``): that HDU's data unit only;
* tables: the row window (or the listed rows), narrowed to the projected
  columns' bytes when rows are wide, plus the heap spans of the selected
  variable-length cells; ``where=`` adds its columns to the projection.

Anything the planner does not understand (gzip-compressed files, servers
without Range support, filesystems without sparse files) makes the hook
return ``None`` and the caller reads a copy of the whole file from the remote
cache (:func:`whole_file`).
``TORCHFITS_HTTP_PARTIAL=0`` forces that path for every read.
"""

from __future__ import annotations

import contextlib
import functools
import http.client
import itertools
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Iterable,
    Iterator,
    Optional,
    Sequence,
    TypeVar,
    cast,
)

from torchfits import _native
from torchfits._errors import HDUNotFoundError, HDUTypeError
from torchfits._fits_structure import (
    BINARY_TABLE_XTENSIONS,
    FitsStructureError,
    HduExtent,
    iter_fits_hdus,
)
from torchfits._sources.base import (
    CacheFullError,
    is_no_answer,
    redact_uri,
    scrub_secrets,
)
from torchfits.http_util import HttpBlockedError, HttpRangeNotSatisfied

from .range_fetch import WholeAnswer
from .range_cache import (
    DEFAULT_GAP_BYTES,
    FILL_RACE_RETRIES,
    MAX_REQUESTS,
    MOST_NEW_COPIES,
    PartialUnsupported,
    Range,
    RangeEntry,
    coalesce,
    default_range_cache,
    range_cache_budget,
    range_cache_ttl,
    subtract,
    total_bytes,
)
from .one_version import has_gone, is_growing
from .paths import FetchedCopy, local_read_path
from .range_fetch import RangeSourceChanged, is_range_url, range_source_for
from .which_hdu import is_auto
from .._numpy import np

_log = logging.getLogger(__name__)
_T = TypeVar("_T")
_S = TypeVar("_S")

FITS_BLOCK = 2880
# Header walk read-ahead: one miss fetches this much, so a run of small HDUs
# costs one round trip instead of one per header.
HEADER_READAHEAD = 64 * 1024
# An image cutout reads each plane's rows y1..y2 as one range when the bytes
# skipped between two row segments are at most this: a request (a round trip,
# and a billed call on object stores) costs about as much as transferring
# this much, so a 64-row cutout of a 20000-pixel-wide float32 image is one
# request, not 64. Wider rows keep one range per row segment.
ROW_GAP_BYTES = 256 * 1024


def partial_enabled() -> bool:
    """False when ``TORCHFITS_HTTP_PARTIAL=0`` forces full downloads.

    Also false where the sparse cache cannot work (no ``os.pread`` /
    ``os.pwrite``, i.e. Windows).
    """
    if not hasattr(os, "pwrite"):
        return False
    return os.environ.get("TORCHFITS_HTTP_PARTIAL", "").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def is_partial_url(path: Any) -> bool:
    """True for a URL partial reads may serve: ``http(s)://`` or an object
    store (``s3://``, ``gs://``, ``az://``, ...)."""
    if not is_range_url(path):
        return False
    # An extension or a section (``url[1][1:10,1:10]``) is native code's to
    # parse, which needs the whole file.
    return not path.rstrip().endswith("]")


def reads_parts(url: Any) -> bool:
    """Whether a read of *url* shall fetch the parts that it needs."""
    return partial_enabled() and is_partial_url(url) and not _has_whole_copy(url)


# When a whole copy was last compared with its source, by its path.
_compared: dict[str, float] = {}
# Whole copies of which the server has another version: when it has said so, and of
# which file with this path.
_outdated: dict[str, tuple[float, tuple[int, int]]] = {}


def _has_whole_copy(url: str) -> bool:
    """Whether the cache has all of this file, for example from ``stage()``.

    A server is asked for its version as often as for that of a file whose parts are
    in the cache. The copy counts unless the server has another version: if the server
    does not answer, and if it has no names for its versions, too, as for datasets.
    An outdated copy stays until something needs the whole file.
    """
    from torchfits import _cache_store as store
    from torchfits._sources import open_source

    source = open_source(url)
    try:
        for tier in store.tiers():
            copy = store.entry_path(source.cache_key, tier.root)
            try:
                st = os.stat(copy)
            except FileNotFoundError:
                continue
            if store.offline():
                return True
            now, ttl = time.monotonic(), range_cache_ttl()
            this = (st.st_ino, st.st_mtime_ns)
            when, which = _outdated.get(str(copy), (0.0, None))
            if which == this and now - when < ttl:
                return False
            before = _compared.get(str(copy))
            if before is not None and now - before < ttl:
                return True
            if _is_outdated(source, copy):
                _outdated[str(copy)] = (now, this)
                _compared.pop(str(copy), None)
                return False
            _outdated.pop(str(copy), None)
            _note_comparison(copy, now)
            return True
    except OSError as exc:
        # The read itself meets the same error, if there still is one then.
        _log.debug("cannot compare %s: %s", redact_uri(url), scrub_secrets(str(exc)))
    finally:
        source.release()
    return False


def _note_comparison(copy: Path, when: float) -> None:
    if len(_compared) > 65536:
        _compared.clear()
    _compared[str(copy)] = when


def _replace_outdated(url: str) -> None:
    """Fetch *url* once more if a read has seen that the server has another version."""
    from torchfits import _cache_store as store
    from torchfits._sources import open_source

    if not _outdated or not is_range_url(url):
        return
    source = open_source(url)
    try:
        copies = [store.entry_path(source.cache_key, t.root) for t in store.tiers()]
        known = [name for name in map(str, copies) if name in _outdated]
        if known:
            now = time.monotonic()
            copy, _ = store.ensure(source, refresh=True)
            _note_comparison(copy, now)
            for name in known:
                _outdated.pop(name, None)
    finally:
        source.release()


def _is_outdated(source: Any, copy: Path) -> bool:
    """Whether the server has another version than *copy*, or names one, and nobody knows
    whether *copy* has it."""
    from torchfits import _cache_store as store

    try:
        is_same = store.compare(source, copy)
    except OSError as exc:
        if not is_no_answer(exc):
            raise
        _log.warning(
            "%s does not answer; reading the local copy: %s",
            source.display,
            scrub_secrets(str(exc)),
        )
        return False
    if is_same is None:
        has_name = source.asked.tag is not None
        return has_name or not store.read_sidecar(copy).get("version")
    return not is_same


class _Answers(threading.local):
    """What :func:`_run` has learned about the last URL that this thread could not read in
    parts: the answer to its request, if that is the whole file."""

    last: tuple[str, Any] | None = None

    def keep(self, url: str, response: Any) -> None:
        self.take("")
        self.last = url, response

    def take(self, url: str) -> Any:
        last, self.last = self.last, None
        if last is None or last[0] == url:
            return None if last is None else last[1]
        with contextlib.suppress(OSError, http.client.HTTPException):
            last[1].close()
        return None


_answers = _Answers()


def _was_fetched(copy: str, begin: float) -> bool:
    """Whether *copy* has come from its server since *begin*."""
    from torchfits import _cache_store as store

    try:
        # Its sidecar says so, but takes longer to read than a small image.
        if os.stat(copy).st_mtime < begin - 1:
            return False
    except OSError:
        return False
    return bool(store.read_sidecar(Path(copy)).get("fetched", 0) >= begin)


def whole_file(url: str) -> str:
    """The local copy of *url*, for a read that partial reads cannot serve.

    The file is fetched whole into the remote cache (retries, tiers,
    integrity checks). An extension or a section (``url[1][1:10,1:10]``)
    selects from the copy.
    """
    from torchfits.data.remote import resolve_local_path

    from .paths import cfitsio_base_path

    base = cfitsio_base_path(url)
    _replace_outdated(base)
    begin, now = time.time(), time.monotonic()
    path = resolve_local_path(base, answer=_answers.take(base))
    if path != base and _was_fetched(path, begin):
        # Nobody has to ask the server right away whether that is the current version.
        _note_comparison(Path(path), now)
    copy = FetchedCopy(path + url[len(base) :])
    copy.url = redact_uri(url)
    return copy


# ---------------------------------------------------------------------------
# header cards
# ---------------------------------------------------------------------------


def card_text(raw: bytes | None) -> str | None:
    """Value of a raw card tail (bytes after ``= ``): string or bare token."""
    if raw is None:
        return None
    text = raw.decode("latin-1").lstrip()
    if text.startswith("'"):
        out: list[str] = []
        i = 1
        while i < len(text):
            ch = text[i]
            if ch == "'":
                if i + 1 < len(text) and text[i + 1] == "'":
                    out.append("'")
                    i += 2
                    continue
                break
            out.append(ch)
            i += 1
        return "".join(out).rstrip()
    return text.split("/", 1)[0].strip()


def card_int(cards: dict[str, bytes], key: str, default: int | None = None) -> int:
    value = card_text(cards.get(key))
    if value is None or value == "":
        if default is None:
            raise PartialUnsupported(f"header lacks {key}")
        return default
    try:
        return int(value)
    except ValueError:
        try:
            as_float = float(value.replace("D", "E"))
        except ValueError:
            raise PartialUnsupported(f"{key}={value!r} is not an integer") from None
        if not as_float.is_integer():
            raise PartialUnsupported(f"{key}={value!r} is not an integer") from None
        return int(as_float)


@dataclass(frozen=True)
class Hdu:
    """One HDU of a remote file: where it is and the cards planning needs. What they say
    is kept, as a table can have hundreds of columns, and each read asks for them."""

    extent: HduExtent

    @property
    def index(self) -> int:
        return self.extent.index

    @property
    def cards(self) -> dict[str, bytes]:
        return self.extent.cards

    @property
    def data_start(self) -> int:
        return self.extent.data_start

    @property
    def data_end(self) -> int:
        return self.extent.data_start + self.extent.data_size

    @functools.cached_property
    def xtension(self) -> str:
        if self.index == 0:
            return "PRIMARY"
        return (card_text(self.cards.get("XTENSION")) or "").strip().upper()

    @functools.cached_property
    def is_compressed_image(self) -> bool:
        return self.xtension in BINARY_TABLE_XTENSIONS and (
            (card_text(self.cards.get("ZIMAGE")) or "").upper() == "T"
        )

    @functools.cached_property
    def is_compressed_table(self) -> bool:
        return self.xtension == "BINTABLE" and (
            (card_text(self.cards.get("ZTABLE")) or "").upper() == "T"
        )

    @functools.cached_property
    def is_table(self) -> bool:
        # A tile-compressed table (ZTABLE) is not a table here: its rows are
        # tiles (see ensure_ztable_rows), unpacked here.
        return (
            self.xtension == "TABLE" or self.xtension in BINARY_TABLE_XTENSIONS
        ) and not (self.is_compressed_image or self.is_compressed_table)

    @functools.cached_property
    def columns(self) -> list[Column]:
        return _binary_columns(self)

    def int(self, key: str, default: int | None = None) -> int:
        return card_int(self.cards, key, default)

    def text(self, key: str) -> str | None:
        return card_text(self.cards.get(key))


# ---------------------------------------------------------------------------
# entries and the HDU index
# ---------------------------------------------------------------------------

_index_lock = threading.Lock()
_index_memo: dict[tuple[str, str], _Walk] = {}


def _reset_index_lock_in_child() -> None:
    # A forked worker must not inherit the lock held by a parent thread.
    global _index_lock
    _index_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_index_lock_in_child)


# Validating probe of a header-only read of the primary HDU: eight FITS
# blocks (288 cards) instead of the general 64 KiB read-ahead.
HEADER_PROBE_BYTES = 8 * 2880


def open_entry(url: str, *, stream: bool = False, head_bytes: int = 0) -> RangeEntry:
    """The range-cache entry of *url*, opened and version-checked.

    ``stream=True`` keeps the opening request's body open for a read that
    will want the file from its start (see :meth:`RangeEntry.open`);
    *head_bytes* sizes the validating probe of a new entry.
    """
    entry = default_range_cache().entry(range_source_for(url))
    entry.open(stream=stream, head_bytes=head_bytes)
    return entry


def _reads_from_front(hdu: Any) -> bool:
    """True when a whole-HDU read of *hdu* likely starts right after HDU 0's
    header: the primary HDU, or HDU 1 (a table behind an empty primary)."""
    if hdu is None or (isinstance(hdu, str) and hdu.strip().lower() == "auto"):
        return True
    return isinstance(hdu, int) and not isinstance(hdu, bool) and hdu in (0, 1)


@dataclass
class _Walk:
    """The HDUs walked so far for one remote file version."""

    hdus: list[Hdu]
    complete: bool = False


def hdu_index(
    entry: RangeEntry, upto: int | None = None, *, want_data: bool = False
) -> list[Hdu]:
    """HDUs of the remote file, walked by Range requests (headers only).

    With *upto*, the walk stops once HDU *upto* is known (or the file ends):
    reaching HDU *k* costs the headers of HDUs 0..k, not of the whole file.
    Without it every HDU is walked. The result is a prefix of the HDU list
    when the walk stopped early.

    ``want_data=True`` (the caller will read HDU *upto* whole) sizes the
    request for its header like the extension before it, so that in a run of
    equal extensions -- the usual MEF -- the data arrives with the header
    instead of one round trip later.
    """
    with entry._lock:
        key = (entry.digest, entry._version().version)
        with _index_lock:
            walk = _index_memo.get(key)
        if walk is None:
            walk = _Walk([])
        else:
            # The memo outlives the cached bytes (eviction, another cache
            # directory): make sure every known header is still there -- a
            # no-op when it is, concurrent ranged GETs instead of a walk
            # when not.
            spans = [(h.extent.header_start, h.data_start) for h in walk.hdus]
            if want_data and upto is not None and upto < len(walk.hdus):
                target_hdu = walk.hdus[upto]
                spans.append((target_hdu.data_start, target_hdu.data_end))
            entry.ensure(spans, gap=0)
        target = upto if upto is not None else -1
        if not walk.complete and (upto is None or target >= len(walk.hdus)):
            if walk.hdus:
                last = walk.hdus[-1].extent
                start = (last.index + 1, min(last.end, entry.size))
            else:
                start = (0, 0)
            reader = entry.reader(readahead=HEADER_READAHEAD)
            reader.seek(start[1])
            try:
                complete = True
                for extent in iter_fits_hdus(
                    cast(Any, reader), entry.size, check_data=False, start=start
                ):
                    walk.hdus.append(Hdu(extent))
                    if upto is not None and extent.index >= upto:
                        complete = False
                        break
                    if want_data and upto is not None and extent.index == upto - 1:
                        reader.set_readahead(
                            _final_hop_readahead(walk.hdus, entry.size)
                        )
            except FitsStructureError as exc:
                raise PartialUnsupported(f"not a plain FITS file: {exc}") from exc
            walk.complete = complete
        with _index_lock:
            if len(_index_memo) > 256:
                _index_memo.clear()
            _index_memo[key] = walk
        return walk.hdus


# Cap on the speculative read-ahead of the final header hop.
FINAL_HOP_MAX_BYTES = 64 * 1024 * 1024


def _final_hop_readahead(hdus: list[Hdu], size: int) -> int:
    """Read-ahead for the header of the HDU after ``hdus[-1]`` when its data
    is wanted too: the size of that previous extension (header + data), if it
    is an extension; the plain header read-ahead otherwise."""
    last = hdus[-1].extent
    if last.index == 0:
        return HEADER_READAHEAD
    span = last.end - last.header_start
    return max(HEADER_READAHEAD, min(span, FINAL_HOP_MAX_BYTES, size))


# ---------------------------------------------------------------------------
# TFORM layout
# ---------------------------------------------------------------------------

_TFORM = re.compile(r"^\s*(\d*)\s*([LXBIJKAEDCMPQ])(.*)$")
_ELEM_BYTES = {
    "L": 1,
    "B": 1,
    "A": 1,
    "I": 2,
    "J": 4,
    "E": 4,
    "K": 8,
    "D": 8,
    "C": 8,
    "M": 16,
    "P": 8,
    "Q": 16,
}


@dataclass(frozen=True)
class Column:
    index: int  # 1-based TTYPE/TFORM number
    name: str
    offset: int  # byte offset in the row
    width: int  # bytes in the row
    vla: str | None  # "P"/"Q" for variable-length arrays
    heap_code: str | None  # element type of the heap array


def _field_bytes(repeat: int, code: str) -> int:
    if code == "X":
        return (repeat + 7) // 8
    return repeat * _ELEM_BYTES[code]


def binary_columns(hdu: Hdu) -> Sequence[Column]:
    """Byte layout of a BINTABLE row (raises PartialUnsupported if odd)."""
    return hdu.columns


def _binary_columns(hdu: Hdu) -> list[Column]:
    nfields = hdu.int("TFIELDS", 0)
    columns: list[Column] = []
    offset = 0
    for i in range(1, nfields + 1):
        tform = hdu.text(f"TFORM{i}") or ""
        match = _TFORM.match(tform.upper())
        if match is None:
            raise PartialUnsupported(f"unparsed TFORM{i}={tform!r}")
        repeat = int(match.group(1)) if match.group(1) else 1
        code = match.group(2)
        vla = heap_code = None
        if code in ("P", "Q"):
            vla = code
            rest = match.group(3).lstrip()
            heap_code = rest[:1] if rest[:1] in _ELEM_BYTES or rest[:1] == "X" else None
            if heap_code is None or heap_code in ("P", "Q"):
                raise PartialUnsupported(f"unparsed VLA TFORM{i}={tform!r}")
        width = _field_bytes(repeat, code)
        name = (hdu.text(f"TTYPE{i}") or "").strip()
        columns.append(Column(i, name, offset, width, vla, heap_code))
        offset += width
    if offset != hdu.int("NAXIS1"):
        raise PartialUnsupported(
            f"TFORM widths ({offset}) disagree with NAXIS1 ({hdu.int('NAXIS1')})"
        )
    return columns


def _heap_bytes(code: str, nelem: int) -> int:
    if code == "X":
        return (nelem + 7) // 8
    return nelem * _ELEM_BYTES[code]


def heap_spans(
    entry: RangeEntry,
    hdu: Hdu,
    columns: Sequence[Column],
    row_ranges: Sequence[Range],
) -> list[Range]:
    """Absolute heap ranges of the VLA cells of *columns* in *row_ranges*.

    The row bytes (descriptors) must already be cached. Rows are 0-based
    half-open ``[first, stop)`` spans.
    """
    vla = [c for c in columns if c.vla is not None]
    if not vla:
        return []
    rowbytes = hdu.int("NAXIS1")
    nrows = hdu.int("NAXIS2")
    heap_base = hdu.data_start + hdu.int("THEAP", rowbytes * nrows)
    starts: list[Any] = []
    stops: list[Any] = []
    step = max(1, (64 << 20) // max(1, rowbytes))
    chunks = [
        (a, min(stop, a + step))
        for first, stop in row_ranges
        for a in range(first, stop, step)
    ]
    for first, stop in chunks:
        raw = entry.read(hdu.data_start + first * rowbytes, (stop - first) * rowbytes)
        rows = np.frombuffer(raw, dtype=np.uint8).reshape(stop - first, rowbytes)
        for col in vla:
            assert col.heap_code is not None
            if col.vla == "P":
                cell = np.ascontiguousarray(rows[:, col.offset : col.offset + 8])
                # 'P' descriptors are unsigned 32-bit (count, offset): a heap
                # offset past 2 GiB must not read as negative.
                desc = cell.view(">u4").astype(np.int64)
            else:
                cell = np.ascontiguousarray(rows[:, col.offset : col.offset + 16])
                desc = cell.view(">i8").astype(np.int64)
            nelem = desc[:, 0]
            off = desc[:, 1]
            if col.heap_code == "X":
                nbytes = (nelem + 7) // 8
            else:
                nbytes = nelem * _ELEM_BYTES[col.heap_code]
            keep = nbytes > 0
            if not bool(keep.any()):
                continue
            begin = heap_base + off[keep]
            starts.append(begin)
            stops.append(begin + nbytes[keep])
    if not starts:
        return []
    begin = np.concatenate(starts)
    end = np.concatenate(stops)
    if bool((begin < hdu.data_start).any()) or bool((end > entry.size).any()):
        raise PartialUnsupported("VLA descriptor points outside the file")
    return _coalesce_arrays(begin, end, DEFAULT_GAP_BYTES)


def _coalesce_arrays(begin: Any, end: Any, gap: int) -> list[Range]:
    """:func:`coalesce` for numpy arrays of starts and stops (many spans)."""
    order = np.argsort(begin, kind="stable")
    begin = begin[order]
    end = end[order]
    reach = np.maximum.accumulate(end)
    breaks = np.nonzero(begin[1:] > reach[:-1] + gap)[0] + 1
    first = np.concatenate(([0], breaks))
    last = np.concatenate((breaks - 1, [len(begin) - 1]))
    return [(int(begin[a]), int(reach[b])) for a, b in zip(first, last)]


# ---------------------------------------------------------------------------
# planners
# ---------------------------------------------------------------------------


def _image_axes(hdu: Hdu) -> list[int]:
    naxis = hdu.int("NAXIS", 0)
    return [hdu.int(f"NAXIS{i}") for i in range(1, naxis + 1)]


def plan_image_subset(hdu: Hdu, x1: int, y1: int, x2: int, y2: int) -> list[Range]:
    """Row (segment) ranges of an uncompressed image window, every plane."""
    axes = _image_axes(hdu)
    if len(axes) < 2:
        return []
    elem = abs(hdu.int("BITPIX")) // 8
    n1, n2 = axes[0], axes[1]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(n1, x2), min(n2, y2)
    if x2 <= x1 or y2 <= y1:
        return []
    planes = 1
    for n in axes[2:]:
        planes *= n
    row = n1 * elem
    # The pixels follow any PCOUNT parameter values, as CFITSIO reads them.
    base = hdu.data_start + max(0, hdu.int("PCOUNT", 0)) * elem
    out: list[Range] = []
    if (n1 - (x2 - x1)) * elem <= ROW_GAP_BYTES:
        for p in range(planes):
            plane = base + p * n2 * row
            begin = plane + y1 * row + x1 * elem
            out.append((begin, plane + (y2 - 1) * row + x2 * elem))
    else:
        seg = (x2 - x1) * elem
        for p in range(planes):
            plane = base + p * n2 * row + x1 * elem
            for y in range(y1, y2):
                start = plane + y * row
                out.append((start, start + seg))
    return out


def _tile_rows(hdu: Hdu, x1: int, y1: int, x2: int, y2: int) -> list[int]:
    """0-based table rows of the compressed tiles a window intersects."""
    zaxes = [hdu.int(f"ZNAXIS{i}") for i in range(1, hdu.int("ZNAXIS") + 1)]
    if len(zaxes) < 2:
        return list(range(hdu.int("NAXIS2")))
    tiles = [
        hdu.int(f"ZTILE{i}", zaxes[0] if i == 1 else 1)
        for i in range(1, len(zaxes) + 1)
    ]
    if any(t <= 0 for t in tiles):
        raise PartialUnsupported(f"invalid ZTILE {tiles}")
    counts = [(n + t - 1) // t for n, t in zip(zaxes, tiles)]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(zaxes[0], x2), min(zaxes[1], y2)
    if x2 <= x1 or y2 <= y1:
        return []
    spans = [
        range(x1 // tiles[0], (x2 - 1) // tiles[0] + 1),
        range(y1 // tiles[1], (y2 - 1) // tiles[1] + 1),
        *(range(c) for c in counts[2:]),
    ]
    strides = [1]
    for c in counts[:-1]:
        strides.append(strides[-1] * c)
    rows = [0]
    for axis, span in enumerate(spans):
        rows = [r + t * strides[axis] for r in rows for t in span]
    rows.sort()
    if rows and rows[-1] >= hdu.int("NAXIS2"):
        raise PartialUnsupported("tile grid larger than the compressed table")
    return rows


def _rows_to_ranges(rows: Iterable[int]) -> list[Range]:
    out: list[Range] = []
    for r in rows:
        if out and out[-1][1] == r:
            out[-1] = (out[-1][0], r + 1)
        else:
            out.append((r, r + 1))
    return out


def _table_row_bytes(
    hdu: Hdu, columns: Sequence[Column] | None, row_ranges: Sequence[Range]
) -> list[Range]:
    """Byte ranges of *row_ranges*, narrowed to *columns* when rows are wide."""
    rowbytes = hdu.int("NAXIS1")
    base = hdu.data_start
    whole = [(base + a * rowbytes, base + b * rowbytes) for a, b in row_ranges]
    if not columns:
        return whole
    fields = coalesce((c.offset, c.offset + c.width) for c in columns)
    selected = sum(e - s for s, e in fields)
    nrows = sum(b - a for a, b in row_ranges)
    if rowbytes - selected <= ROW_GAP_BYTES or nrows * len(fields) > 1_000_000:
        return whole
    out: list[Range] = []
    for a, b in row_ranges:
        for r in range(a, b):
            row = base + r * rowbytes
            out.extend((row + s, row + e) for s, e in fields)
    return out


def _select_columns(
    all_columns: Sequence[Column], names: Optional[Sequence[str]]
) -> list[Column] | None:
    """Columns named in *names* (case-insensitive); ``None`` = all."""
    if not names:
        return None
    wanted = {str(n).strip().upper() for n in names}
    picked = [c for c in all_columns if c.name.strip().upper() in wanted]
    if len({c.name.strip().upper() for c in picked}) < len(wanted):
        return None  # an unknown name: the reader raises; fetch everything
    return picked


def where_columns(where: Optional[str], known: Sequence[Column]) -> list[str] | None:
    """Which of the columns *known* a ``where=`` predicate reads; ``None`` if it cannot be
    parsed."""
    if where is None:
        return []
    try:
        from torchfits._where import columns_for

        return columns_for(where, {column.name for column in known})
    except Exception:  # noqa: BLE001 - the reader reports the real error
        return None


# ---------------------------------------------------------------------------
# the hooks
# ---------------------------------------------------------------------------


@dataclass
class Localized:
    """A remote file served from its sparse local copy."""

    url: str
    entry: RangeEntry
    version: str = ""

    def __post_init__(self) -> None:
        if not self.version and self.entry.stat is not None:
            self.version = self.entry.stat.version

    @property
    def hdus(self) -> list[Hdu]:
        """Every HDU (walks the whole file's headers once)."""
        self._check_version()
        return hdu_index(self.entry)

    def get(self, index: int, *, want_data: bool = False) -> Hdu:
        """HDU *index*, walking only as far as it; IndexError past the end.

        ``want_data``: the caller reads that HDU whole (see hdu_index).
        """
        self._check_version()
        hdus = hdu_index(self.entry, upto=index, want_data=want_data)
        if index >= len(hdus):
            raise IndexError(index)
        return hdus[index]

    @functools.cached_property
    def shown(self) -> str:
        """The URL for messages (credentials and signatures redacted)."""
        return redact_uri(self.url)

    @property
    def path(self) -> str:
        """The local copy, which messages call by its URL."""
        self._check_version()
        data = self.entry.data_path
        if data is None:  # another reader has seen a change in this moment
            raise RangeSourceChanged(f"{self.shown}: remote file changed")
        path = FetchedCopy(data)
        path.url = self.shown
        is_growing(str(path))
        return path

    def resolve(
        self, hdu: Any, *, want_data: bool = False, of_table: bool = False
    ) -> int:
        """Index of *hdu* (int or EXTNAME) with torchfits' own lookup rules, which are
        others for a table: an image can have the same name."""
        if isinstance(hdu, bool):
            raise PartialUnsupported("bool HDU")
        if of_table and is_auto(hdu):
            for index in itertools.count():
                try:
                    found = self.get(index)
                except IndexError:
                    raise HDUTypeError.without_tables(self.shown) from None
                if found.is_table or found.is_compressed_table:
                    return index
        if isinstance(hdu, int):
            if hdu >= 0:
                try:
                    self.get(hdu, want_data=want_data)
                    return hdu
                except IndexError:
                    pass
            raise HDUNotFoundError.for_request(self.path, hdu, len(self.hdus))
        if isinstance(hdu, str):
            self.hdus  # a name may be on any HDU: every header must be cached
            find: Any = _native.find_table if of_table else _native.find_hdu
            try:
                return int(find(self.path, hdu))
            except Exception as exc:  # noqa: BLE001 - re-raised typed
                raise HDUNotFoundError.for_request(
                    self.path, hdu, len(self.hdus)
                ) from exc
        raise PartialUnsupported(f"HDU selector {hdu!r}")

    def _check_version(self) -> None:
        stat = self.entry.stat
        if stat is None or stat.version != self.version:
            # The entry moved to another version (a change seen by another
            # reader of the same URL): what was planned is for the old one.
            raise RangeSourceChanged(f"{self.shown}: remote file changed")

    def ensure(self, ranges: Iterable[Range], *, defer: bool = False) -> None:
        self._check_version()
        self.entry.ensure(ranges, defer=defer)

    def into_one_file(self, fetch: Callable[[], _T]) -> _T:
        """*fetch()*, and once more if the local copy was another file in the end.

        When somebody has evicted the copy, a new one begins without what earlier
        requests of the same read have put into the old one. So whoever wants to know
        the :attr:`path` that has everything asks for it in *fetch*.
        """
        for _ in range(MOST_NEW_COPIES):
            before = self.entry.data_path
            try:
                fetched = fetch()
            except RangeSourceChanged:
                raise
            except Exception:
                if before is not None and before.is_file():
                    raise
                continue
            if self.entry.data_path == before:
                return fetched
        raise PartialUnsupported(
            f"{self.shown}: somebody removes the local copy again and again"
        )


def read_fetched(
    fetch: Callable[[], tuple[str, _S]], read: Callable[[str, _S], _T]
) -> _T:
    """``read(*fetch())``, where ``fetch`` gives the name of a local copy first.

    Anybody can remove that copy before ``read`` has opened it: another program that
    needs room in the cache, or a call of ``clear_cache``. Then both begin again.
    """
    for _ in range(MOST_NEW_COPIES):
        path, found = fetch()
        try:
            return read(path, found)
        except Exception:
            if os.path.exists(local_read_path(path)):
                raise
            _log.debug("somebody has removed the local copy %s", path)
    return read(*fetch())


def _run(
    url: str,
    plan: Callable[[Localized], _T],
    *,
    stream: bool = False,
    head_bytes: int = 0,
) -> _T | None:
    """Open *url*'s entry, walk its headers and run *plan*; ``None`` = fall back.

    A remote change detected mid-read drops the entry and starts over once.
    """
    for attempt in (0, 1):
        entry: RangeEntry | None = None
        has_only_time = False
        try:
            entry = open_entry(url, stream=stream, head_bytes=head_bytes)
            has_only_time = entry.stat is not None and entry.stat.strong_etag is None
            local = Localized(url, entry)
            local.get(0)  # a plain FITS file at all? (gzip etc. fall back)
            return local.into_one_file(functools.partial(plan, local))
        except RangeSourceChanged:
            if attempt == 0:
                continue
            if has_only_time:
                # One name can stand for several servers, on each of which the same
                # file has another time. All of it from one answer is of one version.
                return None
            raise
        except (PartialUnsupported, HttpRangeNotSatisfied) as exc:
            _log.debug(
                "partial read of %s not possible: %s",
                redact_uri(url),
                scrub_secrets(str(exc)),
            )
            if isinstance(exc, WholeAnswer):
                _answers.keep(url, exc.response)
            return None
        except HttpBlockedError:
            raise
        finally:
            if entry is not None:
                entry.close_stream()
    return None  # pragma: no cover


# First look at a file whose reader wants windows of an image. In a compressed file the
# places of the tiles come behind the header, often further away than the usual 64 KiB,
# and another request takes longer than these bytes do.
WINDOW_PROBE_BYTES = 256 * 1024


def localize_windows(url: str, plan: Callable[[Localized], _T]) -> _T | None:
    """``plan(local)`` for a caller that reads windows of an image next; ``None`` =
    fall back."""
    return _run(url, plan, head_bytes=WINDOW_PROBE_BYTES)


def localize_subset(
    url: str, hdu: Any, x1: int, y1: int, x2: int, y2: int
) -> tuple[str, int] | None:
    """A local copy with the headers and the bytes that a window of an image needs, and
    the number of the HDU."""

    def plan(local: Localized) -> tuple[str, int]:
        index = local.resolve(hdu)
        ensure_subsets(local, index, [(x1, y1, x2, y2)])
        return local.path, index

    return _run(url, plan, head_bytes=WINDOW_PROBE_BYTES)


def _ensure_parts(
    local: Localized, ranges: Iterable[Range], *, defer: bool = False
) -> None:
    """Fetch these parts, as many of them at the same time as one call can.

    That call would also fetch what is between the parts, if there were more of them.
    What is between two of so many comes along when it costs no more than a request.
    """
    parts = coalesce(ranges, DEFAULT_GAP_BYTES)
    if len(parts) > MAX_REQUESTS:
        parts = coalesce(parts, ROW_GAP_BYTES)
    for at in range(0, max(1, len(parts)), MAX_REQUESTS):
        local.ensure(parts[at : at + MAX_REQUESTS], defer=defer)


def ensure_subsets(
    local: Localized, index: int, boxes: Iterable[tuple[int, int, int, int]]
) -> None:
    """Fetch what these windows ``(x1, y1, x2, y2)`` of HDU *index* need into *local*'s
    cache, as many parts at the same time as it can."""
    h = local.get(index)
    if h.is_compressed_image:
        rows = {row for box in boxes for row in _tile_rows(h, *box)}
        row_ranges = _rows_to_ranges(sorted(rows))
        _ensure_parts(local, _table_row_bytes(h, None, row_ranges))
        _ensure_parts(local, heap_spans(local.entry, h, binary_columns(h), row_ranges))
    elif h.xtension in ("PRIMARY", "IMAGE"):
        _ensure_parts(
            local, (part for box in boxes for part in plan_image_subset(h, *box))
        )
    # Anything else: headers suffice for the reader to raise its own error.


def ensure_table_rows(
    local: Localized,
    index: int,
    *,
    columns: Optional[Sequence[str]],
    row_ranges: Optional[Sequence[Range]],
    where: Optional[str] = None,
    defer: bool = False,
) -> None:
    """Fetch a table's row window(s) for the projected columns (+ heap).

    ``defer=True`` (a background prefetch) fetches the row bytes into memory
    only (see ``RangeEntry.commit_staged``); heap cells, which need the row
    descriptors on disk, are left to the read itself.
    """
    h = local.get(index)
    if h.is_compressed_table:
        ensure_ztable_rows(
            local, index, columns=columns, row_ranges=row_ranges, where=where
        )
        return
    if not h.is_table:
        # An image (or compressed image) read through a table entry point:
        # the reader raises its own error; or it is an image read() with
        # row options, which needs the whole unit.
        local.ensure([(h.data_start, h.data_end)])
        return
    nrows = h.int("NAXIS2", 0)
    if row_ranges is None:
        row_ranges = [(0, nrows)]
    row_ranges = [(max(0, a), min(nrows, b)) for a, b in row_ranges if b > a]
    row_ranges = [r for r in row_ranges if r[1] > r[0]]
    if h.xtension == "TABLE":
        _ensure_parts(local, _table_row_bytes(h, None, row_ranges), defer=defer)
        return
    all_columns = binary_columns(h)
    names: list[str] | None = None
    if columns:
        extra = where_columns(where, all_columns)
        if extra is not None:
            names = [*columns, *extra]
    selected = _select_columns(all_columns, names)
    _ensure_parts(local, _table_row_bytes(h, selected, row_ranges), defer=defer)
    if defer:
        return
    vla_cols = [c for c in (selected or all_columns) if c.vla is not None]
    if vla_cols:
        _ensure_parts(local, heap_spans(local.entry, h, vla_cols, row_ranges))


def ensure_ztable_rows(
    local: Localized,
    index: int,
    *,
    columns: Optional[Sequence[str]],
    row_ranges: Optional[Sequence[Range]],
    where: Optional[str] = None,
) -> None:
    """Fetch what decoding some rows and columns of a tile-compressed table
    (``ZTABLE``) needs: the per-tile descriptor rows, then the heap blocks of
    the selected columns in the tiles that hold the requested rows.

    A column that was variable-length before compression keeps its arrays
    inside its compressed blocks; a read that needs one fetches the whole
    data unit, as does a table whose layout this cannot parse.
    """
    from torchfits.fits_schema import parse_tform

    h = local.get(index)
    whole = [(h.data_start, h.data_end)]
    try:
        all_columns = binary_columns(h)
    except PartialUnsupported:
        local.ensure(whole)
        return
    names: list[str] | None = None
    if columns:
        extra = where_columns(where, all_columns)
        if extra is not None:
            names = [*columns, *extra]
    selected = _select_columns(all_columns, names) or all_columns
    if any(c.vla is None for c in selected) or any(
        parse_tform(h.text(f"ZFORM{c.index}") or "").vla for c in selected
    ):
        local.ensure(whole)
        return
    from torchfits._table.ztable import tile_spans

    nrows = h.int("ZNAXIS2", 0)
    ntiles = h.int("NAXIS2", 0)
    tile = h.int("ZTILELEN", 0)
    if nrows > 0 and tile < 1:
        local.ensure(whole)  # corrupt: the decoder reports it from the bytes
        return
    tile = min(max(tile, 1), max(nrows, 1))
    tiles = tile_spans(nrows, tile, row_ranges or [(0, nrows)])
    # The decoder reads every tile's descriptor row (16 bytes per column and
    # tile): fetch them all, then only the wanted blocks of the heap.
    local.ensure([(h.data_start, h.data_start + h.int("NAXIS1") * ntiles)])
    if tiles:
        local.ensure(heap_spans(local.entry, h, selected, tiles))


class TooLarge(Exception):
    """The rows of the table in this HDU should not all be on the disk at the same time.
    ``rows`` of them make a good part."""

    def __init__(self, hdu: int, rows: int) -> None:
        super().__init__(hdu, rows)
        self.hdu = hdu
        self.rows = rows


def _bytes_of_row(
    hdu: Hdu, columns: Optional[Sequence[str]], where: Optional[str]
) -> int:
    """How many bytes a read of these columns fetches for each row, on average."""
    rowbytes = max(1, hdu.int("NAXIS1", 1))
    if hdu.xtension == "TABLE":
        return rowbytes
    every = binary_columns(hdu)
    extra = where_columns(where, every)
    names = [*columns, *extra] if columns and extra is not None else None
    picked = _select_columns(every, names) or every
    width = sum(column.width for column in picked)
    if rowbytes - width <= ROW_GAP_BYTES:
        width = rowbytes
    if any(column.vla for column in picked):
        width += hdu.int("PCOUNT", 0) // max(1, hdu.int("NAXIS2", 1))
    return max(1, width)


def _room_for_rows(
    local: Localized,
    hdu: Hdu,
    first: int,
    stop: int,
    each: Callable[[], int],
    readers: int = 1,
) -> int | None:
    """How many bytes of these rows may be on the disk at the same time, None if all of
    them. ``each()`` of them has so many. What is there already may stay. There are
    *readers* with as many rows."""
    rowbytes = max(1, hdu.int("NAXIS1", 1))
    begin, end = (hdu.data_start + row * rowbytes for row in (first, stop))
    missing = total_bytes(local.entry.missing([(begin, end)]))
    if not missing:
        return None
    return local.entry.room_for(missing * each() // rowbytes, readers)


def refuse_large(
    local: Localized,
    index: int,
    columns: Optional[Sequence[str]],
    row_ranges: Optional[Sequence[Range]],
    where: Optional[str] = None,
) -> None:
    """Raise :class:`TooLarge` if a read of these rows had better go in parts."""
    h = local.get(index)
    if not h.is_table or h.is_compressed_table:
        return
    nrows = h.int("NAXIS2", 0)
    for first, stop in row_ranges or [(0, nrows)]:
        stop = min(nrows, stop)
        if stop - first > 1:

            def each() -> int:
                return _bytes_of_row(h, columns, where)

            room = _room_for_rows(local, h, first, stop, each)
            if room is not None:
                part = min(SCAN_WINDOW_BYTES, room // 2)
                raise TooLarge(index, max(1, part // each()))


def localize_table(
    url: str,
    hdu: Any,
    *,
    columns: Optional[Sequence[str]] = None,
    row_ranges: Optional[Sequence[Range]] = None,
    where: Optional[str] = None,
    can_be_in_parts: bool = False,
) -> tuple[str, int] | None:
    """A local copy with the headers and what a read of a table needs (``table.read``,
    ``scan``, ``read``), and the number of the HDU."""

    def plan(local: Localized) -> tuple[str, int]:
        index = local.resolve(hdu, of_table=True)
        if can_be_in_parts:
            refuse_large(local, index, columns, row_ranges, where)
        try:
            ensure_table_rows(
                local, index, columns=columns, row_ranges=row_ranges, where=where
            )
        except CacheFullError as exc:
            # The disk can have less room than it says, as with a quota. Nobody knows how
            # much, and a scan with small parts still fetches several at a time.
            h = local.get(index)
            if not can_be_in_parts or not h.is_table or h.is_compressed_table:
                raise
            each = _bytes_of_row(h, columns, where)
            raise TooLarge(index, max(1, SCAN_WINDOW_BYTES // 8 // each)) from exc
        return local.path, index

    return _run(url, plan, stream=row_ranges is None and _reads_from_front(hdu))


def row_ranges_for(
    *,
    start_row: int = 1,
    num_rows: int = -1,
    rows: Optional[Sequence[int]] = None,
) -> list[Range] | None:
    """0-based half-open row spans from torchfits' row arguments.

    ``start_row`` is 1-based and ``num_rows=-1`` means "to the end" (``None``
    is returned for the whole table); ``rows`` are 0-based indices.
    """
    if rows is not None:
        try:
            picked = sorted({int(r) for r in rows})
        except (TypeError, ValueError):
            return None
        if any(r < 0 for r in picked):
            return None
        return _rows_to_ranges(picked)
    first = max(0, int(start_row) - 1)
    if num_rows is None or int(num_rows) < 0:
        if first == 0:
            return None
        return [(first, 1 << 62)]
    return [(first, first + int(num_rows))]


def localize_metadata(
    path: Any, hdu: Any = None, of_table: bool = False
) -> tuple[Any, Any]:
    """``(path, hdu)`` for a header-only read of a possibly remote *path*.

    An ``http(s)://`` URL becomes its sparse local copy with every header
    cached (no data bytes), and an EXTNAME becomes its index; errors for an
    HDU the file does not have name the URL. When partial reads are off or
    impossible, it is the local copy of the whole file.
    """
    from .paths import guard_fits_path

    guard_fits_path(path)
    if not reads_parts(path):
        return whole_file(path), hdu
    is_number = isinstance(hdu, int) and not isinstance(hdu, bool)

    def plan(local: Localized) -> tuple[Any, Any]:
        found = hdu
        if is_number:
            if hdu >= 0:
                local.resolve(hdu)  # walks HDUs 0..hdu only
        elif isinstance(hdu, str) and hdu.strip().lower() != "auto":
            found = local.resolve(hdu, of_table=of_table)
        else:
            # The HDU count, or autodetection: every header.
            local.hdus
        return local.path, found

    probe = HEADER_PROBE_BYTES if is_number and hdu == 0 else 0
    fetched = _run(path, plan, head_bytes=probe)
    return (whole_file(path), hdu) if fetched is None else fetched


def localize_read(
    path: str,
    hdu: Any,
    *,
    columns: Optional[Sequence[str]] = None,
    start_row: int = 1,
    num_rows: int = -1,
    mode: str = "auto",
    autodetect_hdu: Callable[[str], int] | None = None,
    of_table: bool = False,
) -> tuple[str, Any]:
    """``(path, hdu)`` for ``torchfits.read`` of a possibly remote *path*.

    Fetches the headers plus, per requested HDU, its whole data unit -- or,
    for a table, the requested row window and columns -- and returns the
    sparse local copy, or the whole file when partial reads are off or
    impossible. It raises :class:`TooLarge` for the rows of a table that should come
    in parts. Without an HDU, it is the first table if the caller wants one
    (*of_table*), and else the one that *autodetect_hdu* finds.
    """
    if not reads_parts(path):
        return whole_file(path), hdu
    whole = start_row == 1 and (num_rows is None or num_rows < 0)

    def plan(local: Localized) -> tuple[str, Any]:
        target = hdu
        if target is None or (
            isinstance(target, str) and target.strip().lower() == "auto"
        ):
            local.hdus  # whoever looks for it may need every header
            if of_table:
                target = _native.find_table(local.path)
                if target is None:
                    raise HDUTypeError.without_tables(local.shown)
            elif autodetect_hdu is None:
                raise PartialUnsupported("HDU autodetection unavailable")
            else:
                target = int(autodetect_hdu(local.path))
        if isinstance(target, (list, tuple)):
            for item in target:
                h = local.get(local.resolve(item))
                local.ensure([(h.data_start, h.data_end)])
            return local.path, target
        index = local.resolve(target, want_data=whole)
        h = local.get(index)
        if mode != "image":
            # Tables (plain or ZTABLE) fetch their rows; anything else its
            # whole data unit.
            row_ranges = row_ranges_for(start_row=start_row, num_rows=num_rows)
            refuse_large(local, index, columns, row_ranges)
            ensure_table_rows(local, index, columns=columns, row_ranges=row_ranges)
        else:
            local.ensure([(h.data_start, h.data_end)])
        return local.path, index

    found = _run(path, plan, stream=whole and _reads_from_front(hdu))
    return (whole_file(path), hdu) if found is None else found


# Rows a lazy remote scan fetches in its first window: whole batches, about this many
# bytes of rows. Each window has twice the rows of the one before, up to the second
# number, so that somebody who only wants the first rows waits for few, and a long scan
# does not wait for an answer of the server every moment.
SCAN_WINDOW_BYTES = 8 * 1024 * 1024
MOST_WINDOW_BYTES = 64 * 1024 * 1024


_FILL_RACE_RETRIES = FILL_RACE_RETRIES


def is_fill_race(exc: BaseException) -> bool:
    """True for a native read refused because its file changed under it.

    On a range-cache file that only means more ranges were filled in.
    """
    return "replaced on disk" in str(exc)


@dataclass
class RemoteScan:
    """A remote table scan that fetches its rows window by window."""

    local: Localized
    path: str  # the local copy that has the headers
    index: int
    columns: Optional[Sequence[str]]
    first: int  # 0-based first row
    stop: int  # 0-based end row (exclusive)
    window: int  # rows of the first window (a multiple of the batch size)
    most: int = 0  # rows of the largest one
    batch: int = 1  # rows of a batch
    where: Optional[str] = None
    # The bytes of rows that may be on the disk, None if all of them may stay there.
    room: int | None = None
    # Begins the scan again, with the version that the server has then.
    again: Callable[[], Any] = lambda: None
    # The bytes of rows that it has let go so far.
    _let_go: int = 0
    # Whether the local copy is for this scan alone.
    _is_own: bool = False
    _process: int = field(default_factory=os.getpid)

    def _window(self, first: int) -> Range:
        return first, min(self.stop, first + self.window)

    def _after_fork(self) -> None:
        """Go on in a child with a local copy that it has opened itself: a thread of its
        parent can have held the lock of the other one, and nobody releases it here."""
        if self._process != os.getpid():
            self._process = os.getpid()
            self._is_own = False
            url = self.local.url
            self.local = Localized(url, open_entry(url), self.local.version)

    def _ensure(self, a: int, b: int) -> str:
        """The local copy that has these rows."""
        self._after_fork()

        def fetch() -> str:
            # Publish what the prefetch fetched while the previous window's
            # native reader was open, then fetch whatever is still missing.
            self.local.entry.commit_staged()
            ensure_table_rows(
                self.local,
                self.index,
                columns=self.columns,
                row_ranges=[(a, b)],
                where=self.where,
            )
            return self.local.path

        return self.local.into_one_file(fetch)

    def _make_room(self, follow: Callable[[str | None], None]) -> None:
        """Let go of the rows that the scan has read, once they are too many."""
        if self.room is None:
            return
        self._after_fork()
        entry = self.local.entry
        if self._is_own and total_bytes(entry.ranges) <= self.room:
            return
        self.local._check_version()  # the windows are those of this one
        follow(None)
        hdus = hdu_index(entry, upto=self.index)[: self.index + 1]
        headers = [(h.extent.header_start, h.data_start) for h in hdus]
        if self._is_own:
            self._let_go += total_bytes(subtract(entry.ranges, headers))
            size = hdus[-1].data_end - hdus[-1].data_start
            if self.room and self._let_go > 1.5 * size:
                # The arrays of one row after the other are all over the heap, and
                # each part of the rows would fetch most of it again.
                self.room = None
                return
            has_gone(str(entry.data_path))
            entry.begin_with(headers, of=entry)
        else:
            # Other readers of the same table go on with the one that they share.
            url, version = self.local.url, self.local.version
            self.local = Localized(url, entry.own_copy(headers), version)
            self._is_own = True

    def _end(self) -> None:
        # The copy that a child has from its parent is not its own.
        if self._is_own and self._process == os.getpid():
            self._is_own = False
            has_gone(str(self.local.entry.data_path))
            self.local.entry.end()

    def iterate(
        self,
        run: Callable[[Any], Iterable[tuple[_T, int]]],
        row_slice: Any,
        follow: Callable[[str | None], None],
    ) -> Iterator[_T]:
        """The batches of ``run((a, b))`` for each window, while the next one arrives.

        ``run`` gives each batch with the number of the row behind it. Another program
        can evict the local copy at any time. Then the rows arrive in a new one, and
        ``follow`` has to open it, given its name, before ``run``.

        Windows are whole multiples of the batch size starting at the scan's
        first row, so the batches are exactly those of a local scan.
        """
        first = self.first
        if first >= self.stop:
            for batch, _ in run(row_slice):
                yield batch
            return
        try:
            while first < self.stop:
                self._make_room(follow)
                first, end = self._window(first)
                # The first rows come soon, and a long scan does not ask for few at a time.
                self.window = max(self.window, min(2 * self.window, self.most))
                later = self._window(end) if end < self.stop else None
                try:
                    for batch, behind in self._batches(run, follow, first, end, later):
                        yield batch
                        first = behind
                    first = end
                except CacheFullError:
                    if not self._takes_less(end - first):
                        raise
        finally:
            self._end()

    def _takes_less(self, rows: int) -> bool:
        """Go on with fewer rows at a time, and without those that have been read. The disk
        can have less room than it says, as with a quota."""
        smaller = rows // 2 // self.batch * self.batch
        if not smaller and self.room == 0:
            return False
        self.window = self.most = smaller or self.batch
        self.room = 0
        return True

    def _batches(
        self,
        run: Callable[[Any], Iterable[tuple[_T, int]]],
        follow: Callable[[str | None], None],
        pos: int,
        end: int,
        later: Range | None,
    ) -> Iterator[tuple[_T, int]]:
        """The batches of one window, each with the number of the row behind it."""
        races = 0
        while True:
            # Fetched by the previous window's prefetch (waits for it while it
            # runs); an error there is raised here, by the read's own fetch.
            path = self._ensure(pos, end)
            if later is not None:
                # Not before this window is here, which would wait for it.
                threading.Thread(
                    target=self._prefetch,
                    args=(self.local, *later),
                    name="torchfits-scan-prefetch",
                    daemon=True,
                ).start()
                later = None
            try:
                follow(path)
                for batch, behind in run((pos, end)):
                    yield batch, behind
                    pos = behind
                    races = 0  # progress: the budget is per stall
                return
            except FileNotFoundError:  # evicted in this very moment
                if races == MOST_NEW_COPIES:
                    raise
                races += 1
            except RuntimeError as exc:
                # Another reader of this URL (thread or process) filled
                # other ranges of the cache file under the scan's open
                # handle, which then reports the file as replaced. The
                # bytes this scan reads never change: resume where it was
                # (batches stay aligned to the batch size). A busy
                # neighbour can do that between any two batches, so only
                # refusals without progress in between count.
                if races == _FILL_RACE_RETRIES or not is_fill_race(exc):
                    raise
                races += 1

    def _prefetch(self, local: Localized, a: int, b: int) -> None:
        try:
            # In memory only: writing the data file now would change its
            # mtime under the native reader of the window being consumed.
            ensure_table_rows(
                local,
                self.index,
                columns=self.columns,
                row_ranges=[(a, b)],
                where=self.where,
                defer=True,
            )
        except Exception:  # noqa: BLE001 - the consumer's own fetch reports it
            _log.debug("prefetch of rows [%d, %d) failed", a, b, exc_info=True)


def _ask_for_all(url: str) -> Any:
    """The unread answer to a request for all of a file, if that is what a dataset needs
    anyway: the file is small, or its server does not give parts of it. None otherwise."""
    from torchfits import _cache_store as store
    from torchfits.http_util import http_open

    if not url.lower().startswith(("http://", "https://")):
        return None
    if default_range_cache().entry(range_source_for(url)).index_path.exists():
        return None  # its headers may be here
    try:
        answer = http_open(url, headers={"Range": "bytes=0-"})
    except (OSError, http.client.HTTPException):
        return None  # whoever comes next asks again, and says what is wrong
    if (getattr(answer, "status", None) or answer.getcode()) == 200:
        return answer
    size = str(answer.headers.get("Content-Range", "")).rpartition("/")[2]
    if size.isdigit() and int(size) <= SCAN_WINDOW_BYTES:
        if store.has_room_for(int(size)):
            return answer
    answer.close()
    return None


def whole_file_of_dataset(
    url: str,
    hdu: Any,
    *,
    columns: Optional[Sequence[str]],
    row_slice: Any = None,
    where: Optional[str] = None,
    is_once: bool = False,
) -> str | None:
    """The local copy of the file of a dataset with rows of a table, or None if the rows
    had better come in parts.

    So it is if there is no room for the file, or if the rows are less than half of a
    large one, and few enough to stay here in parts for the next epoch, unless they are
    read only once.
    """
    from torchfits import _cache_store as store
    from torchfits._sources import open_source
    from torchfits._table.rows import window_in
    from torchfits.data.remote import resolve_local_path

    was_full = False

    def in_parts(local: Localized) -> bool:
        size = local.entry.size
        has_room = not was_full and store.has_room_for(size)
        if has_room and size <= SCAN_WINDOW_BYTES:
            return False
        h = local.get(local.resolve(hdu, of_table=True))
        if not h.is_table or h.is_compressed_table or not h.int("TFIELDS", 0):
            return False
        if not has_room:
            return True
        first, stop = window_in(row_slice)(h.int("NAXIS2", 0))
        nbytes = max(0, stop - first) * _bytes_of_row(h, columns, where)
        return 2 * nbytes <= size and (is_once or nbytes <= range_cache_budget())

    answer = None
    key = open_source(url).cache_key
    # A dataset does not ask whether the copy that is here is the last version.
    is_here = any(store.entry_path(key, tier.root).is_file() for tier in store.tiers())
    if not is_here and reads_parts(url):
        answer = _ask_for_all(url)
        if answer is None:
            if _run(url, in_parts):
                return None
            answer = _answers.take(url)
    try:
        return resolve_local_path(url, answer=answer)
    except CacheFullError:
        # The disk can have less room than it says, as with a quota.
        was_full = True
        if is_here or not reads_parts(url) or not _run(url, in_parts):
            raise
        return None


def remote_scan(
    url: str,
    hdu: Any,
    *,
    columns: Optional[Sequence[str]],
    row_slice: Any,
    batch_size: int,
    where: Optional[str] = None,
    readers: int = 1,
) -> RemoteScan | None:
    """A :class:`RemoteScan` of a table HDU of *url*; ``None`` = fall back. There are
    *readers* at the same time, each with as many other rows."""
    if not reads_parts(url):
        return None
    from torchfits._table.rows import window_in

    window_of = window_in(row_slice)

    def plan(local: Localized) -> RemoteScan:
        index = local.resolve(hdu, of_table=True)
        h = local.get(index)
        if h.is_compressed_table:
            # The tiles of the scanned rows; the scan decodes them locally.
            ensure_table_rows(
                local,
                index,
                columns=columns,
                row_ranges=[window_of(h.int("ZNAXIS2", 0))],
                where=where,
            )
            return RemoteScan(local, local.path, index, columns, 0, 0, 1)
        path = local.path
        if not h.is_table:
            # Not a table: the reader raises its own error from the headers.
            return RemoteScan(local, path, index, columns, 0, 0, 1)
        first, stop = window_of(h.int("NAXIS2", 0))
        first = min(first, stop)
        each = _bytes_of_row(h, columns, where)
        room = _room_for_rows(local, h, first, stop, lambda: each, readers)
        most = MOST_WINDOW_BYTES if room is None else min(MOST_WINDOW_BYTES, room // 2)

        def rows(nbytes: int) -> int:
            return max(1, nbytes // (each * batch_size)) * batch_size

        window = rows(min(SCAN_WINDOW_BYTES, most))
        return RemoteScan(
            local,
            path,
            index,
            columns,
            first,
            stop,
            window,
            rows(most),
            batch_size,
            where,
            room,
        )

    return _run(url, plan)
