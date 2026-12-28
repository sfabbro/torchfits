"""Torch-free FITS structure walk: does a byte stream hold every declared HDU?

Shared by the remote download cache (``data/remote.py``), which refuses a
body shorter than its own headers declare, and ``torchfits verify``, which
reports such a file as truncated instead of trusting its checksum keywords
(or their absence). Only the Python standard library is used, so the CLI's
metadata commands stay free of the tensor runtime.
"""

from __future__ import annotations

from torchfits._errors import TorchFitsError
from typing import IO, TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:
    import bz2
    import gzip

    ByteStream = IO[bytes] | gzip.GzipFile | bz2.BZ2File

FITS_BLOCK = 2880
FITS_CARD = 80
# XTENSION values that name a binary table: the standard BINTABLE plus the
# legacy names it was proposed under (CFITSIO reads both as BINARY_TBL).
BINARY_TABLE_XTENSIONS = frozenset({"BINTABLE", "A3DTABLE", "3DTABLE"})


class FitsStructureError(ValueError, TorchFitsError):
    """A body that does not hold every HDU its own headers declare."""


MAX_NAXIS = 999  # FITS 4.0 section 4.4.1.1


def axis_count(value: Any, key: str = "NAXIS") -> int:
    """``NAXIS`` / ``ZNAXIS`` as an int in 0..999, else FitsStructureError.

    Callers loop over the axes, so a hostile count such as 2**31 must not
    reach them.
    """
    try:
        naxis = int(value)
    except (TypeError, ValueError):
        raise FitsStructureError(f"{key} is not an integer: {value!r}") from None
    if not 0 <= naxis <= MAX_NAXIS:
        raise FitsStructureError(f"{key} = {naxis} is outside 0-{MAX_NAXIS}")
    return naxis


def header_int(cards: dict[str, bytes], key: str, default: int | None = None) -> int:
    raw = cards.get(key)
    if raw is None:
        if default is None:
            raise FitsStructureError(f"header lacks {key}")
        return default
    text = raw.split(b"/", 1)[0].strip()
    try:
        return int(text)
    except ValueError:
        raise FitsStructureError(f"header {key} is not an integer: {text!r}") from None


def hdu_data_size(cards: dict[str, bytes], primary: bool) -> int:
    """Data-unit byte count from BITPIX/NAXISn/PCOUNT/GCOUNT (FITS 4.0 §4.4.1)."""
    bitpix = header_int(cards, "BITPIX")
    naxis = header_int(cards, "NAXIS")
    if bitpix not in (8, 16, 32, 64, -32, -64) or not 0 <= naxis <= 999:
        raise FitsStructureError(f"invalid BITPIX={bitpix} / NAXIS={naxis}")
    if naxis == 0:
        return 0
    axes = [header_int(cards, f"NAXIS{i}") for i in range(1, naxis + 1)]
    if any(n < 0 for n in axes):
        raise FitsStructureError(f"negative axis length in {axes}")
    groups = cards.get("GROUPS", b"").split(b"/", 1)[0].strip() == b"T"
    if primary and groups and axes[0] == 0:
        axes = axes[1:]  # random groups: NAXIS1 = 0 is not a real axis
    count = 1
    for n in axes:
        count *= n
    pcount = header_int(cards, "PCOUNT", 0)
    gcount = header_int(cards, "GCOUNT", 1)
    if pcount < 0 or gcount < 0:
        # A negative count would give a negative size and shift the walk.
        raise FitsStructureError(f"negative PCOUNT={pcount} / GCOUNT={gcount}")
    return abs(bitpix) // 8 * gcount * (pcount + count)


def skip_bytes(handle: ByteStream, n: int, size: int | None) -> int:
    """Advance *n* bytes; return how many were actually there."""
    if n <= 0:
        return 0
    if size is not None:
        pos = handle.tell()
        got = max(0, min(n, size - pos))
        handle.seek(pos + got)
        return got
    got = 0
    while got < n:
        chunk = handle.read(min(n - got, 1 << 20))
        if not chunk:
            break
        got += len(chunk)
    return got


class HduExtent:
    """Where one HDU sits in a byte stream (see :func:`iter_fits_hdus`).

    ``cards`` maps each keyword to the raw bytes after its ``= `` indicator
    (value and comment, first occurrence only). ``data_size`` is the
    unpadded data-unit size, heap included (``hdu_data_size``).
    """

    __slots__ = ("index", "header_start", "data_start", "data_size", "cards")

    def __init__(
        self,
        index: int,
        header_start: int,
        data_start: int,
        data_size: int,
        cards: dict[str, bytes],
    ) -> None:
        self.index = index
        self.header_start = header_start
        self.data_start = data_start
        self.data_size = data_size
        self.cards = cards

    @property
    def end(self) -> int:
        """Offset just past the data unit's 2880-byte padding."""
        return self.data_start + self.data_size + (-self.data_size % FITS_BLOCK)


# What follows the last complete HDU: two trailing-byte rules, on purpose.
#
# * By default -- this walker, and the count of the HDUs in ``_native`` -- another HDU
#   starts only at a whole ``XTENSION=`` (there also at ``SIMPLE  =``).
#   Anything shorter, such as one trailing ``X``, is junk after the last HDU,
#   as CFITSIO reads it.
# * A downloaded body walked with ``cut_header_prefix=True``
#   (``_cache_store._walk_fits_hdus``) may have stopped mid-transfer with no
#   expected length to check it against, so a tail that is any prefix of
#   ``XTENSION=`` is a header cut short and the body is refused as truncated.
#
# Changing one rule means revisiting the other.
def iter_fits_hdus(
    handle: ByteStream,
    size: int | None,
    *,
    check_data: bool = True,
    start: tuple[int, int] = (0, 0),
    cut_header_prefix: bool = False,
) -> Iterator[HduExtent]:
    """Yield each HDU's :class:`HduExtent` while walking *handle*.

    Header blocks are read up to each ``END`` card and each data unit is
    sized from the header. A body that ends inside a header raises
    :class:`FitsStructureError`; so does one that ends inside a data unit,
    unless ``check_data=False`` (a caller that has not fetched the data
    yet). A missing final 2880-byte pad is tolerated (CFITSIO reads such
    files), and bytes after the last HDU that do not start an ``XTENSION``
    header are ignored as trailing junk. *size* is the byte length for
    seekable files, ``None`` for streams. ``start=(index, offset)`` resumes
    a walk at HDU *index*, whose header the caller has positioned *handle*
    at (*offset*). With ``cut_header_prefix``, a tail that is the start of
    ``XTENSION=`` is a header cut short, not junk (see the trailing-byte
    rules above).
    """
    index, offset = start
    while True:
        header_start = offset
        block = handle.read(FITS_BLOCK)
        offset += len(block)
        if index == 0:
            if not block.startswith(b"SIMPLE  ="):
                raise FitsStructureError("no primary header")
        elif not block.startswith(b"XTENSION="):
            if cut_header_prefix and block and b"XTENSION=".startswith(block):
                raise FitsStructureError(f"HDU {index}: header ends before END card")
            # Not an extension header (trailing-byte rules above): the walk
            # ends at the last complete HDU.
            return
        cards: dict[str, bytes] = {}
        found_end = False
        while not found_end:
            for off in range(0, len(block) - FITS_CARD + 1, FITS_CARD):
                card = block[off : off + FITS_CARD]
                key = card[:8].rstrip().decode("ascii", "replace")
                if key == "END":
                    found_end = True
                    break
                if card[8:10] == b"= " and key not in cards:
                    cards[key] = card[10:]
            if found_end:
                break
            if len(block) < FITS_BLOCK:
                raise FitsStructureError(f"HDU {index}: header ends before END card")
            block = handle.read(FITS_BLOCK)
            offset += len(block)
        if len(block) < FITS_BLOCK:
            # CFITSIO refuses a header whose last 2880-byte record is short,
            # even when the END card itself arrived.
            raise FitsStructureError(f"HDU {index}: header record truncated")
        data_size = hdu_data_size(cards, index == 0)
        extent = HduExtent(index, header_start, offset, data_size, cards)
        if check_data or size is None:
            got = skip_bytes(handle, data_size, size)
            if got < data_size:
                raise FitsStructureError(
                    f"HDU {index}: data truncated ({got} of {data_size} bytes)"
                )
            offset += got
            offset += skip_bytes(handle, -data_size % FITS_BLOCK, size)
        else:
            # Seek only: the data unit itself is never read.
            offset = min(extent.end, size)
            handle.seek(offset)
        yield extent
        index += 1


def walk_fits_hdus(
    handle: ByteStream, size: int | None, *, cut_header_prefix: bool = False
) -> int:
    """Check that *handle* covers every HDU its headers declare.

    Header blocks are read up to each ``END`` card and each data unit is
    sized from the header; a body that ends inside a header or a data unit
    raises :class:`FitsStructureError`. A missing final 2880-byte pad is
    tolerated (CFITSIO reads such files), and bytes after the last HDU that
    do not start an ``XTENSION`` header are ignored as trailing junk
    (``cut_header_prefix``: see :func:`iter_fits_hdus`).
    *size* is the byte length for seekable files, ``None`` for streams.
    Returns the number of HDUs walked.
    """
    count = 0
    for _extent in iter_fits_hdus(handle, size, cut_header_prefix=cut_header_prefix):
        count += 1
    return count
