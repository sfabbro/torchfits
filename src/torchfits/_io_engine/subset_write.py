"""In-place image section updates: ``torchfits.write_subset()``.

The new pixels' big-endian storage values are written over the old ones with
``pwrite``; nothing else in the file moves. ``DATASUM`` is updated from the
bytes that were replaced (no second pass over the data unit) and
``CHECKSUM`` re-derived from the header, and every in-process cache that
could hold the old pixels is dropped.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, Optional, Union

from torchfits import _posix
from torchfits._int_codes import CODE_BITPIX, CODE_RANGE, CONVENTION_OFFSET, INT64_MIN

from ._file_ops import one_change_at_a_time

__all__ = ["write_subset"]

_STORAGE = {8: "u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}
_BITPIX_CODE = {bits: code for code, bits in CODE_BITPIX.items()}
_ONES = 0xFFFFFFFF  # the 32-bit ones'-complement sum works modulo 2**32 - 1


def _card_value(cards: Sequence[str], key: str) -> Optional[str]:
    for card in cards:
        if card[:8].rstrip() == key and card[8:10] == "= ":
            text = card[10:]
            if text.lstrip().startswith("'"):
                body = text.lstrip()[1:]
                return body.split("'", 1)[0].strip()
            return text.split("/", 1)[0].strip()
    return None


def _read_scale(cards: Sequence[str]) -> tuple[float, float, Optional[int]]:
    """``(BSCALE, BZERO, BLANK)`` as the image read applies them.

    CFITSIO parses the three when it opens the HDU (ffgphd), each card over
    the one before it, so the last card of a name counts. BSCALE and BZERO
    are bare numbers (``scale_card_number``: a logical, a quoted string or a
    complex pair counts as 1 or 0, an empty value as 0); BLANK counts only
    as an integer.
    """
    from .._hdu.dataview import scale_card_number
    from ..header_parser import _split_value_comment, _type_value

    values: dict[str, Any] = {}
    for card in cards:
        key = card[:8].rstrip()
        if card[8:9] == "=" and key in ("BSCALE", "BZERO", "BLANK"):
            values[key] = _type_value(_split_value_comment(card[9:])[0], key)[0]
    scale = []
    for key, default in (("BSCALE", 1.0), ("BZERO", 0.0)):
        number = scale_card_number(values[key]) if key in values else None
        scale.append(default if number is None else number)
    blank = values.get("BLANK")
    code = blank if isinstance(blank, int) and not isinstance(blank, bool) else None
    return scale[0], scale[1], code


def _sum32(buf: bytes) -> int:
    """Sum of the big-endian 32-bit words of ``buf``, modulo 2**32 - 1."""
    import numpy as np

    words = np.frombuffer(buf, dtype=">u4")
    return int(words.sum(dtype=np.uint64)) % _ONES


def _as_array(data: Any) -> Any:
    import sys

    import numpy as np

    torch = sys.modules.get("torch")  # a tensor argument means torch is loaded
    if torch is not None and isinstance(data, torch.Tensor):
        data = data.detach()
        if data.device.type != "cpu":
            data = data.cpu()
        return data.resolve_conj().numpy()
    return np.asarray(data)


def _stored_values(
    arr: Any, bitpix: int, bscale: Any, bzero: Any, blank: Optional[int]
) -> Any:
    """Big-endian storage values for physical ``arr`` (inverse BSCALE/BZERO)."""
    import numpy as np

    storage = np.dtype(_STORAGE[bitpix])
    kind = arr.dtype.kind
    if kind not in "biuf":
        raise TypeError(f"cannot write {arr.dtype} values into a FITS image")
    if kind == "b":
        arr = arr.astype(np.uint8)
        kind = "u"
    if bscale == 0:
        raise ValueError(
            "BSCALE is 0: every pixel of this image reads as BZERO, so no value "
            "can be written"
        )
    trivial = bscale == 1 and bzero == 0
    if bitpix < 0:
        if trivial:
            return np.ascontiguousarray(arr, dtype=storage)
        values = (arr.astype(np.float64) - float(bzero)) / float(bscale)
        return np.ascontiguousarray(values, dtype=storage)

    bits = abs(bitpix)
    lo, hi = CODE_RANGE[_BITPIX_CODE[bits]]
    integral_offset = bscale == 1 and float(bzero).is_integer()
    if kind in "iu" and integral_offset:
        # Exact integer path: unsigned / int8 conventions, plain integers.
        zero = int(bzero)
        if bits == 64 and zero == CONVENTION_OFFSET["K"]:
            if kind == "i" and arr.size and int(arr.min()) < 0:
                raise ValueError(
                    "values below 0 cannot be stored in this image "
                    "(BITPIX = 64, BZERO = 2**63 holds 0..2**64-1)"
                )
            raw = arr.astype(np.uint64).view(np.int64) ^ np.int64(INT64_MIN)
            return np.ascontiguousarray(raw, dtype=storage)
        if arr.dtype == np.uint64 and arr.size and int(arr.max()) > 2**63 - 1:
            raise ValueError(
                f"values up to {int(arr.max())} do not fit this image's "
                f"stored range (BITPIX = {bitpix}, BZERO = {bzero})"
            )
        raw = arr.astype(np.int64) - np.int64(zero)
        if raw.size and (int(raw.min()) < lo or int(raw.max()) > hi):
            raise ValueError(
                f"values {int(arr.min())}..{int(arr.max())} do not fit this "
                f"image's stored range (BITPIX = {bitpix}, BSCALE = {bscale}, "
                f"BZERO = {bzero})"
            )
        return np.ascontiguousarray(raw, dtype=storage)

    # Physical values through BSCALE/BZERO, rounded to the nearest stored
    # integer (ties to even, as write(quantize=) rounds); NaN -> BLANK.
    phys = arr.astype(np.float64)
    codes = np.rint((phys - float(bzero)) / float(bscale))
    nan = np.isnan(codes)
    if nan.any() and (blank is None or not lo <= blank <= hi):
        # A BLANK no stored code can equal marks no pixel to the read.
        raise ValueError(
            "NaN values need a BLANK card to be stored in an integer image; "
            + (
                "this HDU has none"
                if blank is None
                else f"this HDU's BLANK = {blank} is outside its stored range"
            )
        )
    valid = codes[~nan]
    # ``hi + 1`` (a power of two) is exact in float64 where ``hi`` is not:
    # 2**63 compares equal to float(2**63 - 1) and would wrap on the cast.
    if valid.size and (
        not np.isfinite(valid).all() or valid.min() < lo or valid.max() >= hi + 1
    ):
        raise ValueError(
            "values do not fit this image's stored range after inverse scaling "
            f"(BITPIX = {bitpix}, BSCALE = {bscale}, BZERO = {bzero})"
        )
    codes[nan] = 0
    stored = codes.astype(np.int64)
    if nan.any():
        # BLANK goes in after the cast: float64 holds no 64-bit code above
        # 2**53 exactly, and 2**63 - 1 would wrap.
        stored[nan] = blank
    return np.ascontiguousarray(stored, dtype=storage)


def _placement(
    full: tuple[int, ...], shape: tuple[int, ...], start: Any
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    import operator

    ndim = len(full)
    if isinstance(start, (str, bytes)) or not isinstance(start, Sequence):
        raise TypeError("start must be a sequence of ints (one per image axis)")
    if any(isinstance(v, bool) for v in start):
        raise TypeError("start must hold ints, not bools (True means index 1)")
    try:
        begin = tuple(operator.index(v) for v in start)
    except TypeError:
        raise TypeError(
            "start must be a sequence of ints (one per image axis)"
        ) from None
    if len(begin) != ndim:
        raise ValueError(
            f"start has {len(begin)} entries but the image has {ndim} axes"
        )
    if len(shape) > ndim:
        raise ValueError(f"data has {len(shape)} axes but the image has {ndim}")
    shape = (1,) * (ndim - len(shape)) + tuple(shape)
    for axis, (s0, n, size) in enumerate(zip(begin, shape, full)):
        if s0 < 0 or s0 + n > size:
            raise ValueError(
                f"data of shape {shape} at {begin} does not fit the image "
                f"{full} (axis {axis})"
            )
    return shape, begin


class _Target:
    """Where an image HDU's pixels live and how they are stored."""

    def __init__(self, path: str, hdu: Union[int, str]) -> None:
        from ._hdu_edit import _file_hdus, _file_headers, _resolve_target
        from ._hdu_splice import (
            _header_cards,
            _int_card,
            _logical_card,
            header_has_card,
            xtension_of,
        )

        headers = _file_headers(path)
        self.index = _resolve_target(path, headers, hdu)
        _start, self.data_start, self.end, raw = _file_hdus(path, len(headers))[
            self.index
        ]
        cards = _header_cards(raw)
        if self.index > 0:
            if header_has_card(raw, "ZIMAGE") and _logical_card(cards, "ZIMAGE"):
                raise ValueError(
                    f"HDU {hdu!r} is a tile-compressed image: write_subset updates "
                    "uncompressed images in place only. Read, edit and rewrite it "
                    "with replace_hdu(..., compress=...), or stream a new file "
                    "with torchfits.image.writer(compress=...)."
                )
            xtension = xtension_of(raw)
            if xtension != "IMAGE":
                raise ValueError(
                    f"HDU {hdu!r} is a table (XTENSION = '{xtension}'), not an "
                    "image; use torchfits.table.update_rows for table cells"
                )
        if _logical_card(cards, "GROUPS"):
            raise ValueError(f"HDU {hdu!r} holds random groups, not an image")
        naxis = _int_card(cards, "NAXIS")
        if naxis <= 0:
            raise ValueError(f"HDU {hdu!r} has no data (NAXIS = 0)")
        self.shape = tuple(_int_card(cards, f"NAXIS{i}") for i in range(naxis, 0, -1))
        if 0 in self.shape:
            raise ValueError(f"HDU {hdu!r} has no pixels (shape {self.shape})")
        self.bitpix = _int_card(cards, "BITPIX")
        if self.bitpix not in _STORAGE:
            raise ValueError(f"HDU {hdu!r} has an invalid BITPIX ({self.bitpix})")
        # The pixels follow any PCOUNT parameter values, where every reader
        # (and CFITSIO) reads them.
        self.data_start += max(0, _int_card(cards, "PCOUNT")) * abs(self.bitpix) // 8
        # The scale the read applies, which the stored values must invert.
        self.bscale, self.bzero, self.blank = _read_scale(cards)
        self.has_datasum = header_has_card(raw, "DATASUM")
        self.has_checksum = header_has_card(raw, "CHECKSUM")
        datasum = _card_value(cards, "DATASUM") if self.has_datasum else None
        try:
            self.datasum: Optional[int] = (
                int(float(datasum)) if datasum is not None else None
            )
        except ValueError:
            self.datasum = None


def _apply(path: str, target: _Target, stored: Any, begin: tuple[int, ...]) -> None:
    """pwrite ``stored`` (a box at ``begin``) into ``path``; refresh checksums."""
    import torchfits._C as cpp

    from .image_stream import box_runs

    track = target.has_datasum or target.has_checksum
    old_sum = new_sum = 0
    itemsize = stored.dtype.itemsize
    # The box's last pixel ends the last run: check that the file holds it
    # (and, with checksums, the rest of its 4-byte word) before any write, so
    # a truncated file is refused untouched instead of half-updated.
    last = 0
    for full, start, n in zip(target.shape, begin, stored.shape):
        last = last * full + start + n - 1
    need = target.data_start + (last + 1) * itemsize
    if track:
        need = -(-need // 4) * 4
    if need > target.end:
        raise ValueError("image data unit extends past its HDU")
    fd = _posix.open(path, os.O_RDWR)
    try:
        size = os.fstat(fd).st_size
        if size < need:
            raise OSError(
                f"{path!r} is truncated: the image data unit needs {need} bytes, "
                f"the file has {size}; nothing was written"
            )
        for index, element in box_runs(target.shape, stored.shape, begin):
            run = memoryview(stored[index]).cast("B")
            offset = target.data_start + element * itemsize
            if offset + len(run) > target.end:
                raise ValueError("image data unit extends past its HDU")
            if not track:
                _posix.pwrite_all(fd, run, offset)
                continue
            # The data unit starts on a 2880-byte record, so file offsets
            # are word-aligned exactly where the checksum's words are.
            lo = offset - offset % 4
            hi = -(-(offset + len(run)) // 4) * 4
            old = _posix.pread(fd, hi - lo, lo)
            if len(old) != hi - lo:
                raise OSError(f"short read of the image data unit in {path!r}")
            new = bytearray(old)
            new[offset - lo : offset - lo + len(run)] = run
            old_sum += _sum32(old)
            new_sum += _sum32(bytes(new))
            _posix.pwrite_all(fd, new, lo)
    finally:
        os.close(fd)
    if not track:
        return
    if target.datasum is not None:
        datasum = (target.datasum - old_sum + new_sum) % _ONES
        if datasum != 0:
            cpp.update_hdu_datasum(path, target.index, str(datasum))
            return
        # 0 mod 2**32-1 is either +0 (an all-zero data unit) or -0; only a
        # full pass can tell which one CFITSIO writes.
    cpp.write_hdu_checksums(path, target.index)


def _drop_cached_copies(path: str) -> None:
    """Forget every in-process and cache-tier copy of ``path``'s pixels."""
    from ._file_ops import _invalidate_written_target

    _invalidate_written_target(path)
    try:
        from .. import _cache_store as store
        from .. import _decoded as decoded
    except ImportError:  # pragma: no cover - optional cache layer
        return
    keys = {"file://" + os.path.abspath(path), "file://" + os.path.realpath(path)}
    names = set()
    for key in keys:
        names.add(store.entry_name(key))
        names.add(decoded.derived_name(key, "fits"))
        for values in decoded.VALUES:
            names.add(decoded.derived_name(key, "blocks", values))
    try:
        roots = [tier.root for tier in store.tiers()]
    except Exception:  # noqa: BLE001 - best effort: no usable cache tier
        roots = []
    for root in roots:
        for name in names:
            entry = root / name
            if entry.exists():
                store.remove_entry(entry)
    watched = {os.path.abspath(path), os.path.realpath(path)}
    for memo_key, hit in list(decoded._resolve_memo.items()):
        if hit[1] in watched or os.path.realpath(str(hit[1])) in watched:
            decoded._resolve_memo.pop(memo_key, None)
            decoded._valid_memo.pop(str(hit[0]), None)


@one_change_at_a_time
def write_subset(
    path: str | os.PathLike[str],
    data: Any,
    start: Sequence[int],
    hdu: Union[int, str] = 0,
    *,
    atomic: bool = False,
) -> None:
    """Overwrite a box of an uncompressed image HDU in an existing file.

    See ``torchfits.write_subset`` for the contract.
    """
    from .._compression import sniff
    from ._file_ops import _atomic_replace_target
    from .paths import guard_edit_path

    path = guard_edit_path(path)
    if os.path.isdir(path):
        raise IsADirectoryError(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No such FITS file: '{path}'")
    wrapper = sniff(path)
    if wrapper is not None:
        raise ValueError(
            f"'{path}' is {wrapper}-compressed as a whole; its pixels cannot be "
            "updated in place. Decompress it first, or read, edit and write a "
            "new file."
        )
    target = _Target(path, hdu)
    arr = _as_array(data)
    shape, begin = _placement(target.shape, tuple(arr.shape), start)
    stored = _stored_values(
        arr.reshape(shape), target.bitpix, target.bscale, target.bzero, target.blank
    )
    if 0 in shape:
        return
    if atomic:
        import shutil

        real = os.path.realpath(path)
        with _atomic_replace_target(path, gzip_gz=False, target=real) as temp:
            shutil.copyfile(real, temp)
            _apply(temp, target, stored, begin)
    else:
        _apply(path, target, stored, begin)
    _drop_cached_copies(path)
