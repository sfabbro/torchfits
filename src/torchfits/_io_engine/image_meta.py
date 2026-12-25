"""Image metadata helpers for FITS image reads."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from typing import Any, cast

from .caches import (
    MISSING,
    image_meta_cache,
    signature_cached_get,
    signature_cached_set,
    path_signature,
    UNSET_SIGNATURE,
)
from .._hdu.dataview import ABSENT, scale_card_number, scale_card_values
from ..hdu import Header
from ..header_parser import _type_value


ImageMeta = tuple[int, int, tuple[int, ...], float, float, bool]


def _sig_get(cache: Any, key: tuple[str, int], default: Any = None) -> Any:
    """Signature-validated read for policy caches (staleness-safe)."""
    return signature_cached_get(cache, key, default)


def _sig_set(
    cache: Any,
    key: tuple[str, int],
    value: Any,
    max_size: int,
    signature: Any = UNSET_SIGNATURE,
) -> None:
    signature_cached_set(cache, key, value, max_size, signature)


def _scale_pair(
    bscale_raw: Any, bzero_raw: Any, *, compressed: bool = False
) -> tuple[float, float]:
    """BSCALE and BZERO as CFITSIO reads the pixels with them.

    Each is a typed card value, or ABSENT when there is no card. A value
    that is no number to CFITSIO (``BSCALE = F``) counts as that card's
    default while the other card still applies, as every reader does; a
    warning says so (see scale_card_number).
    """
    values = []
    for name, raw, default in (
        ("BSCALE", bscale_raw, 1.0),
        ("BZERO", bzero_raw, 0.0),
    ):
        if raw is ABSENT:
            values.append(default)
            continue
        number = scale_card_number(raw, compressed=compressed)
        if number is None:
            shown = ("T" if raw else "F") if isinstance(raw, bool) else repr(raw)
            warnings.warn(
                f"{name} = {shown} is not a number; the pixels are read with "
                f"{name} = {default:g}",
                stacklevel=3,
            )
            number = default
        values.append(number)
    return values[0], values[1]


def _parse_image_meta(header_data: Mapping[str, Any]) -> ImageMeta:
    bitpix_raw = header_data.get("BITPIX", 0)
    naxis_raw = header_data.get("NAXIS", 0)
    bitpix = int(bitpix_raw) if bitpix_raw is not None else 0
    naxis = int(naxis_raw) if naxis_raw is not None else 0
    dims = []
    for i in range(1, naxis + 1):
        key = f"NAXIS{i}"
        if key in header_data:
            try:
                dims.append(int(header_data.get(key, 0)))
            except (TypeError, ValueError):
                break
    zimage = header_data.get("ZIMAGE", False)
    if isinstance(zimage, str):
        zimage = zimage.strip().upper() in {"T", "TRUE", "1"}
    xtension = str(header_data.get("XTENSION", "")).strip().upper()
    has_compression_keys = any(
        k in header_data for k in ("ZCMPTYPE", "ZBITPIX", "ZNAXIS", "ZTILE1")
    )
    is_compressed = bool(zimage) or (xtension == "BINTABLE" and has_compression_keys)
    scale_cards = list(scale_card_values(header_data, compressed=is_compressed))
    if isinstance(bitpix_raw, str):
        # A Header of read_header_dict's value texts: type them as a parsed
        # header would.
        scale_cards = [
            v if v is ABSENT else _type_value(str(v).strip(), k)[0]
            for k, v in zip(("BSCALE", "BZERO"), scale_cards)
        ]
    bscale, bzero = _scale_pair(*scale_cards, compressed=is_compressed)
    return (bitpix, naxis, tuple(dims), bscale, bzero, is_compressed)


def _gz_image_meta(path: str, hdu: int) -> ImageMeta | None:
    """ImageMeta of a plain image HDU in a ``.gz`` file from the header index.

    Each skinny CFITSIO probe below re-inflates a whole ``.gz`` file; one
    indexed header answers all of them. Tile-compressed HDUs (whose image
    geometry lives in Z* cards) still go through CFITSIO.
    """
    from . import gz_index
    from ..header_parser import fast_parse_header_cards

    text = gz_index.header_string(path, hdu)
    if text is None:
        return None
    try:
        # A Header, whose cards show a repeated BSCALE / BZERO.
        meta = _parse_image_meta(Header(fast_parse_header_cards(text)))
    except (TypeError, ValueError):
        return None
    return None if meta[5] else meta


def _skinny_image_meta(path: str, hdu: int, cpp_module: Any) -> ImageMeta | None:
    """Build ImageMeta via skinny CFITSIO queries (no full header dump, but
    for an image with a BSCALE or BZERO card: see below)."""
    try:
        bitpix, torch_shape = cpp_module.read_shape(path, hdu)
    except (RuntimeError, TypeError, ValueError):
        return None
    bitpix = int(bitpix)
    # read_shape returns torch order; ImageMeta dims are FITS NAXIS1..n order.
    dims = tuple(int(d) for d in reversed(tuple(torch_shape)))
    naxis = len(dims)

    def _key(name: str, default: Any) -> Any:
        try:
            return cpp_module.read_keys(path, hdu, [name])[name]
        except (KeyError, RuntimeError, TypeError, ValueError):
            return default

    zimage = _key("ZIMAGE", False)
    if isinstance(zimage, str):
        zimage = zimage.strip().upper() in {"T", "TRUE", "1"}
    xtension = str(_key("XTENSION", "") or "").strip().upper()
    has_compression_keys = any(
        _key(k, None) is not None for k in ("ZCMPTYPE", "ZBITPIX", "ZNAXIS", "ZTILE1")
    )
    is_compressed = bool(zimage) or (xtension == "BINTABLE" and has_compression_keys)
    cards = (_key("BSCALE", ABSENT), _key("BZERO", ABSENT))
    if not is_compressed and (cards[0] is not ABSENT or cards[1] is not ABSENT):
        # read_keys finds the first card of a repeated name, and an image is
        # read with the last: the header's cards show it.
        from ..io import read_header

        try:
            cards = scale_card_values(read_header(path, hdu))
        except (RuntimeError, TypeError, ValueError):
            pass  # read_keys' values: right unless a name repeats
    bscale, bzero = _scale_pair(*cards, compressed=is_compressed)
    return (bitpix, naxis, dims, bscale, bzero, is_compressed)


def get_image_meta(
    path: str, hdu: int, *, cpp_module: Any | None = None
) -> ImageMeta | None:
    """Fetch and cache compact FITS image metadata for policy decisions."""
    if cpp_module is None:
        import torchfits._C as _cpp

        cpp_module = _cpp

    sig = (path, hdu)
    # MISSING, not None: a failed probe is cached as None, and must be served
    # as such instead of re-running every probe below on each call.
    cached = _sig_get(image_meta_cache, sig, MISSING)
    if cached is not MISSING:
        return cast("ImageMeta | None", cached)

    before = path_signature(path)
    meta = _gz_image_meta(path, hdu)
    if meta is None:
        meta = _skinny_image_meta(path, hdu, cpp_module)
    if meta is None:
        try:
            meta = _parse_image_meta(Header(cpp_module.read_header_dict(path, hdu)))
        except (RuntimeError, TypeError, ValueError):
            meta = None

    _sig_set(image_meta_cache, sig, meta, 256, before)
    return meta


def get_image_meta_from_handle(
    file_handle: Any,
    path: str,
    hdu: int,
    *,
    read_header: Callable[[Any, int, bool], Mapping[str, Any]],
) -> ImageMeta | None:
    """Fetch image metadata using an already-open FITS handle."""
    sig = (path, hdu)
    cached = _sig_get(image_meta_cache, sig, MISSING)
    if cached is not MISSING:
        return cast("ImageMeta | None", cached)

    before = path_signature(path)
    try:
        meta = _parse_image_meta(read_header(file_handle, hdu, True))
    except (RuntimeError, TypeError, ValueError):
        meta = None

    _sig_set(image_meta_cache, sig, meta, 256, before)
    return meta
