"""Image metadata and mmap policy helpers for FITS image reads."""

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
from ..hdu import Header
from ..header_parser import _parse_fits_number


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


def _scale_pair(bscale_raw: Any, bzero_raw: Any) -> tuple[float, float]:
    """BSCALE and BZERO as FITS numbers (``2.5D0`` included).

    A value that is not a number (``BSCALE = F``) is not a scale: the reader
    leaves the pixels unscaled, so both are reported as the identity, with a
    warning that says so.
    """
    values = []
    for name, raw, default in (
        ("BSCALE", bscale_raw, 1.0),
        ("BZERO", bzero_raw, 0.0),
    ):
        if raw is None:
            values.append(default)
            continue
        number: Any = None
        if isinstance(raw, str):
            number = _parse_fits_number(raw)
        elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
            number = raw
        if number is None:
            shown = ("T" if raw else "F") if isinstance(raw, bool) else repr(raw)
            warnings.warn(
                f"{name} = {shown} is not a number; the pixels are read unscaled",
                stacklevel=3,
            )
            return 1.0, 0.0
        values.append(float(number))
    return values[0], values[1]


def _parse_image_meta(header_data: Mapping[str, Any]) -> ImageMeta:
    bitpix_raw = header_data.get("BITPIX", 0)
    naxis_raw = header_data.get("NAXIS", 0)
    bitpix = int(bitpix_raw) if bitpix_raw is not None else 0
    naxis = int(naxis_raw) if naxis_raw is not None else 0
    bscale, bzero = _scale_pair(header_data.get("BSCALE"), header_data.get("BZERO"))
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
    return (bitpix, naxis, tuple(dims), bscale, bzero, is_compressed)


def _gz_image_meta(path: str, hdu: int) -> ImageMeta | None:
    """ImageMeta of a plain image HDU in a ``.gz`` file from the header index.

    Each skinny CFITSIO probe below re-inflates a whole ``.gz`` file; one
    indexed header answers all of them. Tile-compressed HDUs (whose image
    geometry lives in Z* cards) still go through CFITSIO.
    """
    from . import gz_index
    from ..header_parser import fast_parse_header

    text = gz_index.header_string(path, hdu)
    if text is None:
        return None
    try:
        meta = _parse_image_meta(fast_parse_header(text))
    except (TypeError, ValueError):
        return None
    return None if meta[5] else meta


def _skinny_image_meta(path: str, hdu: int, cpp_module: Any) -> ImageMeta | None:
    """Build ImageMeta via skinny CFITSIO queries (no full header dump)."""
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

    bscale, bzero = _scale_pair(_key("BSCALE", None), _key("BZERO", None))

    zimage = _key("ZIMAGE", False)
    if isinstance(zimage, str):
        zimage = zimage.strip().upper() in {"T", "TRUE", "1"}
    xtension = str(_key("XTENSION", "") or "").strip().upper()
    has_compression_keys = any(
        _key(k, None) is not None for k in ("ZCMPTYPE", "ZBITPIX", "ZNAXIS", "ZTILE1")
    )
    is_compressed = bool(zimage) or (xtension == "BINTABLE" and has_compression_keys)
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


def resolve_image_mmap(
    path: str, hdu: int, mmap: bool | str, cache_capacity: int
) -> bool:
    """Resolve the image ``mmap`` argument: ``"auto"`` reads without mmap.

    A plain read of an uncompressed image (pread into the tensor, converted
    in place) is as fast as mapping the file or faster: measured on Linux
    (CANFAR) at every size and on macOS below 1 MB, where a map, its page
    faults and its unmap cost 5-15 us a file. Compressed images never map.
    ``path``, ``hdu`` and ``cache_capacity`` are unused.
    """
    _ = path, hdu, cache_capacity
    if isinstance(mmap, bool):
        return mmap
    if isinstance(mmap, str) and mmap.strip().lower() == "auto":
        return False
    raise ValueError("mmap must be bool or 'auto'")
