"""HDU/header access helpers for root FITS I/O."""

from __future__ import annotations

import logging
import os
import warnings
from typing import Any, Callable, Optional, Union, cast

from ..header_parser import fast_parse_header, fast_parse_header_cards
from ..hdu import HDUList, Header

from .caches import (
    _HEADER_CACHE_MAX,
    auto_hdu_cache,
    cache_lock,
    get_cached_handle,
    get_cached_hdu_type,
    header_cache,
    path_signature,
    set_cached_hdu_type,
    signature_cached_get,
)
from .._errors import (
    FITSFileNotFoundError,
    FITSFormatError,
    HDUNotFoundError,
    KeywordNotFoundError,
)
from ._hdu_lookup import (
    call_with_lookup,
    raise_hdu_index_error,
    require_existing_file,
)
from .paths import (
    cfitsio_base_path,
    coerce_fits_path,
    guard_fits_path,
    is_cfitsio_network_url,
)

_log = logging.getLogger(__name__)


def localize_metadata(path: Any, hdu: Any = None) -> tuple[Any, Any]:
    """Serve a header-only read of a remote URL from ranged header fetches.

    See :func:`remote_partial.localize_metadata`; local paths return at once
    without importing the remote machinery.
    """
    from .paths import is_remote_read_url

    if not is_remote_read_url(path):
        return path, hdu
    from .remote_partial import localize_metadata as _localize

    return _localize(path, hdu)


def read_header_fast(file_handle: Any, hdu_index: int, fast_header: bool = True) -> Any:
    """Read header using fast bulk parsing or fallback to slow method."""
    import torchfits._C as cpp

    if fast_header:
        try:
            header_string = cpp.read_header_string(file_handle, hdu_index)
            if header_string:
                return fast_parse_header(header_string)
        except (AttributeError, RuntimeError, OSError):
            pass

    # cpp.read_header keeps LONGSTRN '&' markers and detached CONTINUE cards.
    # The fast parser joins them; this fallback has to as well.
    from .._hdu.card import _reassemble_longstr_cards

    return _reassemble_longstr_cards(cpp.read_header(file_handle, hdu_index))


def _header_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().upper() in {"T", "TRUE", "1", "YES", "Y"}
    try:
        return bool(int(value))
    except (TypeError, ValueError, OverflowError):
        return bool(value)


def find_first_hdu(path: str) -> Optional[int]:
    """Find first payload HDU, preferring image/compressed-image over table."""
    import torchfits._C as cpp

    path = coerce_fits_path(path)
    file_handle, cached = get_cached_handle(path)
    first_table_hdu: Optional[int] = None
    first_shaped_empty_hdu: Optional[int] = None
    try:
        num_hdus = cpp.get_num_hdus(file_handle)
        for i in range(num_hdus):
            hdu_type = get_cached_hdu_type(path, i)
            if hdu_type is None:
                try:
                    hdu_type = cpp.get_hdu_type(file_handle, i)
                    set_cached_hdu_type(path, i, hdu_type)
                except Exception:
                    # Probe: an HDU whose type cannot be read is not a
                    # payload candidate; the scan continues with the next.
                    _log.debug(
                        "get_hdu_type failed for %r HDU %s; skipping it",
                        path,
                        i,
                        exc_info=True,
                    )
                    hdu_type = None
            if hdu_type == "IMAGE":
                try:
                    shape = file_handle.get_shape(i)
                except Exception:
                    _log.debug(
                        "get_shape failed for %r HDU %s; skipping IMAGE candidate",
                        path,
                        i,
                        exc_info=True,
                    )
                    shape = []
                if shape and all(int(dim) > 0 for dim in shape):
                    return i
                if len(shape) > 1 and first_shaped_empty_hdu is None:
                    # A zero-size N-D image with declared axes (``(3, 0, 12)``;
                    # a 1-D ``(0,)`` is the empty-primary placeholder),
                    # e.g. the uncompressed extension a tile-compressed write
                    # stores it in: a better last resort than the empty
                    # primary, whose read would lose the declared shape.
                    first_shaped_empty_hdu = i
                continue

            if hdu_type == "RANDOM_GROUPS":
                return i

            if hdu_type in {"ASCII_TABLE", "BINARY_TABLE"}:
                try:
                    hdr = read_header_fast(file_handle, i, fast_header=True)
                except Exception:
                    # Probe: without a header the table is a plain-table
                    # candidate, not a compressed image.
                    _log.debug(
                        "header read failed for %r HDU %s; treating it as a table",
                        path,
                        i,
                        exc_info=True,
                    )
                    hdr = {}
                zimage = _header_truthy(hdr.get("ZIMAGE"))
                has_compression_keys = any(
                    k in hdr for k in ("ZCMPTYPE", "ZBITPIX", "ZNAXIS", "ZTILE1")
                )
                if zimage or has_compression_keys:
                    return i
                if first_table_hdu is None:
                    first_table_hdu = i
    finally:
        if not cached:
            try:
                file_handle.close()
            except Exception:
                # Cleanup only: never mask the scan's result or error.
                _log.debug("closing %r after the HDU scan failed", path, exc_info=True)

    return first_table_hdu if first_table_hdu is not None else first_shaped_empty_hdu


def autodetect_hdu(path: str) -> int:
    """Return the first HDU with payload, preferring image/compressed-image HDUs."""
    path = coerce_fits_path(path)
    sig = path_signature(path)
    cache_key = (path, "payload")
    # Signature validation (stored != current) lives in exactly one place:
    # signature_cached_get. auto_hdu_cache stores the same (signature, value)
    # shape it validates, so this used to be a fourth hand-written copy of a
    # rule that has to tell a permanently-unstattable extended-syntax path
    # from a file that no longer exists.
    cached_hdu = signature_cached_get(auto_hdu_cache, cache_key)
    if cached_hdu is not None:
        return int(cached_hdu)

    resolved = find_first_hdu(path)
    # Cache the negative answer too (no payload HDU -> 0): uncached, every call
    # on a payload-less file re-opened it and re-walked every HDU header. The
    # stored signature rotates the answer when the file is replaced.
    value = 0 if resolved is None else int(resolved)

    with cache_lock:
        auto_hdu_cache[cache_key] = (sig, value)
        auto_hdu_cache.move_to_end(cache_key)
        while len(auto_hdu_cache) > 512:
            auto_hdu_cache.popitem(last=False)
    return value


def _reassemble_longstr_cards(cards: Any) -> list[Any] | None:
    """Join LONGSTRN ``&``+CONTINUE chains in an ordered header card list.

    ``cpp.open_and_read_headers`` surfaces CONTINUE segments verbatim (the raw
    quoted field rides in the card's comment slot), so ``HDUList.fromfile``
    headers kept the ``&`` marker and detached CONTINUE cards while
    ``read_header`` joined them. Mirrors ``FastHeaderParser`` semantics: a
    string value ending in ``&`` joins the CONTINUE card(s) that follow (the
    ``&`` is chain notation and is restored verbatim when no CONTINUE
    follows). Returns a rebuilt card list, or ``None`` when nothing needs
    joining.
    """
    # Without a CONTINUE card every '&' marker is restored as it was: nothing
    # to join (the common case; a cheap scan for 100k-card headers).
    if not any(card[0] == "CONTINUE" for card in cards):
        return None

    from ..header_parser import FastHeaderParser, _longstr_marker

    from .._hdu.card import _COMMENTARY_KEYS, _is_string_typed

    out: list[Any] = []
    target: int | None = None  # index of the string card CONTINUE extends
    marker: int | None = None  # index of the card with a pending trailing '&'
    changed = False

    def restore_marker() -> None:
        nonlocal marker, changed
        if marker is not None:
            card = out[marker]
            out[marker] = card._replace(value=card.value + "&")
            marker = None
            changed = True

    for card in cards:
        if card.key != "CONTINUE":
            # Any non-CONTINUE card ends the chain: the '&' is content again,
            # and only a string-valued card can be the next CONTINUE target
            # (a CONTINUE after a number or COMMENT is an orphan).
            restore_marker()
            out.append(card)
            target = None
            if not isinstance(card.value, str) or card.key in _COMMENTARY_KEYS:
                continue
            if card.value.endswith("&"):
                # A trailing '&' is the quoted-chain signal (see _hdu/card.py):
                # judge the card, not the shape of the unquoted value, so a
                # chain like KEY = '(1.5,2.5)...&' or a run of digits is still
                # joined to itself instead of to the preceding keyword.
                out[-1] = card._replace(value=card.value[:-1])
                marker = len(out) - 1
                changed = True
                target = len(out) - 1
            elif _is_string_typed(card.key, card.value):
                target = len(out) - 1
            continue
        field = (
            card.comment
            if str(card.comment).strip()
            else (card.value if isinstance(card.value, str) else "")
        )
        if target is None or not isinstance(out[target].value, str):
            out.append(card)  # orphan CONTINUE: keep verbatim
            continue
        comment_start = FastHeaderParser._find_comment_separator(field)
        segment = (field[:comment_start] if comment_start != -1 else field).strip()
        seg_comment = field[comment_start + 1 :].strip() if comment_start != -1 else ""
        changed = True  # the CONTINUE card itself is consumed
        if not segment:
            continue
        has_marker = _longstr_marker(segment)
        seg_value = (
            FastHeaderParser._parse_string_value(segment)
            if segment.startswith("'")
            else segment
        )
        if has_marker and isinstance(seg_value, str) and seg_value.endswith("&"):
            seg_value = seg_value[:-1]
        head = out[target]
        out[target] = head._replace(value=head.value + seg_value)
        if seg_comment:
            out[target] = out[target]._replace(
                comment=f"{head.comment} {seg_comment}" if head.comment else seg_comment
            )
        marker = target if has_marker else None

    restore_marker()
    return out if changed else None


def open_hdulist(path: str, mode: str = "r", *, inherit: bool = False) -> HDUList:
    """Open a FITS file for reading/writing."""
    path = coerce_fits_path(path)
    guard_fits_path(path)
    if mode == "r" and isinstance(path, str):
        from .paths import file_url_local_path, is_file_url, is_remote_read_url

        if is_file_url(path):
            path = file_url_local_path(path)

        if is_remote_read_url(path):
            # An HDUList reads its HDUs through one open file handle, so it
            # cannot fetch byte ranges on demand: an object-store or VOSpace
            # URL (no CFITSIO driver; it raised "file not found") is fetched
            # whole into the remote cache, as a read partial requests cannot
            # serve is; http(s) stays with CFITSIO's network driver.
            from .remote_partial import whole_file

            path = whole_file(path)
    check_path = cfitsio_base_path(path)
    # Network URLs are opened by CFITSIO itself; only local paths need exists().
    if (
        mode == "r"
        and not is_cfitsio_network_url(path)
        and not os.path.exists(check_path)
    ):
        raise FITSFileNotFoundError(f"FITS file not found: {path}")

    try:
        hdul = HDUList.fromfile(path, mode, inherit=inherit)
        # join LONGSTRN '&'+CONTINUE chains in place (the object is
        # shared with TensorHDU's DataView) so open() headers carry the same
        # string values read_header produces.
        for i in range(len(hdul)):
            header = hdul[i].header
            rebuilt = _reassemble_longstr_cards(header.cards)
            if rebuilt is not None:
                header.clear()
                for card in rebuilt:
                    header.append(card)
        return hdul
    except PermissionError:
        raise PermissionError(f"Permission denied accessing file: {path}")
    except (ValueError, FileNotFoundError, KeyError, FITSFormatError):
        # Argument errors (unsupported mode=, bad path) keep their type.
        raise
    except Exception as exc:
        prefix = f"Failed to open FITS file '{path}'"
        if isinstance(exc, RuntimeError) and str(exc).startswith(prefix):
            raise  # HDUList.fromfile already said it; do not repeat the prefix
        raise RuntimeError(f"{prefix}: {exc}") from exc


def _resolve_hdu_index(
    path: str,
    hdu: Union[int, str, None],
    *,
    autodetect_hdu: Callable[[str], int],
) -> int:
    """Resolve ``hdu`` to a 0-based index (supports ``None`` / ``\"auto\"`` / EXTNAME)."""
    path = coerce_fits_path(path)
    guard_fits_path(path)
    if hdu is None or (isinstance(hdu, str) and hdu.strip().lower() == "auto"):
        return int(call_with_lookup(path, None, autodetect_hdu, path))
    if isinstance(hdu, int):
        # A negative index is never valid: say so up front, with the same
        # HDUNotFoundError every route raises for an index past the end.
        if hdu < 0:
            raise_hdu_index_error(path, hdu)
        return int(hdu)
    if not isinstance(hdu, str):
        raise TypeError(f"hdu must be int, str, None, or 'auto', got {type(hdu)!r}")

    # Name resolution is the only branch that needs the data extension, so the
    # import sits here rather than at the top: read_header(path, 0) reaches the
    # isinstance(hdu, int) branch above without loading it.
    import torchfits._C as cpp

    try:
        return int(cpp.resolve_hdu_name_cached(path, hdu))
    except Exception as exc:
        _log.debug(
            "_resolve_hdu_index: resolve_hdu_name_cached(%r, %r) failed: %s",
            path,
            hdu,
            exc,
        )

    # Skinny fallback: probe EXTNAME only (no full header dump).
    # Missing EXTNAME (common on primary) must continue, not abort the scan.
    # File-level failures propagate: a missing/unreadable file must not be
    # reported as "HDU not found" after probing phantom HDUs.
    from .. import _core_api

    require_existing_file(path)
    n_hdus = _core_api.read_num_hdus(path)
    # Same rule as CFITSIO fits_movnam_hdu: EXTNAME, else HDUNAME, compared
    # trimmed and case-insensitively.
    wanted = hdu.strip().upper()
    for i in range(max(0, n_hdus)):
        # One keyword read per HDU; an absent EXTNAME/HDUNAME is left out
        # rather than raised (a native exception per HDU on every scan).
        try:
            names = _core_api.read_keys(
                path, i, ["EXTNAME", "HDUNAME"], missing_ok=True
            )
        except Exception:
            # An HDU whose keywords cannot be read has no name to match; a
            # name found nowhere raises HDUNotFoundError below.
            _log.debug("read_keys failed for %r HDU %s", path, i, exc_info=True)
            continue
        for keyword in ("EXTNAME", "HDUNAME"):
            value = names.get(keyword)
            if isinstance(value, str) and value.strip().upper() == wanted:
                return i
    raise HDUNotFoundError.for_request(path, hdu, n_hdus)


def read_nrows(path: str, hdu: Union[int, str, None] = 1) -> int:
    """Return table row count via CFITSIO ``fits_get_num_rows`` (no full header).

    Default ``hdu=1`` (first extension). Raises if the HDU is not a table.
    """
    from .. import _core_api

    path = coerce_fits_path(path)
    path, hdu = localize_metadata(path, hdu)
    hdu_index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
    nrows = call_with_lookup(
        path, hdu_index, _core_api.read_nrows, path, hdu_index, expect="table"
    )
    packed = _compressed_table_cards(path, hdu_index)
    if packed is not None:
        # A tile-compressed table: the rows of the table it stores.
        from .._table.ztable import _int_value

        return _int_value(packed, "ZNAXIS2")
    return nrows


def _compressed_table_cards(path: Any, hdu_index: Any) -> Any:
    """Header cards of a tile-compressed table HDU (``ZTABLE``), else None."""
    from .._table.ztable import ztable_info

    found = ztable_info(path, hdu_index)
    return None if found is None else found[1]


def read_keys(
    path: str,
    keys: list[str] | tuple[str, ...],
    hdu: Union[int, str, None] = 0,
) -> dict[str, Any]:
    """Read named header keywords via CFITSIO ``fits_read_keyword`` (no full dump).

    Missing keys raise ``KeywordNotFoundError`` (also a ``RuntimeError``).
    Default ``hdu=0`` matches ``read_header``.
    """
    from .. import _core_api

    if not keys:
        raise ValueError("keys must be a non-empty sequence of keyword names")
    path = coerce_fits_path(path)
    path, hdu = localize_metadata(path, hdu)
    key_list = [str(k) for k in keys]
    hdu_index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
    try:
        return call_with_lookup(
            path, hdu_index, _core_api.read_keys, path, hdu_index, key_list
        )
    except RuntimeError as exc:
        if isinstance(exc, (HDUNotFoundError, FITSFormatError)):
            raise
        missing_error = _missing_keywords_error(path, hdu_index, key_list)
        if missing_error is None:
            raise
        raise missing_error from exc


def _missing_keywords_error(
    path: str, hdu_index: int, keys: list[str]
) -> KeywordNotFoundError | None:
    """Re-check a failed ``read_keys``: which of ``keys`` are absent, if any."""
    from .. import _core_api

    try:
        found = _core_api.read_keys(path, hdu_index, keys, missing_ok=True)
        cards = _core_api.read_header_dict(path, hdu_index)
    except Exception:
        return None  # diagnostic only: the caller re-raises its own error
    present = {str(k).upper() for k in found}
    missing = [k for k in keys if k.upper() not in present]
    if not missing:
        return None
    error = KeywordNotFoundError.for_keys(
        missing,
        [card[0] for card in cards],
        path=path,
        hdu=hdu_index,
        hint="read the header (torchfits.read_header) and use header.get(key) "
        "for an optional keyword",
    )
    return error


def read_shape(
    path: str, hdu: Union[int, str, None] = 0
) -> tuple[int, tuple[int, ...]]:
    """Return ``(bitpix, shape)`` via CFITSIO image params (no full header).

    ``shape`` is torch / row-major order (reversed NAXISn). Default ``hdu=0``.
    """
    from .. import _core_api

    path = coerce_fits_path(path)
    path, hdu = localize_metadata(path, hdu)
    hdu_index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
    try:
        return call_with_lookup(
            path, hdu_index, _core_api.read_shape, path, hdu_index, expect="image"
        )
    except RuntimeError as exc:
        if hdu_index != 0 or "GROUPS=T" not in str(exc):
            raise
    # A random-groups primary: the shape of RandomGroups.data.
    from .._hdu.groups import groups_geometry

    geometry = groups_geometry(get_header(path, 0, autodetect_hdu=autodetect_hdu))
    return geometry.bitpix, geometry.shape


def read_hdu_type(path: str, hdu: Union[int, str, None] = 0) -> str:
    """Return HDU type string (``IMAGE`` / ``BINARY_TABLE`` / …) without full header.

    A random-groups primary (``GROUPS = T``, ``NAXIS1 = 0``) is
    ``RANDOM_GROUPS``.
    """
    from .. import _core_api

    path = coerce_fits_path(path)
    path, hdu = localize_metadata(path, hdu)
    hdu_index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
    return call_with_lookup(path, hdu_index, _core_api.read_hdu_type, path, hdu_index)


def read_num_hdus(path: str) -> int:
    """Return number of HDUs in the file (one open; no header dump)."""
    from .. import _core_api

    path = coerce_fits_path(path)
    path, _ = localize_metadata(path)
    guard_fits_path(path)
    return call_with_lookup(path, None, _core_api.read_num_hdus, path)


def read_colnames(path: str, hdu: Union[int, str, None] = 1) -> list[str]:
    """Return table column names (TTYPEn) without materializing the full header."""
    from .. import _core_api

    path = coerce_fits_path(path)
    path, hdu = localize_metadata(path, hdu)
    hdu_index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
    return call_with_lookup(
        path, hdu_index, _core_api.read_colnames, path, hdu_index, expect="table"
    )


def read_extname(path: str, hdu: Union[int, str, None] = 0) -> str | None:
    """Return EXTNAME for an HDU, or None if absent."""
    from .. import _core_api

    path = coerce_fits_path(path)
    path, hdu = localize_metadata(path, hdu)
    hdu_index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
    # missing_ok: an HDU without EXTNAME is the common case (most primaries),
    # so it must not go through an exception and the lookup re-check.
    values = call_with_lookup(
        path, hdu_index, _core_api.read_keys, path, hdu_index, ["EXTNAME"], True
    )
    return values.get("EXTNAME")


def read_table_info(path: str, hdu: Union[int, str, None] = 1) -> dict[str, Any]:
    """One-open table metadata: ``nrows``, ``colnames``, ``tforms``."""
    from .. import _core_api

    path = coerce_fits_path(path)
    path, hdu = localize_metadata(path, hdu)
    hdu_index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
    info = call_with_lookup(
        path, hdu_index, _core_api.read_table_info, path, hdu_index, expect="table"
    )
    info["nrows"] = int(info["nrows"])
    info["colnames"] = [str(n) for n in info["colnames"]]
    info["tforms"] = [str(t) for t in info["tforms"]]
    packed = _compressed_table_cards(path, hdu_index)
    if packed is not None:
        # A tile-compressed table: the geometry of the table it stores.
        from .._table.ztable import _int_value, _string_value, _find

        info["nrows"] = _int_value(packed, "ZNAXIS2")
        tforms = []
        for i, name in enumerate(info["colnames"], start=1):
            at = _find(packed, f"ZFORM{i}")
            if at < 0:
                raise ValueError(
                    f"corrupt tile-compressed table in HDU {hdu_index} of {path}: "
                    f"no ZFORM{i} card (the format of column {i}, {name!r})"
                )
            tforms.append(_string_value(packed[at]))
        info["tforms"] = tforms
    return info


def get_header(
    path: str,
    hdu: Union[int, str, None] = None,
    *,
    autodetect_hdu: Callable[[str], int],
) -> Header:
    """Get the header of a FITS file."""
    from .. import _core_api

    path = coerce_fits_path(path)
    path, hdu = localize_metadata(path, hdu)
    hdu_index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
    cache_key = (path, hdu_index)
    # Signature validation (stored != current) lives in exactly one place:
    # signature_cached_get. header_cache stores the same (signature, value)
    # shape it validates, so this used to be a third hand-written copy of a rule
    # that has to tell a permanently-unstattable extended-syntax path from a file
    # that no longer exists -- and it used to answer for the deleted one.
    cached = signature_cached_get(header_cache, cache_key)
    if cached is not None:
        # A clone, so callers can mutate without poisoning the cache.
        return cast(Header, cached)._clone()
    # Stat before reading: a write racing the read leaves a stale signature.
    sig = path_signature(path)

    def _read_header(path: str, hdu_index: int) -> Header:
        # Both probes go through libtorchfits_core, so reading a header -- the
        # first thing an interactive session does -- never loads the data
        # extension.
        fast_failure: Exception | None = None
        try:
            header_string = _core_api.read_header_string(path, hdu_index)
            if header_string:
                header = Header(fast_parse_header_cards(header_string))
                with cache_lock:
                    header_cache[cache_key] = (sig, header)
                    header_cache.move_to_end(cache_key)
                    while len(header_cache) > _HEADER_CACHE_MAX:
                        header_cache.popitem(last=False)
                return header._clone()
        except Exception as exc:
            fast_failure = exc
        try:
            header = Header(_core_api.read_header_dict(path, hdu_index))
        except RuntimeError as exc:
            # read_header_dict propagates open/parse failures; surface them as
            # OSError so unreadable files match the documented read_header
            # contract that capability probes rely on.
            raise OSError(str(exc)) from exc
        # Warn only when the fallback actually rescued the read, i.e. when the
        # fast path was genuinely at fault. A plain user error (missing HDU,
        # unreadable file) fails on both probes, and blaming the fast path for
        # it emitted a misleading RuntimeWarning next to the real error.
        if fast_failure is not None:
            warnings.warn(
                f"get_header: fast path failed for {path!r} hdu={hdu_index}: "
                f"{fast_failure}; fell back to read_header_dict",
                RuntimeWarning,
                stacklevel=3,
            )
        return header

    return call_with_lookup(path, hdu_index, _read_header, path, hdu_index)
