"""FITS checksum helpers for the torchfits I/O engine."""

from __future__ import annotations

import operator
from typing import Any, Dict

from torchfits import _native

from ._file_ops import one_change_at_a_time
from ._hdu_lookup import call_with_lookup
from .which_hdu import which_hdu


def _validate_hdu(hdu: Any, path: str) -> int:
    """Index of ``hdu``: a non-negative int, or an EXTNAME resolved like read()."""
    if isinstance(hdu, str):
        from .hdu_api import _resolve_hdu_index, autodetect_hdu

        return _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
    if isinstance(hdu, bool):
        raise TypeError("hdu must be a non-negative integer or an EXTNAME string")
    try:
        hdu = operator.index(hdu)
    except TypeError:
        raise TypeError(
            "hdu must be a non-negative integer or an EXTNAME string"
        ) from None
    if hdu < 0:
        from ._hdu_lookup import raise_hdu_index_error

        raise_hdu_index_error(path, hdu)
    return int(hdu)


@one_change_at_a_time
def write_checksums(
    path: str, hdu: int | str | tuple[str, int] = 0, *, atomic: bool = False
) -> None:
    """Compute and write the DATASUM and CHECKSUM keywords of an HDU.

    ``hdu`` is an index or an EXTNAME (case-insensitive, as in ``read()``).
    With *atomic*, that happens in a copy, which then replaces the file.
    """
    from .paths import edit_path, guard_fits_path

    from .caches import invalidate_path_caches

    path = edit_path(path)
    guard_fits_path(path)
    index = _validate_hdu(hdu, str(path))
    # Two new cards when the HDU has no CHECKSUM/DATASUM yet: written in the
    # header padding when they fit, else on a copy published atomically, so
    # the rest of the file is never shifted in place.
    from ._header_space import edit_header_safely
    from .hdu_api import get_header, autodetect_hdu

    try:
        header = get_header(
            str(path), index, autodetect_hdu=autodetect_hdu, stored=True
        )
        need = sum(key not in header for key in ("CHECKSUM", "DATASUM"))
    except (OSError, RuntimeError, ValueError, KeyError):
        need = 0  # the checksum call below reports the real error

    def make_room(target: str) -> None:
        _native.write_checksums(target, index, is_alone=True)

    def write(target: str) -> None:
        call_with_lookup(path, index, _native.write_checksums, target, index)

    steps = (make_room, write)
    edit_header_safely(str(path), {index: need}, write, in_steps=steps, atomic=atomic)
    # The header just gained CHECKSUM/DATASUM; cached headers keyed on an
    # unchanged size/mtime (coarse filesystems) would keep serving the old one.
    invalidate_path_caches(str(path))


def verify_checksums(
    path: str, hdu: int | str | tuple[str, int] | None = 0
) -> Dict[str, Any]:
    """Verify the DATASUM and CHECKSUM keywords of an HDU.

    ``hdu`` is an index or an EXTNAME (case-insensitive, as in ``read()``), or None or
    ``"auto"`` for the first HDU with data.

    ``datastatus`` and ``hdustatus`` are the codes of CFITSIO's ``ffvcks``:
    - ``0`` — checksum keywords absent (nothing to verify)
    - ``1`` — checksum present and correct
    - ``-1`` — checksum present but incorrect (corrupt)

    Returns a dict with ``datastatus``, ``hdustatus``, ``ok``, ``present``,
    and ``status`` (``"ok"``, ``"no_checksums"``, or ``"fail"``).
    ``status`` is ``"fail"`` only when a present checksum is incorrect; a
    correct DATASUM without a CHECKSUM keyword (or vice versa) is ``"ok"``.
    ``present`` is False when the HDU has neither keyword.
    """
    from .paths import coerce_fits_path, guard_fits_path, with_whole

    path, hdu = which_hdu(coerce_fits_path(path), hdu)
    guard_fits_path(path)

    def verify(path: str) -> tuple[int, int]:
        index = _validate_hdu("auto" if hdu is None else hdu, str(path))
        made: tuple[int, int] = call_with_lookup(
            path, index, _native.verify_checksums, str(path), index
        )
        return made

    datastatus, hdustatus = with_whole(path, verify)
    data_i = int(datastatus)
    hdu_i = int(hdustatus)

    if data_i < 0 or hdu_i < 0:
        status_str = "fail"
        ok = False
        present = True
    elif data_i == 0 and hdu_i == 0:
        status_str = "no_checksums"
        ok = True
        present = False
    else:
        status_str = "ok"
        ok = True
        present = True

    return {
        "datastatus": data_i,
        "hdustatus": hdu_i,
        "ok": ok,
        "present": present,
        "status": status_str,
    }
