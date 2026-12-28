"""Changing a box of an image in its file: ``torchfits.write_subset()``.

The numbers for the file are written over the old ones, and nothing else in
the file moves. ``DATASUM`` follows from the bytes that were replaced, without
a second pass over the data, and every copy in this process that could hold
the old pixels is dropped.
"""

from __future__ import annotations

import operator
import os
import sys
from collections.abc import Sequence
from typing import Any, NoReturn

from torchfits import _native

from ._file_ops import (
    _atomic_replace_target,
    _invalidate_written_target,
    locked,
    one_change_at_a_time,
)
from .paths import guard_edit_path
from .._numpy import np

__all__ = ["write_subset"]


def _as_array(data: Any) -> Any:
    """What the native module can read ``data`` from."""
    torch = sys.modules.get("torch")  # a tensor argument means torch is loaded
    if torch is not None and isinstance(data, torch.Tensor):
        return data.detach().cpu().resolve_conj().resolve_neg()
    if hasattr(data, "__dlpack__"):
        return data

    return np.asarray(data)


def _begin(start: Any) -> list[int]:
    if isinstance(start, (str, bytes)) or not isinstance(start, Sequence):
        raise TypeError("start must be a sequence of ints (one per image axis)")
    if any(isinstance(v, bool) for v in start):
        raise TypeError("start must hold ints, not bools (True means index 1)")
    try:
        return [operator.index(v) for v in start]
    except TypeError:
        raise TypeError(
            "start must be a sequence of ints (one per image axis)"
        ) from None


def _explain(path: str, hdu: int | str | tuple[str, int], error: Exception) -> NoReturn:
    """Raise what is wrong with the file, or else ``error``."""
    from .._compression import sniff
    from ._hdu_edit import _file_hdus, _resolve_target

    if os.path.isdir(path):
        raise IsADirectoryError(path) from None
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No such FITS file: '{path}'") from None
    wrapper = sniff(path)
    if wrapper is not None:
        raise ValueError(
            f"'{path}' is {wrapper}-compressed as a whole; its pixels cannot be "
            "updated in place. Decompress it first, or read, edit and write a "
            "new file."
        ) from None
    if not isinstance(error, (TypeError, ValueError)):
        _resolve_target(path, len(_file_hdus(path)), hdu)
    raise error


def _change(
    path: str, hdu: int | str | tuple[str, int], begin: list[int], pixels: Any
) -> None:
    number = _native.write_box(path, hdu, begin, pixels)
    if number is not None:
        _native.write_checksums(path, number)


def _drop_cached_copies(path: str) -> None:
    """Forget every in-process and cache-tier copy of ``path``'s pixels."""
    _invalidate_written_target(path)
    try:
        from .. import _cache_store as store
    except ImportError:  # pragma: no cover - optional cache layer
        return
    watched = {os.path.abspath(path), os.path.realpath(path)}
    try:
        roots = [tier.root for tier in store.tiers() if tier.root.is_dir()]
    except Exception:  # noqa: BLE001 - best effort: no usable cache tier
        roots = []
    if roots:
        from .. import _decoded as decoded

        names = set()
        for key in ("file://" + name for name in watched):
            names.add(store.entry_name(key))
            names.add(decoded.derived_name(key, "fits"))
            for values in decoded.VALUES:
                names.add(decoded.derived_name(key, "blocks", values))
        for root in roots:
            for name in names:
                entry = root / name
                if entry.exists():
                    store.remove_entry(entry)
    loaded = sys.modules.get("torchfits._decoded")
    if loaded is not None:
        for memo_key, hit in list(loaded._resolve_memo.items()):
            if hit[1] in watched or os.path.realpath(str(hit[1])) in watched:
                loaded._resolve_memo.pop(memo_key, None)
                loaded._valid_memo.pop(str(hit[0]), None)


@one_change_at_a_time
def write_subset(
    path: str | os.PathLike[str],
    data: Any,
    start: Sequence[int],
    hdu: int | str | tuple[str, int] = 0,
    *,
    atomic: bool = False,
) -> None:
    """Overwrite a box of an uncompressed image HDU in an existing file.

    See ``torchfits.write_subset`` for the contract.
    """
    path = guard_edit_path(path)
    if isinstance(hdu, bool) or not isinstance(hdu, (int, str)):
        raise TypeError("hdu must be an int index or EXTNAME string")
    begin, pixels = _begin(start), _as_array(data)
    try:
        if atomic:
            real = os.path.realpath(path, strict=True)
            with (
                locked(real),
                _atomic_replace_target(path, gzip_gz=False, target=real) as temp,
            ):
                _native.assemble_file(temp, [(real, 0, None)])
                _change(temp, hdu, begin, pixels)
        else:
            _change(path, hdu, begin, pixels)
    except Exception as error:  # noqa: BLE001 - only to say more about it
        _explain(path, hdu, error)
    _drop_cached_copies(path)
