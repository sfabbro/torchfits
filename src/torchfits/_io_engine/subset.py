"""Image subset/cutout readers for FITS I/O."""

from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING, Any, Optional, Tuple, Type, cast

if TYPE_CHECKING:
    from torch import Tensor

from .device import to_device, validate_device
from ._hdu_lookup import (
    call_with_lookup,
    raise_hdu_index_error,
    resolve_hdu_name,
)
from .paths import fetch_whole, is_remote_read_url, require_bz2_support


def redact_uri(uri: str) -> str:
    # Imported on use: torchfits._sources pulls in the HTTP stack, which a
    # local cutout (CLI included) does not need.
    from torchfits._sources.base import redact_uri as redact

    return redact(uri)


def _localize_subset(
    url: str, hdu: int | str, x1: int, y1: int, x2: int, y2: int
) -> tuple[str, int] | None:
    """Sparse local copy holding what a window of *url* needs, or ``None``."""
    from .remote_partial import is_partial_url, localize_subset, partial_enabled

    if not (partial_enabled() and is_partial_url(url)):
        return None
    found = localize_subset(url, hdu, x1, y1, x2, y2)
    if found is None:
        return None
    local, index = found
    return local.path, index


def _open_cached_copy(url: str, path: str, hdu: int | str) -> Any:
    """``cpp.SubsetReader`` on a downloaded copy; failures name the URL."""
    import torchfits._C as cpp

    try:
        if isinstance(hdu, str):
            hdu = int(cpp.resolve_hdu_name_cached(path, hdu))
        return cpp.SubsetReader(path, int(hdu))
    except OSError as exc:
        exc.add_note(f"while reading the cached copy of {redact_uri(url)} at {path}")
        raise
    except RuntimeError as exc:
        raise RuntimeError(
            f"{exc} (reading the cached copy of {redact_uri(url)} at {path})"
        ) from exc


class _RemoteSubset:
    """Cutouts of one HDU of a remote URL (http(s), object store) through the
    range cache.

    Each cutout fetches what its window needs into the sparse local copy and
    reads it with a native ``SubsetReader`` on that copy. The native reader is
    reopened whenever new bytes landed since it was opened, because CFITSIO
    buffers (and its decompressed-tile cache) may hold blocks read before
    they were fetched.
    """

    def __init__(self, url: str, hdu: int | str, local: Any, index: int) -> None:
        self.url = url
        self.hdu_arg = hdu
        self.local = local
        self.index = index
        self._pid = os.getpid()
        self._native: Any = None
        self._generation = -1
        # One cutout at a time: a fetch may swap the native reader.
        self._lock = threading.Lock()
        h = local.get(index)
        prefix = "ZNAXIS" if h.is_compressed_image else "NAXIS"
        self.shape = (h.int(f"{prefix}2", 0), h.int(f"{prefix}1", 0))

    @classmethod
    def open(cls, url: str, hdu: int | str) -> _RemoteSubset | None:
        from .remote_partial import is_partial_url, localize_headers, partial_enabled

        if not (partial_enabled() and is_partial_url(url)):
            return None
        local = localize_headers(url)
        if local is None:
            return None
        index = local.resolve(hdu)
        h = local.get(index)
        if not (h.is_compressed_image or h.xtension in ("PRIMARY", "IMAGE")):
            raise ValueError(f"HDU {hdu!r} of {redact_uri(url)} is not an image")
        return cls(url, hdu, local, index)

    def _relocalize(self) -> None:
        from .remote_partial import localize_headers

        local = localize_headers(self.url)
        if local is None:
            raise OSError(f"{redact_uri(self.url)}: partial read no longer possible")
        self.close()
        self.local = local
        self.index = local.resolve(self.hdu_arg)
        self._pid = os.getpid()

    def read(self, x1: int, y1: int, x2: int, y2: int) -> Tensor:
        if os.getpid() != self._pid:
            # A forked child may have inherited the lock held mid-cutout.
            self._lock = threading.Lock()
        with self._lock:
            return self._read(x1, y1, x2, y2)

    def _read(self, x1: int, y1: int, x2: int, y2: int) -> Tensor:
        from .range_fetch import RangeSourceChanged
        from .remote_partial import ensure_subset

        if os.getpid() != self._pid:
            # A forked worker: its own entry, pool and native handle.
            self._native = None
            self._relocalize()
        try:
            ensure_subset(self.local, self.index, x1, y1, x2, y2)
        except RangeSourceChanged:
            # The remote file changed: read the new version from now on.
            self._relocalize()
            ensure_subset(self.local, self.index, x1, y1, x2, y2)
        entry = self.local.entry
        if self._native is None or self._generation != entry.generation:
            self.close()
            self._native = _open_cached_copy(self.url, self.local.path, self.index)
            self._generation = entry.generation
        return cast("Tensor", self._native.read(x1, y1, x2, y2))

    def close(self) -> None:
        if self._native is not None:
            try:
                self._native.close()
            finally:
                self._native = None


class SubsetReader:
    """Persistent subset reader for repeated cutouts on one image HDU."""

    def __init__(
        self,
        path: str,
        hdu: int | str = 0,
        device: str = "cpu",
        *,
        one_shot: bool = False,
    ):
        """``one_shot``: the reader serves one cutout, so the native reader
        maps the image on its read instead of when opened."""
        import torchfits._C as cpp
        from .paths import coerce_fits_path, guard_fits_path

        path = coerce_fits_path(path)
        if not isinstance(path, str):
            raise ValueError("path must be a string")
        guard_fits_path(path)
        require_bz2_support(path)
        if not isinstance(hdu, (int, str)):
            raise ValueError("hdu must be an integer or string")
        if isinstance(hdu, int) and hdu < 0:
            raise_hdu_index_error(path, hdu)
        validate_device(device)
        self._device = device
        self._reader: Any = None
        self._remote: _RemoteSubset | None = None

        if is_remote_read_url(path):
            self._remote = _RemoteSubset.open(path, hdu)
            if self._remote is None:
                self._reader = _open_cached_copy(path, fetch_whole(path), hdu)
            return

        if isinstance(hdu, str):
            hdu = resolve_hdu_name(path, hdu)

        self._reader = call_with_lookup(
            path, hdu, cpp.SubsetReader, path, int(hdu), one_shot
        )

    @property
    def hdu(self) -> int:
        if self._remote is not None:
            return self._remote.index
        return int(self._reader.hdu)

    @property
    def shape(self) -> Tuple[int, int]:
        if self._remote is not None:
            return self._remote.shape
        return int(self._reader.height), int(self._reader.width)

    def read_subset(self, x1: int, y1: int, x2: int, y2: int) -> Tensor:
        if self._remote is not None:
            out = self._remote.read(int(x1), int(y1), int(x2), int(y2))
        else:
            out = cast("Tensor", self._reader.read(int(x1), int(y1), int(x2), int(y2)))
        if str(self._device) != "cpu":
            out = to_device(out, self._device)
        return out

    def close(self) -> None:
        if self._remote is not None:
            self._remote.close()
        if self._reader is not None:
            self._reader.close()

    def __call__(self, x1: int, y1: int, x2: int, y2: int) -> Tensor:
        return self.read_subset(x1, y1, x2, y2)

    def __enter__(self) -> SubsetReader:
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        tb: Any,
    ) -> None:
        self.close()


def open_subset_reader(
    path: str, hdu: int | str = 0, device: str = "cpu"
) -> SubsetReader:
    """Open a persistent cutout reader for repeated subsets on one HDU."""
    return SubsetReader(path=path, hdu=hdu, device=device)


def read_subset_once(
    path: str, hdu: int | str, x1: int, y1: int, x2: int, y2: int
) -> Tensor:
    """One cutout of an image HDU, through a one-shot native reader."""
    with SubsetReader(path, hdu, one_shot=True) as reader:
        return reader.read_subset(x1, y1, x2, y2)
