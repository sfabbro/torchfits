"""Image subset/cutout readers for FITS I/O."""

from __future__ import annotations

import math
import operator
import os
import threading
from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, Optional, Tuple, Type, TypeVar, cast

from torchfits import _native

if TYPE_CHECKING:
    import torch
    from torch import Tensor

    from .remote_partial import Localized

from .._errors import FileChangedError, HDUTypeError, TorchFitsError, path_text
from .device import to_device, validate_device
from ._hdu_lookup import (
    call_with_lookup,
    hdu_kind_error,
    no_image_error,
    raise_hdu_index_error,
    resolve_hdu_name,
)
from .one_version import Watch, until_same
from .paths import is_remote_read_url, with_whole
from .which_hdu import is_auto, which_hdu
from .._numpy import array_tensor, np


_T = TypeVar("_T")


def redact_uri(uri: str) -> str:
    # Imported on use: torchfits._sources pulls in the HTTP stack, which a
    # local cutout (CLI included) does not need.
    from torchfits._sources.base import redact_uri as redact

    return redact(uri)


def _cut(
    path: str, hdu: int | str | tuple[str, int], func: Callable[..., _T], *args: Any
) -> _T:
    """``func(*args)`` for a local file, with errors that name the file."""
    try:
        return call_with_lookup(path, hdu, func, *args, expect="image")
    except RuntimeError as exc:
        if isinstance(exc, TorchFitsError):
            raise
        index = resolve_hdu_name(path, hdu) if isinstance(hdu, str) else hdu
        error = no_image_error(path, index, 2)
        shown = path_text(path)
        raise error or RuntimeError(f"HDU {index} of {shown}: {exc}") from exc


def _open_image(path: str, hdu: int | str | tuple[str, int]) -> Any:
    """An ``ImageReader`` for a local file."""
    return _cut(path, hdu, _native.ImageReader, path, hdu)


class _RemoteSubset:
    """Cutouts of one HDU of a remote URL (http(s), object store) through the
    range cache.

    Each cutout fetches what its window needs into the sparse local copy and
    reads it with an ``ImageReader`` on that copy. The native reader is
    reopened whenever new bytes landed since it was opened, because it may
    keep bytes that it read before they were fetched. Other programs can remove
    the local copy at any time. What a call needs is in one copy nevertheless, and
    an open reader keeps it.
    """

    def __init__(
        self, url: str, hdu: Any, local: Localized, index: int, header: Any
    ) -> None:
        self.url = url
        self.hdu_arg = hdu
        self.local = local
        self.index = index
        self._pid = os.getpid()
        self._native: Any = None
        self._generation = -1
        # One cutout at a time: a fetch may swap the native reader.
        self._lock = threading.Lock()
        prefix = "ZNAXIS" if header.is_compressed_image else "NAXIS"
        self.shape = (header.int(f"{prefix}2", 0), header.int(f"{prefix}1", 0))

    @classmethod
    def open(cls, url: str, hdu: int | str | tuple[str, int]) -> _RemoteSubset | None:
        from .remote_partial import localize_windows, reads_parts

        if not reads_parts(url):
            return None

        def plan(local: Localized) -> _RemoteSubset:
            index = local.resolve(hdu)
            h = local.get(index)
            if not (h.is_compressed_image or h.xtension in ("PRIMARY", "IMAGE")):
                raise hdu_kind_error(local.path, index, "image") or HDUTypeError(
                    f"HDU {hdu!r} of {redact_uri(url)} is not an image"
                )
            return cls(url, hdu, local, index, h)

        return localize_windows(url, plan)

    def _relocalize(self) -> None:
        from .remote_partial import localize_windows

        found = localize_windows(
            self.url, lambda local: (local, local.resolve(self.hdu_arg))
        )
        if found is None:
            raise OSError(f"{redact_uri(self.url)}: partial read no longer possible")
        self.close()
        self.local, self.index = found
        self._pid = os.getpid()

    def read(self, x1: int, y1: int, x2: int, y2: int) -> Tensor:
        with self._locked():
            return cast(
                "Tensor", self._fetched([(x1, y1, x2, y2)]).read(x1, y1, x2, y2)
            )

    def read_cutouts(
        self, corners: Tensor, width: int, height: int, out: Any, threads: int
    ) -> Tensor | None:
        boxes = [(x, y, x + width, y + height) for x, y in corners.tolist()]
        with self._locked():
            return cast(
                "Tensor | None",
                self._fetched(boxes).read_cutouts(corners, width, height, out, threads),
            )

    def _locked(self) -> threading.Lock:
        if os.getpid() != self._pid:
            # A forked child may have inherited the lock held mid-cutout.
            self._lock = threading.Lock()
        return self._lock

    def _fetched(self, boxes: list[tuple[int, int, int, int]]) -> Any:
        """The native reader, once the local copy has what these boxes need."""
        from .range_cache import PartialUnsupported
        from .range_fetch import RangeSourceChanged
        from .remote_partial import ensure_subset, read_fetched, whole_file

        if os.getpid() != self._pid:
            # A forked worker: its own entry, pool and native handle.
            self._native = None
            self._relocalize()

        def fetch_all() -> tuple[str, int]:
            for box in boxes:
                ensure_subset(self.local, self.index, *box)
            return self.local.path, self.local.entry.generation

        def fetch() -> tuple[str, int]:
            try:
                try:
                    return self.local.into_one_file(fetch_all)
                except RangeSourceChanged:
                    # The remote file changed: read the new version from now on.
                    self._relocalize()
                    return self.local.into_one_file(fetch_all)
            except PartialUnsupported:
                # E.g. somebody cleans the cache all the time.
                return whole_file(self.url), -1

        def open_reader(path: str, generation: int) -> Any:
            if self._native is None or self._generation != generation:
                self.close()
                self._native = _open_image(path, self.index)
                self._generation = generation
            return self._native

        return read_fetched(fetch, open_reader)

    def close(self) -> None:
        if self._native is not None:
            try:
                self._native.close()
            finally:
                self._native = None


class SubsetReader:
    """Persistent subset reader for repeated cutouts on one image HDU."""

    def __init__(
        self, path: str, hdu: int | str | tuple[str, int] = 0, device: str = "cpu"
    ):
        path, hdu = _checked(path, hdu)
        validate_device(device)
        # What another process has to ask for. None when this reader is closed.
        self._asked: tuple[Any, ...] | None = (path, hdu, device)
        self._device = device
        self._is_on_cpu = str(device) == "cpu"
        self._reader: Any = None
        self._remote: _RemoteSubset | None = None

        self._path = path
        if is_remote_read_url(path):
            self._remote = _RemoteSubset.open(path, hdu)
            if self._remote is None:

                def open_whole(copy: str) -> Any:
                    self._path = copy
                    return _open_image(copy, hdu)

                self._reader = with_whole(path, open_whole)
        else:
            self._reader = _open_image(path, hdu)
        # What reads the pixels.
        self._source: Any = self._reader if self._remote is None else self._remote

    def __reduce__(self) -> tuple[Any, ...]:
        """Another process, such as a worker of a DataLoader, opens the file again."""
        if self._asked is None:
            raise RuntimeError("SubsetReader is closed")
        # A copy of a remote file in the cache of another computer is another file.
        version = None if is_remote_read_url(self._asked[0]) else self.version()
        return _open_again, (version, *self._asked)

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

    def version(self) -> Any:
        """The version of the file that is open, None if that is no question."""
        return None if self._reader is None else self._reader.version()

    def read_subset(self, x1: int, y1: int, x2: int, y2: int) -> Tensor:
        """The box with the corners (x1, y1)-(x2, y2), half-open."""
        # The tensor itself takes most of the time of a small cutout, so there is as
        # little as possible around it.
        out: Tensor = self._source.read(int(x1), int(y1), int(x2), int(y2))
        return out if self._is_on_cpu else to_device(out, self._device)

    def read_cutouts(
        self,
        corners: Any,
        size: int | Sequence[int],
        *,
        out: Tensor | None = None,
        fill: float | None = None,
        threads: int | None = None,
    ) -> Tensor:
        """Many cutouts of one size in one call, as :func:`torchfits.read_cutouts`."""

        def read() -> Tensor:
            return _read_cutouts(
                self._source.read_cutouts,
                lambda: self.shape,
                corners,
                size,
                out=out,
                fill=fill,
                device=self._device,
                threads=threads,
            )

        def read_by_shape() -> Tensor:
            with Watch(self._path, self.version):
                return read()

        return read() if fill is None else until_same(self._path, read_by_shape)

    def close(self) -> None:
        self._asked = None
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


def _open_again(version: Any, path: str, hdu: int | str, device: str) -> SubsetReader:
    """The copy of a reader that was open for this version of the file."""
    reader = SubsetReader(path, hdu, device)
    # Two computers that share a disk can have another number for it, the first one here.
    if version is not None and reader.version()[1:4] != version[1:4]:
        reader.close()
        raise FileChangedError.for_path(
            path, "has changed since its reader was opened; open it again"
        )
    return reader


def _checked(path: Any, hdu: Any) -> tuple[str, int | str]:
    """``path`` as a string that may be read, and what ``hdu`` names in it."""
    from .paths import coerce_fits_path, guard_fits_path

    path, hdu = which_hdu(coerce_fits_path(path), hdu)
    if not isinstance(path, str):
        raise ValueError("path must be a string")
    guard_fits_path(path)
    if is_auto(hdu):
        from .hdu_api import chosen_hdu

        hdu = chosen_hdu(path, hdu)
    if not isinstance(hdu, (int, str)):
        raise ValueError("hdu must be an integer or string")
    if isinstance(hdu, int) and hdu < 0:
        raise_hdu_index_error(path, hdu)
    return path, hdu


def open_subset_reader(
    path: str, hdu: int | str | tuple[str, int] = 0, device: str = "cpu"
) -> SubsetReader:
    """Open a persistent cutout reader for repeated subsets on one HDU."""
    return SubsetReader(path=path, hdu=hdu, device=device)


def read_subset(
    path: str, hdu: int | str | tuple[str, int], x1: int, y1: int, x2: int, y2: int
) -> Tensor:
    """One cutout of an image HDU."""
    path, hdu = _checked(path, hdu)
    box = int(x1), int(y1), int(x2), int(y2)
    if is_remote_read_url(path):
        with SubsetReader(path, hdu) as reader:
            return reader.read_subset(*box)
    cutout: Tensor = _cut(path, hdu, _native.read_window, path, hdu, *box)
    return cutout


def read_windows(
    windows: Sequence[tuple[Any, Any, int, int, int, int]],
    *,
    fill: float | None = None,
) -> Sequence[Tensor | None]:
    """``[read_subset(*window) for window in windows]``, but all of them at the
    same time: windows of many files wait for the disk together.

    ``None`` stands for each that has to be read alone. These are all of them if
    one of the files is on a server, or if something is wrong with one, because the
    read of that one says what. With ``fill``, these are also the windows that reach
    over an edge, and those of an image whose type cannot hold that number.
    """
    checked = [
        (*_checked(path, hdu), x1, y1, x2, y2) for path, hdu, x1, y1, x2, y2 in windows
    ]
    cutouts: list[Tensor] | None = None
    if not any(is_remote_read_url(window[0]) for window in checked):
        cutouts = _native.read_windows(checked)
    if cutouts is None:
        return [None] * len(checked)
    if fill is None:
        return cutouts
    return [
        cutout
        if cutout.shape[-2:] == (y2 - y1, x2 - x1) and _can_hold(cutout.dtype, fill)
        else None
        for cutout, (*_, x1, y1, x2, y2) in zip(cutouts, checked)
    ]


def read_cutouts(
    path: str,
    hdu: int | str | tuple[str, int],
    corners: Any,
    size: int | Sequence[int],
    *,
    out: Tensor | None = None,
    fill: float | None = None,
    device: str = "cpu",
    threads: int | None = None,
) -> Tensor:
    """See :func:`torchfits.read_cutouts`."""
    path, hdu = _checked(path, hdu)
    if is_remote_read_url(path):
        with SubsetReader(path, hdu, device) as reader:
            return reader.read_cutouts(
                corners, size, out=out, fill=fill, threads=threads
            )
    validate_device(device)
    corners = _as_corners(corners)

    options: dict[str, Any] = {
        "out": out,
        "fill": fill,
        "device": device,
        "threads": threads,
    }

    def cut() -> Tensor:
        read = partial(_native.read_cutouts, path, hdu)
        return _read_cutouts(read, lambda: (), corners, size, **options)

    def cut_by_shape() -> Tensor:
        image = _native.ImageReader(path, hdu, shares=True)

        def shape() -> tuple[int, int]:
            return image.height, image.width

        with Watch(path, image.version):
            return _read_cutouts(image.read_cutouts, shape, corners, size, **options)

    if fill is None and len(corners):
        return _cut(path, hdu, cut)
    return until_same(path, lambda: _cut(path, hdu, cut_by_shape))


def _read_cutouts(
    read: Callable[..., Any],
    image_shape: Callable[[], Sequence[int]],
    corners: Any,
    size: int | Sequence[int],
    *,
    out: Tensor | None,
    fill: float | None,
    device: str,
    threads: int | None,
) -> Tensor:
    """Cutouts through ``read(corners, width, height, out, threads)``, which
    needs every one of them inside of the image.

    It fills ``out``, or returns a new tensor when that has another type."""
    import torch

    corners = _as_corners(corners)
    height, width = _as_size(size)
    if out is not None and not isinstance(out, torch.Tensor):
        raise TypeError(f"out must be a torch.Tensor; got {type(out).__name__}")

    rows, columns = height, width
    if fill is not None or len(corners) == 0:
        shape = image_shape()
        # read() says what is wrong with an image that has no two axes.
        if len(shape) == 2 and all(shape):
            rows, columns = shape
    box = min(width, columns), min(height, rows)
    is_smaller = box != (width, height)
    # A cutout that reaches out of the image is read where it fits, and moved.
    inside = corners
    if fill is not None:
        last = torch.tensor([columns - box[0], rows - box[1]])
        inside = corners.minimum(last).clamp(min=0)

    into = out
    if out is not None and (
        is_smaller
        or out.device.type != "cpu"
        or not out.is_contiguous()
        or out.is_neg()  # the pixels would show with the other sign
    ):
        into = None
    cutouts = read(inside, *box, into, operator.index(threads or 0))
    if cutouts is None:
        assert out is not None
        cutouts = out
        if not out.is_inference():
            # What autograd kept of it for a backward pass is gone.
            torch.autograd.graph.increment_version(out)
    elif out is not None:
        shape = (*cutouts.shape[:-2], height, width)
        if out.shape != shape:
            raise ValueError(
                f"out has the shape {tuple(out.shape)}, but the cutouts have {shape}"
            )
        cutouts = cutouts.to(out.dtype)
    value = None if fill is None else _as_fill(fill, cutouts.dtype)
    if is_smaller or value is not None:
        moved = is_smaller | (inside != corners).any(dim=1)
        if is_smaller or bool(moved.any()):
            cutouts = _fill_outside(
                cutouts, inside, corners, height, width, moved, value
            )
    if out is None:
        return to_device(cutouts, device) if str(device) != "cpu" else cutouts
    return out if cutouts is out else out.copy_(cutouts)


def _as_corners(corners: Any) -> Tensor:
    """``corners`` as n pairs of ``int64`` on the CPU."""
    import torch

    if not isinstance(corners, torch.Tensor):
        array = np.asarray(corners)
        # torch takes neither the other byte order nor negative strides.
        array = array.astype(array.dtype.newbyteorder("="), order="C")
        corners = array_tensor(array)
    if corners.is_floating_point() and not bool(corners.isfinite().all()):
        raise ValueError("corners must be finite numbers")
    corners = corners.to("cpu", torch.int64)
    if corners.numel() == 0:
        corners = corners.reshape(0, 2)
    if corners.ndim != 2 or corners.shape[1] != 2:
        raise ValueError(
            "corners must be n pairs (x, y), the first column and row of each "
            f"cutout; got the shape {tuple(corners.shape)}"
        )
    return cast("Tensor", corners)


def _as_size(size: Any) -> tuple[int, int]:
    """``size`` as (height, width)."""
    try:
        try:
            height = width = operator.index(size)
        except TypeError:
            height, width = map(operator.index, size)
    except (TypeError, ValueError):
        raise TypeError(
            f"size must be one integer or a pair (height, width); got {size!r}"
        ) from None
    if height < 1 or width < 1:
        raise ValueError(f"size must be positive; got {size!r}")
    return height, width


def _as_fill(fill: Any, dtype: torch.dtype) -> Tensor:
    """``fill`` as a value of the type of the cutouts."""
    import torch

    value = fill.item() if getattr(fill, "ndim", None) == 0 else fill
    if not isinstance(value, (int, float)):
        raise TypeError(f"fill must be a number; got {fill!r}")
    if dtype.is_floating_point or dtype.is_complex:
        fits = not abs(value) > torch.finfo(dtype).max or abs(value) == math.inf
        hint = ""
    else:
        limits = torch.iinfo(dtype)
        fits = limits.min <= value <= limits.max and value == int(value)
        hint = "; pass a floating point tensor as out="
    if not fits:
        raise ValueError(
            f"fill={value} does not fit into the {dtype} of the cutouts{hint}"
        )
    return torch.tensor(value, dtype=dtype)


def _can_hold(dtype: torch.dtype, fill: Any) -> bool:
    try:
        _as_fill(fill, dtype)
    except (TypeError, ValueError):
        return False
    return True


def _fill_outside(
    boxes: Tensor,
    inside: Tensor,
    corners: Tensor,
    height: int,
    width: int,
    moved: Tensor,
    fill: Tensor | None,
) -> Tensor:
    """The cutouts at ``corners``, when ``boxes`` were read at ``inside``."""
    rows, columns = boxes.shape[-2:]
    cutouts = boxes
    if (rows, columns) != (height, width):
        cutouts = boxes.new_empty((*boxes.shape[:-2], height, width))
    for i in moved.nonzero().flatten().tolist():
        (x, y), (x0, y0) = corners[i].tolist(), inside[i].tolist()
        left, right = max(x, x0), min(x + width, x0 + columns)
        top, bottom = max(y, y0), min(y + height, y0 + rows)
        pixels = None
        if left < right and top < bottom:
            pixels = boxes[i][..., top - y0 : bottom - y0, left - x0 : right - x0]
            pixels = pixels.clone()
        cutouts[i] = cast("Tensor", fill)
        if pixels is not None:
            cutouts[i][..., top - y : bottom - y, left - x : right - x] = pixels
    return cutouts
