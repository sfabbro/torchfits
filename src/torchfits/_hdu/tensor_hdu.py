"""Image/cube HDU with lazy data loading and native integration."""

from __future__ import annotations

import threading
from functools import partial
from typing import TYPE_CHECKING, Any, Iterator, Optional, Tuple

from torchfits import _native

from .._errors import FileChangedError
from .._fits_structure import axis_count
from .._io_engine.device import to_device
from .._io_engine.one_version import Changed, ScanWatch, until_same
from .._posix import hold_over_fork
from ._repr import render_html_table
from .dataview import DataView, _BITPIX_TO_KIND, _dtype, decoded_kind
from .header import Header
from .open_file import read_of

if TYPE_CHECKING:
    from torch import Tensor

# For what an open HDU knows of its file. Nobody waits for anything else while having it.
_state_lock = hold_over_fork(threading.RLock())


def _image_geometry_keys(header: Any) -> tuple[str, str]:
    """``("NAXIS", "BITPIX")``, or the ``Z`` cards of a tile-compressed image.

    Those are for a header with the cards as they are in the file
    (``read_header(path, hdu, decompress=False)``), where the image is a ``BINTABLE``
    of tiles.
    """
    try:
        zimage = header.get("ZIMAGE")
        has_z = "ZNAXIS" in header and "ZBITPIX" in header
    except (AttributeError, TypeError):
        return "NAXIS", "BITPIX"
    if has_z and (zimage is True or str(zimage).strip().upper() in {"T", "TRUE"}):
        return "ZNAXIS", "ZBITPIX"
    return "NAXIS", "BITPIX"


class TensorHDU:
    def __init__(
        self,
        data: Optional[Tensor] = None,
        header: Optional[Header] = None,
        file_handle: Any = None,
        hdu_index: int = 0,
        source_path: Optional[str] = None,
        lazy_handle: Any = None,
    ):
        self._data = data
        if header is not None and not isinstance(header, Header):
            # A dict, a list or a header of another library is read as cards (the writers and
            # the header caches read a Header's cards and version), once:
            # later changes to the caller's dict do not reach the HDU.
            header = Header(header or None)
        self._header = header or Header()
        self._file_handle = file_handle
        self._first_index = hdu_index
        self._source_path = source_path
        self._lazy_handle = lazy_handle
        self._data_view = (
            DataView(file_handle, hdu_index, header=self._header)
            if file_handle
            else None
        )
        self._closed = False
        # The codec of a compressed image, whose header does not name it.
        self._codec: str | None = None

    def __getstate__(self) -> dict[str, Any]:
        with _state_lock:
            state = self.__dict__.copy()
        if state["_lazy_handle"] is not None:
            state["_file_handle"] = state["_data_view"] = None  # which it makes again
        return state

    @property
    def _hdu_index(self) -> int:
        """The number that this HDU has in its file now."""
        file = self._lazy_handle
        return self._first_index if file is None else file.place(self._first_index)

    def _place_in(self) -> tuple[Any, int] | None:
        """The open file, and the number of this HDU when it was opened."""
        file = self._lazy_handle
        return None if file is None else (file, self._first_index)

    def _ensure_data_view(self) -> DataView:
        """Open the shared file handle on first data access.

        Headers need no open file and no PyTorch, so a file-backed HDU starts
        without them.
        """
        with _state_lock:
            self._check_open()
            opened, handle = self._lazy_handle, self._file_handle
        if opened is not None:
            handle = opened.get()
        if handle is None:
            raise ValueError("No file handle available")
        view = DataView(
            handle,
            self._first_index,
            header=self._header,
            opened=opened,
            compressed=self._compression() is not None,
        )
        with _state_lock:
            self._check_open()
            if self._data_view is None:  # no other thread was faster
                self._file_handle, self._data_view = handle, view
            return self._data_view

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError(
                "TensorHDU file handle is closed; cannot read image data"
            )

    @property
    def data(self) -> DataView:
        view = self._data_view
        return self._ensure_data_view() if view is None else view

    @data.setter
    def data(self, pixels: Any) -> None:
        raise AttributeError(
            "the pixels of an HDU are not replaced through hdu.data: "
            "torchfits.replace_hdu(path, n, pixels) does that in the file, and "
            "TensorHDU(pixels, header=hdu.header) makes a new HDU"
        )

    @property
    def header(self) -> Header:
        return self._header

    @property
    def name(self) -> str:
        """``EXTNAME``, or ``"PRIMARY"`` for a primary HDU without one, and ``""`` for
        an extension without one."""
        return self._display_name()

    @property
    def shape(self) -> Tuple[int, ...]:
        """The shape of :meth:`to_tensor`, from the header: nothing is read."""
        if self._data is not None:
            return tuple(self._data.shape)
        naxis_key, _ = _image_geometry_keys(self.header)
        naxis = axis_count(self.header.get(naxis_key, 0), naxis_key)
        sides = [self.header[f"{naxis_key}{at}"] for at in range(naxis, 0, -1)]
        return tuple(map(int, sides))

    @property
    def dtype(self) -> Any:
        """The type of :meth:`to_tensor`, from the header: nothing is read."""
        if self._data is not None:
            return self._data.dtype
        kind = self._get_dtype_str()
        if not kind.isidentifier() or kind == "unknown":
            raise ValueError(f"an image cannot have the type {kind} (BITPIX)")
        return _dtype(kind)

    def mark_closed(self) -> None:
        """Detach file-backed state; safe to call from HDUList.close()."""
        with _state_lock:
            self._closed = True
            self._file_handle = None
            self._lazy_handle = None
            self._data_view = None

    def to_tensor(self, device: str = "cpu") -> Tensor:
        if self._data is not None:
            return to_device(self._data, device)
        return to_device(self._read_native(), device)

    def _read_native(self, *, raw_scale: bool = False) -> Any:
        """Decode a file-backed image, optionally preserving its stored values."""
        with _state_lock:
            self._check_open()
            path, handle = self._source_path, self._file_handle
            opened, first = self._lazy_handle, self._first_index
        if not isinstance(path, str) or not path:
            if handle is None:
                raise ValueError("No file handle available")
            return handle.read_image(self._hdu_index, raw=raw_scale)

        def read() -> Any:
            hdu = first if opened is None else opened.place(first)
            return _native.read_image(path, hdu, raw=raw_scale)

        return read_of(opened, first, read)

    def chunks(self, chunk_size: Tuple[int, ...]) -> Iterator[Tensor]:
        """Yield row-band slabs of the image lazily (bounded memory).

        ``chunk_size`` follows numpy/torch convention: element 0 is the slab
        height along the first (outermost) axis; remaining elements are
        accepted but always read in full. Each yielded tensor equals the
        corresponding slice of :meth:`to_tensor`.
        """
        return self._chunks_iter(chunk_size)

    def _chunks_iter(self, chunk_size: Tuple[int, ...]) -> Iterator[Tensor]:
        if self._data is not None:
            step = max(1, int(chunk_size[0])) if chunk_size else 64
            data = self._data
            for start in range(0, data.shape[0], step):
                yield data[start : start + step]
            return

        source = self._source_path
        if not isinstance(source, str) or not source:
            raise RuntimeError(
                "TensorHDU.chunks() requires a file-backed HDU opened by "
                "path (torchfits.open); in-memory handles are unsupported"
            )
        # ImageReader windows NAXIS1/NAXIS2 only. On a cube the first torch
        # axis is NAXIS3, so a y-band is not to_tensor()[start:stop].
        # ponytail: a spectral slab reads the whole cube, then views it.
        # An n-d subset would keep the bounded-memory path.
        # A tile-compressed cube has NAXIS = 2 (its tile table) and
        # ZNAXIS = 3; a 1-d vector has no rows for ImageReader to window.
        naxis = 0
        if self._header is not None:
            naxis_key = _image_geometry_keys(self._header)[0]
            try:
                naxis = int(self._header.get(naxis_key, 0))
            except (TypeError, ValueError):
                naxis = 0
        if naxis >= 3 or naxis == 1:
            data = self.to_tensor()
            step = max(1, int(chunk_size[0])) if chunk_size else 64
            for start in range(0, int(data.shape[0]), step):
                yield data[start : start + step]
            return

        with _state_lock:
            if self._closed:
                raise RuntimeError(
                    "TensorHDU file handle is closed; cannot iterate chunks"
                )
            opened, first = self._lazy_handle, self._first_index

        def begin() -> tuple[Any, ScanWatch, int, int]:
            hdu = first if opened is None else opened.place(first)
            reader = _native.ImageReader(source, hdu)
            watch = ScanWatch(source, reader.version)
            with watch:
                return reader, watch, reader.width, reader.height

        begin_again = partial(until_same, source, begin)
        reader, watch, width, height = read_of(opened, first, begin_again)
        try:
            step = max(1, int(chunk_size[0])) if chunk_size else 64
            for y0 in range(0, height, step):
                with _state_lock:
                    closed = self._closed
                if closed:
                    raise RuntimeError("TensorHDU was closed during chunk iteration")
                try:
                    with watch:
                        band = reader.read(0, y0, width, min(y0 + step, height))
                except Changed as changed:
                    raise FileChangedError.for_path(
                        source,
                        "the file has changed since the first chunk of this image",
                    ) from changed.__cause__
                yield band
        finally:
            reader.close()

    def _get_shape_str(self) -> str:
        if self._data is not None:
            return str(tuple(self._data.shape))
        elif self._file_handle or self._source_path:
            naxis_key, _ = _image_geometry_keys(self.header)
            try:
                naxis = axis_count(self.header.get(naxis_key, 0), naxis_key)
            except ValueError:
                return "unknown"
            if naxis == 0:
                return "()"
            dims = [
                str(self.header.get(f"{naxis_key}{i + 1}", 0)) for i in range(naxis)
            ]
            return f"({', '.join(reversed(dims))})"
        return "()"

    def _get_dtype_str(self) -> str:
        if self._data is not None:
            return str(self._data.dtype).replace("torch.", "")
        elif self._file_handle or self._source_path:
            _, bitpix_key = _image_geometry_keys(self.header)
            try:
                bitpix = int(self.header.get(bitpix_key, 0))
            except (TypeError, ValueError):
                return "unknown"
            if bitpix in _BITPIX_TO_KIND:
                # The dtype to_tensor() returns, not the storage kind.
                compressed = self._compression() is not None
                return decoded_kind(bitpix, self.header, compressed=compressed)
            return str(bitpix)
        return "unknown"

    @property
    def shape_str(self) -> str:
        """Public accessor for the human-readable shape string."""
        return self._get_shape_str()

    @property
    def dtype_str(self) -> str:
        """Public accessor for the human-readable dtype string."""
        return self._get_dtype_str()

    def _compression(self) -> str | None:
        """``ZCMPTYPE`` of a tile-compressed image (``RICE_1``, ...), else None."""
        if self._codec is not None:
            return self._codec
        if _image_geometry_keys(self.header)[0] != "ZNAXIS":
            return None
        codec = self.header.get("ZCMPTYPE")
        return str(codec).strip() if codec else "compressed"

    def _display_name(self) -> str:
        """``EXTNAME``; an unnamed HDU shows ``PRIMARY`` unless its header
        says it is an extension (``XTENSION``), which shows blank."""
        name = self.header.get("EXTNAME")
        if name is not None:
            return str(name)
        return "" if "XTENSION" in self.header else "PRIMARY"

    def __repr__(self) -> str:
        name = self._display_name()
        codec = self._compression()
        extra = f", compression='{codec}'" if codec else ""
        return (
            f"TensorHDU(name='{name}', shape={self._get_shape_str()}, "
            f"dtype={self._get_dtype_str()}{extra})"
        )

    def _repr_html_(self) -> str:
        return render_html_table(
            "TensorHDU",
            ["Name", "Shape", "Dtype", "Compression"],
            [
                [
                    self._display_name(),
                    self._get_shape_str(),
                    self._get_dtype_str(),
                    self._compression() or "",
                ]
            ],
        )
