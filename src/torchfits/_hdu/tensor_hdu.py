"""Image/cube HDU with lazy data loading and C++ backend integration."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Iterator, Optional, Tuple

from .._fits_structure import axis_count
from .._io_engine.device import to_device
from ._repr import render_html_table
from .dataview import DataView, _BITPIX_TO_KIND, decoded_kind
from .header import Header

if TYPE_CHECKING:
    from torch import Tensor


def _image_geometry_keys(header: Any) -> tuple[str, str]:
    """``("NAXIS", "BITPIX")``, or the ``Z`` cards of a tile-compressed image.

    A tile-compressed image is stored as a ``BINTABLE`` of tiles whose plain
    ``NAXISn`` / ``BITPIX`` describe that table; the image's own geometry is
    in ``ZNAXISn`` / ``ZBITPIX``.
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
        self._header = header or Header()
        self._file_handle = file_handle
        self._hdu_index = hdu_index
        self._source_path = source_path
        self._lazy_handle = lazy_handle
        self._data_view = (
            DataView(file_handle, hdu_index, header=self._header)
            if file_handle
            else None
        )
        self._closed = False
        self._io_lock = threading.RLock()

    def _ensure_data_view(self) -> DataView:
        """Open the shared file handle on first data access.

        ``torchfits.open`` reads headers through the torch-free core, so a
        file-backed HDU starts with no native handle; ``torchfits._C`` (and
        therefore PyTorch) is imported only when ``.data`` is touched.
        """
        with self._io_lock:
            if self._closed:
                raise RuntimeError(
                    "TensorHDU file handle is closed; cannot read image data"
                )
            if self._data_view is None:
                if self._lazy_handle is not None:
                    handle = self._lazy_handle.get()
                    self._file_handle = handle
                else:
                    handle = self._file_handle
                if handle is None:
                    raise ValueError("No file handle available")
                self._data_view = DataView(handle, self._hdu_index, header=self._header)
            return self._data_view

    @property
    def data(self) -> DataView:
        return self._ensure_data_view()

    @property
    def header(self) -> Header:
        return self._header

    def mark_closed(self) -> None:
        """Detach file-backed state; safe to call from HDUList.close()."""
        with self._io_lock:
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
        with self._io_lock:
            if self._closed:
                raise RuntimeError(
                    "TensorHDU file handle is closed; cannot read image data"
                )
            if not (isinstance(self._source_path, str) and self._source_path):
                if self._file_handle is None:
                    raise ValueError("No file handle available")
            import torchfits._C as cpp

            read_full = cpp.read_full_raw if raw_scale else cpp.read_full
            # Prefer a private per-call handle: the HDUList's shared FITSFile
            # keeps CFITSIO cursor state that is not safe under concurrent
            # access (H1). Fall back to the shared handle only when the HDU
            # was constructed without a source path.
            source = self._source_path
            if isinstance(source, str) and source:
                # Re-validate immediately before the CFITSIO reopen: the URL
                # was guarded at HDUList open, but this connection re-resolves
                # (cfitsio-http-ssrf / residual DNS rebinding).
                from .._io_engine.paths import guard_fits_path

                guard_fits_path(source)
                handle = cpp.open_fits_file(source, "r")
                try:
                    return read_full(handle, self._hdu_index)
                finally:
                    handle.close()

            handle = self._file_handle
            hdu_index = self._hdu_index
            return read_full(handle, hdu_index)

    def chunks(self, chunk_size: Tuple[int, ...]) -> Iterator[Tensor]:
        """Yield row-band slabs of the image lazily (bounded memory).

        ``chunk_size`` follows numpy/torch convention: element 0 is the slab
        height along the first (outermost) axis; remaining elements are
        accepted but always read in full. Each yielded tensor equals the
        corresponding slice of :meth:`to_tensor`.
        """
        source = self._source_path
        if self._data is None and isinstance(source, str) and source:
            # Guard eagerly, outside the generator body (cfitsio-http-ssrf),
            # and re-validate immediately before the CFITSIO reopen below.
            from .._io_engine.paths import guard_fits_path

            guard_fits_path(source)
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
        # SubsetReader windows NAXIS1/NAXIS2 only. On a cube the first torch
        # axis is NAXIS3, so a y-band is not to_tensor()[start:stop].
        # ponytail: a spectral slab reads the whole cube, then views it.
        # An n-d subset would keep the bounded-memory path.
        # A tile-compressed cube has NAXIS = 2 (its tile table) and
        # ZNAXIS = 3; a 1-d vector has no rows for SubsetReader to window.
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

        with self._io_lock:
            if self._closed:
                raise RuntimeError(
                    "TensorHDU file handle is closed; cannot iterate chunks"
                )
            import torchfits._C as cpp

            # Private reader per iteration protocol: never shares the
            # HDUList's underlying fitsfile* across threads (H1).
            reader = cpp.SubsetReader(source, int(self._hdu_index))
        try:
            height = int(reader.height)
            step = max(1, int(chunk_size[0])) if chunk_size else 64
            for y0 in range(0, height, step):
                with self._io_lock:
                    closed = self._closed
                if closed:
                    raise RuntimeError("TensorHDU was closed during chunk iteration")
                yield reader.read(0, y0, int(reader.width), min(y0 + step, height))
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
                return decoded_kind(bitpix, self.header)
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
        if _image_geometry_keys(self.header)[0] != "ZNAXIS":
            return None
        codec = self.header.get("ZCMPTYPE")
        return str(codec).strip() if codec else "compressed"

    def __repr__(self) -> str:
        name = self.header.get("EXTNAME", "PRIMARY")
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
                    self.header.get("EXTNAME", "PRIMARY"),
                    self._get_shape_str(),
                    self._get_dtype_str(),
                    self._compression() or "",
                ]
            ],
        )
