"""Torch-free path to the native metadata surface.

``torchfits._core`` is a nanobind module over ``libtorchfits_core``, the half of
the native stack that links CFITSIO and nothing else; ``torchfits._C`` adds the
data readers and writers on top of the same library. The functions here are the
path-based metadata probes -- ``read_header_dict``, ``read_nrows``,
``read_colnames``, ``read_keys``, ``read_shape``, ``read_num_hdus``,
``read_hdu_type``, ``read_table_info``, ``read_header_string`` -- routed through
the core, so ``torchfits.read_header``, ``torchfits.read_nrows`` and
``torchfits.read_colnames`` never load the data extension.

Handle-based metadata (``FITSFile.get_header`` and friends) stays on ``_C``:
those handles are passed to the tensor readers, so they must be the same Python
type the extension owns. Both modules call the same C++ implementation in
``core/metadata_api.cpp``, so the two paths cannot report different values.

This module is private. It exists so the routing is visible in one place, not
so callers can reach past the public API.
"""

from __future__ import annotations

import threading
from typing import Any, Protocol

from torchfits._io_engine import gz_index
from torchfits._io_engine.caches import path_version
from torchfits._io_engine.paths import guard_fits_path


class _CoreModule(Protocol):
    """The slice of ``torchfits._core`` this shim depends on.

    Spelled out rather than imported: mypy cannot use a module object as an
    annotation, and a protocol makes the dependency explicit -- if a binding
    is renamed or its signature changes, this fails to satisfy the protocol and
    ``mypy`` says so.
    """

    __build_id__: str
    Metadata: Any  # read-only handle class (one open, many probes)

    def core_library_build_id(self) -> str: ...
    def check_open_name(self, filename: str) -> None: ...
    def thread_count(self) -> int: ...
    def usable_cpus(self) -> int: ...
    def read_header_dict(
        self, filename: str, hdu_num: int
    ) -> list[tuple[str, str, str]]: ...
    def read_header_string(self, filename: str, hdu_num: int) -> str: ...
    def read_header_and_version(
        self, filename: str, hdu: int | str
    ) -> tuple[str, tuple[int, int, int, int, int] | None]: ...
    def read_num_hdus(self, filename: str) -> int: ...
    def read_hdu_type(self, filename: str, hdu_num: int) -> str: ...
    def read_nrows(self, filename: str, hdu_num: int) -> int: ...
    def read_colnames(self, filename: str, hdu_num: int) -> list[str]: ...
    def read_table_info(self, filename: str, hdu_num: int) -> dict[str, Any]: ...
    def read_keys(
        self, filename: str, hdu_num: int, keys: list[str], missing_ok: bool = ...
    ) -> dict[str, Any]: ...
    def read_shape(
        self, filename: str, hdu_num: int
    ) -> tuple[int, tuple[int, ...]]: ...


__all__ = [
    "read_colnames",
    "read_header_and_version",
    "read_header_dict",
    "read_header_string",
    "read_hdu_listing",
    "read_hdu_type",
    "read_keys",
    "read_nrows",
    "read_num_hdus",
    "read_shape",
    "read_table_info",
    "verify_core_link",
]

_lock = threading.Lock()
_module: _CoreModule | None = None


def _core() -> _CoreModule:
    """Import ``torchfits._core`` once, checking it matches ``_C``'s build.

    The guard is what makes a half-rebuilt checkout fail loudly. ``_C`` resolves
    its CFITSIO symbols against ``libtorchfits_core`` at load time, so a stale
    core next to a fresh extension is a cross-version call into a C library:
    exactly the class of bug that shows up as a segfault rather than an
    exception. Compare the ids the build stamped into both and refuse to
    continue if they disagree.
    """
    global _module
    if _module is not None:
        return _module
    with _lock:
        from torchfits import _core as core

        verify_core_link(core)
        _module = core
        return _module


def verify_core_link(core: _CoreModule) -> None:
    """Raise unless the loaded ``libtorchfits_core`` matches the module beside it.

    ``_core.so`` embeds the build id CMake stamped on the core when the *module*
    was compiled. ``core_library_build_id()`` is read out of the shared object
    the process actually loaded. A stale library left next to a fresh module
    passes every compile-time check and only misbehaves once a struct layout
    disagrees -- so compare the two before making a call.

    ``_C`` embeds the same id (``_C.__core_build_id__``);
    :func:`torchfits._ensure_runtime_init` checks that side when the data
    extension is first loaded. This function must not import ``_C``: the
    metadata path never loads it.
    """
    module_id = getattr(core, "__build_id__", None)
    library_id = core.core_library_build_id()
    if not module_id or not library_id:
        raise ImportError(
            "torchfits is missing its native core build id "
            f"(_core={module_id!r}, libtorchfits_core={library_id!r}); rebuild the "
            "extension (pip install -e . --no-build-isolation) rather than mixing "
            "artifacts from different builds."
        )
    if module_id != library_id:
        raise ImportError(
            "torchfits._core and the libtorchfits_core it loaded are from "
            f"different builds:\n  _core: {module_id}\n  library: {library_id}\n"
            "Reinstall the package (pip install -e . --no-build-isolation) so every "
            "native artifact comes from the same build."
        )


def _guarded(path: str) -> str:
    """The local file of *path*, checked like every path that is read."""
    return guard_fits_path(path)


def check_open_name(path: str) -> None:
    """Raise ``ValueError`` unless *path* is a file name, alone or followed by
    an extension and the section of an image."""
    _core().check_open_name(path)


def read_header_dict(path: str, hdu: int) -> list[tuple[str, str, str]]:
    """Full card list for ``hdu`` (0-based), duplicates preserved."""
    return _core().read_header_dict(_guarded(path), hdu)


def read_header_string(path: str, hdu: int) -> str:
    """Bulk header text for ``hdu`` (0-based), for the Python fast parser."""
    path = _guarded(path)
    # A .gz file would be fully decompressed by CFITSIO on every call.
    text = gz_index.header_string(path, hdu)
    if text is not None:
        return text
    return _core().read_header_string(path, hdu)


def read_header_and_version(path: str, hdu: int | str) -> tuple[str, Any]:
    """Header text of an HDU, by its number (0-based) or its name.

    And the ``path_version`` of the file that it was read from, which is not
    always the one that has the name before or after the call.
    """
    path = _guarded(path)
    before = path_version(path)
    text = gz_index.header_string(path, hdu)
    if text is not None:
        return text, before
    text, version = _core().read_header_and_version(path, hdu)
    return text, before if version is None else version


def read_num_hdus(path: str) -> int:
    """HDU count, with the truncation check that catches a corrupt header tail."""
    path = _guarded(path)
    count = gz_index.num_hdus(path)
    if count is not None:
        return count
    return int(_core().read_num_hdus(path))


def read_hdu_type(path: str, hdu: int) -> str:
    """``IMAGE`` / ``ASCII_TABLE`` / ``BINARY_TABLE`` / ``UNKNOWN`` for ``hdu``."""
    path = _guarded(path)
    kind = gz_index.hdu_type(path, hdu)
    if kind is not None:
        return kind
    return str(_core().read_hdu_type(path, hdu))


def read_nrows(path: str, hdu: int) -> int:
    """Table row count via ``fits_get_num_rows`` (no full header dump)."""
    return int(_core().read_nrows(_guarded(path), hdu))


def read_colnames(path: str, hdu: int) -> list[str]:
    """Column names from ``TTYPEn`` (no full header dump)."""
    return list(_core().read_colnames(_guarded(path), hdu))


def read_table_info(path: str, hdu: int) -> dict[str, Any]:
    """``{"nrows", "colnames", "tforms"}`` for a table HDU."""
    return dict(_core().read_table_info(_guarded(path), hdu))


def read_keys(
    path: str, hdu: int, keys: list[str], missing_ok: bool = False
) -> dict[str, Any]:
    """Named header keywords, typed the way :func:`torchfits.read_header` types them.

    With ``missing_ok`` absent keywords are left out instead of raising.
    """
    return dict(_core().read_keys(_guarded(path), hdu, list(keys), missing_ok))


def read_shape(path: str, hdu: int) -> tuple[int, tuple[int, ...]]:
    """``(bitpix, shape)`` for an image HDU, shape in torch (row-major) order."""
    bitpix, dims = _core().read_shape(_guarded(path), hdu)
    return int(bitpix), tuple(int(d) for d in dims)


def read_hdu_listing(path: str) -> list[tuple[str, str]]:
    """``(hdu_type, header_string)`` for every HDU of the file.

    One open handle walks the file once. Calling :func:`read_hdu_type` and
    :func:`read_header_string` per HDU opens the file each time, and CFITSIO
    re-scans every preceding header to reach HDU ``i``: quadratic in the HDU
    count (a 2,000-extension file took ~10 s to list).

    The handle's own count has the last word. :func:`read_num_hdus` may answer
    from the per-path metadata without opening the file, so for a file
    replaced out of band within the validation interval it gave the old count:
    the listing then failed ("Could not move to HDU") or left out the new
    file's last HDUs. It is still where the walk starts: asked once the walk
    has reached the last HDU, the handle knows its count without walking the
    file again (asked first, it walked every header twice).
    """
    path = _guarded(path)
    count = gz_index.num_hdus(path)
    if count is not None:
        # The gzip index already answers each HDU without decompressing.
        return [
            (read_hdu_type(path, i), read_header_string(path, i)) for i in range(count)
        ]
    expected = int(_core().read_num_hdus(path))
    with _core().Metadata(path) as meta:
        listing: list[tuple[str, str]] = []
        try:
            for i in range(expected):
                listing.append((str(meta.hdu_type(i)), str(meta.header_text(i))))
        except RuntimeError:
            if len(listing) < int(meta.num_hdus()):
                raise
            return listing  # the file has fewer HDUs than the cached count
        for i in range(expected, int(meta.num_hdus())):
            listing.append((str(meta.hdu_type(i)), str(meta.header_text(i))))
        return listing
