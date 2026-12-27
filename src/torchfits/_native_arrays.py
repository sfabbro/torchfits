"""Torch-free pixel plumbing: numpy results and tensor/array duck typing.

Reading a FITS image and writing it somewhere else (``torchfits compress``,
``cutout``, ``diff``, a ``write`` of an HDU list opened from a file) only moves
bytes. Those paths take the decoded pixels as numpy arrays and never import
PyTorch, whose import costs about a second. Nothing here imports torch: a value
can only be a ``torch.Tensor`` once something else has imported torch, so the
checks below look in ``sys.modules`` instead.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
from collections.abc import Iterator
from typing import Any, Literal

from ._numpy import has_numpy


@contextlib.contextmanager
def _export(library: Literal["numpy"] | None) -> Iterator[None]:
    from bolide import _native

    previous = _native.set_library(library)
    try:
        yield
    finally:
        _native.set_library(previous)


def numpy_export() -> contextlib.AbstractContextManager[None]:
    """Native reads on this thread return numpy arrays instead of tensors.

    Same decoded buffer, same dtype and shape, no copy: only the Python
    wrapper differs. Scoped to the calling thread and restored on exit.
    Without NumPy they stay tensors, which every caller takes as well.
    """
    return _export("numpy") if has_numpy() else contextlib.nullcontext()


def plain_export() -> contextlib.AbstractContextManager[None]:
    """Native reads on this thread return arrays of bolide, which have a
    ``shape`` and a ``dtype`` that is a string, and no methods.

    They are for the other functions of bolide, and for ``numpy.asarray`` and
    ``torch.from_dlpack``. Nobody has to import one of these libraries first.
    """
    return _export(None)


def is_tensor(value: Any) -> bool:
    """``isinstance(value, torch.Tensor)`` without importing torch."""
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(value, torch.Tensor)


def dtype_name(value: Any) -> str:
    """Element type of a tensor or numpy array: ``"int16"``, ``"float32"``...

    Torch and numpy spell the shared dtypes the same way (``bool``,
    ``uint16``, ``complex64``, ...), so one table serves both.
    """
    dtype = value.dtype
    name = getattr(dtype, "name", None)  # numpy: native name, any byte order
    if isinstance(name, str):
        return name
    return str(dtype).removeprefix("torch.")


def is_floating(value: Any) -> bool:
    """Floating-point (not complex) pixels, for a tensor or numpy array."""
    if is_tensor(value):
        return bool(value.is_floating_point())
    return bool(value.dtype.kind == "f")


def numel(value: Any) -> int:
    """Element count of a tensor or numpy array."""
    if is_tensor(value):
        return int(value.numel())
    return int(value.size)


class LazyModule:
    """Module stand-in that imports on first attribute access.

    Unlike ``importlib.util.LazyLoader`` it registers nothing in
    ``sys.modules``, so ``"torch" in sys.modules`` stays an honest answer to
    "has torch been imported?".
    """

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attr: str) -> Any:
        # import_module looks for the module as well, but takes 5 times as long.
        module = sys.modules.get(self._name) or importlib.import_module(self._name)
        return getattr(module, attr)
