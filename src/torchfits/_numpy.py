"""NumPy where it is installed, and the little of it that torchfits needs where it is not.

torchfits takes and gives NumPy arrays, but it does not need NumPy: tensors, lists and Arrow
data go to a file and come back without it. Modules import ``np`` from here instead of NumPy
itself. That imports NumPy when something of it is first used, and :mod:`torchfits._arrays`
if there is no NumPy.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__all__ = [
    "array_memory",
    "array_tensor",
    "arrow_array",
    "arrow_dtype",
    "has_numpy",
    "list_array",
    "np",
    "tensor_array",
    "tensor_memory",
    "to_arrow",
]


class _Numpy:
    module: Any = None

    def load(self) -> Any:
        try:
            self.module = importlib.import_module("numpy")
        except ModuleNotFoundError as error:
            if error.name != "numpy":
                raise
            self.module = importlib.import_module("torchfits._arrays")
        return self.module

    def __getattr__(self, name: str) -> Any:
        value = getattr(self.module or self.load(), name)
        setattr(self, name, value)  # found without this function the next time
        return value


_numpy = _Numpy()

if TYPE_CHECKING:
    import numpy as np
else:
    np = _numpy


def has_numpy() -> bool:
    return bool((_numpy.module or _numpy.load()).__name__ == "numpy")


def tensor_array(tensor: Any) -> "np.ndarray":
    """The elements of a tensor as an array, not copied if they are on the CPU."""
    if has_numpy():
        # NumPy knows nothing of the flags that keep signs, as in x.conj().imag.
        tensor = tensor.detach().cpu().resolve_conj().resolve_neg()
        return tensor.numpy()  # type: ignore[no-any-return]
    return np.asarray(tensor)


def array_tensor(array: Any) -> Any:
    """An array of numbers as a tensor, not copied."""
    if has_numpy():
        import torch

        if getattr(getattr(array, "dtype", None), "char", "") == "Q":
            array = array.view("uint64")  # PyTorch knows only one of NumPy's two
        return torch.as_tensor(array)
    return array.tensor()


def list_array(values: Any) -> Any:
    """The numbers of a list as an array: float64, int64 or bool. None if it has
    anything but Python's own floats, integers of 64 bits or truth values, or more
    than one kind of them. NumPy takes three times as long, and says less."""
    from torchfits import _native

    if type(values) is not list:
        return None
    if has_numpy():
        return _native.numbers_of_list(values, "numpy")
    tensor = _native.numbers_of_list(values, "torch")
    return None if tensor is None else np.asarray(tensor)


def in_one_piece(column: Any) -> Any:
    """A column of Arrow as one array, or as it is if that would be too long. To combine
    the chunks of a column that has only one copies it."""
    if not hasattr(column, "combine_chunks"):
        return column
    return column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()


def arrow_array(column: Any) -> Any:
    """``column.to_numpy(zero_copy_only=False)`` of an Arrow column, which needs NumPy."""
    if has_numpy():
        return column.to_numpy(zero_copy_only=False)
    import pyarrow as pa
    from torch.utils.dlpack import from_dlpack

    column = in_one_piece(column)
    of, nulls = column.type, column.null_count
    if pa.types.is_boolean(of) and not nulls:
        return np.asarray(from_dlpack(column.cast(pa.uint8())) != 0)
    if pa.types.is_integer(of) or pa.types.is_floating(of):
        if nulls and pa.types.is_integer(of):
            column = column.cast(pa.float64(), safe=False)
        if nulls:
            column = column.fill_null(float("nan"))
        return np.asarray(from_dlpack(column))
    if pa.types.is_list(of) or pa.types.is_large_list(of):
        cells = [arrow_array(cell.values) if cell.is_valid else None for cell in column]
        return np.asarray(cells, dtype=object)
    return np.asarray(column.to_pylist(), dtype=object)


def to_arrow(array: Any, mask: Any, type: Any = None) -> Any:
    """``pyarrow.array`` of an array of one dimension: null where ``mask`` is True."""
    import pyarrow as pa

    if has_numpy():
        return pa.array(array, type=type, mask=mask)
    import pyarrow.compute as pc

    values = pa.array(array)
    values = pc.if_else(pa.array(mask), pa.scalar(None, values.type), values)
    return values if type is None else values.cast(type)


def tensor_memory(tensor: Any) -> memoryview:
    """The bytes of a contiguous tensor on the CPU, which can be written to."""
    import ctypes

    size = tensor.numel() * tensor.element_size()
    if not size:
        return memoryview(bytearray())  # at a real address, without which Arrow aborts
    memory = (ctypes.c_ubyte * size).from_address(tensor.data_ptr())
    memory.tensor = tensor  # must live as long
    return memoryview(memory).cast("B")


def array_memory(array: Any) -> memoryview:
    """The bytes of an array of numbers."""
    if not has_numpy():
        return tensor_memory(array.tensor().contiguous())
    return memoryview(np.ascontiguousarray(array)).cast("B")


# Where Arrow and NumPy call a type of number differently.
_ARROW_NAMES = {"halffloat": "float16", "float": "float32", "double": "float64"}


def arrow_dtype(of: Any) -> Any:
    """The NumPy type of an Arrow type of numbers or booleans, ``object`` for another one."""
    if has_numpy():
        return np.dtype(of.to_pandas_dtype())
    try:
        return np.dtype(_ARROW_NAMES.get(str(of), str(of)))
    except TypeError:
        return np.dtype(object)
