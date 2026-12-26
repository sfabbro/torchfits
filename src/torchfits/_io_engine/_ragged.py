"""Columns whose rows are arrays of different lengths, as one array and the places where the rows
begin.

A list of a tensor for each row is what a caller has, and Arrow has something better. The writers ask
a column many questions: is there a null, do all cells have the same type, does a type need an
offset? Of a list they have to ask each cell, which took more than 99 percent of the time of a write.
Here they ask once.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping
from itertools import accumulate, chain
from operator import attrgetter
from typing import TYPE_CHECKING, Any

from bolide import _native

from .._native_arrays import dtype_name, is_tensor
from .._numpy import arrow_array, has_numpy, np, tensor_array

if TYPE_CHECKING:
    from typing_extensions import TypeIs

# The types of elements that a column of a FITS file can have.
_TYPES = frozenset(
    "bool uint8 int8 int16 uint16 int32 uint32 int64 uint64 float32 float64 "
    "complex64 complex128".split()
)
# What a schema can say about the values of a column, other than its format.
_CHANGES = ("dim", "tdim", "bscale", "tscal", "bzero", "tzero", "null", "tnull")


class Ragged:
    """The rows of a column, one after the other in ``values``. Row ``i`` goes from ``starts[i]`` to
    ``starts[i + 1]``. It has at least one row and no nulls.

    ``cells`` gives the same column as a list or an object array of a cell for each row, as code takes
    it that does not know this class. ``whole`` holds the values as a cell of the caller does, which
    can be a list.
    """

    def __init__(
        self, values: Any, starts: Any, cells: Callable[[], Any], whole: Any = None
    ) -> None:
        self.values = values
        self.starts = starts
        self.cells = cells
        self.whole = values if whole is None else whole

    def __len__(self) -> int:
        return len(self.starts) - 1

    @property
    def dtype(self) -> Any:
        """The NumPy type of the elements."""
        return np.dtype(dtype_name(self.values))

    @property
    def _fits_ragged(self) -> tuple[Any, Any]:
        """For the native writer."""
        return self.values, self.starts

    def varies(self) -> bool:
        """Whether there are two rows with different lengths."""
        starts = self.starts
        return bool((starts[1:] - starts[:-1] != starts[1]).any())

    def two_cells(self) -> list[Any]:
        """An empty cell, and one with the values of all rows, as the caller would write them."""
        return [self.whole[:0], self.whole]

    def with_values(self, values: Any) -> Ragged:
        """The same rows with other values."""

        def cells() -> list[Any]:
            array = tensor_array(values) if is_tensor(values) else values
            ends = self.starts.tolist()
            return [array[start:end] for start, end in zip(ends, ends[1:])]

        return Ragged(values, self.starts, cells)


def is_ragged(value: Any) -> TypeIs[Ragged]:
    return type(value) is Ragged


def expand(value: Any) -> Any:
    """*value* with a cell for each row, if it is ragged."""
    return value.cells() if is_ragged(value) else value


def _joined(value: Any) -> Ragged | None:
    """A list, a tuple or an object array with a tensor for each row, or with a NumPy array for each,
    or with a list of numbers for each, or None if it is anything else. All of them need one type of
    elements, and one axis."""
    if type(value) is list:
        found = _native.join_tensors(value, "numpy" if has_numpy() else "torch")
        if found is not None and dtype_name(found[0]) in _TYPES:
            values, starts = found
            return Ragged(
                values, starts if has_numpy() else np.asarray(starts), lambda: value
            )
    if type(value) in (list, tuple):
        rows = value
    elif type(value) is np.ndarray and value.dtype == np.object_ and value.ndim == 1:
        rows = value.tolist()
    else:
        return None
    kinds = set(map(type, rows))
    if len(kinds) != 1:
        return None
    (kind,) = kinds
    if kind is list:
        # The writers find a common type for numbers of different types, and nulls among them.
        types = set(map(type, chain.from_iterable(rows)))
        if len(types) != 1 or not types < {bool, int, float}:
            return None
        whole = list(chain.from_iterable(rows))
        values = np.asarray(whole)
        if types == {int} and values.dtype != np.int64:
            return None  # an integer is too large
        return Ragged(values, _starts(map(len, rows)), lambda: value, whole)
    if kind is np.ndarray and has_numpy():
        first = rows[0].dtype
        if rows[0].ndim != 1 or not first.isnative or first.name not in _TYPES:
            return None
        try:
            values = np.concatenate(rows, dtype=first, casting="no")
        except (TypeError, ValueError):  # they differ in their type or in their axes
            return None
        return Ragged(values, _starts(map(len, rows)), lambda: value)
    torch = sys.modules.get("torch")
    if torch is None or kind is not torch.Tensor:
        return None
    if len(set(map(attrgetter("dtype"), rows))) != 1 or set(map(kind.dim, rows)) != {1}:
        return None
    if dtype_name(rows[0]) not in _TYPES:
        return None
    try:
        with torch.no_grad():
            values = torch.cat(rows).cpu()
    except RuntimeError:  # not all of them are on one device
        return None
    if values.layout is not torch.strided:
        return None
    return Ragged(values, _starts(map(kind.numel, rows)), lambda: value)


def _starts(sizes: Iterable[int]) -> Any:
    """Where rows of these lengths begin, and where the last one ends."""
    if has_numpy():
        return np.cumsum(np.fromiter(chain((0,), sizes), np.int64))
    import torch

    return torch.tensor([0, *accumulate(sizes)])


def joined_arrow(column: Any) -> Ragged | None:
    """An Arrow array of lists of numbers or truth values, or None if it is anything else, or has
    nulls within a list. A list that is null is empty in a file."""
    import pyarrow as pa
    import pyarrow.compute as pc

    kind = column.type
    if not (pa.types.is_list(kind) or pa.types.is_large_list(kind)):
        return None
    if str(kind.value_type) not in _ARROW_TYPES:
        return None
    lists = column
    if isinstance(lists, pa.ChunkedArray):
        lists = lists.combine_chunks()
    if not isinstance(lists, pa.Array) or lists.null_count == len(lists):
        return None  # too long for one array, or without any list
    values = lists.flatten()
    if values.null_count:
        return None
    sizes = pc.fill_null(pc.list_value_length(lists), 0)
    if has_numpy():
        starts = np.zeros(len(lists) + 1, dtype=np.int64)
        np.cumsum(sizes.to_numpy(), out=starts[1:])
    else:
        starts = _starts(sizes.to_pylist())
    return Ragged(arrow_array(values), starts, lambda: arrow_array(column))


# The names that Arrow has for them.
_ARROW_TYPES = _TYPES | {"float", "double"}


def ragged(value: Any, meta: Any = None) -> Ragged | None:
    """*value* as a :class:`Ragged` column, or None if it can not be one, or if the entry *meta* of the
    schema asks for more than to write the values as they are."""
    if is_ragged(value):
        joined: Ragged | None = value
    elif type(value).__module__.startswith("pyarrow."):
        joined = joined_arrow(value)
    else:
        joined = _joined(value)
    return joined if joined is not None and _is_plain(meta, joined) else None


def join_rows(
    columns: dict[str, Any],
    schema: Mapping[str, Any] | None = None,
    *,
    can: bool = True,
) -> dict[str, Any]:
    """*columns* with a :class:`Ragged` one wherever :func:`ragged` finds one, and a cell for each row
    in all others. So does every one if the caller *can* not take a ragged one."""
    out = {}
    for name, value in columns.items():
        joined = ragged(value, (schema or {}).get(name)) if can else None
        out[name] = expand(value) if joined is None else joined
    return out


def _is_plain(meta: Any, column: Ragged) -> bool:
    from ..fits_schema import parse_tform

    if not isinstance(meta, Mapping):
        return True
    if any(meta.get(key) is not None for key in _CHANGES):
        return False
    tform = meta.get("format", meta.get("tform"))
    if tform is None:
        return True
    info = parse_tform(str(tform))
    return info.vla and VLA_DTYPES.get(info.code or "") == str(column.dtype)


# The type of the elements for each code of a format such as ``PE``.
VLA_DTYPES = {
    "L": "bool",
    "B": "uint8",
    "I": "int16",
    "J": "int32",
    "K": "int64",
    "E": "float32",
    "D": "float64",
    "C": "complex64",
    "M": "complex128",
}
