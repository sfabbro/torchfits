"""The part of NumPy that the writers need, for when NumPy is not installed.

What a column of numbers, texts or nulls becomes in a FITS file is decided once, by code that is
written for NumPy arrays. Where NumPy is missing that code gets the arrays of this module instead
(:mod:`torchfits._numpy`): numbers lie in a tensor, texts and other objects in a list. An array of
this module never reaches a caller of torchfits. ``tests/test_arrays.py`` holds each function
against NumPy's.
"""

from __future__ import annotations

import builtins
import contextlib
import math
import operator
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from types import SimpleNamespace
from typing import Any, NoReturn

import torch

from ._numpy import tensor_memory
from ._tensor_buffer import tensor_to_arrow_array


nan = math.nan
inf = math.inf


# -- types of elements ---------------------------------------------------------


class generic:
    """The scalars of NumPy, of which there are none here: calling one of these types gives a
    number of Python."""

    kind = ""
    itemsize = 0
    tensor: Any = None

    def __new__(cls, value: Any = 0) -> Any:
        return array(value, dtype=cls).item()


class number(generic): ...


class integer(number): ...


class signedinteger(integer): ...


class unsignedinteger(integer): ...


class inexact(number): ...


class floating(inexact): ...


class complexfloating(inexact): ...


class flexible(generic): ...


class str_(flexible):
    kind = "U"


class bytes_(flexible):
    kind = "S"


class void(flexible):
    kind = "V"


class object_(generic):
    kind = "O"
    itemsize = 8


class datetime64(generic):
    kind = "M"


class timedelta64(signedinteger):
    kind = "m"


class memmap:
    """No array of this module is one."""


def _scalar(name: str, base: type, kind: str, itemsize: int) -> Any:
    tensor = getattr(torch, name.rstrip("_"))
    return type(name, (base,), {"kind": kind, "itemsize": itemsize, "tensor": tensor})


bool_ = _scalar("bool_", generic, "b", 1)
int8 = _scalar("int8", signedinteger, "i", 1)
int16 = _scalar("int16", signedinteger, "i", 2)
int32 = _scalar("int32", signedinteger, "i", 4)
int64 = _scalar("int64", signedinteger, "i", 8)
uint8 = _scalar("uint8", unsignedinteger, "u", 1)
uint16 = _scalar("uint16", unsignedinteger, "u", 2)
uint32 = _scalar("uint32", unsignedinteger, "u", 4)
uint64 = _scalar("uint64", unsignedinteger, "u", 8)
float16 = _scalar("float16", floating, "f", 2)
float32 = _scalar("float32", floating, "f", 4)
float64 = _scalar("float64", floating, "f", 8)
complex64 = _scalar("complex64", complexfloating, "c", 8)
complex128 = _scalar("complex128", complexfloating, "c", 16)

_INTEGERS = (int8, int16, int32, int64, uint8, uint16, uint32, uint64)
_NUMBERS = (bool_, *_INTEGERS, float16, float32, float64, complex64, complex128)
_OF_TENSOR = {kind.tensor: kind for kind in _NUMBERS}
_BY_NAME = {kind.__name__.rstrip("_"): kind for kind in _NUMBERS}
_BY_NAME |= {f"{kind.kind}{kind.itemsize}": kind for kind in _NUMBERS}
_BY_NAME |= {"object": object_, "O": object_, "?": bool_, "str": str_, "bytes": bytes_}
_FOREIGN = ">" if sys.byteorder == "little" else "<"
_OF_PYTHON = {
    bool: bool_,
    int: int64,
    float: float64,
    complex: complex128,
    str: str_,
    bytes: bytes_,
    object: object_,
}


class dtype:
    """The type of the elements of an array."""

    __slots__ = ("type", "itemsize", "isnative")
    type: Any
    itemsize: int
    isnative: bool  # False: the elements have their bytes the other way round

    def __init__(self, of: Any, width: int | None = None) -> None:
        self.isnative = True
        if isinstance(of, dtype):
            self.isnative = of.isnative
            of, width = of.type, of.itemsize
        elif isinstance(of, torch.dtype):
            of = _OF_TENSOR.get(of, of)
        elif isinstance(of, str):
            text = re.fullmatch(r"[<>=|]?([US])(\d+)", of)
            if text:
                of = str_ if text[1] == "U" else bytes_
                width = int(text[2]) * (4 if text[1] == "U" else 1)
            else:
                self.isnative = not of.startswith(_FOREIGN)
                of = _BY_NAME.get(of.lstrip("<>=|"), of)
        else:
            of = _OF_PYTHON.get(of, of)
        if not (isinstance(of, type) and issubclass(of, generic) and of.kind):
            raise TypeError(f"Cannot interpret {of!r} as a data type")
        self.type = of
        self.itemsize = of.itemsize if width is None else width
        self.isnative |= self.itemsize == 1

    @property
    def kind(self) -> str:
        return str(self.type.kind)

    @property
    def name(self) -> str:
        if self.kind in "US":
            return f"{'str' if self.kind == 'U' else 'bytes'}{8 * self.itemsize}"
        return str(self.type.__name__.rstrip("_"))

    @property
    def tensor(self) -> torch.dtype:
        if self.type.tensor is None:
            raise TypeError(f"no tensor holds {self}")
        return self.type.tensor  # type: ignore[no-any-return]

    def newbyteorder(self, order: str) -> "dtype":
        out = dtype(self)
        out.isnative = order != _FOREIGN or self.itemsize == 1
        return out

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, dtype):
            try:
                other = dtype(other)
            except TypeError:
                return False
        return (self.type, self.itemsize, self.isnative) == (
            other.type,
            other.itemsize,
            other.isnative,
        )

    def __hash__(self) -> int:
        return hash((self.type, self.itemsize, self.isnative))

    def __str__(self) -> str:
        if self.kind == "U":
            return f"<U{self.itemsize // 4}"
        return f"|S{self.itemsize}" if self.kind == "S" else self.name

    def __repr__(self) -> str:
        return f"dtype('{self}')"


def _swapped(values: torch.Tensor) -> torch.Tensor:
    """The same tensor with the bytes of each element the other way round."""
    numbers = values.contiguous().reshape(-1)
    size = values.element_size() // (2 if values.is_complex() else 1)
    rows = numbers.view(torch.uint8).reshape(-1, size).flip(1)
    return rows.reshape(-1).view(values.dtype).reshape(values.shape)


def _signed(values: torch.Tensor) -> torch.Tensor:
    """The same memory, with unsigned integers read as signed ones: sums, products and bits of the
    two are alike, and PyTorch has them for signed ones only."""
    name = str(values.dtype).removeprefix("torch.")
    if name in ("uint16", "uint32", "uint64"):
        return values.view(getattr(torch, name[1:]))
    return values


def _wide(values: torch.Tensor) -> torch.Tensor:
    """Unsigned integers as int64 in the same order: PyTorch counts and compares few unsigned types.
    The zero of uint64 becomes the least int64."""
    if values.dtype == torch.uint64:
        return values.view(torch.int64) ^ torch.iinfo(torch.int64).min
    if values.dtype in (torch.uint16, torch.uint32):
        return values.to(torch.int64)
    return values


# -- arrays --------------------------------------------------------------------


class ndarray:
    """An array: ``values`` is a tensor on the CPU, or a list of texts or other objects."""

    __slots__ = ("values", "dtype", "shape")
    values: Any
    dtype: Any
    shape: tuple[int, ...]

    def __init__(self, values: Any, dtype: Any = None, shape: Any = None) -> None:
        self.values = values
        self.dtype = _dtype(values.dtype if dtype is None else dtype)
        if not isinstance(values, list):
            shape = values.shape
        self.shape = (len(values),) if shape is None else tuple(shape)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    @property
    def itemsize(self) -> int:
        return int(self.dtype.itemsize)

    @property
    def nbytes(self) -> int:
        return self.size * self.itemsize

    @property
    def strides(self) -> tuple[int, ...]:
        if isinstance(self.values, list):
            return ()
        return tuple(n * self.dtype.itemsize for n in self.values.stride())

    @property
    def flags(self) -> Any:
        return SimpleNamespace(
            writeable=True,
            c_contiguous=isinstance(self.values, list) or self.values.is_contiguous(),
        )

    @property
    def real(self) -> "ndarray":
        return ndarray(self.tensor().real) if self.dtype.kind == "c" else self

    @property
    def imag(self) -> "ndarray":
        if self.dtype.kind == "c":
            return ndarray(self.tensor().imag)
        return ndarray(torch.zeros_like(self.tensor()))

    @property
    def T(self) -> "ndarray":
        return ndarray(self.tensor().mT) if self.ndim == 2 else self

    def tensor(self) -> torch.Tensor:
        if isinstance(self.values, list):
            raise TypeError(f"no tensor holds {self.dtype}")
        return self.values  # type: ignore[no-any-return]

    def __dlpack__(self, **options: Any) -> Any:
        return self.tensor().contiguous().__dlpack__(**options)

    def __arrow_array__(self, type: Any = None) -> Any:
        import pyarrow as pa

        if self.dtype.kind in "iuf" and self.ndim == 1:
            out = tensor_to_arrow_array(self.tensor(), pa)
            return out if type is None else out.cast(type)
        return pa.array(self.tolist(), type=type)

    def __dlpack_device__(self) -> Any:
        return self.tensor().__dlpack_device__()

    def __len__(self) -> int:
        if not self.ndim:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def __bool__(self) -> bool:
        if self.size != 1:
            raise ValueError("The truth value of an array of several is ambiguous")
        return bool(self.item())

    def __int__(self) -> int:
        return int(self.item())

    def __float__(self) -> float:
        return float(self.item())

    def __iter__(self) -> Iterator[Any]:
        if self.ndim == 1:
            yield from self.tolist()
        else:
            for row in range(len(self)):
                yield self[row]

    def _of(self, values: Any, shape: Any = None) -> Any:
        return ndarray(values, self.dtype, shape)

    def _one(self, values: Any) -> Any:
        """An element is a number of Python."""
        return values.item() if values.dim() == 0 else self._of(values)

    def __getitem__(self, at: Any) -> Any:
        if isinstance(self.values, list):
            if self.ndim > 1:
                if not isinstance(at, int):
                    raise TypeError(
                        f"an array of {self.dtype} is taken row by row here"
                    )
                size = math.prod(self.shape[1:])
                at %= len(self)
                row = self.values[at * size : (at + 1) * size]
                return self._of(row, self.shape[1:])
            if isinstance(at, int):
                return self.values[at]
            if isinstance(at, slice):
                return self._of(self.values[at])
            at = asarray(at)
            if at.dtype.kind == "b":
                kept = zip(self.values, at.tolist())
                return self._of([x for x, keep in kept if keep])
            return self._of([self.values[i] for i in at.tolist()])
        at = _index(at)
        if isinstance(at, slice) and (at.step or 1) < 0:
            at = list(range(*at.indices(len(self))))  # a tensor has no steps backwards
        return self._one(self.values[at])

    def __setitem__(self, at: Any, value: Any) -> None:
        if isinstance(self.values, list):
            if isinstance(at, int):
                self.values[at] = value
                return
            at = asarray(at)
            if at.dtype.kind == "b":
                at = flatnonzero(at)
            several = isinstance(value, (list, ndarray))
            for n, i in enumerate(at.tolist()):
                self.values[i] = value[n] if several else value
            return
        if isinstance(value, ndarray):
            value = value.values
        elif isinstance(value, (list, tuple)):
            value = asarray(value).values
        if isinstance(value, torch.Tensor):
            value = _signed(value.to(self.values.dtype))
        elif self.dtype.kind == "u" and self.itemsize > 1:
            top = 1 << (8 * self.itemsize)
            value = value - top if value >= top // 2 else value
        _signed(self.values)[_index(at)] = value

    def item(self) -> Any:
        (value,) = self.ravel().tolist()
        return value

    def tolist(self) -> Any:
        if not isinstance(self.values, list):
            return self.values.tolist()
        if self.ndim == 1:
            return list(self.values)
        return [row.tolist() for row in self] if self.ndim else self.values[0]

    def tobytes(self) -> bytes:
        return bytes(tensor_memory(self.tensor().contiguous()))

    def copy(self) -> Any:
        if isinstance(self.values, list):
            return self._of(list(self.values), self.shape)
        return self._of(self.values.clone())

    def reshape(self, *shape: Any) -> Any:
        if len(shape) == 1 and not isinstance(shape[0], int):
            shape = tuple(shape[0])
        if isinstance(self.values, list):
            if -1 in shape:
                rest = -math.prod(shape)
                shape = tuple(self.size // rest if n == -1 else n for n in shape)
            if math.prod(shape) != self.size:
                raise ValueError(f"cannot reshape {self.shape} into {shape}")
            return self._of(self.values, shape)
        return self._of(self.values.reshape(shape))

    def ravel(self) -> Any:
        return self.reshape(-1)

    def view(self, kind: Any) -> Any:
        if isinstance(kind, type) and issubclass(kind, ndarray):
            return kind(self.values, self.dtype, self.shape)
        kind = dtype(kind)
        if kind.kind in "US":
            # The memory is cut anew, and the zeros at the end of a text are none of it.
            if isinstance(self.values, list):
                size = kind.itemsize // (4 if kind.kind == "U" else 1)
                old = self.itemsize // (4 if kind.kind == "U" else 1)
                zero: Any = "\0" if kind.kind == "U" else b"\0"
                data = zero[:0].join(text.ljust(old, zero) for text in self.values)
            else:
                size, zero, data = kind.itemsize, b"\0", self.tobytes()
            texts = [data[i : i + size] for i in range(0, len(data), size)]
            before = self.shape[:-1]
            rows = len(texts) // builtins.max(1, math.prod(before))
            return ndarray([x.rstrip(zero) for x in texts], kind, (*before, rows))
        return ndarray(self.tensor().contiguous().view(kind.tensor), kind)

    def astype(self, kind: Any, order: str = "K", copy: bool = True) -> Any:
        kind = dtype(kind)
        if kind == self.dtype:
            return self.copy() if copy else self
        if isinstance(self.values, list) or kind.kind in "OUS":
            return array(self.ravel().tolist(), dtype=kind).reshape(self.shape)
        if not self.dtype.isnative:
            native = ndarray(_swapped(self.values), self.dtype.newbyteorder("="))
            return native.astype(kind, copy=False)
        if not kind.isnative:
            native = self.astype(kind.newbyteorder("="), copy=False)
            return ndarray(_swapped(native.values), kind)
        values = self.values
        if self.dtype.kind == "c" and kind.kind != "c":
            values = values.real
        if self.dtype.type is uint64 and kind.kind in "fc":
            # PyTorch reads the upper half of uint64 as negative numbers.
            values = values.view(torch.int64)
            high = values < 0
            values = values.to(torch.float64) + high.to(torch.float64) * 2.0**64
        return ndarray(values.to(kind.tensor), kind)

    # -- one number, or one for each row ---------------------------------------

    def min(self) -> Any:
        return self._end(torch.min)

    def max(self, axis: Any = None, initial: Any = None) -> Any:
        if initial is not None and not self.size:
            return initial
        if axis is not None:
            return ndarray(self.tensor().amax(dim=axis))
        return self._end(torch.max)

    def _end(self, end: Any) -> Any:
        if not self.size:
            raise ValueError("zero-size array has no smallest and no largest value")
        value = end(_wide(self.tensor())).item()
        return value + 2**63 if self.dtype.type is uint64 else value

    def partition(self, _at: Any) -> None:
        self.values = torch.sort(self.tensor()).values

    def sum(self, axis: Any = None, dtype: Any = None) -> Any:
        if dtype is not None:
            return self.astype(dtype, copy=False).sum(axis)
        if self.dtype.type is uint64:
            out = torch.sum(_signed(self.tensor()), dim=axis).view(torch.uint64)
        else:
            out = torch.sum(_wide(self.tensor()), dim=axis)
        return ndarray(out) if out.dim() else out.item()

    def any(self, axis: Any = None) -> Any:
        found = self.tensor() != 0
        return bool(found.any()) if axis is None else ndarray(found.any(dim=axis))

    def all(self, axis: Any = None) -> Any:
        found = self.tensor() != 0
        return bool(found.all()) if axis is None else ndarray(found.all(dim=axis))

    # -- element by element ----------------------------------------------------

    def _compared(self, other: Any, compare: Callable[[Any, Any], Any]) -> Any:
        if isinstance(self.values, list) or (
            isinstance(other, ndarray) and isinstance(other.values, list)
        ):
            if isinstance(other, (ndarray, list)):
                pairs: Iterable[Any] = zip(self.tolist(), list(other))
            else:
                pairs = ((x, other) for x in self.tolist())
            return array([bool(compare(x, y)) for x, y in pairs], bool_)
        a = self.values
        if isinstance(other, int) and not isinstance(other, bool):
            # A number that the type does not hold is larger or smaller than all of them.
            if self.dtype.kind in "iu":
                info = iinfo(self.dtype)
                if not info.min <= other <= info.max:
                    return full(self.shape, compare(0, other), bool_)
            if self.dtype.type is uint64:
                other -= 2**63
            return ndarray(compare(_wide(a), other))
        if isinstance(other, float):
            return ndarray(compare(self.astype(float64).values, other))
        if isinstance(other, (bool, complex)):
            return ndarray(compare(a, other))
        other = asarray(other)
        if (self.dtype.type is uint64) != (other.dtype.type is uint64):
            a, b = self.astype(float64).values, other.astype(float64).values
        else:
            a, b = _wide(a), _wide(other.values)
        return ndarray(compare(a, b))

    def __eq__(self, other: object) -> Any:
        return self._compared(other, operator.eq)

    def __ne__(self, other: object) -> Any:
        return self._compared(other, operator.ne)

    def __lt__(self, other: Any) -> Any:
        return self._compared(other, operator.lt)

    def __le__(self, other: Any) -> Any:
        return self._compared(other, operator.le)

    def __gt__(self, other: Any) -> Any:
        return self._compared(other, operator.gt)

    def __ge__(self, other: Any) -> Any:
        return self._compared(other, operator.ge)

    __hash__ = None  # type: ignore[assignment]

    def _computed(self, other: Any, compute: Callable[[Any, Any], Any]) -> Any:
        if isinstance(other, float) and self.dtype.kind in "biu":
            return self.astype(float64)._computed(other, compute)
        kind = self.dtype
        if not isinstance(other, (bool, int, float, complex)):
            other = asarray(other)
            kind = result_type(kind, other.dtype)
            other = _signed(other.astype(kind, copy=False).tensor())
        elif kind.type is uint64 and isinstance(other, int) and other >= 2**63:
            other -= 2**64
        a = _signed(self.astype(kind, copy=False).tensor())
        out = compute(a, other)
        return ndarray(out.view(kind.tensor) if kind.kind == "u" else out)

    def __add__(self, other: Any) -> Any:
        return self._computed(other, operator.add)

    def __sub__(self, other: Any) -> Any:
        return self._computed(other, operator.sub)

    def __mul__(self, other: Any) -> Any:
        return self._computed(other, operator.mul)

    def __rsub__(self, other: Any) -> Any:
        return -self + other

    def __truediv__(self, other: Any) -> Any:
        if self.dtype.kind in "biu":
            return self.astype(float64) / other
        return self._computed(other, operator.truediv)

    def __floordiv__(self, other: Any) -> Any:
        return self._computed(other, operator.floordiv)

    def __and__(self, other: Any) -> Any:
        return self._computed(other, operator.and_)

    def __or__(self, other: Any) -> Any:
        return self._computed(other, operator.or_)

    def __xor__(self, other: Any) -> Any:
        return self._computed(other, operator.xor)

    def __lshift__(self, other: Any) -> Any:
        return self._computed(other, operator.lshift)

    def __rshift__(self, other: Any) -> Any:
        return self._computed(other, operator.rshift)

    def __invert__(self) -> Any:
        return ndarray(~self.tensor())

    def __neg__(self) -> Any:
        return ndarray(-self.tensor())

    def __abs__(self) -> Any:
        return ndarray(self.tensor().abs())

    __radd__ = __add__
    __rmul__ = __mul__
    __rand__ = __and__
    __ror__ = __or__

    def __repr__(self) -> str:
        return f"array({self.tolist()}, dtype={self.dtype})"


_dtype = dtype  # the attribute of the same name hides it in the class


def _index(at: Any) -> Any:
    if isinstance(at, tuple):
        return tuple(_index(i) for i in at)
    if isinstance(at, ndarray):
        return at.values if at.dtype.kind == "b" else at.values.to(torch.int64)
    return at


# -- making arrays -------------------------------------------------------------


def _leaves(value: Any, out: list[Any]) -> tuple[int, ...]:
    """Append the elements of nested lists to ``out``; returns the shape."""
    if isinstance(value, (ndarray, torch.Tensor)):
        value = value.tolist()
    if not isinstance(value, (list, tuple, range)):
        out.append(value)
        return ()
    shape: Any = None
    for item in value:
        inner = _leaves(item, out)
        if shape is not None and inner != shape:
            raise ValueError(
                "setting an array element with a sequence. The requested array has an "
                "inhomogeneous shape"
            )
        shape = inner
    return (len(value), *(shape or ()))


def _type_of(leaves: list[Any]) -> Any:
    """The type in which NumPy keeps these elements."""
    kinds = set(map(type, leaves))
    if not kinds:
        return dtype(float64)
    if kinds <= {bool, int, float, complex}:
        ints = [x for x in leaves if type(x) is int]
        low, high = builtins.min(ints, default=0), builtins.max(ints, default=0)
        if low < -(2**63) or high >= 2**64:
            return dtype(object_)
        if complex in kinds:
            return dtype(complex128)
        if float in kinds or (high >= 2**63 and builtins.min(ints) < 2**63):
            return dtype(float64)
        if int in kinds:
            return dtype(uint64 if high >= 2**63 else int64)
        return dtype(bool_)
    if kinds == {str}:
        return dtype(str_, 4 * builtins.max(1, *map(len, leaves)))
    if kinds == {bytes}:
        return dtype(bytes_, builtins.max(1, *map(len, leaves)))
    if str in kinds and kinds <= {str, bool, int, float, complex}:
        return dtype(str_, 4 * builtins.max(1, *(len(str(x)) for x in leaves)))
    return dtype(object_)


def array(value: Any, dtype: Any = None, copy: bool = True, order: Any = None) -> Any:
    kind = None if dtype is None else _dtype(dtype)
    if isinstance(value, torch.Tensor):
        value = ndarray(value.detach().cpu())
    if isinstance(value, ndarray):
        if type(value) is not ndarray:
            value = ndarray(value.values, value.dtype, value.shape)
        return value.astype(value.dtype if kind is None else kind, copy=copy)
    if kind is not None and kind.kind == "O":
        if not isinstance(value, (list, tuple)):
            return ndarray([value], kind, ())
        return ndarray(list(value), kind)
    leaves: list[Any] = []
    shape = _leaves(value, leaves)
    if kind is None:
        kind = _type_of(leaves)
    if kind.kind in "OUS":
        if kind.kind == "U":
            leaves = [x.decode() if type(x) is bytes else str(x) for x in leaves]
        elif kind.kind == "S":
            leaves = [x.encode() if type(x) is str else bytes(x) for x in leaves]
        if kind.kind != "O":
            kind = kind if kind.itemsize else _type_of(leaves)
            width = kind.itemsize // (4 if kind.kind == "U" else 1)
            leaves = [x[:width] for x in leaves]
        return ndarray(leaves, kind, shape)
    if any(not isinstance(x, (bool, int, float, complex)) for x in leaves):
        leaves = [nan if x is None and kind.kind in "fc" else x for x in leaves]
    if kind.type is uint64:
        leaves = [int(x) for x in leaves]
        if leaves and (builtins.min(leaves) < 0 or builtins.max(leaves) >= 2**64):
            raise OverflowError("Python integer out of bounds for uint64")
        signed = [x - 2**64 if x >= 2**63 else x for x in leaves]
        values = torch.tensor(signed, dtype=torch.int64).view(torch.uint64)
    else:
        if kind.kind == "i":
            leaves = [int(x) for x in leaves]
        try:
            values = torch.tensor(leaves, dtype=kind.tensor)
        except RuntimeError as error:  # a number that the type does not hold
            raise OverflowError(str(error)) from None
    return ndarray(values.reshape(shape), kind)


def asarray(value: Any, dtype: Any = None) -> Any:
    return array(value, dtype=dtype, copy=False)


def asanyarray(value: Any) -> Any:
    return value if isinstance(value, ndarray) else asarray(value)


def ascontiguousarray(value: Any, dtype: Any = None) -> Any:
    out = asarray(value, dtype)
    if isinstance(out.values, list):
        return out
    values = out.values.contiguous()
    return ndarray(values if values.dim() else values.reshape(1), out.dtype)


def require(value: Any, dtype: Any = None, requirements: Any = None) -> Any:
    return ascontiguousarray(value, dtype)


def empty(shape: Any, dtype: Any = float64) -> Any:
    return zeros(shape, dtype)


def zeros(shape: Any, dtype: Any = float64) -> Any:
    kind = _dtype(dtype)
    if kind.kind in "OUS":
        return full(shape, {"O": None, "U": "", "S": b""}[kind.kind], kind)
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    return ndarray(torch.zeros(shape, dtype=kind.tensor), kind)


def ones(shape: Any, dtype: Any = float64) -> Any:
    return full(shape, 1, dtype)


def full(shape: Any, value: Any, dtype: Any = None) -> Any:
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    kind = _type_of([value]) if dtype is None else _dtype(dtype)
    if kind.kind in "OUS":
        return ndarray([value] * math.prod(shape), kind, shape)
    out = zeros(shape, kind)
    out[...] = value
    return out


def arange(*limits: int, dtype: Any = int64) -> Any:
    return asarray(torch.arange(*limits), dtype)


def frombuffer(data: Any, dtype: Any = float64) -> Any:
    kind = _dtype(dtype)
    if not len(data):
        return zeros(0, kind)
    # A tensor is never read-only, so that bytes are copied.
    return ndarray(torch.frombuffer(bytearray(data), dtype=kind.tensor), kind)


# -- questions about types -----------------------------------------------------


class iinfo:
    def __init__(self, of: Any) -> None:
        self.dtype = of.dtype if isinstance(of, ndarray) else dtype(of)
        if self.dtype.kind not in "iu":
            raise ValueError(f"Invalid integer data type {self.dtype.kind!r}.")
        self.bits = 8 * self.dtype.itemsize
        signed = self.dtype.kind == "i"
        self.max = 2 ** (self.bits - signed) - 1
        self.min = -self.max - 1 if signed else 0


def issubdtype(of: Any, kind: Any) -> bool:
    of = of.type if isinstance(of, dtype) else dtype(of).type
    return issubclass(of, kind if isinstance(kind, type) else dtype(kind).type)


def result_type(*of: Any) -> Any:
    """The type that holds elements of all these types."""
    kinds = [x.dtype if isinstance(x, ndarray) else dtype(x) for x in of]
    out = kinds[0]
    for kind in kinds[1:]:
        if out != kind:
            out = _promoted(out, kind)
    return out


promote_types = result_type


def _promoted(a: Any, b: Any) -> Any:
    if a.kind == "b":
        return b
    if b.kind == "b":
        return a
    if a.kind == b.kind and a.kind in "US":
        return a if a.itemsize >= b.itemsize else b
    if "O" in (a.kind, b.kind):
        return dtype(object_)
    order = "uifc"
    if a.kind not in order or b.kind not in order:
        raise TypeError(f"no type holds {a} and {b}")
    if a.kind == b.kind:
        return a if a.itemsize >= b.itemsize else b
    if order.index(a.kind) > order.index(b.kind):
        a, b = b, a
    if b.kind == "i":  # an unsigned and a signed type
        size = builtins.max(b.itemsize, 2 * a.itemsize)
        return dtype(f"i{size}") if size <= 8 else dtype(float64)
    # An integer needs a float of twice its size, and at least that of the other.
    size = builtins.min(8, 2 * a.itemsize) if a.kind in "ui" else a.itemsize
    if b.kind == "f":
        return dtype(f"f{builtins.max(size, b.itemsize)}")
    return dtype(f"c{builtins.max(2 * builtins.max(size, 4), b.itemsize)}")


def can_cast(of: Any, to: Any, casting: str = "safe") -> bool:
    of, to = dtype(of), dtype(to)
    if casting == "same_kind" and of.kind in "biufc" and to.kind in "biufc":
        order = "buifc"
        return order.index(of.kind) <= order.index(to.kind)
    try:
        return bool(result_type(of, to) == to)
    except TypeError:
        return False


# -- functions of arrays -------------------------------------------------------


def _by_element(name: str) -> Any:
    def apply(value: Any) -> Any:
        value = asarray(value)
        if value.dtype.kind in "biu":
            if name in ("isnan", "isinf"):
                return zeros(value.shape, bool_)
            if name == "isfinite":
                return ones(value.shape, bool_)
            return value
        out = getattr(torch, name)(value.tensor())
        return ndarray(out) if out.dim() else out.item()

    apply.__name__ = name
    return apply


isnan = _by_element("isnan")
isinf = _by_element("isinf")
isfinite = _by_element("isfinite")
trunc = _by_element("trunc")
floor = _by_element("floor")
ceil = _by_element("ceil")
rint = _by_element("round")


def abs(value: Any) -> Any:
    return builtins.abs(asarray(value))


def where(condition: Any, *values: Any) -> Any:
    condition = asarray(condition)
    if not values:
        return tuple(ndarray(at) for at in torch.where(condition.values))
    a, b = map(asarray, values)
    kind = result_type(a.dtype, b.dtype)
    if kind.kind in "OUS":
        if a.shape or b.shape:
            raise TypeError("where() takes single texts here")
        one, other = a.item(), b.item()
        found = [one if yes else other for yes in condition.ravel().tolist()]
        return ndarray(found, kind, condition.shape)
    chosen = torch.where(
        condition.values, a.values.to(kind.tensor), b.values.to(kind.tensor)
    )
    return ndarray(chosen, kind)


def any(value: Any, axis: Any = None) -> Any:  # noqa: A001
    if isinstance(value, Iterator):
        return builtins.any(value)
    return asarray(value).any(axis)


def all(value: Any, axis: Any = None) -> Any:  # noqa: A001
    return asarray(value).all(axis)


def ndim(value: Any) -> int:
    return int(asarray(value).ndim)


def prod(values: Any) -> int:
    return math.prod(int(n) for n in values)


def count_nonzero(value: Any) -> int:
    return int(torch.count_nonzero(asarray(value).tensor()))


def flatnonzero(value: Any) -> Any:
    return ndarray(torch.nonzero(asarray(value).tensor().reshape(-1)).reshape(-1))


def unique(value: Any) -> Any:
    value = asarray(value)
    if value.dtype.type is uint64:
        ordered = torch.unique(_wide(value.values)) ^ torch.iinfo(torch.int64).min
        return ndarray(ordered.view(torch.uint64))
    return value._of(torch.unique(_wide(value.tensor())).to(value.values.dtype))


def searchsorted(ordered: Any, value: Any, side: str = "left") -> Any:
    at = torch.searchsorted(
        _wide(ordered.tensor()),
        _wide(asarray(value, ordered.dtype).tensor()),
        right=side == "right",
    )
    return ndarray(at) if at.dim() else at.item()


def maximum(value: Any, least: Any) -> Any:
    return ndarray(torch.clamp(asarray(value).tensor(), min=least))


def _comparison(compared: Callable[[Any, Any], Any]) -> Any:
    def compare(a: Any, b: Any) -> Any:
        a = asarray(a)
        is_text = isinstance(b, (str, bytes))
        if a.dtype.kind != "O" and (a.dtype.kind in "US") != is_text:
            raise TypeError(f"{a.dtype} does not compare with {b!r}")
        return compared(a, b)

    return compare


equal = _comparison(operator.eq)
not_equal = _comparison(operator.ne)
less = _comparison(operator.lt)
less_equal = _comparison(operator.le)
greater = _comparison(operator.gt)
greater_equal = _comparison(operator.ge)


def isin(value: Any, of: Sequence[Any]) -> Any:
    value = asarray(value)
    if isinstance(value.values, list):
        found = [x in of for x in value.values]
        return ndarray(torch.tensor(found, dtype=torch.bool).reshape(value.shape))
    out = zeros(value.shape, bool_)
    for x in of:
        if not isinstance(x, (str, bytes)):
            out = out | (value == x)
    return out


def ravel(value: Any) -> Any:
    return asarray(value).ravel()


def diff(value: Any) -> Any:
    return value[1:] - value[:-1]


def repeat(value: Any, times: int) -> Any:
    return ndarray(torch.repeat_interleave(asarray(value).tensor(), times))


def concatenate(arrays: Sequence[Any], axis: int = 0) -> Any:
    arrays = [asarray(a) for a in arrays]
    kind = result_type(*(a.dtype for a in arrays))
    if kind.kind in "OUS":
        return ndarray([x for a in arrays for x in a.values], kind)
    return ndarray(torch.cat([a.values.to(kind.tensor) for a in arrays], axis), kind)


def stack(arrays: Sequence[Any]) -> Any:
    arrays = [asarray(a) for a in arrays]
    kind = result_type(*(a.dtype for a in arrays))
    return ndarray(torch.stack([a.tensor().to(kind.tensor) for a in arrays]), kind)


def broadcast_shapes(*shapes: Any) -> tuple[int, ...]:
    return tuple(torch.broadcast_shapes(*shapes))  # type: ignore[no-untyped-call]


def broadcast_to(value: Any, shape: Any) -> Any:
    return ndarray(torch.broadcast_to(asarray(value).tensor(), tuple(shape)))


def clip(value: Any, low: Any, high: Any) -> Any:
    return ndarray(torch.clamp(asarray(value).tensor(), low, high))


def dot(a: Any, b: Any) -> Any:
    return torch.dot(a.tensor(), b.tensor()).item()


def sqrt(value: float) -> float:
    return math.sqrt(value)


def array_equal(a: Any, b: Any, equal_nan: bool = False) -> bool:
    a, b = asarray(a), asarray(b)
    if a.shape != b.shape:
        return False
    equal = a == b
    if equal_nan and a.dtype.kind in "fc" and b.dtype.kind in "fc":
        equal = equal | (isnan(a) & isnan(b))
    return bool(equal.all())


def isclose(a: Any, b: Any, rtol: float, atol: float, equal_nan: bool) -> Any:
    a, b = (asarray(x).astype(float64, copy=False).values for x in (a, b))
    return ndarray(torch.isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan))


def errstate(**_kinds: str) -> Any:
    """PyTorch says nothing about an overflow."""
    return contextlib.nullcontext()


def iscomplexobj(value: Any) -> bool:
    return bool(asarray(value).dtype.kind == "c")


def frompyfunc(function: Any, _taken: int, _given: int) -> Any:
    def apply(value: Any) -> Any:
        of = [function(x) for x in value.ravel().tolist()]
        return ndarray(of, object_, value.shape)

    return apply


def _texts(value: Any, texts: list[Any], kind: Any) -> Any:
    size = builtins.max(1, *map(len, texts)) * (4 if value.dtype.kind == "U" else 1)
    return ndarray(texts, dtype(kind, builtins.max(size, value.itemsize)), value.shape)


char = SimpleNamespace(
    str_len=lambda value: array([len(x) for x in value.values], int64).reshape(
        value.shape
    ),
    ljust=lambda value, width: _texts(
        value, [x.ljust(width) for x in value.values], value.dtype.type
    ),
    rstrip=lambda value: _texts(
        value, [x.rstrip() for x in value.values], value.dtype.type
    ),
)


# -- arrays with a mask --------------------------------------------------------


class MaskedArray(ndarray):
    """An array some of whose elements are missing: those where ``mask`` is True."""

    __slots__ = ("mask",)
    mask: Any

    def __init__(self, data: Any, dtype: Any = None, mask: Any = False) -> None:
        data = asarray(data, dtype)
        super().__init__(data.values, data.dtype, data.shape)
        self.mask = (
            full(self.shape, mask, bool_)
            if isinstance(mask, bool)
            else asarray(mask, bool_).reshape(self.shape)
        )

    @property
    def data(self) -> Any:
        return ndarray(self.values, self.dtype, self.shape)

    def filled(self, value: Any) -> Any:
        out = self.data.copy()
        out[self.mask] = value
        return out

    def copy(self) -> Any:
        return type(self)(self.data.copy(), mask=self.mask.copy())

    def reshape(self, *shape: Any) -> Any:
        return type(self)(self.data.reshape(*shape), mask=self.mask.reshape(*shape))

    def ravel(self) -> Any:
        return self.reshape(-1)

    def __getitem__(self, at: Any) -> Any:
        data, mask = self.data[at], self.mask[at]
        if isinstance(mask, bool):
            return ma.masked if mask else data
        return type(self)(data, mask=mask)


def _getmaskarray(value: Any) -> Any:
    if isinstance(value, MaskedArray):
        return value.mask
    return zeros(asarray(value).shape, bool_)


ma = SimpleNamespace(
    MaskedArray=MaskedArray,
    masked=object(),
    getmaskarray=_getmaskarray,
    getdata=lambda value: value.data if isinstance(value, MaskedArray) else value,
    isMaskedArray=lambda value: isinstance(value, MaskedArray),
)


def __getattr__(name: str) -> NoReturn:
    raise ModuleNotFoundError(
        f"this needs NumPy (numpy.{name}), which is not installed: install it, or give "
        "tensors, lists or Arrow data",
        name="numpy",
    )
