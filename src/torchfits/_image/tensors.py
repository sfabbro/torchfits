"""Results as tensors of any library, and tensors of any library to read from and to
write into.

None of these libraries has to be there. Results go out with DLPack
(https://dmlc.github.io/dlpack/latest/), which all of them have to take over tensors of
each other without a copy.
"""

from __future__ import annotations

import array
import ctypes as C
import itertools
import math
import operator
import reprlib
import struct
import sys

TYPE_CHECKING = False
if TYPE_CHECKING:
    from types import ModuleType
    from typing import Any

# bl_type. PyTorch, JAX and NumPy have the same names.
TYPES = {
    1: "uint8",
    2: "int8",
    3: "uint16",
    4: "int16",
    5: "uint32",
    6: "int32",
    7: "uint64",
    8: "int64",
    9: "float32",
    10: "float64",
}
CODES = {name: code for code, name in TYPES.items()}
# How the buffer protocol calls them.
FORMATS = dict(
    zip(
        "BbHhIiLlQqfd",
        [*list(TYPES.values())[:8], "uint64", "int64", "float32", "float64"],
        strict=True,
    )
)

# With an = before them, they have the same size everywhere, and Python 3.12 does not
# turn a float that is too large into infinity.
LETTERS = {name: f"={letter}" for letter, name in FORMATS.items()}

ALIGNED = 64  # bytes. With less, JAX makes a copy
LARGE = 4 << 20  # bytes, from which on large pages save time

if sys.platform == "win32":
    system = C.CDLL("ucrtbase")
    aligned, free = system._aligned_malloc, system._aligned_free
    aligned.argtypes, aligned.restype = [C.c_size_t, C.c_size_t], C.c_void_p

    def allocate(size: int) -> int | None:
        """The address of so many bytes of memory, or None if there is no room."""
        found: int | None = aligned(size, ALIGNED)
        return found

else:
    system = C.CDLL(None)
    aligned, free, advise = system.posix_memalign, system.free, system.madvise
    aligned.argtypes = [C.POINTER(C.c_void_p), C.c_size_t, C.c_size_t]
    advise.argtypes = [C.c_void_p, C.c_size_t, C.c_int]

    def allocate(size: int) -> int | None:
        """The address of so many bytes of memory, or None if there is no room."""
        block = C.c_void_p()
        return None if aligned(C.byref(block), ALIGNED, size) else block.value


free.argtypes, free.restype = [C.c_void_p], None

capsule_of, is_capsule, rename = (
    getattr(C.pythonapi, f"PyCapsule_{name}") for name in ("New", "IsValid", "SetName")
)
capsule_of.argtypes, capsule_of.restype = (
    [C.c_void_p, C.c_char_p, C.c_void_p],
    C.py_object,
)
is_capsule.argtypes = rename.argtypes = [C.py_object, C.c_char_p]
get_buffer, release_buffer = (
    C.pythonapi.PyObject_GetBuffer,
    C.pythonapi.PyBuffer_Release,
)
get_buffer.argtypes, release_buffer.argtypes = (
    [C.py_object, C.c_void_p, C.c_int],
    [C.c_void_p],
)
release_buffer.restype = None


def new(
    framework: ModuleType | None, dtype: str, shape: tuple[int, ...]
) -> tuple[Any, int | None]:
    """A new tensor of a framework, which is a module or None, and the address of its
    numbers.

    The numbers have to be there before `finished` makes a tensor of what this returns.
    """
    tensor: Any
    name = framework.__name__ if framework is not None else None
    if framework is not None and name == "torch":
        # The program can have chosen another device for new tensors, where no address
        # is one of the CPU.
        tensor = framework.empty(shape, dtype=getattr(framework, dtype), device="cpu")
        address, size = tensor.data_ptr(), tensor.nbytes
    elif framework is not None and name == "numpy":
        tensor = framework.empty(shape, getattr(framework, dtype))
        size = tensor.nbytes
        address = C.addressof(C.c_char.from_buffer(tensor)) if size else None
    else:
        tensor = Numbers(dtype, shape)
        address, size = tensor.address, tensor.size
    if size >= LARGE and sys.platform == "linux":
        advise(address & -4096, size, 14)  # MADV_HUGEPAGE
    return tensor, address


def finished(framework: ModuleType | None, tensor: Any) -> Any:
    if framework is None or not isinstance(tensor, Numbers):
        return tensor
    made = framework.from_dlpack(tensor)
    if getattr(made, "nbytes", tensor.size) != tensor.size:
        raise TypeError(
            f"{framework.__name__} made {type_name(made.dtype)} of {tensor.dtype}, which changes numbers. Ask for a "
            'dtype of 32 bits, or let JAX have 64: jax.config.update("jax_enable_x64", True)'
        )
    return made


class Numbers:
    """Memory for numbers in C order.

    `from_dlpack` of any library makes a tensor of it, once, and without a copy.

    dtype, shape: the type, by the name that PyTorch and NumPy have for it, and the
        sides
    address, size: where the numbers are in memory, and how many bytes they take
    """

    HEAD = 256  # bytes for a struct of DLPack, and for the shape and the strides of a tensor with up to 11 axes
    # DLTensor: data, device, its number, axes, kind, bits, lanes, shape, strides,
    # offset. In the old struct, two pointers follow it. In the new one, the version,
    # these two pointers and the flags come first.
    OLD, NEW = struct.Struct("PiiiBBHPPQPP"), struct.Struct("IIPPQPiiiBBHPPQ")
    NAMES = b"dltensor", b"dltensor_versioned"
    CPU = 1
    KINDS = {"int": 0, "uint": 1, "float": 2}
    FREE = C.cast(free, C.c_void_p).value

    _block: Any = None
    _capsule: Any = None

    def __init__(self, dtype: str, shape: tuple[int, ...]) -> None:
        self.dtype, self.shape = dtype, tuple(shape)
        kind = dtype.rstrip("0123456789")
        self._type = self.KINDS[kind], int(dtype[len(kind) :])
        self.size = math.prod(shape) * self._type[1] // 8
        self._block = allocate(self.HEAD + self.size)
        if self._block is None:
            raise MemoryError(f"there is no room for {self.size:,} bytes")
        self.address: int = self._block + self.HEAD

    def __dlpack_device__(self) -> tuple[int, int]:
        return self.CPU, 0

    def __dlpack__(
        self,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any:
        if self._capsule is not None:
            raise BufferError("another tensor has these numbers now")
        if dl_device is not None and tuple(dl_device) != (self.CPU, 0):
            raise BufferError("these numbers are in the memory of the CPU")
        is_new = max_version is not None and max_version[0] >= 1
        axes, sides = len(self.shape), self._block + self.NEW.size
        steps = [math.prod(self.shape[axis + 1 :]) for axis in range(axes)]
        head = (C.c_char * self.HEAD).from_address(self._block)
        struct.pack_into(f"{2 * axes}q", head, self.NEW.size, *self.shape, *steps)
        tensor = (
            self.address,
            self.CPU,
            0,
            axes,
            *self._type,
            1,
            sides,
            sides + 8 * axes,
            0,
        )
        # The struct is where the memory starts. So whoever takes it over gives back all
        # of it with `free`.
        if is_new:
            self.NEW.pack_into(head, 0, 1, 0, 0, self.FREE, 0, *tensor)
        else:
            self.OLD.pack_into(head, 0, *tensor, 0, self.FREE)
        self._capsule = capsule_of(self._block, self.NAMES[is_new], None)
        return self._capsule

    def __del__(
        self, is_capsule: Any = is_capsule, rename: Any = rename, free: Any = free
    ) -> None:
        if self._capsule is not None:
            if not any(is_capsule(self._capsule, name) for name in self.NAMES):
                return  # Whoever takes the memory over renames the capsule.
            rename(self._capsule, b"freed")
        free(self._block)


class Buffer:
    """The memory of an object that has the buffer protocol, such as bytes and arrays of
    NumPy and JAX.
    """

    def __init__(self, data: Any) -> None:
        self._view = (C.c_void_p * 10)()  # Py_buffer, which begins with the address
        get_buffer(data, self._view, 0)  # BufferError if there are gaps
        self.address = self._view[0]

    def __del__(self, release: Any = release_buffer) -> None:
        release(self._view)


class View:
    """The memory of a tensor of any library, as long as this object exists.

    Its numbers lie in C order without gaps.

    size: how many bytes that are
    is_open: whether one may write into it
    """

    def __init__(self, tensor: Any) -> None:
        if hasattr(tensor, "data_ptr"):  # PyTorch
            if tensor.device.type != "cpu":
                raise BufferError(f"these numbers are on the device {tensor.device}")
            if not tensor.is_contiguous():
                raise BufferError("there are gaps between these numbers")
            # It can put off changing the sign of numbers, and then those in memory are
            # not what the tensor holds.
            if tensor.is_neg():
                raise BufferError(
                    "these numbers have another sign than their memory, before `resolve_neg`"
                )
            self._owner, self.address, self.size = (
                tensor,
                tensor.data_ptr(),
                tensor.nbytes,
            )
            self.shape, self.dtype = tuple(tensor.shape), type_name(tensor.dtype)
            self.is_open = not tensor.requires_grad
        else:
            view = memoryview(tensor)
            self.shape, self.dtype, self.size = (
                view.shape or (),
                FORMATS.get(view.format, view.format),
                view.nbytes,
            )
            self.is_open = not view.readonly
            if self.is_open and self.size > 0:  # the same as below, and faster
                self._owner = C.c_char.from_buffer(view)
                self.address = C.addressof(self._owner)
            else:
                self._owner = Buffer(view)
                self.address = self._owner.address


# What libraries raise for tensors whose numbers are not simply in memory.
HAVE_NO_VIEW = BufferError, RuntimeError, TypeError, ValueError


def view_of(tensor: Any) -> View | None:
    """The `View` of a tensor, or None where there is none."""
    try:
        return View(tensor)
    except HAVE_NO_VIEW:
        return None


def output(tensor: Any, dtype: str, shape: tuple[int, ...]) -> View:
    """The `View` of a tensor for so many numbers of this type, or an error that says
    what is wrong with it.
    """
    try:
        view = View(tensor)
        if (view.dtype, view.shape) != (dtype, shape):
            raise BufferError(f"it is {view.dtype} of shape {view.shape}")
        if not view.is_open:
            raise BufferError(
                "nobody may write to it, or it is part of a graph for gradients"
            )
    except HAVE_NO_VIEW as error:
        needed = f"out should be a contiguous, writeable {dtype} tensor of shape {shape} on the CPU"
        raise ValueError(f"{needed}, but {error}") from None
    return view


def integers(
    numbers: Any, axes: int, name: str, one: bool = False, zeros: int = 0
) -> tuple[int | None, int | None, Any]:
    """Rows of integers as int64 for the core, from a tensor of any library or from
    lists.

    Returns their address, how many rows there are, and what has to exist as long as the
    address is in use. If `one` is true, a single row may come without a list around it,
    and then None stands for the number. In front of every row come so many zeros.
    """
    if (
        isinstance(numbers, tuple)
        and len(numbers) == axes
        and all(len(sides_of(part)) == 1 for part in numbers)
    ):
        # Two arrays of two numbers look like two corners as well, and nobody would
        # notice.
        raise ValueError(
            f"{name} should be integers of shape (n, {axes}), and not a tuple with an array for each axis, as "
            f"np.nonzero and world_to_array_index return them. np.stack({name}, axis=1) makes the rows"
        )
    view = view_of(numbers)
    if view and (view.dtype, view.shape[-1:], view.address % 8, zeros) == (
        "int64",
        (axes,),
        0,
        0,
    ):
        match view.shape:
            case (n, _):
                return view.address, n, view
            case (_,) if one:
                return view.address, None, view
    try:
        rows = numbers.tolist() if hasattr(numbers, "tolist") else list(numbers)
        n = None if one and rows and is_integer(rows[0]) else len(rows)
        rows = [rows] if n is None else rows
        flat = array.array("q", itertools.chain.from_iterable(rows))
        are_right = all(len(row) == axes for row in rows)
    except (TypeError, OverflowError) as error:
        should_have_numbers(error, name)
        are_right = False
    if not are_right or rows and type_name(getattr(numbers, "dtype", "")) == "bool":
        needed = f"{name} should be integers of shape " + (
            f"({axes},) or (n, {axes})" if one else f"(n, {axes})"
        )
        raise ValueError(needed + but(numbers, axes, name))
    if not flat:
        return None, 0, None
    if zeros:
        narrow, wide = flat, zeros + axes
        flat = array.array("q", bytes(8 * len(rows) * wide))
        for axis in range(axes):
            flat[zeros + axis :: wide] = narrow[axis::axes]
    return flat.buffer_info()[0], n, flat


def sides_of(tensor: Any) -> tuple[int, ...]:
    """Its shape, or () for whatever has none."""
    return tuple(getattr(tensor, "shape", ()))


def should_have_numbers(error: Exception, name: str) -> None:
    """An error if this one is from JAX, which traces a function.

    Then the argument has no numbers yet.
    """
    if type(error).__module__.partition(".")[0] == "jax":
        text = f"{name} has no numbers yet, because JAX traces this function, for example for jax.jit"
        raise ValueError(
            f"{text}. Read the pixels outside of it, and pass them to it"
        ) from None


def but(numbers: Any, axes: int, name: str) -> str:
    """What is wrong with these rows of integers, for the end of an error."""

    def is_wrong(row: Any) -> bool:
        try:
            return len(row) != axes or not array.array("q", row)
        except (TypeError, OverflowError):
            return True

    text, are_two = f", and not {reprlib.repr(numbers)}", False
    if hasattr(numbers, "dtype") and hasattr(numbers, "shape"):
        shape = tuple(numbers.shape)
        text, are_two = (
            f", and not {type_name(numbers.dtype)} of shape {shape}",
            len(shape) == 2 == shape[0],
        )
    elif isinstance(numbers, (list, tuple)) and any(
        hasattr(row, "__len__") for row in numbers
    ):
        first = next(i for i, row in enumerate(numbers) if is_wrong(row))
        text, are_two = (
            f", but {name}[{first}] is {reprlib.repr(numbers[first])}",
            len(numbers) == 2,
        )
    if are_two and name == "corners":
        text += ". np.stack((rows, columns), axis=1) makes corners of rows and columns"
    return text


def is_integer(number: Any) -> bool:
    try:
        operator.index(number)
    except (TypeError, ValueError, RuntimeError):
        return False
    return True


def packed(number: Any, dtype: str, name: str) -> bytes:
    """The bytes of a number, for an argument with this name that has to fit into the
    type.
    """
    is_float = dtype.startswith("float")
    try:
        exact = number if is_float else int(number)
        if not is_float and exact != number:
            raise ValueError(number)
        return struct.pack(LETTERS[dtype], exact)
    except (TypeError, ValueError, OverflowError, struct.error):
        # Whoever wants to mark pixels with NaN can have floats of any image.
        other = "" if is_float else '. With dtype="float64", it can be any number'
        text = f"{name} should be a number that {dtype} can hold, and not {reprlib.repr(number)}{other}"
        raise ValueError(text) from None


def whole(number: Any, name: str, least: int = 0) -> int:
    """The number, for an argument with this name that has to be a whole one, and no
    less than `least`.
    """
    try:
        exact = operator.index(number)
        if least <= exact < 1 << 63:
            return exact
    except (TypeError, ValueError, RuntimeError):
        pass
    raise ValueError(
        f"{name} should be a whole number from {least} on, and not {reprlib.repr(number)}"
    )


def type_name(dtype: Any) -> str:
    """The name that all libraries have for a type: "float32", torch.float32 and
    numpy.dtype("float32") are the same.
    """
    if isinstance(dtype, str):
        return dtype
    name = (
        getattr(dtype, "name", None)
        or getattr(dtype, "__name__", None)
        or str(dtype).removeprefix("torch.")
    )
    return name if getattr(dtype, "isnative", True) else f"{name} in another byte order"
