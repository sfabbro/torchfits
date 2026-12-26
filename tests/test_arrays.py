"""``torchfits._arrays`` gives what NumPy gives: every line below runs with both."""

import math

import numpy
import pytest
import torch

from torchfits import _arrays

NAN, INF = math.nan, math.inf
INTEGERS = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
TYPES = ("bool", *INTEGERS, "float32", "float64", "complex64", "complex128")

MAKING = [
    "np.asarray([])",
    "np.asarray([True, False])",
    "np.asarray([1, True])",
    "np.asarray([1, 2.5])",
    "np.asarray([1, 2j])",
    "np.asarray([2**63, 1])",
    "np.asarray([2**63, -1])",
    "np.asarray([2**64, 1])",
    "np.asarray([[1, 2], [3, 4]])",
    "np.asarray([(1, 2), (3, 4)], dtype='float32')",
    "np.asarray(3)",
    "np.asarray(['a', 'bcd', ''])",
    "np.asarray([b'a', b'bcd'])",
    "np.asarray(['a', None])",
    "np.asarray(['a', 1])",
    "np.asarray([['a', 'bc'], ['d', '']])",
    "np.asarray([1, None], dtype=object)",
    "np.array([1.7, -1.7], dtype=np.float64).astype(np.int32)",
    "np.array(['a', 'bcd']).astype('S2')",
    "np.array([b'a', b'bcd']).astype(str)",
    "np.array([1, 0, 3]).astype(bool)",
    "np.array([2**64 - 1, 5], dtype=np.uint64).astype(np.float64)",
    "np.zeros((2, 3), np.int16)",
    "np.ones(3)",
    "np.full(3, 2.5)",
    "np.full((2, 2), 7, dtype=np.uint64)",
    "np.full(2, 'ab', dtype='U2')",
    "np.arange(5)",
    "np.arange(2, 5)",
    "np.frombuffer(bytes(range(8)), dtype='<i2')",
    "np.frombuffer(bytes(range(8)), dtype='>i4').astype(np.int32)",
    "np.ascontiguousarray(3)",
]

USING = [
    "np.arange(6).reshape(2, -1)",
    "np.arange(6).reshape(2, 3)[1]",
    "np.arange(6).reshape(2, 3)[:, 1:]",
    "np.arange(6)[::-1]",
    "np.arange(6)[np.array([4, 0])]",
    "np.arange(6)[np.array([True, False] * 3)]",
    "np.array(['a', 'b', 'c'])[np.array([True, False, True])]",
    "np.arange(3)[:, None] <= np.arange(4)",
    "np.array([1, 2, 3]) / 2",
    "np.array([7, -7]) // 2",
    "np.array([1, 2, 3], np.uint16) + 5",
    "np.array([1, 2, 3], np.uint64) ^ 2**63",
    "np.array([2**64 - 1], np.uint64) + np.array([1], np.uint64)",
    "1.5 * np.array([1, 2])",
    "3 - np.array([1.5, 2])",
    "np.array([2**64 - 1, 0], np.uint64) == 2**64 - 1",
    "np.array([2**64 - 1, 0], np.uint64) > 5",
    "np.array([200, 3], np.uint8) > 300",
    "np.array([1, 2]) != 1.5",
    "np.array(['a', 'b']) == 'a'",
    "np.array([1, None], dtype=object) == 1",
    "~np.array([True, False])",
    "np.array([True, False]) & np.array([True, True])",
    "np.array([3, 1, 2]).max()",
    "np.array([2**64 - 1, 2**63], np.uint64).min()",
    "np.arange(6).reshape(2, 3).max(axis=1)",
    "np.array([], dtype=np.int64).max(initial=0)",
    "np.array([2**32 - 1] * 3, np.uint32).sum(dtype=np.uint64)",
    "np.array([True, True]).sum()",
    "np.array([[True, False], [True, True]]).all(axis=1)",
    "np.array([[True, False], [False, False]]).any(axis=1)",
    "np.array([1.5, NAN, INF, -INF]).astype(np.float32)",
    "np.array([1, 2], np.int32).view(np.uint8)",
    "np.array([[65, 66, 0], [67, 0, 0]], np.uint8).view('S3')",
    "np.array(['ab', 'c', 'd', 'ef']).view('U4')",
    "np.array(['ab', 'c']).view('U1')",
    "np.array([1, 258], np.int16).astype('>i2').tobytes()",
    "np.array([1, 2, 3], np.int16).nbytes",
    "np.array([1 + 2j]).imag",
]

FUNCTIONS = [
    "np.isnan(np.array([1.5, NAN]))",
    "np.isfinite(np.array([1.5, NAN, INF]))",
    "np.isinf(np.array([1, 2]))",
    "np.trunc(np.array([1.5, -1.5]))",
    "np.floor(np.array([1.5, -1.5]))",
    "np.ceil(np.array([1.5, -1.5]))",
    "np.rint(np.array([0.5, 1.5, -2.5]))",
    "np.abs(np.array([-1.5, 2]))",
    "np.where(np.array([True, False]), np.array([1, 2]), 0)",
    "np.where(np.array([True, False]), 1.5, np.array([1, 2]))",
    "np.where(np.array([True, False]), 'T', 'F')",
    "np.where(np.array([False, True, True]))[0]",
    "np.count_nonzero(np.array([0, 1, 2]))",
    "np.flatnonzero(np.array([0, 1, 2]))",
    "np.unique(np.array([3, 1, 3, 2]))",
    "np.unique(np.array([2**64 - 1, 1, 2**63], np.uint64))",
    "np.searchsorted(np.array([1, 3, 5]), 3)",
    "np.searchsorted(np.array([1, 3, 5]), np.array([0, 3, 9]), side='right')",
    "np.searchsorted(np.array([1, 2**64 - 1], np.uint64), np.uint64(2**63))",
    "np.concatenate([np.array([1, 2]), np.array([1.5])])",
    "np.concatenate([np.ones((1, 2)), np.zeros((1, 2))], axis=1)",
    "np.stack([np.array([1, 2]), np.array([3, 4])])",
    "np.repeat(np.array([True, False]), 2)",
    "np.diff(np.array([1, 4, 9]))",
    "np.maximum(np.array([1, 4, 9]), 3)",
    "np.clip(np.array([1, 4, 9]), 2, 5)",
    "np.isin(np.array([1, 2, 3]), [2, 2**63])",
    "np.isin(np.array(['a', 'b']), ['b', 'c'])",
    "np.broadcast_to(np.array([1, 2]), (2, 2))",
    "np.broadcast_shapes((2, 1), (3,))",
    "np.array_equal(np.array([1, NAN]), np.array([1, NAN]), equal_nan=True)",
    "np.array_equal(np.array([1, 2]), np.array([1, 3]))",
    "np.isclose(np.array([1.0, 2.0]), np.array([1.1, 2.0]), 1e-3, 0.0, equal_nan=True)",
    "np.char.str_len(np.array(['a', 'bcd']))",
    "np.char.ljust(np.array(['a', 'bcd']), 4)",
    "np.char.rstrip(np.array(['a ', 'bcd']))",
    "np.frompyfunc(lambda x: x or 'none', 1, 1)(np.array(['a', None], dtype=object))",
    "np.iscomplexobj(np.array([1j]))",
    "np.uint64(2**64 - 1)",
    "np.iinfo(np.uint16).max",
    "np.iinfo(np.int64).min",
    "np.ma.MaskedArray(np.array([1, 2]), mask=[False, True]).filled(9)",
    "np.ma.getmaskarray(np.ma.MaskedArray(np.array([1, 2]), mask=[False, True]))",
    "np.ma.getmaskarray(np.array([1, 2]))",
    "np.ma.MaskedArray(np.arange(4), mask=[0, 1, 0, 1]).reshape(2, 2).mask",
]


def _plain(value):
    """Type, shape and elements, in a form that compares."""
    if isinstance(value, (numpy.ndarray, _arrays.ndarray)):
        kind = value.dtype.kind
        name = kind if kind in "USO" else value.dtype.name
        return name, tuple(value.shape), repr(value.tolist())
    if isinstance(value, numpy.generic):
        value = value.item()
    return repr(value)


@pytest.mark.parametrize("line", MAKING + USING + FUNCTIONS)
def test_same_as_numpy(line):
    names = {"NAN": NAN, "INF": INF}
    want = eval(line, {"np": numpy, **names})
    assert _plain(eval(line, {"np": _arrays, **names})) == _plain(want)


@pytest.mark.parametrize("a", TYPES)
def test_types_combine_as_in_numpy(a):
    assert _arrays.dtype(a).name == numpy.dtype(a).name
    assert _arrays.dtype(a).itemsize == numpy.dtype(a).itemsize
    assert _arrays.dtype(getattr(torch, a)) == a
    for b in TYPES:
        assert _arrays.result_type(a, b).name == numpy.result_type(a, b).name
        assert _arrays.can_cast(a, b) == numpy.can_cast(a, b)
        for kind in ("number", "integer", "unsignedinteger", "floating"):
            want = numpy.issubdtype(numpy.dtype(a), getattr(numpy, kind))
            assert _arrays.issubdtype(a, getattr(_arrays, kind)) == want


@pytest.mark.parametrize("name", TYPES)
@pytest.mark.parametrize("to", TYPES)
def test_elements_change_type_as_in_numpy(name, to):
    values = [0, 1, 100]
    want = numpy.array(values).astype(name).astype(to)
    assert _plain(_arrays.array(values).astype(name).astype(to)) == _plain(want)


@pytest.mark.parametrize("name", INTEGERS)
def test_the_ends_of_each_type_of_integer(name):
    info = numpy.iinfo(name)
    ends = [int(info.min), int(info.max), 1]
    a, b = _arrays.array(ends, name), numpy.array(ends, name)
    assert (a.min(), a.max(), a.tolist()) == (b.min(), b.max(), b.tolist())
    for value in (info.min, 1, info.max):
        for compare in ("__eq__", "__lt__", "__ge__"):
            want = getattr(b, compare)(value).tolist()
            assert getattr(a, compare)(int(value)).tolist() == want
    a[a == 1] = int(info.max)
    b[b == 1] = info.max
    assert a.tolist() == b.tolist()


def test_a_ragged_list_is_refused():
    with pytest.raises(ValueError, match="inhomogeneous"):
        _arrays.asarray([[1, 2], [3]])
    with pytest.raises(OverflowError):
        _arrays.asarray([-1], _arrays.uint64)
    with pytest.raises(ModuleNotFoundError, match="needs NumPy"):
        _arrays.fromfile
