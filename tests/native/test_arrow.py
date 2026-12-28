"""Tensors as the columns of a table for Arrow, all in one call."""

import gc
import subprocess
import sys

import numpy as np
import pytest

from torchfits import _native

pa = pytest.importorskip("pyarrow")
torch = pytest.importorskip("torch")

NUMBERS = "uint8 int8 uint16 int16 uint32 int32 uint64 int64 float16 float32 float64".split()


def table(tensors):
    return pa.table(_native.tensors_to_arrow(tensors))


@pytest.mark.parametrize("rows", [0, 1, 7, 8, 1000])
def test_columns_as_pyarrow_makes_them(rows):
    numbers = np.random.default_rng(3).integers(0, 256, (rows, 24), "u1")
    tensors, columns = {}, {}
    for name in NUMBERS:
        array = np.nan_to_num(numbers.view(name))
        for key, part in {name: array[:, 0], f"three {name}": array[:, :3]}.items():
            tensors[key] = torch.from_numpy(part.copy())
            flat = pa.array(part.reshape(-1))
            columns[key] = flat if part.ndim == 1 else pa.FixedSizeListArray.from_arrays(flat, part.shape[1])
    truths = numbers[:, :9] > 127
    tensors["truth"], columns["truth"] = torch.from_numpy(truths[:, 0].copy()), pa.array(truths[:, 0])
    tensors["truths"] = torch.from_numpy(truths.copy())
    columns["truths"] = pa.FixedSizeListArray.from_arrays(pa.array(truths.reshape(-1)), 9)
    made = table(tensors)
    made.validate(full=True)
    assert made.equals(pa.table(columns))


def test_numbers_stay_where_they_are():
    numbers = torch.arange(10.0)
    made = table({"a": numbers[3:], "b": numbers[:7]})
    numbers += 1
    assert made["a"].to_pylist() == numbers[3:].tolist() and made["b"].to_pylist() == numbers[:7].tolist()
    # Nobody else has them any more.
    rows = _native.tensors_to_arrow({"a": torch.arange(100_000)})
    gc.collect()
    assert pa.table(rows)["a"].to_pylist() == list(range(100_000))
    with pytest.raises(RuntimeError, match="taken"):
        pa.table(rows)


def test_any_byte_but_zero_is_true():
    made = table({"a": torch.arange(256, dtype=torch.uint8).view(torch.bool)})
    assert made["a"].to_pylist() == [False] + [True] * 255


def test_it_is_none_when_somebody_has_to_look_at_a_column():
    good = torch.zeros(4)
    for other in (
        torch.zeros(3),
        torch.zeros(()),
        torch.zeros(4, 0),
        torch.zeros(4, 2, 2),
        torch.zeros(8)[::2],
        torch.zeros(4, dtype=torch.complex64),
        torch.zeros(4, dtype=torch.bfloat16),
        torch.zeros(4, requires_grad=True),
        torch.zeros(4, device="meta"),
        [0.0] * 4,
        None,
    ):
        assert _native.tensors_to_arrow({"a": good, "b": other}) is None
        assert _native.tensors_to_arrow({"b": other, "a": good}) is None
    assert _native.tensors_to_arrow({}) is None
    # NumPy can have the bytes of a number in the other order.
    assert _native.tensors_to_arrow({"a": np.arange(4, dtype=">i4")}) is None


def test_signs_that_pytorch_keeps_in_a_flag():
    imaginary = torch.tensor([1 + 2j, 3 - 4j]).conj().imag
    made = _native.tensors_to_arrow({"a": imaginary.contiguous()})
    assert made is None or pa.table(made)["a"].to_pylist() == [-2.0, 4.0]


def test_somebody_has_the_rows_until_python_ends():
    lines = """
        import atexit, pyarrow, torch
        from torchfits import _native
        made = pyarrow.table(_native.tensors_to_arrow({"a": torch.zeros(1000)}))
        pyarrow.keeps_it = made["a"]
        atexit.register(lambda: print(len(made)))
    """
    lines = "\n".join(line.strip() for line in lines.strip().splitlines())
    done = subprocess.run([sys.executable, "-c", lines], capture_output=True, text=True)
    assert (done.returncode, done.stdout, done.stderr) == (0, "1000\n", "")
