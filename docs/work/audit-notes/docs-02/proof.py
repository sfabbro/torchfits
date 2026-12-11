"""Documented table scaling, TNULL, and zscale limits versus this build."""

# The built extension is loaded before torchfits is imported.
# ruff: noqa: E402
import importlib.util
import inspect
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

base = "/tmp/torchfits-build/src/torchfits/cpp_src"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)


load("torchfits._core", base + "/_core.cpython-312-x86_64-linux-gnu.so")
load("torchfits._C", base + "/_C.cpython-312-x86_64-linux-gnu.so")

import numpy as np
import torch
import torchfits
from torchfits.data.datasets import FitsStagedCutoutIterableDataset
from torchfits.transforms import estimate_background, zscale_limits
from torchfits.transforms.fits_meta import TNullToNan

OUT = Path(tempfile.mkdtemp(prefix="docs02-"))
INT64_MAX = 2**63 - 1


def case(title):
    print("\n== " + title)


def fresh(name):
    path = OUT / name
    torchfits.table.write(
        path,
        {"a": np.array([0, 0, 0], dtype=np.int64)},
        schema={"a": {"format": "1K", "bscale": 0.5}},
        overwrite=True,
    )
    return path


case("staged cutout default")
default = (
    inspect.signature(FitsStagedCutoutIterableDataset.__init__)
    .parameters["cutouts_per_file"]
    .default
)
print("cutouts_per_file", default)


def stored_code(value):
    """Exact (value - TZERO) / TSCAL for TZERO 0 and TSCAL 1/2."""
    return (Fraction(value) - Fraction(0)) / Fraction("0.5")


case("1K TSCAL 0.5 stored code of 2**62-1 fits; 2**62 does not")
fit = 2**62 - 1
for label, value in (("2**62-1", fit), ("2**62", 2**62)):
    code = stored_code(value)
    print(
        label,
        "stored",
        int(code),
        "exact",
        code.denominator == 1,
        "fits int64",
        INT64_MAX * -1 <= int(code) <= INT64_MAX,
    )

case("replace_column writes both and reads -2**62")
for label, value in (("fit", fit), ("overflow", 2**62), ("small", 4)):
    path = fresh(f"replace-{label}.fits")
    try:
        torchfits.table.replace_column(
            path, "a", np.array([value, 1, 2], dtype=np.int64)
        )
        got = torchfits.table.read(path).column("a").to_pylist()
        print(label, "wrote", got[0], "equals -2**62", got[0] == float(-(2**62)))
    except Exception as exc:
        print(label, type(exc).__name__, exc)

case("update append insert refuse the fitting value")
for label, value in (("fit", fit), ("overflow", 2**62)):
    path = fresh(f"upd-{label}.fits")
    try:
        torchfits.table.update_rows(
            path, {"a": np.array([value], dtype=np.int64)}, slice(0, 1)
        )
        print(
            "update", label, "wrote", torchfits.table.read(path).column("a").to_pylist()
        )
    except Exception as exc:
        print("update", label, type(exc).__name__, str(exc).split(";")[0])
        print("  unchanged", torchfits.table.read(path).column("a").to_pylist())
    path = fresh(f"app-{label}.fits")
    try:
        torchfits.table.append_rows(path, {"a": np.array([value], dtype=np.int64)})
        print(
            "append", label, "wrote", torchfits.table.read(path).column("a").to_pylist()
        )
    except Exception as exc:
        print("append", label, type(exc).__name__, str(exc).split(";")[0])
    path = fresh(f"ins-{label}.fits")
    try:
        torchfits.table.insert_rows(
            path, {"a": np.array([value], dtype=np.int64)}, row=0
        )
        print(
            "insert", label, "wrote", torchfits.table.read(path).column("a").to_pylist()
        )
    except Exception as exc:
        print("insert", label, type(exc).__name__, str(exc).split(";")[0])

case("scaled TNULL is an Arrow null; a real NaN stays NaN")
path = OUT / "scaled-null.fits"
torchfits.table.write(
    path,
    {"f": np.array([1, -999, 3], dtype=np.int32)},
    schema={"f": {"format": "J", "bscale": 0.01, "tnull": -999}},
    overwrite=True,
)
for backend in ("auto", "cpp", "torch"):
    column = torchfits.table.read(path, backend=backend).column("f")
    print(
        backend, "values", column.to_pylist(), "is_null", column.is_null().to_pylist()
    )
print("read_torch", torchfits.table.read_torch(path)["f"].tolist())
nan_path = OUT / "real-nan.fits"
torchfits.table.write(nan_path, {"f": np.array([0.01, np.nan, 0.03])}, overwrite=True)
nan_col = torchfits.table.read(nan_path).column("f")
print("real NaN", nan_col.to_pylist(), "is_null", nan_col.is_null().to_pylist())

case("TNullToNan.from_header compares to 0, not header TNULL -32768")
path = OUT / "unsigned-null.fits"
torchfits.table.write(
    path,
    {"A": np.array([0, 1, 2], dtype=np.uint16)},
    schema={"A": {"tnull": 0}},
    overwrite=True,
)
header = torchfits.read_header(path, 1)
print(
    "TFORM",
    header["TFORM1"],
    "TZERO",
    header["TZERO1"],
    "TNULL",
    header["TNULL1"],
)
factory = TNullToNan.from_header(dict(header))
print("from_header nulls", factory.nulls)
stored = torch.tensor([-32768, 0, 1, 100])
print("stored through factory", factory({"A": stored})["A"].tolist())
keyword = TNullToNan({"A": int(header["TNULL1"])})
print("stored through header TNULL", keyword({"A": stored})["A"].tolist())

case("proxy zscale is median ± (1.4826 × MAD) / contrast")
rng = np.random.default_rng(0)
values = rng.normal(0, 1, size=(64, 64)).astype(np.float32)
values[0, 0] = -30
values[0, 1] = 30
image = torch.tensor(values)
median, sigma = estimate_background(image)
z1, _z2 = zscale_limits(image, contrast=0.25)
mad = sigma / 1.4826
formula = median - (sigma / 0.25)
bare = median - (mad / 0.25)
print("z1", float(z1))
print(
    "median - (1.4826*MAD)/contrast",
    float(formula),
    "delta",
    abs(float(z1) - float(formula)),
)
print("median - MAD/contrast", float(bare), "delta", abs(float(z1) - float(bare)))
