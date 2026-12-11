"""Local proofs for src-table-01. No network."""

# The built extension is loaded before torchfits is imported.
# ruff: noqa: E402
import importlib.util
import os
import sys
import traceback

base = "/tmp/torchfits-build/src/torchfits/cpp_src"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)


load("torchfits._core", base + "/_core.cpython-312-x86_64-linux-gnu.so")
load("torchfits._C", base + "/_C.cpython-312-x86_64-linux-gnu.so")

import numpy as np
import pyarrow as pa
import torchfits
import torchfits._C as cpp
from torchfits._fits_structure import iter_fits_hdus
from torchfits._table._cell_shape import arrow_unnest, flatten_string_cells
from torchfits._table._mutation_coerce import (
    _column_scaling_map,
    _coerce_table_column_array,
    _exact_int_list,
    _infer_fits_format,
)

OUT = "/tmp/audit-src-table-01"
os.makedirs(OUT, exist_ok=True)


def case(title):
    print("\n== " + title)


case("ASCII I8 append of 100000 is refused as int16; CFITSIO stores it")
path = os.path.join(OUT, "ascii_i8.fits")
torchfits.table.write(
    path,
    {"n": np.array([1, 2, 3], dtype=np.int32)},
    table_type="ascii",
    schema={"n": {"format": "I8"}},
    overwrite=True,
)
hdr = torchfits.read_header(path, 1)
print("XTENSION", hdr.get("XTENSION"), "TFORM1", hdr.get("TFORM1"))
try:
    torchfits.table.append_rows(path, {"n": np.array([100000], dtype=np.int32)})
    print(
        "append unexpectedly succeeded",
        torchfits.table.read(path).column("n").to_pylist(),
    )
except Exception as exc:
    print(type(exc).__name__, exc)
try:
    torchfits.table.update_rows(
        path, {"n": np.array([100000], dtype=np.int32)}, slice(0, 1)
    )
    print("update unexpectedly succeeded")
except Exception as exc:
    print("update", type(exc).__name__, exc)
cpp.append_fits_table_rows(
    path, 1, {"n": np.array([100000], dtype=np.int32)}, False, {}
)
torchfits.clear_all_caches()
print("after direct CFITSIO append", torchfits.table.read(path).column("n").to_pylist())

case("1K TSCAL=0.5 replace of 2**62 stores -2**63")
path = os.path.join(OUT, "kscale.fits")
torchfits.table.write(
    path,
    {"a": np.array([0, 0, 0], dtype=np.int64)},
    schema={"a": {"format": "1K", "bscale": 0.5}},
    overwrite=True,
)
torchfits.table.replace_column(path, "a", np.array([np.int64(2**62), 1, 2]))
hdr = torchfits.read_header(path, 1)
print("TFORM", hdr["TFORM1"], "TSCAL", hdr["TSCAL1"], "TZERO", hdr.get("TZERO1"))
print("read", torchfits.table.read(path).column("a").to_pylist())
raw = open(path, "rb").read()
with open(path, "rb") as fh:
    extents = list(iter_fits_hdus(fh, len(raw), check_data=False))
start = extents[1].data_start
cell = raw[start : start + 8]
print(
    "raw stored int64",
    int.from_bytes(cell, "big", signed=True),
    "bytes",
    cell.hex(),
)
print("in-range control")
path = os.path.join(OUT, "kscale_ok.fits")
torchfits.table.write(
    path,
    {"a": np.array([0, 0, 0], dtype=np.int64)},
    schema={"a": {"format": "1K", "bscale": 0.5}},
    overwrite=True,
)
torchfits.table.replace_column(path, "a", np.array([4, 1, 2], dtype=np.int64))
print("control read", torchfits.table.read(path).column("a").to_pylist())

case("uint64 Python list [2**63+1, 2] loses the low bit")
val = 2**63 + 1
print("value", val)
print("np.asarray", np.asarray([val, 2]).dtype, np.asarray([val, 2]).tolist())
print(
    "exact_int_list",
    _exact_int_list([val, 2]).dtype,
    [int(x) for x in _exact_int_list([val, 2])],
)
coerced = _coerce_table_column_array("U", [val, 2])
print("coerced", coerced.dtype, [int(x) for x in coerced.tolist()])
path = os.path.join(OUT, "u64_update.fits")
torchfits.table.write(path, {"U": np.zeros(2, dtype=np.uint64)}, overwrite=True)
torchfits.table.update_rows(path, {"U": [val, 2]}, slice(0, 2))
got = [int(x) for x in torchfits.read(path, hdu=1)["U"].tolist()]
print("update read", got, "expected", [val, 2], "delta", got[0] - val)
path = os.path.join(OUT, "u64_append.fits")
torchfits.table.write(path, {"U": np.zeros(1, dtype=np.uint64)}, overwrite=True)
torchfits.table.append_rows(path, {"U": [val, 2]})
got = [int(x) for x in torchfits.read(path, hdu=1)["U"].tolist()]
print("append read", got, "tail expected", [val, 2])

case("TSCAL 0 is read as scale 1 and append overflows in CFITSIO")
header = {
    "TFIELDS": 1,
    "TTYPE1": "A",
    "TFORM1": "1J",
    "TSCAL1": 0.0,
    "TZERO1": 5.0,
}
print("scaling map TSCAL 0 TZERO 5", _column_scaling_map(header, {}))
print("scaling map TSCAL 0 TZERO 0", _column_scaling_map({**header, "TZERO1": 0.0}, {}))
path = os.path.join(OUT, "tscal0.fits")
torchfits.table.write(
    path,
    {"a": np.array([1, 2, 3], dtype=np.int32)},
    schema={"a": {"format": "1J", "bscale": 0.0, "bzero": 5.0}},
    overwrite=True,
)
hdr = torchfits.read_header(path, 1)
print(
    "file TSCAL",
    hdr.get("TSCAL1"),
    "TZERO",
    hdr.get("TZERO1"),
    "read",
    torchfits.table.read(path).column("a").to_pylist(),
)
before = open(path, "rb").read()
try:
    torchfits.table.append_rows(path, {"a": np.array([10], dtype=np.int32)})
    print(
        "append unexpectedly succeeded",
        torchfits.table.read(path).column("a").to_pylist(),
    )
except Exception as exc:
    print(type(exc).__name__, exc)
print("file changed", open(path, "rb").read() != before)

case("2D uint8 is inferred as A and insert_column rejects it")
arr = np.zeros((3, 4), np.uint8)
arr[0] = [1, 2, 3, 4]
print("infer 2d uint8", _infer_fits_format(arr))
print("infer 1d uint8", _infer_fits_format(np.zeros(3, np.uint8)))
print("infer 2d uint16", _infer_fits_format(np.zeros((3, 4), np.uint16)))
path = os.path.join(OUT, "u8.fits")
torchfits.table.write(path, {"id": np.arange(3, dtype=np.int32)}, overwrite=True)
try:
    torchfits.table.insert_column(path, "pix", arr)
    print("insert unexpectedly succeeded", torchfits.read_header(path, 1).get("TFORM2"))
except Exception as exc:
    print(type(exc).__name__, exc)

case("object None becomes the text None")
arr = np.array([["ab", None], ["cd", "ef"]], dtype=object)
print("flatten", flatten_string_cells("s", arr)[0].tolist())
path = os.path.join(OUT, "none_str.fits")
torchfits.table.write(path, {"s": arr}, overwrite=True)
hdr = torchfits.read_header(path, 1)
print("TFORM", hdr.get("TFORM1"), "TDIM", hdr.get("TDIM1"))
print("flat", torchfits.table.read(path).column("s").to_pylist())
print("shaped", torchfits.table.read(path, shape_cells=True).column("s").to_pylist())

case("empty string cell shape (2, 0) crashes in ljust")
try:
    torchfits.table.write(
        os.path.join(OUT, "empty_s.fits"),
        {"s": np.zeros((2, 0), dtype="U4")},
        overwrite=True,
    )
    print("write unexpectedly succeeded")
except Exception:
    traceback.print_exc()

case("arrow_unnest ignores a sliced child's offset")
inner = pa.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], type=pa.int32())
mid = pa.FixedSizeListArray.from_arrays(inner, 2)
mid_sl = mid.slice(1, 4)
outer = pa.FixedSizeListArray.from_arrays(mid_sl, 2)
print(
    "logical",
    outer.to_pylist(),
    "outer.offset",
    outer.offset,
    "child.offset",
    outer.values.offset,
)
print("unnest", arrow_unnest(pa, outer).to_pylist())
print("expected", [[3, 4, 5, 6], [7, 8, 9, 10]])

print("\nDONE")
