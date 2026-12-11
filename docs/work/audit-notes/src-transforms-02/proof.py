"""Local proofs for src-transforms-02. Run with the built extension preloaded."""

# The built extension is loaded before torchfits is imported.
# ruff: noqa: E402
from __future__ import annotations

import importlib.util
import sys


def _load(name: str, filename: str) -> None:
    path = f"/tmp/torchfits-build/src/torchfits/cpp_src/{filename}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


_load("torchfits._core", "_core.cpython-312-x86_64-linux-gnu.so")
_load("torchfits._C", "_C.cpython-312-x86_64-linux-gnu.so")

import torch

from torchfits.transforms.fits_meta import (
    FITSHeaderNormalize,
    TNullToNan,
)
from torchfits.transforms.helpers import estimate_background
from torchfits.transforms.mask import apply_mask, mask_from_dq


def show(title: str, value: object) -> None:
    print(f"\n== {title}")
    print(value)


print("torch", torch.__version__)
print("core", sys.modules["torchfits._core"].__file__)
print("C", sys.modules["torchfits._C"].__file__)

# Stored unsigned int16: TNULL keyword is -32768. Valid 0 must stay 0.
unsigned = {
    "TFIELDS": 1,
    "TTYPE1": "FLUX",
    "TFORM1": "I",
    "TZERO1": 32768,
    "TSCAL1": 1,
    "TNULL1": -32768,
}
stored = torch.tensor([-32768, 0, 1, 100], dtype=torch.int16)
from_header = TNullToNan.from_header(unsigned)
show("unsigned nulls", from_header.nulls)
show(
    "unsigned from_header",
    from_header.forward({"FLUX": stored})["FLUX"].tolist(),
)
show(
    "unsigned raw sentinel -32768",
    TNullToNan({"FLUX": -32768}).forward({"FLUX": stored})["FLUX"].tolist(),
)

# Scaled integer column: decoded sentinel is NaN, so the stored TNULL is missed.
scaled = {
    "TFIELDS": 1,
    "TTYPE1": "FLUX",
    "TFORM1": "J",
    "TSCAL1": 0.01,
    "TZERO1": 0,
    "TNULL1": -999,
}
scaler = TNullToNan.from_header(scaled)
show("scaled nulls", scaler.nulls)
try:
    got = scaler.forward({"FLUX": torch.tensor([1, -999, 3], dtype=torch.int32)})
    show("scaled int32", got["FLUX"].tolist())
except Exception as exc:
    show("scaled int32", f"{type(exc).__name__}: {exc}")
show(
    "scaled float32",
    scaler.forward({"FLUX": torch.tensor([-999.0, 1.0, 0.0])})["FLUX"].tolist(),
)

# Out-of-range sentinels wrap inside the column dtype.
show(
    "int16 sentinel 32768",
    TNullToNan({"C": 32768})
    .forward({"C": torch.tensor([-32768, 0, 1], dtype=torch.int16)})["C"]
    .tolist(),
)
show(
    "uint8 sentinel 256",
    TNullToNan({"C": 256})
    .forward({"C": torch.tensor([0, 1, 255], dtype=torch.uint8)})["C"]
    .tolist(),
)
legacy = {
    "TFIELDS": 1,
    "TTYPE1": "F",
    "TFORM1": "I",
    "TZERO1": 32768,
    "TSCAL1": 1,
    "TNULL1": 65535,
}
show("legacy nulls", TNullToNan.from_header(legacy).nulls)
show(
    "legacy int16",
    TNullToNan.from_header(legacy)
    .forward({"F": torch.tensor([-1, 0, 32767, -32768], dtype=torch.int16)})["F"]
    .tolist(),
)
byte = {
    "TFIELDS": 1,
    "TTYPE1": "BCOL",
    "TFORM1": "B",
    "TZERO1": -128,
    "TSCAL1": 1,
    "TNULL1": 0,
}
show("byte nulls", TNullToNan.from_header(byte).nulls)
show(
    "byte uint8",
    TNullToNan.from_header(byte)
    .forward({"BCOL": torch.tensor([0, 128, 255], dtype=torch.uint8)})["BCOL"]
    .tolist(),
)

# BSCALE 0: forward collapses, inverse divides by the zero span.
zero = FITSHeaderNormalize({"BITPIX": 16, "BSCALE": 0.0, "BZERO": 5.0})
flux = torch.tensor([1.0, 2.0, 9.0])
forwarded = zero.forward(flux)
show("bscale0 range", zero._in_range)
show("bscale0 forward", (str(forwarded.dtype), forwarded.tolist()))
try:
    show("bscale0 inverse", zero.inverse(forwarded).tolist())
except Exception as exc:
    show("bscale0 inverse", f"{type(exc).__name__}: {exc}")
int_flux = torch.tensor([1, 2, 9], dtype=torch.int16)
int_forward = zero.forward(int_flux)
show("bscale0 int16 forward", (str(int_forward.dtype), int_forward.tolist()))
try:
    show("bscale0 int16 inverse", zero.inverse(int_forward).tolist())
except Exception as exc:
    show("bscale0 int16 inverse", f"{type(exc).__name__}: {exc}")

# Constant float image: inverse restores flux and turns ivar into inf.
norm = FITSHeaderNormalize({"BITPIX": -32}, scale_floats=True)
payload = {"flux": torch.full((2, 2), 5.0), "ivar": torch.full((2, 2), 2.0)}
out = norm.forward(payload)
back = norm.inverse(out)
show(
    "constant forward",
    (out["flux"][0, 0].item(), out["ivar"][0, 0].item()),
)
show(
    "constant inverse",
    (back["flux"][0, 0].item(), back["ivar"][0, 0].item()),
)
varied = {
    "flux": torch.tensor([1.0, 2.0, 4.0]),
    "ivar": torch.tensor([2.0, 3.0, 4.0]),
}
varied_back = norm.inverse(norm.forward(varied))
show("varied inverse flux", varied_back["flux"].tolist())
show("varied inverse ivar", varied_back["ivar"].tolist())

# apply_mask treats complex as an integer and keeps only the real part.
complex_flux = torch.tensor([1 + 2j, 3 + 4j])
complex_mask = torch.tensor([True, False])
masked = apply_mask(complex_flux, complex_mask)
show("apply_mask complex", (str(masked.dtype), masked.tolist()))

# Signed DQ narrowed through int64 sign-extends bits above the storage width.
dq = torch.tensor([-32768, 1, -1], dtype=torch.int16)
show("dq bit 15", mask_from_dq(dq, bad_bits=15).tolist())
show("dq bit 16", mask_from_dq(dq, bad_bits=16).tolist())
wide = torch.tensor([-2147483648, 1, -1], dtype=torch.int32)
show("dq32 bit 31", mask_from_dq(wide, bad_bits=31).tolist())
show("dq32 bit 32", mask_from_dq(wide, bad_bits=32).tolist())

# Finite float64 weights above the float32 range are cast to inf and dropped.
data32 = torch.tensor([10.0, 0.0, 1.0], dtype=torch.float32)
for label, ivar in (
    ("1e38", torch.tensor([1e38, 1.0, 1.0], dtype=torch.float64)),
    ("1e39", torch.tensor([1e39, 1.0, 1.0], dtype=torch.float64)),
):
    med, std = estimate_background(data32, dim=(-1,), ivar=ivar, weighted=True)
    show(
        f"float32 flux ivar {label}",
        (med.reshape(-1).tolist(), std.reshape(-1).tolist(), str(ivar.dtype)),
    )
data64 = data32.double()
med, std = estimate_background(
    data64,
    dim=(-1,),
    ivar=torch.tensor([1e39, 1.0, 1.0], dtype=torch.float64),
    weighted=True,
)
show("float64 flux ivar 1e39", (med.reshape(-1).tolist(), std.reshape(-1).tolist()))

print("\nDONE")
