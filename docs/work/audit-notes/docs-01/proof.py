"""Prove two docs/api-data.md contracts that the constructors reject."""

# The built extension is loaded before torchfits is imported.
# ruff: noqa: E402
import importlib.util
import inspect
import sys


def load(name: str, filename: str):
    path = f"/tmp/torchfits-build/src/torchfits/cpp_src/{filename}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


load("torchfits._core", "_core.cpython-312-x86_64-linux-gnu.so")
load("torchfits._C", "_C.cpython-312-x86_64-linux-gnu.so")

from torchfits.data import FitsSpectrumDataset
from torchfits.data.multiband import FitsMultiBandDataset

mmap_default = (
    inspect.signature(FitsMultiBandDataset.__init__).parameters["mmap"].default
)
print("FitsMultiBandDataset mmap default:", repr(mmap_default))
print("docs/api-data.md table default: 'auto'")

try:
    FitsSpectrumDataset(["a.fits"], hdu=["B", "R"], ivar_hdu="IVAR")
    print("shared ivar_hdu: constructed")
except ValueError as exc:
    print("shared ivar_hdu:", type(exc).__name__, exc)

try:
    FitsSpectrumDataset(["a.fits"], hdu=["B", "R"], mask_hdu="MASK")
    print("shared mask_hdu: constructed")
except Exception as exc:
    print("shared mask_hdu:", type(exc).__name__, exc)
