"""Stale filesystem cache entry after a same-second source rewrite."""

# The built extension is loaded before torchfits is imported.
# ruff: noqa: E402
import importlib.util
import os
import sys
import tempfile
from pathlib import Path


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

import torch
import torchfits
from torchfits import _cache_store as store

root = Path(tempfile.mkdtemp())
src = root / "src.fits"
cache = root / "cache"
torchfits.write(src, torch.zeros(8, 8))
# Whole-second stamp, the value a second-resolution clock or touch stores.
stamp = 1_700_000_000_000_000_000
os.utime(src, ns=(stamp, stamp))
first = torchfits.stage(str(src), to=cache)
entry = Path(first.paths[0])
torchfits.write(src, torch.ones(8, 8), overwrite=True)
os.utime(src, ns=(stamp + 500_000_000, stamp + 500_000_000))
current = store.file_entry_is_current(str(src), entry)
second = torchfits.stage(str(src), to=cache)
print("sizes", src.stat().st_size, entry.stat().st_size)
print("mtime_ns", src.stat().st_mtime_ns, entry.stat().st_mtime_ns)
print("file_entry_is_current", current)
print("second_fetched", second.fetched)
print("cached_sum", float(torchfits.read(second.paths[0]).sum()))
print("source_sum", float(torchfits.read(str(src)).sum()))
os.utime(src, ns=(stamp + 2_000_000_000, stamp + 2_000_000_000))
print("next_second_current", store.file_entry_is_current(str(src), entry))
