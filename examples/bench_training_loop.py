"""Benchmark: is the GPU ever idle waiting for torchfits? ("GPU never idle")

For each reference training workload this script measures the training-step
time fed by

* a **perfect loader**: the same batches, pre-placed in device memory, and
* the **torchfits loader**: ``make_loader(..., device=...)`` reading FITS
  files from a warm local cache (the same files, read once before timing),

and reports ``ratio = torchfits step / perfect step``. The 1.4 target is a
ratio <= 1.05 on every workload with no more DataLoader workers than cores.

Reference workloads (synthetic FITS data, generated on the fly):

``cutout``   ResNet-18 on multi-band (3 x 64-128 px) cutouts, one MEF file per
             sample, labels from a header keyword.
``unet``     U-Net denoising 512 x 512 tiles cut from multi-extension CCD
             frames (``FitsCutoutDataset`` over the MEF extensions).
``spectra``  1-D CNN on spectra with inverse variance and a validity mask
             (``FitsSpectrumDataset(ivar_hdu=, mask_hdu=)``).
``catalog``  MLP on catalog rows selected with ``where=``
             (``FitsTableDataset``), and the same rows streamed as column
             chunks (``FitsTableIterableDataset(as_batches=True)``).

Usage::

    pixi run python examples/bench_training_loop.py                 # CPU sizes
    pixi run python examples/bench_training_loop.py --device cuda --size gpu \\
        --num-workers 8 --json results.json
    pixi run python examples/bench_training_loop.py --workload spectra --profile

``--size`` picks data and model sizes (``fast`` for CI smoke runs, ``cpu``,
``gpu`` for the full reference sizes); ``--width``, ``--batch-size``,
``--steps`` and ``--tile`` override single knobs. ``--profile`` adds a
single-process breakdown of where loader time goes (file reads, collation,
host-to-device copy, device transform). ``--json`` writes one record per
workload for torchfits-harness.

On a CPU the model and the loader share the same cores, so the ratio mostly
measures that contention; the GPU lanes are what the 1.4 gate reads. In
``TORCHFITS_EXAMPLE_FAST=1`` (CI) it runs every workload for a few steps.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import torchfits
from torchfits.data import (
    FitsCutoutDataset,
    FitsImageDataset,
    FitsSpectrumDataset,
    FitsTableDataset,
    FitsTableIterableDataset,
    make_loader,
)
from torchfits.data.prefetch import batch_to
from torchfits.hdu import HDUList, TableHDU, TensorHDU

WORKLOADS = ("cutout", "unet", "spectra", "catalog")

# Data and model sizes per preset. "gpu" is the reference size of the plan.
SIZES: dict[str, dict[str, Any]] = {
    "fast": dict(
        cutout_px=32, n_cutouts=48, cutout_width=8, tile=64, frame=128,
        n_frames=2, n_ccds=2, unet_width=4, nwave=256, n_spectra=48,
        spec_width=8, n_rows=4096, mlp_width=32, batch=16, steps=4, warmup=1,
    ),
    "cpu": dict(
        cutout_px=64, n_cutouts=512, cutout_width=16, tile=128, frame=512,
        n_frames=4, n_ccds=4, unet_width=8, nwave=4096, n_spectra=512,
        spec_width=16, n_rows=200_000, mlp_width=128, batch=64, steps=30,
        warmup=3,
    ),
    "gpu": dict(
        cutout_px=128, n_cutouts=4096, cutout_width=64, tile=512, frame=2048,
        n_frames=8, n_ccds=8, unet_width=64, nwave=4096, n_spectra=8192,
        spec_width=64, n_rows=2_000_000, mlp_width=512, batch=256, steps=200,
        warmup=20,
    ),
}  # fmt: skip

SEED = 1234


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


class _BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + (x if self.down is None else self.down(x)))


class ResNet18(nn.Module):
    """ResNet-18 (BasicBlock [2, 2, 2, 2]); ``width=64`` is the standard model."""

    def __init__(self, in_ch: int, n_classes: int, width: int = 64) -> None:
        super().__init__()
        w = [width, width * 2, width * 4, width * 8]
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, w[0], 7, 2, 3, bias=False),
            nn.BatchNorm2d(w[0]),
            nn.ReLU(),
            nn.MaxPool2d(3, 2, 1),
        )
        layers, cin = [], w[0]
        for i, cout in enumerate(w):
            stride = 1 if i == 0 else 2
            layers += [_BasicBlock(cin, cout, stride), _BasicBlock(cout, cout, 1)]
            cin = cout
        self.layers = nn.Sequential(*layers)
        self.head = nn.Linear(cin, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layers(self.stem(x))
        return self.head(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))


def _double_conv(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
    )


class UNet(nn.Module):
    """A four-level U-Net; ``width=64`` is the classic channel count."""

    def __init__(self, ch: int = 1, width: int = 64, depth: int = 4) -> None:
        super().__init__()
        widths = [width * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList()
        cin = ch
        for w in widths[:-1]:
            self.down.append(_double_conv(cin, w))
            cin = w
        self.mid = _double_conv(widths[-2], widths[-1])
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for w_hi, w in zip(reversed(widths[1:]), reversed(widths[:-1])):
            self.up.append(nn.ConvTranspose2d(w_hi, w, 2, stride=2))
            self.dec.append(_double_conv(2 * w, w))
        self.out = nn.Conv2d(widths[0], ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.out(x)


class SpecCNN(nn.Module):
    """1-D CNN classifier over (flux, sqrt(ivar)) channels, masked."""

    def __init__(self, n_classes: int, width: int = 64) -> None:
        super().__init__()
        layers, cin = [], 2
        for i in range(5):
            cout = width * min(2**i, 8)
            layers += [
                nn.Conv1d(cin, cout, 7, padding=3),
                nn.BatchNorm1d(cout),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ]
            cin = cout
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(cin, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x).mean(dim=-1))


class MLP(nn.Module):
    def __init__(self, n_in: int, n_classes: int, width: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# synthetic data
# ---------------------------------------------------------------------------


def _write_cutouts(root: str, cfg: dict[str, Any]) -> list[str]:
    rng = np.random.default_rng(SEED)
    px = cfg["cutout_px"]
    paths = []
    for i in range(cfg["n_cutouts"]):
        path = os.path.join(root, f"cutout_{i:05d}.fits")
        hdus: list[Any] = [TensorHDU(torch.empty(0))]
        for band in ("G", "R", "Z"):
            data = rng.normal(0.0, 1.0, (px, px)).astype(np.float32)
            header = {"EXTNAME": band, "CLASS": int(i % 10)}
            hdus.append(TensorHDU(torch.from_numpy(data), header))
        HDUList(hdus).write(path, overwrite=True)
        paths.append(path)
    return paths


def _write_frames(
    root: str, cfg: dict[str, Any]
) -> list[tuple[str, int, int, int, int]]:
    rng = np.random.default_rng(SEED + 1)
    frame, tile = cfg["frame"], cfg["tile"]
    specs = []
    for i in range(cfg["n_frames"]):
        path = os.path.join(root, f"frame_{i:03d}.fits")
        hdus: list[Any] = [TensorHDU(torch.empty(0))]
        for ccd in range(cfg["n_ccds"]):
            data = rng.normal(100.0, 5.0, (frame, frame)).astype(np.float32)
            hdus.append(TensorHDU(torch.from_numpy(data), {"EXTNAME": f"CCD{ccd}"}))
        HDUList(hdus).write(path, overwrite=True)
        for ccd in range(cfg["n_ccds"]):
            for y in range(0, frame - tile + 1, tile):
                for x in range(0, frame - tile + 1, tile):
                    specs.append((path, ccd + 1, x, y, tile))
    return specs


def _write_spectra(root: str, cfg: dict[str, Any]) -> list[str]:
    rng = np.random.default_rng(SEED + 2)
    n = cfg["nwave"]
    paths = []
    for i in range(cfg["n_spectra"]):
        path = os.path.join(root, f"spec_{i:05d}.fits")
        flux = rng.normal(1.0, 0.1, n).astype(np.float32)
        ivar = np.full(n, 100.0, np.float32)
        mask = (rng.random(n) > 0.02).astype(np.uint8)
        HDUList(
            [
                TensorHDU(torch.empty(0), {}),
                # label_key is read from the selected HDU (hdu="FLUX").
                TensorHDU(
                    torch.from_numpy(flux), {"EXTNAME": "FLUX", "CLASS": int(i % 5)}
                ),
                TensorHDU(torch.from_numpy(ivar), {"EXTNAME": "IVAR"}),
                TensorHDU(torch.from_numpy(mask), {"EXTNAME": "MASK"}),
            ]
        ).write(path, overwrite=True)
        paths.append(path)
    return paths


CATALOG_FEATURES = ["MAG_G", "MAG_R", "MAG_Z", "PARALLAX", "PMRA", "PMDEC", "RUWE"]


def _write_catalog(root: str, cfg: dict[str, Any]) -> str:
    rng = np.random.default_rng(SEED + 3)
    n = cfg["n_rows"]
    table: dict[str, Any] = {
        name: rng.normal(20.0, 1.5, n).astype(np.float32) for name in CATALOG_FEATURES
    }
    table["CLASS"] = rng.integers(0, 4, n).astype(np.int32)
    path = os.path.join(root, "catalog.fits")
    HDUList([TensorHDU(torch.empty(0)), TableHDU(table)]).write(path, overwrite=True)
    return path


# ---------------------------------------------------------------------------
# workloads: (loader factory, model, step function)
# ---------------------------------------------------------------------------


@dataclass
class Workload:
    name: str
    # make_loader(device_transform) -> iterable of device batches
    make_loader: Callable[[Any], Any]
    model: nn.Module
    loss: Callable[[nn.Module, Any], torch.Tensor]
    transform: Callable[[Any], Any] | None = None


def _cutout_workload(
    root: str, cfg: dict[str, Any], args: argparse.Namespace
) -> Workload:
    paths = _write_cutouts(root, cfg)
    ds = FitsImageDataset(paths, hdu=[1, 2, 3], label_key="CLASS")

    def stretch(x: torch.Tensor) -> torch.Tensor:
        return torch.asinh(x)

    def loader(transform: Any) -> Any:
        return make_loader(
            ds,
            batch_size=cfg["batch"],
            num_workers=args.num_workers,
            persistent_workers=args.num_workers > 0,
            drop_last=True,
            seed=SEED,
            device=args.device,
            device_transform=transform,
        )

    def loss(model: nn.Module, batch: Any) -> torch.Tensor:
        x, y = batch
        return F.cross_entropy(model(x), y)

    model = ResNet18(3, 10, width=args.width or cfg["cutout_width"])
    return Workload("cutout", loader, model, loss, stretch)


def _unet_workload(
    root: str, cfg: dict[str, Any], args: argparse.Namespace
) -> Workload:
    tile = args.tile or cfg["tile"]
    cfg = dict(cfg, tile=tile, frame=max(cfg["frame"], tile))
    specs = _write_frames(root, cfg)
    ds = FitsCutoutDataset(specs)

    def normalize(x: torch.Tensor) -> torch.Tensor:
        return (x - 100.0) / 5.0

    def loader(transform: Any) -> Any:
        return make_loader(
            ds,
            batch_size=max(1, cfg["batch"] // 16),
            num_workers=args.num_workers,
            persistent_workers=args.num_workers > 0,
            drop_last=True,
            seed=SEED,
            device=args.device,
            device_transform=transform,
        )

    def loss(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
        noisy = x + 0.1 * torch.randn_like(x)
        return F.mse_loss(model(noisy), x)

    model = UNet(1, width=args.width or cfg["unet_width"])
    return Workload("unet", loader, model, loss, normalize)


def _spectra_workload(
    root: str, cfg: dict[str, Any], args: argparse.Namespace
) -> Workload:
    paths = _write_spectra(root, cfg)
    ds = FitsSpectrumDataset(
        paths, hdu="FLUX", ivar_hdu="IVAR", mask_hdu="MASK", label_key="CLASS"
    )

    def features(p: dict[str, torch.Tensor]) -> torch.Tensor:
        m = p["mask"].to(p["flux"].dtype)
        return torch.stack([p["flux"] * m, torch.sqrt(p["ivar"]) * m], dim=1)

    def loader(transform: Any) -> Any:
        return make_loader(
            ds,
            batch_size=cfg["batch"],
            num_workers=args.num_workers,
            persistent_workers=args.num_workers > 0,
            drop_last=True,
            seed=SEED,
            device=args.device,
            device_transform=transform,
        )

    def loss(model: nn.Module, batch: Any) -> torch.Tensor:
        x, y = batch
        return F.cross_entropy(model(x), y)

    model = SpecCNN(5, width=args.width or cfg["spec_width"])
    return Workload("spectra", loader, model, loss, features)


def _catalog_features(
    rows: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.stack([rows[name] for name in CATALOG_FEATURES], dim=1)
    return (x - 20.0) / 1.5, rows["CLASS"].long()


def _catalog_workloads(
    root: str, cfg: dict[str, Any], args: argparse.Namespace
) -> list[Workload]:
    path = _write_catalog(root, cfg)
    cols = CATALOG_FEATURES + ["CLASS"]
    where = "MAG_G < 21.5 AND RUWE < 22"
    rows = FitsTableDataset(path, columns=cols, where=where, return_label=False)
    chunks = FitsTableIterableDataset(
        path, columns=cols, where=where, batch_size=cfg["batch"] * 4, as_batches=True
    )
    width = args.width or cfg["mlp_width"]

    def rows_loader(transform: Any) -> Any:
        return make_loader(
            rows,
            batch_size=cfg["batch"] * 4,
            num_workers=args.num_workers,
            persistent_workers=args.num_workers > 0,
            drop_last=True,
            seed=SEED,
            device=args.device,
            device_transform=transform,
        )

    def chunk_loader(transform: Any) -> Any:
        return make_loader(
            chunks,
            batch_size=None,
            num_workers=args.num_workers,
            persistent_workers=args.num_workers > 0,
            device=args.device,
            device_transform=transform,
        )

    def loss(model: nn.Module, batch: Any) -> torch.Tensor:
        x, y = batch
        return F.cross_entropy(model(x), y)

    n_in = len(CATALOG_FEATURES)
    return [
        Workload(
            "catalog_rows", rows_loader, MLP(n_in, 4, width), loss, _catalog_features
        ),
        Workload(
            "catalog_chunks", chunk_loader, MLP(n_in, 4, width), loss, _catalog_features
        ),
    ]


# ---------------------------------------------------------------------------
# timing
# ---------------------------------------------------------------------------


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device.startswith("mps"):
        torch.mps.synchronize()


def _cycle(loader: Any) -> Iterator[Any]:
    while True:
        yielded = False
        for batch in loader:
            yielded = True
            yield batch
        if not yielded:
            raise RuntimeError("loader yielded no batches; raise the data size")


@dataclass
class Result:
    workload: str
    device: str
    size: str
    batch_size: int
    num_workers: int
    steps: int
    perfect_step_ms: float
    loader_step_ms: float
    ratio: float
    loader_wait_frac: float
    perfect_step_ms_runs: list[float] = field(default_factory=list)
    loader_step_ms_runs: list[float] = field(default_factory=list)
    breakdown_us_per_batch: dict[str, float] = field(default_factory=dict)


def _batch_size_of(batch: Any) -> int:
    first = batch[0] if isinstance(batch, (tuple, list)) else batch
    if isinstance(first, dict):
        first = next(iter(first.values()))
    return int(first.shape[0])


def _time_steps(
    batches: Iterator[Any],
    step: Callable[[Any], None],
    steps: int,
    device: str,
) -> tuple[float, float]:
    """(seconds per step, fraction of the wall time spent waiting for data)."""
    _sync(device)
    wait = 0.0
    start = time.perf_counter()
    for _ in range(steps):
        t = time.perf_counter()
        batch = next(batches)
        wait += time.perf_counter() - t
        step(batch)
    _sync(device)
    total = time.perf_counter() - start
    return total / steps, wait / total


def _profile_loader(
    wl: Workload, args: argparse.Namespace, n_batches: int
) -> dict[str, float]:
    """Single-process breakdown of one loader batch, in microseconds.

    The workers that fed the training loop warmed their own read plans; this
    process warms its own with one untimed pass first.
    """
    loader = wl.make_loader(None)
    dl = getattr(loader, "loader", loader)
    ds, collate = dl.dataset, dl.collate_fn
    transform = wl.transform
    batch_sampler = dl.batch_sampler
    fetch = getattr(ds, "__getitems__", None) or (lambda idx: [ds[i] for i in idx])
    if batch_sampler is not None:
        for k, indices in enumerate(batch_sampler):
            if k >= n_batches:
                break
            collate(fetch(indices))
    read = coll = copy = xform = 0.0
    n = 0
    if batch_sampler is None:  # iterable dataset yielding ready batches
        it = iter(ds)
        for _ in range(n_batches):
            t0 = time.perf_counter()
            try:
                host = next(it)
            except StopIteration:
                break
            t1 = time.perf_counter()
            dev = batch_to(host, args.device)
            _sync(args.device)
            t2 = time.perf_counter()
            if transform is not None:
                transform(dev)
                _sync(args.device)
            t3 = time.perf_counter()
            read += t1 - t0
            copy += t2 - t1
            xform += t3 - t2
            n += 1
    else:
        for indices in batch_sampler:
            if n >= n_batches:
                break
            t0 = time.perf_counter()
            samples = fetch(indices)
            t1 = time.perf_counter()
            host = collate(samples)
            t2 = time.perf_counter()
            dev = batch_to(host, args.device)
            _sync(args.device)
            t3 = time.perf_counter()
            if transform is not None:
                payload = dev[0] if isinstance(dev, tuple) else dev
                transform(payload)
                _sync(args.device)
            t4 = time.perf_counter()
            read += t1 - t0
            coll += t2 - t1
            copy += t3 - t2
            xform += t4 - t3
            n += 1
    n = max(n, 1)
    return {
        "read": 1e6 * read / n,
        "collate": 1e6 * coll / n,
        "to_device": 1e6 * copy / n,
        "device_transform": 1e6 * xform / n,
    }


def run_workload(wl: Workload, args: argparse.Namespace, cfg: dict[str, Any]) -> Result:
    device = args.device
    torch.manual_seed(SEED)
    model = wl.model.to(device)
    if args.compile:
        model = torch.compile(model)  # type: ignore[assignment]
    opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)

    def step(batch: Any) -> None:
        opt.zero_grad(set_to_none=True)
        wl.loss(model, batch).backward()
        opt.step()

    def perfect_step(batch: Any) -> None:
        # The perfect loader hands over raw device batches; the step applies
        # the same device transform the torchfits loader applies after its
        # copy, so the two loops do the same device work.
        if wl.transform is not None:
            if isinstance(batch, tuple):
                batch = (wl.transform(batch[0]), batch[1])
            else:
                batch = wl.transform(batch)
        step(batch)

    steps = args.steps or cfg["steps"]
    warmup = cfg["warmup"]

    # Perfect loader: up to 64 distinct batches, read once and pre-placed on
    # the device. Reading them also warms the page cache and the read plans.
    raw = _cycle(wl.make_loader(None))
    perfect = [next(raw) for _ in range(min(steps, 64))]
    perfect_iter = (perfect[i % len(perfect)] for i in range(10**12))
    source = _cycle(wl.make_loader(wl.transform))
    for _ in range(warmup):
        perfect_step(next(perfect_iter))
        step(next(source))

    perfect_runs, loader_runs, waits = [], [], []
    for _ in range(args.repeats):  # interleaved
        p, _ = _time_steps(perfect_iter, perfect_step, steps, device)
        t, w = _time_steps(source, step, steps, device)
        perfect_runs.append(p * 1e3)
        loader_runs.append(t * 1e3)
        waits.append(w)
    p_med = statistics.median(perfect_runs)
    t_med = statistics.median(loader_runs)
    breakdown = _profile_loader(wl, args, min(steps, 20)) if args.profile else {}
    return Result(
        workload=wl.name,
        device=device,
        size=args.size,
        batch_size=_batch_size_of(perfect[0]),
        num_workers=args.num_workers,
        steps=steps,
        perfect_step_ms=p_med,
        loader_step_ms=t_med,
        ratio=t_med / p_med if p_med > 0 else math.nan,
        loader_wait_frac=statistics.median(waits),
        perfect_step_ms_runs=perfect_runs,
        loader_step_ms_runs=loader_runs,
        breakdown_us_per_batch=breakdown,
    )


def _fast_mode() -> bool:
    return os.environ.get("TORCHFITS_EXAMPLE_FAST", "").strip() in ("1", "true", "yes")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workload", choices=("all",) + WORKLOADS, default="all")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", choices=tuple(SIZES), default=None)
    parser.add_argument("--width", type=int, default=None, help="model width")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--tile", type=int, default=None, help="U-Net tile size")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=None, help="torch threads")
    parser.add_argument("--compile", action="store_true", help="torch.compile model")
    parser.add_argument("--profile", action="store_true", help="loader breakdown")
    parser.add_argument("--data-dir", default=None, help="keep data here")
    parser.add_argument("--json", default=None, help="write results here")
    args = parser.parse_args(argv)

    if args.size is None:
        args.size = (
            "fast" if _fast_mode() else ("cpu" if args.device == "cpu" else "gpu")
        )
    if _fast_mode():
        args.repeats = 1
    cfg = dict(SIZES[args.size])
    if args.batch_size:
        cfg["batch"] = args.batch_size
    if args.num_workers is None:
        args.num_workers = 0 if args.size == "fast" else min(4, os.cpu_count() or 1)
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("SKIP: --device cuda requested but CUDA is not available")
        return 0
    if args.device.startswith("mps") and not torch.backends.mps.is_available():
        print("SKIP: --device mps requested but MPS is not available")
        return 0

    tmp = None
    root = args.data_dir
    if root is None:
        tmp = tempfile.TemporaryDirectory(prefix="torchfits_bench_")
        root = tmp.name
    os.makedirs(root, exist_ok=True)

    chosen = WORKLOADS if args.workload == "all" else (args.workload,)
    results: list[Result] = []
    print(
        f"torchfits {torchfits.__version__} | torch {torch.__version__} | "
        f"device={args.device} size={args.size} workers={args.num_workers} "
        f"threads={torch.get_num_threads()}"
    )
    header = (
        f"{'workload':15s} {'batch':>5s} {'perfect ms':>11s} {'torchfits ms':>13s} "
        f"{'ratio':>6s} {'wait':>6s}"
    )
    print(header)
    try:
        for name in chosen:
            sub = os.path.join(root, name)
            os.makedirs(sub, exist_ok=True)
            if name == "cutout":
                workloads = [_cutout_workload(sub, cfg, args)]
            elif name == "unet":
                workloads = [_unet_workload(sub, cfg, args)]
            elif name == "spectra":
                workloads = [_spectra_workload(sub, cfg, args)]
            else:
                workloads = _catalog_workloads(sub, cfg, args)
            for wl in workloads:
                r = run_workload(wl, args, cfg)
                results.append(r)
                print(
                    f"{r.workload:15s} {r.batch_size:5d} {r.perfect_step_ms:11.2f} "
                    f"{r.loader_step_ms:13.2f} {r.ratio:6.3f} "
                    f"{100 * r.loader_wait_frac:5.1f}%"
                )
                if r.breakdown_us_per_batch:
                    parts = ", ".join(
                        f"{k} {v / 1e3:.2f} ms"
                        for k, v in r.breakdown_us_per_batch.items()
                    )
                    print(f"{'':15s} one-process loader batch: {parts}")
    finally:
        if tmp is not None:
            tmp.cleanup()

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump([asdict(r) for r in results], fh, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
