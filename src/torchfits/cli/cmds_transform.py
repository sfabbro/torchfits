"""``torchfits transform`` — apply a named torchfits.transforms class."""

from __future__ import annotations

import argparse
import inspect
import math
from typing import Any

import torchfits
from torchfits._errors import HDUNotFoundError
from torchfits._io_engine.one_version import of_one_version
from torchfits.hdu import Header

from .common import (
    EXIT_OK,
    IoError,
    UsageError,
    add_file_jobs_arg,
    add_hdu_arg,
    add_jobs_arg,
    configure_torch_jobs,
    resolve_batch_io_pairs,
    resolve_file_jobs,
    run_file_jobs,
)

CLI_TRANSFORM_NAMES = (
    "AffineTransform",
    "ArcsinhStretch",
    "AsymmetricSigmaClip",
    "BackgroundSubtract",
    "GlobalScalarNorm",
    "InterquantileScale",
    "LogStretch",
    "MeshBackgroundSubtract",
    "MinMaxNormalize",
    "PercentileClipNormalize",
    "RobustNormalize",
    "SigmaClip",
    "SigmaNormalize",
    "SqrtStretch",
    "ZScaleNormalize",
)


# Transforms whose output is in the input's physical unit (an offset or a
# replacement of outliers by a statistic of the same data). Every other CLI
# transform rescales or stretches the data, so its output has no BUNIT.
_BUNIT_PRESERVING = frozenset(
    {"BackgroundSubtract", "MeshBackgroundSubtract", "SigmaClip", "AsymmetricSigmaClip"}
)


def _keeps_bunit(name: str, transform: Any) -> bool:
    if name == "AffineTransform":
        # flux * scale + offset keeps the unit only for scale == 1.
        return float(getattr(transform, "scale", 0.0)) == 1.0
    return name in _BUNIT_PRESERVING


def _coerce_transform_kwarg_value(raw: str) -> bool | int | float | str:
    """Coerce a ``key=val`` string value to bool/int/float, else leave as str."""
    lowered = raw.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def _parse_transform_spec(spec: str) -> tuple[str, dict[str, Any]]:
    """Split ``Name`` or ``Name:key=val,key2=val2`` into (name, kwargs)."""
    name, sep, kwargs_str = spec.partition(":")
    if not sep:
        return name, {}
    kwargs: dict[str, Any] = {}
    for piece in kwargs_str.split(","):
        piece = piece.strip()
        if not piece:
            continue
        key, eq, value = piece.partition("=")
        key = key.strip()
        if not eq or not key:
            raise UsageError(f"invalid --name kwarg (expected key=val): {piece!r}")
        if key in kwargs:
            raise UsageError(f"duplicate --name kwarg: {key}")
        kwargs[key] = _coerce_transform_kwarg_value(value.strip())
    return name, kwargs


def add_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "transform",
        help="apply a torchfits.transforms class",
        description=(
            "Apply a registered image transform. Multiple inputs need --out-dir; "
            "-j = torch threads; -J = file workers. Available names: "
            + ", ".join(CLI_TRANSFORM_NAMES)
        ),
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="INPUT [OUTPUT], or multiple INPUTs with --out-dir",
    )
    parser.add_argument(
        "--name",
        required=True,
        help=(
            "transform class name; append :key=val,key2=val2 to pass "
            "bool/int/float/string constructor kwargs, e.g. ArcsinhStretch:a=2.0; "
            "choices: " + ", ".join(CLI_TRANSFORM_NAMES)
        ),
    )
    add_hdu_arg(parser, type=int, help="source HDU index (default: the first image)")
    parser.add_argument("-o", "--out", default=None, help="output FITS path")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="directory for outputs when transforming multiple inputs",
    )
    add_jobs_arg(parser)
    add_file_jobs_arg(parser)
    parser.set_defaults(func=run)


def _build_transform(name_spec: str) -> tuple[str, Any]:
    import torchfits.transforms as tf_transforms

    name, kwargs = _parse_transform_spec(name_spec)
    if name not in CLI_TRANSFORM_NAMES:
        raise UsageError(
            f"unknown transform: {name}; choose from {', '.join(CLI_TRANSFORM_NAMES)}"
        )
    cls = getattr(tf_transforms, name)
    if kwargs:
        valid_params = set(inspect.signature(cls).parameters)
        unknown = sorted(set(kwargs) - valid_params)
        if unknown:
            raise UsageError(f"unknown kwarg(s) for {name}: {unknown}")
    try:
        return name, cls(**kwargs)
    except Exception as exc:
        raise UsageError(f"invalid {name} constructor: {exc}") from exc


def _read_image(path: str, hdu: int | None) -> tuple[Any, Any]:
    # A compressed file begins with an HDU without data.
    which = "auto" if hdu is None else hdu
    image = torchfits.read_tensor(path, hdu=which)
    if not math.prod(image.shape):
        where = "" if hdu is None else f" in HDU {hdu}"
        raise IoError(f"{path}: no pixels{where}; name an image with -e")
    return image, torchfits.read_header(path, which)


def _transform_one(
    pair: tuple[str, str],
    *,
    name: str,
    transform: Any,
    hdu: int | None,
) -> None:
    import torch

    from torchfits._io_engine._hdu_rewrite import without_storage_cards

    input_path, output_path = pair
    try:
        tensor, header = of_one_version(input_path, _read_image, input_path, hdu)
        if not isinstance(tensor, torch.Tensor):
            raise IoError(f"{input_path}: read_tensor did not return a tensor")
        if not tensor.is_floating_point():
            # float32 holds every 8- and 16-bit integer, not int32 16777217.
            wide = tensor.element_size() > 2
            tensor = tensor.to(torch.float64 if wide else torch.float32)
        result = transform(tensor)
        if not isinstance(result, torch.Tensor):
            raise IoError(f"{name} did not return a tensor")
        if result.is_floating_point():
            # Keep descriptive/positional keys (EXTNAME, WCS, OBJECT, ...) but
            # drop storage-convention keys that describe the ORIGINAL payload
            # and would make readers misinterpret the transformed bytes
            # (same rule as _hdu_rewrite.replace_hdu's preserve path).
            header = without_storage_cards(header)
        if not _keeps_bunit(name, transform) and "BUNIT" in header:
            # Normalized or stretched values are no longer in BUNIT.
            header = Header(header)
            del header["BUNIT"]
        torchfits.write_tensor(output_path, result, header=header, overwrite=True)
    except UsageError:
        raise
    except IoError:
        raise
    except HDUNotFoundError as exc:
        # An -e index the file does not have is a usage error (exit 2), as
        # in every other subcommand; the message names the file and HDU.
        raise UsageError(str(exc)) from exc
    except Exception as exc:
        raise IoError(f"{input_path}: {exc}") from exc


def run(args: argparse.Namespace) -> int:
    pairs = resolve_batch_io_pairs(
        [str(p) for p in args.paths],
        out=args.out,
        out_dir=args.out_dir,
        refuse_same_path=True,
    )
    name, transform = _build_transform(args.name)
    file_jobs = resolve_file_jobs(int(args.file_jobs), len(pairs))
    configure_torch_jobs(int(args.jobs))

    # Transforms may carry per-call state (_last_state/_last_mask). With
    # multi-file fan-out, give every worker its own instance so concurrent
    # invocations never share mutable state.
    if file_jobs > 1:
        transform = None
    run_file_jobs(
        pairs,
        lambda pair: _transform_one(
            pair,
            name=name,
            transform=transform
            if transform is not None
            else _build_transform(args.name)[1],
            hdu=args.hdu,
        ),
        file_jobs,
        torch_runtime=True,
    )
    return EXIT_OK
