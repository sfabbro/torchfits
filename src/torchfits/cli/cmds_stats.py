"""``torchfits stats`` — basic image statistics."""

from __future__ import annotations

import argparse
from typing import Any

from torchfits import _native

import torchfits
import torchfits.io
from torchfits._io_engine.one_version import of_one_version

from .common import (
    EXIT_OK,
    CliError,
    IoError,
    add_emit_format_args,
    add_file_jobs_arg,
    add_hdu_arg,
    add_jobs_arg,
    configure_torch_jobs,
    emit_records,
    header_extname,
    hdu_type_name,
    resolve_emit_format,
    resolve_file_jobs,
    resolve_paths,
    run_file_jobs,
    selected_hdu_indices,
)


def add_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "stats",
        help="image min/max/mean/std/median of finite pixels",
        description=(
            "Image min/max/mean/std/median over finite pixels, in float64; "
            "NaN/inf/BLANK pixels are excluded and counted in nbad. "
            "The median is the midpoint median (numpy/IRAF). "
            "-j = PyTorch intra-op threads; -J = parallel file workers."
        ),
    )
    parser.add_argument("paths", nargs="*", help="FITS file paths")
    parser.add_argument(
        "--stdin", action="store_true", help="read paths from stdin (one per line)"
    )
    add_hdu_arg(parser)
    add_emit_format_args(parser)
    add_jobs_arg(parser)
    add_file_jobs_arg(parser)
    parser.set_defaults(func=run)


def _pixel_stats(image: Any) -> dict[str, Any]:
    """min/max/mean/std/median over the finite pixels, in float64.

    Non-finite pixels (NaN, +-inf, and integer ``BLANK`` pixels, which the
    reader returns as NaN) are excluded and counted in ``nbad``; one NaN
    would otherwise poison every statistic. Integer images report exact
    integer ``min`` / ``max``. The median is the conventional midpoint median
    (numpy / IRAF): the mean of the two middle values for an even count, not
    the lower one. An image without a finite pixel has no statistics: every
    one is NaN, which ``-f json`` and ``jsonl`` serialize as null.
    """
    statistics = _native.image_statistics(image)
    assert statistics is not None  # it knows all types that an image can have
    nbad, *found = statistics
    names = ("min", "max", "mean", "std", "median")
    values = [float("nan") if value is None else value for value in found]
    return {"nbad": nbad, **dict(zip(names, values))}


def _stats_one(path: str, hdu: str | None) -> list[dict[str, Any]]:
    return of_one_version(path, _stats_now, path, hdu)


def _stats_now(path: str, hdu: str | None) -> list[dict[str, Any]]:
    from torchfits._native_arrays import plain_export

    try:
        with torchfits.open(path) as hdul:
            indices = selected_hdu_indices(len(hdul), hdu, path=path)
            headers = {index: hdul[index].header for index in indices}
            types = {
                index: hdu_type_name(headers[index], hdul[index]) for index in indices
            }
    except CliError:
        raise
    except Exception as exc:
        raise IoError(f"{path}: {exc}") from exc
    records: list[dict[str, Any]] = []
    for index in indices:
        if types[index] != "IMAGE":
            continue
        try:
            with plain_export():
                tensor = torchfits.io.read_tensor(path, hdu=index)
        except CliError:
            raise
        except Exception as exc:
            raise IoError(f"{path}:{index} {exc}") from exc
        header = headers[index]
        records.append(
            {
                "file": path,
                "hdu": index,
                "name": header_extname(header, index),
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype).replace("torch.", ""),
                **_pixel_stats(tensor),
            }
        )
    return records


def run(args: argparse.Namespace) -> int:
    paths = resolve_paths(args.paths, use_stdin=args.stdin)
    file_jobs = resolve_file_jobs(int(args.file_jobs), len(paths))
    configure_torch_jobs(int(args.jobs))
    chunks = run_file_jobs(
        paths,
        lambda path: _stats_one(path, args.hdu),
        file_jobs,
    )
    records = [record for chunk in chunks for record in chunk]
    emit_records(records, format=resolve_emit_format(args))
    return EXIT_OK
