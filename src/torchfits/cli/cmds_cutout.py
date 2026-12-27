"""``torchfits cutout`` — read a pixel subset and write FITS."""

from __future__ import annotations

import argparse
import re
from typing import Any

import torchfits
import torchfits.io
from torchfits._errors import HDUNotFoundError
from torchfits._io_engine.one_version import of_one_version
from torchfits._io_engine.paths import has_cfitsio_filter

from .common import (
    EXIT_OK,
    IoError,
    UsageError,
    add_file_jobs_arg,
    compressed_image_geometry,
    drop_data_range_cards,
    add_hdu_arg,
    resolve_batch_io_pairs,
    resolve_file_jobs,
    run_file_jobs,
)


def add_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "cutout",
        help="extract a pixel box to a FITS file",
        description=(
            "Pixel box extraction. Multiple inputs need --out-dir and a shared "
            "--box, or each path has its own section of pixels, as in "
            "'image.fits[10:100,20:200]' (x and y, 1-based, both ends "
            "included); -J fans out."
        ),
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help=(
            "INPUT [OUTPUT], or multiple INPUTs with --out-dir; "
            "each may end in a section of pixels, such as '[10:100,20:200]'"
        ),
    )
    parser.add_argument("-o", "--out", default=None, help="output FITS path")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="directory for outputs when cutting multiple inputs",
    )
    add_hdu_arg(parser, type=int, help="source HDU index (default: the first image)")
    parser.add_argument(
        "--box",
        default=None,
        help="alt pixel box x1,y1,x2,y2 (0-based half-open); "
        "not for a path that has a section of pixels",
    )
    add_file_jobs_arg(parser)
    parser.set_defaults(func=run)


def _parse_box(raw: str) -> tuple[int, int, int, int]:
    parts = [piece.strip() for piece in raw.split(",")]
    if len(parts) != 4:
        raise UsageError("--box requires x1,y1,x2,y2")
    try:
        x1, y1, x2, y2 = (int(part) for part in parts)
    except (TypeError, ValueError) as exc:
        raise UsageError("--box values must be integers") from exc
    if x1 < 0 or y1 < 0:
        raise UsageError("--box coordinates must be non-negative")
    if x1 >= x2 or y1 >= y2:
        raise UsageError("--box selects no pixels (need x1 < x2, y1 < y2)")
    return x1, y1, x2, y2


def _plane_shape(header: object) -> tuple[int, int] | None:
    """Trailing ``(height, width)`` plane of an image header, if it has one.

    ``--box`` addresses the last two axes (see ``read_subset`` on 3D+ cubes),
    so a cube is checked on its trailing plane. HDUs without a 2-D plane
    return ``None`` and are left to the reader, rather than being refused
    here on a shape this check cannot vouch for.
    """
    # A tile-compressed HDU's NAXIS1/NAXIS2 describe the tile table; the
    # image geometry lives in ZNAXIS* (returned row-major: width last).
    geometry = compressed_image_geometry(header)
    if geometry is not None:
        shape = geometry[0]
        if len(shape) < 2 or shape[-1] <= 0 or shape[-2] <= 0:
            return None
        return shape[-2], shape[-1]
    if "TFIELDS" in header:  # type: ignore[operator]
        return None  # a table
    try:
        if int(header.get("NAXIS", 0)) < 2:  # type: ignore[attr-defined]
            return None
        width = int(header.get("NAXIS1", 0))  # type: ignore[attr-defined]
        height = int(header.get("NAXIS2", 0))  # type: ignore[attr-defined]
    except (TypeError, ValueError, AttributeError):
        return None
    if width <= 0 or height <= 0:
        return None
    return height, width


def _check_box_intersects_image(
    box: tuple[int, int, int, int], header: object, *, path: str, hdu: int
) -> None:
    """Refuse a ``--box`` that lands wholly outside the image.

    A box running off one edge is documented to clamp to the overlap, but a
    box with no overlap at all would otherwise write a valid-looking 0x0
    image and exit 0 -- the same "selects no pixels" condition ``_parse_box``
    already refuses for a degenerate box. ``stats`` renders such a file as
    all-NaN, so the empty product would flow downstream silently.
    """
    plane = _plane_shape(header)
    if plane is None:
        return
    height, width = plane
    x1, y1, _x2, _y2 = box
    # _parse_box already guaranteed x1 < x2, y1 < y2 and x1, y1 >= 0, so a
    # non-empty intersection reduces to the box starting inside the plane.
    if x1 >= width or y1 >= height:
        raise UsageError(
            f"{path}:{hdu}: --box {box[0]},{box[1]},{box[2]},{box[3]} lies "
            f"outside the {width}x{height} image (selects no pixels)"
        )


_CRPIX_XY = re.compile(r"^CRPIX([12])([A-Z]?)$")


def _shift_crpix(header: Any, x1: int, y1: int) -> None:
    """Move ``CRPIX1``/``CRPIX2`` (and alternate ``CRPIXna``) to the cutout.

    The reference pixel is 1-based in the source frame; a cutout starting at
    0-based ``(x1, y1)`` moves it by ``-x1`` / ``-y1``, exactly what CFITSIO
    does to the header of an image section.
    """
    for key in list(header.keys()):
        match = _CRPIX_XY.match(str(key))
        if match is None:
            continue
        try:
            value = float(header[key])
        except (TypeError, ValueError):
            continue
        header[key] = value - (x1 if match.group(1) == "1" else y1)


def _first_image(path: str) -> int:
    from torchfits._io_engine._hdu_lookup import call_with_lookup
    from torchfits._io_engine.hdu_api import autodetect_hdu

    return call_with_lookup(path, None, autodetect_hdu, path)


def _read_box(path: str, hdu: int, box: tuple[int, int, int, int]) -> tuple[Any, Any]:
    """Header and pixel box of one image HDU.

    An http(s) or object-store URL is read partially: its headers by Range
    requests, then only the rows (or compressed tiles) the box needs; a file
    that cannot be read that way (gzip, no Range support, VOSpace) is
    downloaded once and read locally.
    """
    from torchfits._io_engine.paths import is_remote_read_url

    # Cheap prefix test first: torchfits.data (the remote helpers' package)
    # imports torch, which a local cutout never needs.
    if not is_remote_read_url(path):
        header = torchfits.read_header(path, hdu)
        _check_box_intersects_image(box, header, path=path, hdu=hdu)
        return header, torchfits.io.read_subset(path, hdu, *box)

    from torchfits.data.remote import is_remote_url, resolve_local_path

    if is_remote_url(path):
        from torchfits._io_engine.remote_partial import (
            ensure_subset,
            is_partial_url,
            localize_headers,
            partial_enabled,
        )

        local = (
            localize_headers(path)
            if partial_enabled() and is_partial_url(path)
            else None
        )
        if local is None:
            path = resolve_local_path(path)
        else:
            index = local.resolve(hdu)
            header = torchfits.read_header(local.path, index)
            _check_box_intersects_image(box, header, path=path, hdu=hdu)
            ensure_subset(local, index, *box)
            return header, torchfits.io.read_subset(local.path, index, *box)
    header = torchfits.read_header(path, hdu)
    _check_box_intersects_image(box, header, path=path, hdu=hdu)
    return header, torchfits.io.read_subset(path, hdu, *box)


def _cutout_one(
    pair: tuple[str, str],
    *,
    hdu: int | None,
    box: str | None,
) -> None:
    input_path, output_path = pair
    sectioned = has_cfitsio_filter(input_path)
    if sectioned and box is not None:
        raise UsageError(
            "pass either a section of pixels in the path or --box, not both"
        )
    if sectioned and hdu:
        # A bare section is one of the primary HDU, as in CFITSIO; -e N would be
        # silently ignored (or fail on a dataless primary).
        raise UsageError(
            f"-e {hdu} cannot be combined with an image section; put the "
            "extension in the path instead, e.g. 'image.fits[1][101:256,101:256]'"
        )
    if not sectioned and box is None:
        raise UsageError(
            "cutout needs a section of pixels in the path "
            "(e.g. image.fits[10:100,20:200]) or --box x1,y1,x2,y2"
        )
    from torchfits._io_engine._hdu_rewrite import without_storage_cards
    from torchfits._io_engine.paths import is_remote_read_url
    from torchfits._native_arrays import is_floating, numpy_export

    try:
        # The pixels only move between files: read them as numpy (the same
        # decoded buffer a tensor would wrap), so cutout never imports torch.
        with numpy_export():
            if sectioned:
                # One call, so that both are of one version of the file.
                pixels, header = torchfits.io.read_tensor(
                    input_path, hdu=0, return_header=True
                )
            else:
                assert box is not None  # guarded above
                x1, y1, x2, y2 = _parse_box(box)

                def read() -> tuple[Any, Any]:
                    index = hdu
                    if index is None:
                        # A compressed file begins with an HDU without data.
                        is_remote = is_remote_read_url(input_path)
                        index = 0 if is_remote else _first_image(input_path)
                    return _read_box(input_path, index, (x1, y1, x2, y2))

                header, pixels = of_one_version(input_path, read)
                # Keep the stamp on the sky, as CFITSIO does for a section.
                _shift_crpix(header, x1, y1)
        drop_data_range_cards(header)
        if is_floating(pixels):
            # The pixels are physical values: the source scale would apply
            # to them a second time when the cutout is read, and BLANK and
            # the checksums describe the source's stored bytes.
            header = without_storage_cards(header)
        torchfits.io.write(output_path, pixels, header=header, overwrite=True)
    except UsageError:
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
    file_jobs = resolve_file_jobs(int(args.file_jobs), len(pairs))
    run_file_jobs(
        pairs,
        lambda pair: _cutout_one(pair, hdu=args.hdu, box=args.box),
        file_jobs,
    )
    return EXIT_OK
