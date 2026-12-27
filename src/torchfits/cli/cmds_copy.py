"""``torchfits copy`` — byte-identical FITS copy (not an HDU rewrite).

With ``-e`` only the selected HDUs are copied, each byte for byte except
where an HDU changes role: an image extension that becomes the output's
first HDU is rewritten as a primary header (as ``imcopy 'in.fits[1]'``
does), a table first gets an empty primary in front of it, and a primary
image moved behind it becomes an IMAGE extension.
"""

from __future__ import annotations

import argparse
import shutil

from torchfits._io_engine.paths import (
    cfitsio_base_path,
    guard_fits_path,
    has_cfitsio_filter,
)

from .common import (
    Inputs,
    EXIT_OK,
    IoError,
    UsageError,
    add_file_jobs_arg,
    add_hdu_arg,
    hdu_out_of_range,
    is_remote_path,
    parse_hdu_list,
    reject_same_path,
    resolve_batch_io_pairs,
    resolve_file_jobs,
    run_file_jobs,
    staged_output,
)


def add_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "copy",
        help="byte-copy FITS file(s)",
        description=(
            "Exact binary copy of FITS file bytes (preserves CompImage tiles). "
            "Multiple inputs need --out-dir; -J fans out across files."
        ),
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="INPUT [OUTPUT], or multiple INPUTs with --out-dir",
    )
    parser.add_argument("-o", "--out", default=None, help="output FITS path")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="directory for outputs when copying multiple inputs",
    )
    add_hdu_arg(
        parser,
        help=(
            "copy only these HDUs, in this order (comma list; local inputs); "
            "default: the whole file"
        ),
    )
    add_file_jobs_arg(parser)
    parser.set_defaults(func=run)


def _copy_remote(src: str, output_path: str) -> None:
    lowered = src.lower()
    if lowered.startswith(("vos:", "vault:")):
        raise IoError(f"{src}: vos/vault remote copy is not supported")
    # Imported here: the HTTP stack costs every CLI start ~25 ms otherwise.
    from torchfits.http_util import http_open

    with http_open(src) as response, open(output_path, "wb") as dest:
        shutil.copyfileobj(response, dest)


def _empty_primary() -> bytes:
    from torchfits._io_engine._hdu_splice import _fixed_card, _pad_header

    return _pad_header(
        [
            _fixed_card("SIMPLE", "T", "file does conform to FITS standard"),
            _fixed_card("BITPIX", "8", "number of bits per data pixel"),
            _fixed_card("NAXIS", "0", "number of data axes"),
            _fixed_card("EXTEND", "T", "FITS dataset may contain extensions"),
        ]
    )


def _copy_hdus(src: str, output_path: str, wanted: list[int]) -> None:
    """Write the HDUs ``wanted`` of local ``src`` (in that order) to output."""
    from torchfits._io_engine._hdu_splice import (
        _copy_range,
        header_has_card,
        image_extension_as_primary,
        open_fits_bytes,
        primary_as_image_extension,
        scan_hdus,
        xtension_of,
    )
    from torchfits._io_engine.checksum_api import write_checksums

    inputs = Inputs(src)
    hdus = scan_hdus(src)
    for idx in wanted:
        if idx < 0 or idx >= len(hdus):
            raise hdu_out_of_range(src, idx, len(hdus))
    pieces: list[tuple[bytes, int, int]] = []
    restamp: list[int] = []
    if wanted[0] != 0 and xtension_of(hdus[wanted[0]][3]) != "IMAGE":
        pieces.append((_empty_primary(), 0, 0))
    for idx in wanted:
        _start, data_start, end, raw = hdus[idx]
        header = raw
        if not pieces and idx != 0:
            header = image_extension_as_primary(raw)
        elif pieces and idx == 0:
            try:
                header = primary_as_image_extension(raw)
            except ValueError as exc:
                raise UsageError(f"{src}: -e: {exc}") from exc
        if header is not raw and header_has_card(raw, "CHECKSUM", "DATASUM"):
            restamp.append(len(pieces))
        pieces.append((header, data_start, end))
    with staged_output(output_path) as temp_path:
        with open(temp_path, "wb") as dst, open_fits_bytes(src) as fh:
            for header, data_start, end in pieces:
                dst.write(header)
                _copy_range(fh, dst, data_start, end)
        inputs.check()
        for index in restamp:
            write_checksums(temp_path, hdu=index)


def _copy_one(pair: tuple[str, str], hdu: str | None = None) -> None:
    input_path, output_path = pair
    if has_cfitsio_filter(input_path):
        raise UsageError(
            f"{input_path}: copy does not apply [...] sections; select "
            "HDUs with -e, an image section with cutout, rows or columns with "
            "convert"
        )
    reject_same_path(input_path, output_path)
    src = cfitsio_base_path(input_path)
    wanted = parse_hdu_list(hdu)
    try:
        guard_fits_path(src)
        if wanted is not None:
            if is_remote_path(src):
                raise UsageError(
                    f"{input_path}: -e needs a local file; copy the whole file first"
                )
            _copy_hdus(src, output_path, wanted)
            return
        # Byte copy into a temp file published only when complete, so a failed
        # (e.g. interrupted remote) copy never truncates or half-writes OUTPUT.
        with staged_output(output_path, gzip_gz=False) as temp_path:
            if is_remote_path(src):
                _copy_remote(src, temp_path)
            else:
                inputs = Inputs(src)
                shutil.copy2(src, temp_path)
                inputs.check()
    except (UsageError, IoError):
        raise
    except Exception as exc:
        from torchfits.http_util import HttpBlockedError

        if isinstance(exc, HttpBlockedError):
            raise IoError(str(exc)) from exc
        raise IoError(f"{input_path}: {exc}") from exc


def run(args: argparse.Namespace) -> int:
    pairs = resolve_batch_io_pairs(
        [str(p) for p in args.paths],
        out=args.out,
        out_dir=args.out_dir,
        refuse_same_path=True,
    )
    file_jobs = resolve_file_jobs(int(args.file_jobs), len(pairs))
    run_file_jobs(pairs, lambda pair: _copy_one(pair, args.hdu), file_jobs)
    return EXIT_OK
