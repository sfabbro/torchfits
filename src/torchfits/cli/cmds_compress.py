"""``torchfits compress`` / ``decompress`` — tile-compressed FITS I/O."""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import threading
from pathlib import Path
from collections.abc import Iterator
from typing import Any

import torchfits
import torchfits.io
from torchfits._compression import STREAMED, open_wrapped, sniff
from torchfits._fits_structure import BINARY_TABLE_XTENSIONS, axis_count
from torchfits._io_engine._tile_compression import (
    QUANTIZE_METHODS,
    compression_options,
    resolve_tile_dims,
)
from torchfits._io_engine.paths import cfitsio_base_path
from torchfits._table import ztable

from .common import (
    Inputs,
    EXIT_OK,
    IoError,
    UsageError,
    add_emit_format_args,
    emit_records,
    is_remote_path,
    native_progress,
    resolve_emit_format,
    add_file_jobs_arg,
    add_hdu_arg,
    add_jobs_arg,
    add_split_arg,
    configure_torch_jobs,
    ensure_unique_basenames,
    _hdu_width,
    _header_truthy,
    ensure_unique_split_stems,
    hdu_type_name,
    is_compressed_image_header,
    reject_same_path,
    reject_input_output_overlap,
    staged_output,
    resolve_batch_io_pairs,
    resolve_file_jobs,
    run_file_jobs,
    selected_hdu_indices,
)
from .._numpy import np

_CODECS = ("GZIP_1", "GZIP_2", "RICE_1", "HCOMPRESS_1", "PLIO_1", "BZIP2_1")
_TABLE_XTENSIONS = BINARY_TABLE_XTENSIONS | {"TABLE"}


def _add_shared_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "paths",
        nargs="+",
        help="INPUT [OUTPUT], or multiple INPUTs with --out-dir",
    )
    parser.add_argument("-o", "--out", default=None, help="output FITS path")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="directory for outputs (required for multiple inputs or --split hdu)",
    )
    add_split_arg(parser)
    add_hdu_arg(
        parser,
        help="comma-separated HDU indices (default: all; with --split hdu)",
    )
    add_jobs_arg(parser)
    add_file_jobs_arg(parser)
    parser.add_argument(
        "-F",
        "--in-place",
        action="store_true",
        help=(
            "rewrite each INPUT under its own name, atomically (like fpack / "
            "funpack -F); takes one or more INPUTs and no output"
        ),
    )
    parser.add_argument(
        "-D",
        "--delete-input",
        action="store_true",
        help=(
            "delete each INPUT once its output is complete (like fpack / funpack -D)"
        ),
    )


def add_compress_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    parser = subparsers.add_parser(
        "compress",
        help="write tile-compressed FITS",
        description=(
            "Tile-compress image HDUs (lossless GZIP_1 by default). "
            "-j = PyTorch intra-op threads; -J = parallel file workers. "
            "Use --split hdu --out-dir for one file per image HDU; "
            "RICE_1, GZIP_2, HCOMPRESS_1, and BZIP2_1 are lossy for floats; "
            "PLIO_1 rejects floats."
        ),
    )
    _add_shared_args(parser)
    parser.add_argument(
        "--algorithm",
        choices=_CODECS,
        default="GZIP_1",
        help=(
            "codec (default: GZIP_1, lossless for integers and floats); "
            "other codecs quantize floats, as fpack does, and are lossy"
        ),
    )
    parser.add_argument(
        "-t",
        "--tile",
        default=None,
        metavar="N1,N2,...",
        help=(
            "tile size per axis in FITS order (NAXIS1 first), like fpack -t; "
            "omitted axes get 1, -1 = whole axis (write --tile=-1,-1). "
            "Default: one image row per tile (16 rows for HCOMPRESS_1)"
        ),
    )
    parser.add_argument(
        "-q",
        "--quantize-level",
        type=float,
        default=None,
        metavar="Q",
        help=(
            "float quantization, like fpack -q: Q > 0 = noise sigma / Q step, "
            "Q < 0 = absolute step |Q|, 0 = lossless (GZIP_1/GZIP_2 only). "
            "Default: lossless for GZIP_1, 4 otherwise"
        ),
    )
    parser.add_argument(
        "--quantize-method",
        choices=sorted(QUANTIZE_METHODS),
        default=None,
        help="float quantization dithering (default: subtractive_dither_1)",
    )
    parser.add_argument(
        "--dither-seed",
        type=int,
        default=None,
        metavar="N",
        help="dither seed 1..10000 for reproducible output (default: from the clock)",
    )
    parser.add_argument(
        "--int-to-float",
        action="store_true",
        help=(
            "compress integer images as quantized floats, like fpack -i2f "
            "(lossy; output images become BITPIX=-32; default level 4)"
        ),
    )
    tables = parser.add_mutually_exclusive_group()
    tables.add_argument(
        "--table",
        action="store_true",
        help=(
            "also tile-compress binary tables (lossless, like fpack -table; "
            "per-column codecs as fpack picks them)"
        ),
    )
    tables.add_argument(
        "--table-only",
        action="store_true",
        help=(
            "tile-compress binary tables only and copy every other HDU "
            "unchanged (like fpack -tableonly)"
        ),
    )
    parser.add_argument(
        "--table-rows",
        type=int,
        default=None,
        metavar="N",
        help="rows per table tile (default: about 10 MB of rows, as fpack)",
    )
    parser.add_argument(
        "-T",
        "--test",
        action="store_true",
        help=(
            "write nothing: compress each INPUT with every codec (with -t/-q "
            "and the other options) and report its ratio and time (like "
            "fpack -T); --format json/jsonl for records"
        ),
    )
    add_emit_format_args(parser)
    parser.set_defaults(func=run_compress)


def add_decompress_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    parser = subparsers.add_parser(
        "decompress",
        help="write uncompressed FITS",
        description=(
            "Expand tile-compressed image and table HDUs. "
            "-j = PyTorch intra-op threads; -J = parallel file workers. "
            "Use --split hdu --out-dir for one file per image HDU."
        ),
    )
    _add_shared_args(parser)
    parser.set_defaults(func=run_decompress)


def _fz_name(name: str) -> str:
    """``--out-dir`` name of a compressed output: ``x.fits`` -> ``x.fits.fz``."""
    return name if name.lower().endswith(".fz") else f"{name}.fz"


def _unfz_name(name: str) -> str:
    """``--out-dir`` name of an expanded output: ``x.fits.fz`` -> ``x.fits``."""
    return name[:-3] if name.lower().endswith(".fz") and len(name) > 3 else name


def _resolve_file_pairs(
    args: argparse.Namespace, *, compress: bool
) -> list[tuple[str, str]]:
    # Shared resolver in common.py owns the INPUT [OUTPUT] / -o / --out-dir
    # matrix (including basename collision checks and CFITSIO-section naming).
    # --out-dir names follow fpack / funpack: compress adds ".fz", decompress
    # drops it.
    return resolve_batch_io_pairs(
        [str(p) for p in args.paths],
        out=args.out,
        out_dir=args.out_dir,
        refuse_same_path=True,
        out_name=_fz_name if compress else _unfz_name,
    )


# Cards a tile-compressed HDU uses to remember the uncompressed HDU's
# required keywords (CFITSIO imcomp_copy_comp2img). They mean nothing in an
# uncompressed HDU and must not leak into decompressed output.
_RESTORE_CARDS = (
    "ZSIMPLE",
    "ZTENSION",
    "ZEXTEND",
    "ZBLOCKED",
    "ZPCOUNT",
    "ZGCOUNT",
    "ZHECKSUM",
    "ZDATASUM",
)


def _naxis_has_data(header: Any) -> bool:
    try:
        naxis = int(header.get("NAXIS", 0))
        return naxis > 0 and all(
            int(header.get(f"NAXIS{axis}", 0)) > 0 for axis in range(1, naxis + 1)
        )
    except (TypeError, ValueError):
        return False


def _refresh_checksums(path: str, hdu: int) -> None:
    header = torchfits.read_header(path, hdu)
    if "CHECKSUM" in header or "DATASUM" in header:
        torchfits.write_checksums(path, hdu)
        torchfits.io._invalidate_path_caches(path)


_QUANTIZE_OPTIONS = ("quantize_level", "quantize_method", "dither_seed")


def _cli_option_names(message: str) -> str:
    """Spell library keyword names in a validation message as CLI flags.

    ``key=value`` becomes ``--flag value``; a bare ``key=`` (``use another
    compress= codec``) becomes the flag alone.
    """
    import re

    names = [("tile_shape", "--tile")]
    names += [(key, "--" + key.replace("_", "-")) for key in ("int_to_float",)]
    names += [(key, "--" + key.replace("_", "-")) for key in _QUANTIZE_OPTIONS]
    names.append(("compress", "--algorithm"))
    for key, flag in names:
        message = re.sub(rf"{key}=(?=[\s/;,)]|$)", flag, message)
        message = message.replace(f"{key}=", f"{flag} ")
        if key != "compress":
            message = message.replace(key, flag)
    return message


def _parse_tile(text: str | None) -> tuple[int, ...] | None:
    """``--tile N1,N2,...`` (FITS axis order) as a tensor-order tile_shape."""
    if text is None:
        return None
    try:
        dims = [int(part) for part in str(text).split(",")]
    except ValueError:
        raise UsageError(
            f"invalid --tile {text!r}: expected comma-separated integers, "
            "e.g. --tile 100,100"
        ) from None
    if any(size == 0 or size < -1 for size in dims):
        raise UsageError(
            f"invalid --tile {text!r}: tile sizes must be positive (-1 = whole axis)"
        )
    # FITS order (NAXIS1 = fastest axis first) -> tensor order.
    return tuple(reversed(dims))


def _compress_file(
    input_path: str,
    output_path: str,
    *,
    algorithm: str,
    options: dict[str, Any],
    tables: dict[str, Any] | None = None,
) -> None:
    # Write and post-edit a temp file; publish only once it is complete.
    tables = tables or {}
    mode = tables.get("mode")
    inputs = Inputs(input_path)
    with staged_output(output_path) as temp_path:
        plain = temp_path + ".plain.fits"
        try:
            if mode == "table-only":
                source = _plain_fits(input_path, plain)
                ztable.compress_file(source, temp_path, tile_rows=tables.get("rows"))
                inputs.check()
                return
            # Every table keeps its input bytes (a tile-compressed one stays
            # compressed, as fpack copies it), unless --table compresses it.
            pack = None
            if mode == "table":
                input_path = _plain_fits(input_path, plain)
                pack = {"tile_rows": tables.get("rows")}
            _compress_to(
                input_path, temp_path, algorithm=algorithm, options=options, pack=pack
            )
            inputs.check()
        finally:
            with contextlib.suppress(OSError):
                os.unlink(plain)


def _compressed_table_indices(path: str) -> list[int]:
    """HDU indices of the tile-compressed tables (ZTABLE) in ``path``."""
    from torchfits import _core_api as core

    headers = enumerate(core.read_headers(path))
    return [
        index
        for index, (_, header) in headers
        if index > 0 and ztable.is_ztable_header(header)
    ]


def _wrapper(path: str) -> str | None:
    """``"gzip"`` or ``"bzip2"`` when ``path`` is wrapped in one, else None."""
    wrapper = sniff(cfitsio_base_path(path))
    return wrapper if wrapper in STREAMED else None


def _plain_fits(path: str, scratch: str) -> str:
    """``path``, or its gzip/bzip2-unwrapped copy at ``scratch``."""
    base = cfitsio_base_path(path)
    stream = open_wrapped(base, _wrapper(path))
    if stream is None:
        return base
    with stream as src, open(scratch, "wb") as dst:
        shutil.copyfileobj(src, dst, 8 << 20)
    return scratch


def _compress_to(
    input_path: str,
    output_path: str,
    *,
    algorithm: str,
    options: dict[str, Any],
    pack: dict[str, Any] | None = None,
) -> bool:
    """Compress the images of ``input_path``, and its tables if ``pack`` says
    how; True when the primary image moved to HDU 1 (every later HDU then sits
    one index further)."""
    with torchfits.open(input_path) as hdul:
        primary_image = len(hdul) > 0 and _naxis_has_data(hdul[0].header)
        sums = {
            index: (
                hdul[index].header.get("CHECKSUM"),
                hdul[index].header.get("DATASUM"),
            )
            for index in range(len(hdul))
            if "CHECKSUM" in hdul[index].header or "DATASUM" in hdul[index].header
        }
        # Tables are copied from the input, never read: only the other HDUs
        # go through the write (see _interleave_tables).
        tables = _table_hdus(hdul)
        torchfits.io.write(
            output_path,
            torchfits.HDUList([hdul[i] for i in range(len(hdul)) if i not in tables]),
            overwrite=True,
            compress=algorithm,
            **options,
        )
    moved = _mark_moved_primary(output_path) if primary_image else False
    head = (1, 1 + int(moved))
    _interleave_tables(input_path, output_path, tables, head=head, pack=pack)
    _restamp_checksums(output_path, sums, shift=int(moved))
    return moved


def _table_hdus(hdul: Any) -> set[int]:
    """Indices of the table HDUs of *hdul* (not tile-compressed images; a
    tile-compressed table is one, as torchfits.open shows it)."""
    return {
        index
        for index in range(1, len(hdul))
        if str(hdul[index].header.get("XTENSION", "")).strip().upper()
        in _TABLE_XTENSIONS
        and not is_compressed_image_header(hdul[index].header)
    }


def _interleave_tables(
    input_path: str,
    output_path: str,
    tables: set[int],
    *,
    head: tuple[int, int],
    pack: dict[str, Any] | None = None,
) -> None:
    """Put the input's table HDUs *tables* into *output_path* byte for byte,
    at their places among the HDUs the write produced.

    The write re-encodes what it reads, which is lossy for tables (a string
    column came back as bytes, a bit column as logical, a scaled integer
    with TNULL as float), so it only gets the other HDUs; tables are copied,
    as fpack / funpack copy them (a tile-compressed one stays compressed).
    *head* is ``(input HDUs, written HDUs)`` before the first table can sit:
    ``(1, 2)`` when compress moved a primary image behind an empty primary,
    ``(2, 1)`` when decompress put it back. With *pack*, the options of
    ``ztable.append_compressed``, binary tables are compressed on the way.
    """
    if not tables:
        return
    from torchfits._io_engine._hdu_splice import scan_hdus

    source = scan_hdus(input_path)
    written = scan_hdus(output_path)
    plan: list[tuple[str, int]] = [("out", j) for j in range(head[1])]
    nxt = head[1]
    for index in range(head[0], len(source)):
        if index in tables:
            plan.append(("in", index))
        else:
            plan.append(("out", nxt))
            nxt += 1
    if nxt != len(written):
        raise IoError(
            f"{input_path}: the output has {len(written)} HDUs where "
            f"{nxt} were expected; tables not copied"
        )
    spliced = output_path + ".tables"
    try:
        with open(spliced, "wb") as out:
            for kind, index in plan:
                path = input_path if kind == "in" else output_path
                start, _data, end, raw = (source if kind == "in" else written)[index]
                cards = ztable._cards(raw)
                if kind == "in" and pack and ztable.compressible(cards):
                    ztable.append_compressed(out, path, index, cards, **pack)
                else:
                    ztable.append_part(out, path, start, end)
        os.replace(spliced, output_path)
    finally:
        if os.path.exists(spliced):
            os.unlink(spliced)
    torchfits.io._invalidate_path_caches(output_path)


def _restamp_checksums(
    path: str, sums: dict[int, tuple[Any, Any]], *, shift: int
) -> None:
    """Keep checksums on the HDUs that had them, as fpack does.

    The rewrite drops CHECKSUM/DATASUM. Every output HDU whose input HDU
    carried them gets fresh ones; a compressed image also keeps the original
    HDU's values as ZHECKSUM/ZDATASUM (fpack's cards, which funpack uses to
    restore them), and the empty primary in front of a moved primary image
    is stamped too. HDUs without checksums do not gain them.
    """
    if not sums:
        return
    targets: list[int] = []
    for index, (checksum, datasum) in sorted(sums.items()):
        out = index + shift
        header = torchfits.read_header(path, out)
        if is_compressed_image_header(header):
            cards: dict[str, Any] = {}
            if checksum is not None:
                cards["ZHECKSUM"] = (str(checksum), "original HDU checksum")
            if datasum is not None:
                cards["ZDATASUM"] = (str(datasum), "original data unit checksum")
            torchfits.io._write_header_cards_if_supported(path, out, cards)
        targets.append(out)
    if shift and 0 in sums:
        targets.append(0)
    for out in sorted(set(targets)):
        torchfits.write_checksums(path, out)
    torchfits.io._invalidate_path_caches(path)


def _mark_moved_primary(output_path: str) -> bool:
    """Flag a primary image that ``write`` moved to HDU 1 with ZSIMPLE."""
    # A FITS primary cannot be compressed: the image moves to HDU 1 behind an
    # empty primary. Record that with ZSIMPLE (as fpack / CFITSIO do) so
    # decompress can put it back as the primary.
    with torchfits.open(output_path) as out:
        moved = (
            len(out) > 1
            and not _naxis_has_data(out[0].header)
            and is_compressed_image_header(out[1].header)
        )
    if moved:
        torchfits.io._write_header_cards_if_supported(
            output_path, 1, {"ZSIMPLE": (True, "file does conform to FITS standard")}
        )
        _move_card_before(output_path, 1, "ZSIMPLE", "ZBITPIX")
        _refresh_checksums(output_path, 1)
    return moved


def _move_card_before(path: str, hdu: int, key: str, anchor: str) -> None:
    """Move header card *key* of HDU *hdu* to just before *anchor*, in place.

    funpack (CFITSIO imcomp_copy_comp2img) rebuilds the primary header from
    the compressed one in card order, so ZSIMPLE must come before ZBITPIX
    (where CFITSIO itself writes it): appended after the other cards it
    yields a header whose first card is BITPIX, which funpack rejects. Only
    whole 80-byte cards change places, so the header keeps its size.
    """
    from torchfits._io_engine._hdu_splice import scan_hdus

    if sniff(path) is not None:
        return  # offsets would be into the decompressed stream
    header_start, _data_start, _end, raw = scan_hdus(path)[hdu]
    cards = [raw[i : i + 80] for i in range(0, len(raw), 80)]
    keys = [card[:8].decode("ascii", "replace").rstrip() for card in cards]
    if key not in keys or anchor not in keys:
        return
    src, dst = keys.index(key), keys.index(anchor)
    if src < dst:
        return
    cards.insert(dst, cards.pop(src))
    with open(path, "r+b") as handle:
        handle.seek(header_start)
        handle.write(b"".join(cards))
    torchfits.io._invalidate_path_caches(path)


def _decompress_file(input_path: str, output_path: str) -> None:
    # Write and post-edit a temp file; publish only once it is complete.
    inputs = Inputs(input_path)
    with staged_output(output_path) as temp_path:
        if not _compressed_table_indices(input_path):
            _decompress_to(input_path, temp_path)
            inputs.check()
            return
        # Compressed tables expand byte for byte as funpack restores them;
        # compressed images (if any) then expand as before.
        stage = temp_path + ".stage.fits"
        plain = temp_path + ".plain.fits"
        try:
            ztable.decompress_file(_plain_fits(input_path, plain), stage)
            inputs.check()
            with torchfits.open(stage) as hdul:
                images = any(
                    is_compressed_image_header(hdul[i].header) for i in range(len(hdul))
                )
            if images:
                _decompress_to(stage, temp_path)
            else:
                os.replace(stage, temp_path)
        finally:
            for leftover in (stage, plain):
                try:
                    os.unlink(leftover)
                except OSError:
                    pass


def _decompress_to(input_path: str, output_path: str) -> None:
    with torchfits.open(input_path) as hdul:
        hdus = [hdul[index] for index in range(len(hdul))]
        compressed = [is_compressed_image_header(hdu.header) for hdu in hdus]
        # funpack layout restore: a compressed HDU 1 flagged ZSIMPLE behind an
        # empty primary was the original primary image.
        restore_primary = (
            len(hdus) > 1
            and compressed[1]
            and not _naxis_has_data(hdus[0].header)
            and _header_truthy(hdus[1].header.get("ZSIMPLE"))
        )
        tables = _table_hdus(hdul)
        if restore_primary:
            hdus = hdus[1:]
            compressed = compressed[1:]
        # Which HDUs carried checksums: a plain HDU its CHECKSUM/DATASUM, a
        # compressed image the original's ZHECKSUM/ZDATASUM (fpack's cards).
        # The rewrite drops them; funpack writes fresh ones, and so do we.
        stamp = [
            any(
                key in hdu.header
                for key in (
                    ("ZHECKSUM", "ZDATASUM") if comp else ("CHECKSUM", "DATASUM")
                )
            )
            for hdu, comp in zip(hdus, compressed)
        ]
        # Tables are copied from the input, never read (see _interleave_tables).
        offset = 1 if restore_primary else 0
        torchfits.io.write(
            output_path,
            torchfits.HDUList(
                [hdu for i, hdu in enumerate(hdus) if i + offset not in tables]
            ),
            overwrite=True,
            compress=False,
        )
    _interleave_tables(
        input_path, output_path, tables, head=(2, 1) if restore_primary else (1, 1)
    )
    for index, was_compressed in enumerate(compressed):
        if not was_compressed:
            if stamp[index]:
                torchfits.write_checksums(output_path, index)
            continue
        header = torchfits.read_header(output_path, index)
        leaked = [key for key in _RESTORE_CARDS if key in header]
        # fpack names an unnamed image 'COMPRESSED_IMAGE'; CFITSIO (funpack,
        # imcopy) treats that EXTNAME as compression bookkeeping and drops it.
        if str(header.get("EXTNAME", "")).strip() == "COMPRESSED_IMAGE":
            leaked.append("EXTNAME")
        for key in leaked:
            torchfits.io._delete_header_key_if_supported(output_path, index, key)
        if stamp[index]:
            torchfits.write_checksums(output_path, index)
        elif leaked:
            _refresh_checksums(output_path, index)
    torchfits.io._invalidate_path_caches(output_path)


def _rewrite_file(
    input_path: str,
    output_path: str,
    *,
    compress: bool | str,
    options: dict[str, Any],
    tables: dict[str, Any] | None = None,
) -> None:
    try:
        with _local_input(input_path) as local:
            if isinstance(compress, str):
                with native_progress(input_path, "tiles"):
                    _compress_file(
                        local,
                        output_path,
                        algorithm=compress,
                        options=options,
                        tables=tables,
                    )
            else:
                _decompress_file(local, output_path)
    except UsageError:
        raise
    except Exception as exc:
        raise IoError(f"{input_path}: {exc}") from exc


@contextlib.contextmanager
def _local_input(path: str) -> Iterator[str]:
    """A local file holding *path*'s bytes: compress and decompress read the
    input's HDUs byte for byte (tables are copied, wrappers and compressed
    tables expanded), which a URL cannot serve. An http(s) URL is downloaded
    once, another remote source staged, into a directory removed afterwards."""
    if not is_remote_path(path):
        yield path
        return
    if path.lower().startswith(("http://", "https://")):
        from .cmds_verify import _local_copy

        with _local_copy(path) as local:
            yield local
        return
    import tempfile

    with tempfile.TemporaryDirectory(prefix="torchfits-compress-") as tmp:
        yield str(torchfits.stage([path], to=tmp)[0])


def _options_for_image(options: dict[str, Any], tensor: Any) -> dict[str, Any]:
    """Options for one image HDU written on its own (``--split hdu``).

    Integer images are compressed losslessly (unless --int-to-float); the
    per-file check already made sure the quantize options reach a
    floating-point image.
    """
    from torchfits._native_arrays import is_floating

    if is_floating(tensor) or options.get("int_to_float"):
        return options
    return {k: v for k, v in options.items() if k not in _QUANTIZE_OPTIONS}


def _hdu_output_path(
    out_dir: Path, input_path: str, hdu_index: int, *, width: int
) -> str:
    stem = Path(cfitsio_base_path(input_path)).stem
    return str(out_dir / f"{stem}_hdu{hdu_index:0{width}d}.fits")


def _rewrite_one_input_split_hdu(
    input_path: str,
    out_dir: Path,
    hdu: str | None,
    *,
    compress: bool | str,
    options: dict[str, Any],
    batch_inputs: tuple[str, ...] = (),
) -> int:
    """Compress/decompress image HDUs from one input; return count written."""
    from torchfits._io_engine._hdu_rewrite import _image_write_header
    from torchfits._native_arrays import numpy_export

    inputs = Inputs(input_path)
    try:
        with torchfits.open(input_path) as hdul:
            indices = selected_hdu_indices(len(hdul), hdu, path=input_path)
            image_indices = [
                index
                for index in indices
                if hdu_type_name(hdul[index].header, hdul[index]) == "IMAGE"
            ]
    except UsageError:
        raise
    except Exception as exc:
        raise IoError(f"{input_path}: {exc}") from exc

    width = _hdu_width(image_indices)
    written = 0
    for index in image_indices:
        try:
            # The pixels only move between files: numpy, no torch import.
            with numpy_export():
                tensor = torchfits.io.read_tensor(input_path, hdu=index, raw_scale=True)
            header = _image_write_header(torchfits.read_header(input_path, index))
            inputs.check()
            output_path = _hdu_output_path(out_dir, input_path, index, width=width)
            # A generated split name may coincide with another input of the
            # batch (re-splitting into the same directory): refuse instead of
            # silently clobbering an unrelated input.
            for other in batch_inputs:
                reject_same_path(other, output_path)
            torchfits.io.write(
                output_path,
                tensor,
                header=header,
                overwrite=True,
                compress=compress,
                **_options_for_image(options, tensor),
            )
            written += 1
        except UsageError:
            raise
        except IoError:
            raise
        except Exception as exc:
            raise IoError(f"{input_path}:{index}: {exc}") from exc
    return written


def _rewrite_split_hdu(
    args: argparse.Namespace, *, compress: bool | str, options: dict[str, Any]
) -> None:
    if not args.out_dir:
        raise UsageError("--split hdu requires --out-dir")
    if args.out:
        raise UsageError("--split hdu uses --out-dir (not -o/--out)")

    out_dir = Path(args.out_dir)
    inputs = [str(p) for p in args.paths]
    ensure_unique_basenames(inputs, directory=out_dir)
    ensure_unique_split_stems(inputs, directory=out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    file_jobs = resolve_file_jobs(int(args.file_jobs), len(inputs))
    configure_torch_jobs(int(args.jobs))
    counts = run_file_jobs(
        inputs,
        lambda path: _rewrite_one_input_split_hdu(
            path,
            out_dir,
            args.hdu,
            compress=compress,
            options=options,
            batch_inputs=tuple(inputs),
        ),
        file_jobs,
    )
    if sum(counts) == 0:
        raise IoError("no image HDUs to process")


def _image_shape(header: Any) -> tuple[int, ...]:
    """Image shape (tensor order) from a plain or tile-compressed header."""
    prefix = "ZNAXIS" if is_compressed_image_header(header) else "NAXIS"
    naxis = axis_count(header.get(prefix, 0) or 0, prefix)
    return tuple(
        int(header.get(f"{prefix}{axis}", 0) or 0) for axis in range(naxis, 0, -1)
    )


def _validate_compression_inputs(
    inputs: list[str], algorithm: str, hdu: str | None, options: dict[str, Any]
) -> None:
    tile_shape = options.get("tile_shape")
    quantize = any(key in options for key in _QUANTIZE_OPTIONS)
    int_to_float = bool(options.get("int_to_float"))
    if algorithm != "PLIO_1" and tile_shape is None and not quantize:
        return
    for path in inputs:
        has_float = False
        try:
            with torchfits.open(path) as hdul:
                for index in selected_hdu_indices(len(hdul), hdu, path=path):
                    header = hdul[index].header
                    if hdu_type_name(header, hdul[index]) != "IMAGE":
                        continue
                    shape = _image_shape(header)
                    if not shape or 0 in shape:
                        continue  # empty primary: nothing to compress
                    bitpix = int(header.get("ZBITPIX", header.get("BITPIX", 0)) or 0)
                    if algorithm == "PLIO_1" and bitpix < 0:
                        raise UsageError(
                            f"PLIO_1 does not support floating-point image data: {path}:{index}"
                        )
                    # --int-to-float makes every image HDU a float one.
                    has_float = has_float or int_to_float or bitpix < 0
                    if tile_shape is not None:
                        try:
                            resolve_tile_dims(tile_shape, shape, algorithm, index)
                        except ValueError as exc:
                            raise UsageError(f"--tile: {path}: {exc}") from None
        except UsageError:
            raise
        except Exception as exc:
            raise IoError(f"{path}: {exc}") from exc
        if quantize and not has_float:
            raise UsageError(
                f"{path}: --quantize-level/--quantize-method/--dither-seed apply "
                "to floating-point images, but every selected image HDU is "
                "integer (integer images are compressed losslessly unless "
                "--int-to-float)"
            )


def _run_rewrite(
    args: argparse.Namespace,
    *,
    compress: bool | str,
    options: dict[str, Any] | None = None,
    tables: dict[str, Any] | None = None,
) -> int:
    options = options or {}
    split = getattr(args, "split", "file")
    if split == "file" and args.hdu is not None:
        raise UsageError("--hdu applies only with --split hdu")
    if split == "hdu" and tables and tables.get("mode"):
        raise UsageError("--table/--table-only do not apply with --split hdu")
    in_place, delete_input = args.in_place, args.delete_input
    if split == "hdu" and (in_place or delete_input):
        raise UsageError(
            "-F/--in-place and -D/--delete-input do not apply with --split hdu"
        )
    if split == "hdu":
        if isinstance(compress, str):
            _validate_compression_inputs(
                [str(path) for path in args.paths], compress, args.hdu, options
            )
        _rewrite_split_hdu(args, compress=compress, options=options)
        return EXIT_OK

    if in_place or delete_input:
        _check_input_rewrite(
            args,
            in_place=in_place,
            delete_input=delete_input,
            compress=isinstance(compress, str),
        )
    if in_place:
        paths = [str(p) for p in args.paths]
        if len(set(map(os.path.realpath, paths))) != len(paths):
            raise UsageError("-F/--in-place names the same INPUT twice")
        pairs = [(path, path) for path in paths]
    elif delete_input and not (args.out or args.out_dir):
        # Like fpack / funpack -D: every path is an INPUT, written beside
        # itself as NAME.fz (compress) or NAME without .fz (decompress). Two
        # paths are never INPUT OUTPUT here: that would delete one file and
        # overwrite the other.
        pairs = _delete_input_pairs(args, compress=isinstance(compress, str))
    else:
        pairs = _resolve_file_pairs(args, compress=isinstance(compress, str))
    if isinstance(compress, str):
        _validate_compression_inputs(
            [pair[0] for pair in pairs], compress, None, options
        )
    file_jobs = resolve_file_jobs(int(args.file_jobs), len(pairs))
    # Pixels move as numpy arrays and tile codecs run natively: no PyTorch.
    configure_torch_jobs(int(args.jobs))
    stop = threading.Event()  # set by Ctrl-C or a failure under -J

    def one(pair: tuple[str, str]) -> None:
        _rewrite_file(
            pair[0], pair[1], compress=compress, options=options, tables=tables
        )
        if delete_input and not stop.is_set():
            # Only once the output is published, and never after Ctrl-C: a
            # worker still finishing its file keeps its input.
            try:
                os.unlink(pair[0])
            except OSError as exc:
                raise IoError(f"{pair[0]}: output written, input not deleted: {exc}")
            torchfits.io._invalidate_path_caches(pair[0])

    run_file_jobs(pairs, one, file_jobs, stop=stop)
    return EXIT_OK


def _delete_input_pairs(
    args: argparse.Namespace, *, compress: bool
) -> list[tuple[str, str]]:
    """``(INPUT, OUTPUT)`` for -D without -o/--out-dir: each output beside
    its input, named as fpack (``NAME.fz``) or funpack (``NAME`` from
    ``NAME.fz``) name it."""
    pairs = []
    for path in map(str, args.paths):
        output = _fz_name(path) if compress else _unfz_name(path)
        if output == path:
            why = "already ends in .fz" if compress else "has no .fz suffix to drop"
            raise UsageError(
                f"-D/--delete-input: {path} {why}; name the output with -o or --out-dir"
            )
        pairs.append((path, output))
    if len({os.path.realpath(out) for _, out in pairs}) != len(pairs):
        raise UsageError("-D/--delete-input: two INPUTs share an output name")
    reject_input_output_overlap(pairs)
    return pairs


def _check_input_rewrite(
    args: argparse.Namespace, *, in_place: bool, delete_input: bool, compress: bool
) -> None:
    """-F / -D act on local INPUT files: refuse what they cannot act on."""
    if in_place and delete_input:
        raise UsageError("-F/--in-place and -D/--delete-input exclude each other")
    flag = "-F/--in-place" if in_place else "-D/--delete-input"
    if in_place and (args.out or args.out_dir):
        raise UsageError(
            f"{flag} writes each INPUT under its own name: drop -o/--out-dir"
        )
    for path in args.paths:
        path = str(path)
        if is_remote_path(path) or cfitsio_base_path(path) != path:
            raise UsageError(
                f"{flag} needs local INPUT files, not a URL or a name with "
                f"a [...] section: {path}"
            )
        if not os.path.isfile(path):
            raise UsageError(f"{flag}: no such file: {path}")
        wrapper = _wrapper(path) if in_place else None
        if wrapper is not None and (compress or wrapper == "bzip2"):
            # Rewritten under its own name, the output would be a .fz inside
            # gzip, or a plain FITS file named .bz2.
            raise UsageError(
                f"{flag}: {path} is {wrapper}-wrapped; use -D (writes "
                "the output beside it) or -o"
            )


def _test_source(path: str, scratch: str) -> str:
    """What compress encodes for *path*, as a local plain FITS file: a gzip /
    bzip2 wrapper removed and compressed images expanded (tables, a
    tile-compressed one included, stay as they are: compress copies them).
    The ratios -T reports are against this file's size."""
    plain = _plain_fits(path, os.path.join(scratch, "plain.fits"))
    with torchfits.open(plain) as hdul:
        images = any(is_compressed_image_header(hdu.header) for hdu in hdul)
    if not images:
        return plain
    expanded = os.path.join(scratch, "input.fits")
    _decompress_to(plain, expanded)
    return expanded


def _warm_up(source: str, scratch: str, codec: str, tables: dict[str, Any]) -> None:
    """One untimed compression of a tiny file shaped like *source* (an image,
    and a table when *source* has one), so the first timed codec does not
    also pay the one-time imports a real run pays once."""
    with torchfits.open(source) as hdul:
        with_table = bool(_table_hdus(hdul))
    tiny = os.path.join(scratch, "warm.fits")
    # torchfits.io.write, not torchfits.write: the root name sets up the
    # tensor runtime (imports torch), which -T otherwise never needs.
    torchfits.io.write(tiny, np.zeros((16, 16), dtype=np.float32))
    if with_table:
        with torchfits.table.writer(tiny, append=True) as writer:
            writer.write({"X": np.arange(4, dtype=np.int32)})
    try:
        _compress_file(tiny, tiny + ".fz", algorithm=codec, options={}, tables=tables)
    except Exception:  # only a warm-up: the timed runs report their own errors
        pass
    for leftover in (tiny, tiny + ".fz"):
        if os.path.exists(leftover):
            os.unlink(leftover)


def _test_codecs(
    args: argparse.Namespace, options: dict[str, Any], tables: dict[str, Any]
) -> list[dict[str, Any]]:
    """fpack -T: every codec on every INPUT, in a scratch directory, encoding
    what compress itself would (the same table options)."""
    import tempfile
    import time

    from torchfits._io_engine._tile_compression import canonical_algorithm

    paths = [str(p) for p in args.paths]
    if args.out or args.out_dir:
        raise UsageError("-T/--test writes nothing: drop -o/--out-dir")
    if args.hdu is not None or getattr(args, "split", "file") != "file":
        raise UsageError("-T/--test measures whole files: drop -e/--hdu and --split")
    for path in paths:
        if not is_remote_path(path) and cfitsio_base_path(path) != path:
            raise UsageError(
                f"-T/--test measures whole files, not a [...] section or "
                f"extension: {path}"
            )
    configure_torch_jobs(int(args.jobs))
    codecs = _CODECS
    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="torchfits-test-") as scratch:
        warm = False
        for path in paths:
            with _local_input(path) as local:
                try:
                    source = _test_source(local, scratch)
                    size = os.path.getsize(source)
                    # Options that cannot apply to this file (-q on integer
                    # images) are a usage error, as for compress.
                    _validate_compression_inputs([source], codecs[0], None, options)
                except UsageError:
                    raise
                except (OSError, RuntimeError, ValueError, TypeError) as exc:
                    raise IoError(f"{path}: {exc}") from exc
                if not warm:
                    _warm_up(source, scratch, codecs[0], tables)
                    warm = True
                for codec in codecs:
                    record: dict[str, Any] = {"file": path, "algorithm": codec}
                    out = os.path.join(scratch, f"{canonical_algorithm(codec)}.fits.fz")
                    try:
                        _validate_compression_inputs([source], codec, None, options)
                        start = time.perf_counter()
                        _compress_file(
                            source, out, algorithm=codec, options=options, tables=tables
                        )
                        record["seconds"] = round(time.perf_counter() - start, 4)
                        record["bytes"] = os.path.getsize(out)
                        record["ratio"] = round(size / max(1, record["bytes"]), 3)
                    except (
                        UsageError,
                        ValueError,
                        TypeError,
                        RuntimeError,
                        OSError,
                    ) as exc:
                        record["error"] = str(exc)
                    finally:
                        if os.path.exists(out):
                            os.unlink(out)
                    records.append(record)
    return records


def run_compress(args: argparse.Namespace) -> int:
    algo = str(getattr(args, "algorithm", "GZIP_1") or "GZIP_1").strip().upper()
    if algo not in _CODECS:
        raise UsageError(
            f"invalid --algorithm {algo!r}; choose from {', '.join(_CODECS)}"
        )
    options: dict[str, Any] = {}
    tile_shape = _parse_tile(getattr(args, "tile", None))
    if tile_shape is not None:
        options["tile_shape"] = tile_shape
    for key in _QUANTIZE_OPTIONS:
        value = getattr(args, key, None)
        if value is not None:
            options[key] = value
    if getattr(args, "int_to_float", False):
        options["int_to_float"] = True
    try:
        compression_options(algo, **options)
    except (TypeError, ValueError) as exc:
        raise UsageError(_cli_option_names(str(exc))) from None
    tables: dict[str, Any] = {"mode": None, "rows": None}
    if getattr(args, "table", False):
        tables["mode"] = "table"
    elif getattr(args, "table_only", False):
        tables["mode"] = "table-only"
    rows = getattr(args, "table_rows", None)
    if rows is not None:
        if tables["mode"] is None:
            # Like the other mode-specific flags (quantization without a
            # float image, PNG flags on table convert): refused, not ignored.
            raise UsageError("--table-rows applies only with --table or --table-only")
        if rows < 1:
            raise UsageError(f"invalid --table-rows {rows}: must be positive")
        tables["rows"] = rows
    if getattr(args, "test", False):
        if args.in_place or args.delete_input:
            raise UsageError("-T/--test writes nothing: drop -F/-D")
        records = _test_codecs(args, options, tables)
        fmt = resolve_emit_format(args)
        if fmt == "text":
            for r in records:
                if "error" in r:
                    print(f"{r['file']}  {r['algorithm']:<12} skipped: {r['error']}")
                else:
                    print(
                        f"{r['file']}  {r['algorithm']:<12} ratio {r['ratio']:>8.3f}"
                        f"  {r['bytes']:>12d} bytes  {r['seconds']:.3f} s"
                    )
        else:
            emit_records(records, format=fmt)
        failed = sorted(
            {r["file"] for r in records}
            - {r["file"] for r in records if "error" not in r}
        )
        if failed:
            raise IoError(f"no codec could compress {', '.join(failed)}")
        return EXIT_OK
    return _run_rewrite(args, compress=algo, options=options, tables=tables)


def run_decompress(args: argparse.Namespace) -> int:
    return _run_rewrite(args, compress=False)
