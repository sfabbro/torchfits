"""HDU rewrite and multi-HDU write paths for FITS I/O."""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
from collections.abc import Callable, Iterator
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

from .._errors import HDUNotFoundError, _CodecRefusedError
from .._int_codes import CONVENTION_OFFSET
from .._hdu.card import named_written_cards, written_values
from .._hdu.dataview import repeated_scale_cards
from .._hdu.tensor_hdu import _image_geometry_keys
from .._native_arrays import (
    LazyModule,
    dtype_name,
    is_floating,
    is_tensor,
    numel,
    numpy_export,
)
from ..hdu import Header, TableHDURef, TensorHDU

if TYPE_CHECKING:
    import torch
else:
    # Torch-free at import: rewriting file-backed images moves numpy arrays.
    torch = LazyModule("torch")
from ._file_ops import hdus_moved, in_a_copy, one_move_at_a_time
from ._hdu_edit import (
    _CHECKSUM_KEYS,
    _file_hdus,
    _file_header,
    _has_checksums,
    _nonempty,
    _resolve_target,
)
from .paths import edit_path, guard_fits_path
from ._hdu_splice import (
    Piece,
    edited_copy,
    hdu_byte_spans,
    header_has_card,
    primary_as_image_extension,
    publish_spliced,
    restamp_hdus,
)
from ._file_ops import _resolve_compression_algorithm
from .which_hdu import as_hdu
from .caches import invalidate_path_caches

# Re-exported: torchfits-harness wraps _write_hdus_uncompressed in it from here.
from ._file_ops import _atomic_replace_target as _atomic_replace_target
from ._tile_compression import (
    CompressionOptions,
    compression_options,
    integer_image_as_float,
    require_quantizable_image,
)
from ._write_helpers import (
    _COMPRESSION_CARD_KEYS,
    _COMPRESSION_CARD_PREFIXES,
    _NOT_UPDATED_KEYS,
    _aligned_table_header,
    _char_matrices_as_strings,
    _header_mapping,
    _filter_header_cards,
    _is_indexed_header_key,
    _hdu_with_header,
    _header_only_hdu_dict,
    _image_hdu_dict_for_fits_write,
    _has_no_axes,
    _is_header_only_image_hdu,
    _is_skippable_empty_primary,
    _native_byte_order,
    _merge_fits_write_header,
    _normalize_cpp_table_data,
    _normalize_table_input,
    _payload_replay_header,
    _prepare_unsigned_table_data_for_write,
    _preserved_table_tform_cards,
    _replay_cards,
    _table_schema_scale_header_cards,
    _write_boundary_header,
    _without_unfit_column_cards,
    _write_header_cards_if_supported,
    is_unnamed_table,
)
from .._numpy import np

_SCALE_NAMES = frozenset({"BZERO", "BSCALE"})


def cards_for_compressed_write(
    header: Header,
) -> tuple[Dict[str, Any], list[Any], list[Any]]:
    """What a new compressed image gets of *header*: the keywords with their values, the
    cards that the writer takes in their order, text and blank ones included, and those
    that have to be written when the image is there."""
    values = _sanitize_header_for_compressed_write(header) or {}
    now: list[Any] = []
    later: list[Any] = []
    for card in _replay_cards(header) or ():
        goes = card[0] in values or card[0] in ("COMMENT", "HISTORY", "")
        (now if goes else later).append(card)
    return values, now, later


def _sanitize_header_for_compressed_write(
    header: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Mapping of the header cards the compressed dict writer may set.

    Structural/compression keys are dropped so the writer emits canonical
    metadata; HISTORY/COMMENT are excluded (fits_update_key renders them as
    value cards -- the replay step writes them properly); stale CHECKSUM/
    DATASUM never carry over. Byte values must decode as ASCII strictly:
    silently discarding undecodable bytes would write a shortened card.
    """
    if not header:
        return {}

    skip_exact = {
        "SIMPLE",
        "XTENSION",
        "BITPIX",
        "NAXIS",
        "EXTEND",
        "PCOUNT",
        "GCOUNT",
        "TFIELDS",
        "THEAP",
        "BSCALE",
        "BZERO",
        "DATASUM",
        "CHECKSUM",
        "ZIMAGE",
        "ZCMPTYPE",
        "ZBITPIX",
        "ZNAXIS",
        "ZPCOUNT",
        "ZGCOUNT",
        "ZHECKSUM",
        "ZDATASUM",
    }
    skip_prefix = (
        "NAXIS",
        "ZNAXIS",
        "ZTILE",
        "ZNAME",
        "ZVAL",
        # The writer picks the dither offset for the quantizer it uses;
        # a replayed ZDITHER<n> would contradict the tiles it just wrote.
        "ZDITHER",
        "TTYPE",
        "TFORM",
        "TDIM",
        "TSCAL",
        "TZERO",
        "TNULL",
        "TUNIT",
        "TDISP",
    )

    source = header if isinstance(header, Header) else Header(header)
    out: Dict[str, Any] = {}
    # One card per keyword, the later spelling's value under the first key:
    # given both, the native loop updated the keyword in place and a long
    # value overwritten by a short one kept its LONGSTRN card.
    # As the writer names the card: "HIERARCH ZNAXIS1" set ZNAXIS1 and
    # reshaped the image.
    for name, card in named_written_cards(source.cards):
        if (
            name in skip_exact
            or name in _NOT_UPDATED_KEYS
            or _is_indexed_header_key(name, skip_prefix)
        ):
            continue
        value = card.value
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, bytes):
            value = value.decode("ascii")
        out[str(card.key)] = value
    return out


def _sanitize_table_header_for_write(
    header: Optional[Dict[str, Any]],
) -> Header:
    """Write-boundary header for table HDUs.

    Drops the cards the table writer derives from the payload (structural
    block, TTYPE/TFORM/TSCAL/TZERO) plus stale CHECKSUM/DATASUM so a copied
    header can never relabel or rescale the new data. HISTORY/COMMENT are
    kept for the replay step; TUNIT/TDIM/TNULL annotations survive. Rewrites
    re-add the source TFORM spelling per column (see
    ``_preserved_table_tform_cards``).
    """
    return _write_boundary_header(header)


class _TableWriteProxy:
    __slots__ = (
        "_raw_data",
        "_logical_nulls",
        "header",
        "_schema",
        "_replay",
        "_cards",
        "_unnamed",
    )

    def __init__(
        self,
        raw_data: Any,
        header: Header,
        schema: Optional[Dict[str, Dict[str, Any]]] = None,
        logical_nulls: Optional[Dict[str, Any]] = None,
        unnamed: bool = False,
    ):
        from ._write_helpers import split_logical_nulls

        # A boolean column's logical nulls go to the native writer as their
        # own mapping (see split_logical_nulls).
        self._raw_data, found = split_logical_nulls(raw_data)
        self._logical_nulls = {**(logical_nulls or {}), **(found or {})} or None
        # The native writers iterate ``header`` as a plain mapping; the
        # full card list lives in ``_replay`` for the replay step.
        self._replay = header
        self.header = _header_mapping(header)
        self._schema = schema
        # The native writers write these with the table (see
        # _image_hdu_dict_for_fits_write), compressed images beside it or not.
        self._cards = _replay_cards(header)
        self._unnamed = unnamed


def _is_table_hdu_instance(hdu: Any) -> bool:
    """``isinstance(hdu, TableHDU)`` without importing its module (and with
    it torch): nothing is a ``TableHDU`` before that module is loaded."""
    module = sys.modules.get("torchfits._hdu.table_hdu")
    table_hdu = getattr(module, "TableHDU", None)
    return table_hdu is not None and isinstance(hdu, table_hdu)


def _image_write_header(header: Header) -> Header:
    """The header to write a source HDU's stored pixels under.

    A tile-compressed source gives its image's BITPIX. Of a repeated BSCALE,
    BZERO or BLANK the writer keeps the first card: the one a tile-compressed
    image is read with, but an image is read with the last, so only that
    one stays.
    """
    _, bitpix_key = _image_geometry_keys(header)
    if bitpix_key == "BITPIX":
        return _last_scale_cards(header)
    image_header = Header(header)
    image_header["BITPIX"] = header[bitpix_key]
    return image_header


def _last_scale_cards(header: Header) -> Header:
    """*header* without the cards of a repeated BSCALE / BZERO / BLANK but
    its last."""
    last = repeated_scale_cards(header)
    if not last:
        return header
    return Header([card for card in header.cards if last.get(card.key, card) is card])


def _image_write_payload(
    hdu: TensorHDU, *, header: Header | None = None, native: bool = False
) -> Dict[str, Any]:
    """Carry file-backed pixels and their scaling cards together into a write."""
    data = hdu._data
    header = hdu.header if header is None else header
    if native and _has_no_axes(hdu):
        # As the file has it, and not an image with one axis of length 0.
        return _header_only_hdu_dict(header, native=True)
    if data is None:
        with numpy_export():
            data = hdu._read_native(raw_scale=True)
        header = _image_write_header(header)
    elif hasattr(data, "dtype") and not is_tensor(data):
        # A numpy image, written as given (see _write_coerce) once in native
        # byte order: the writer refuses a big-endian (astropy) array.
        data = _native_byte_order(data)
    else:
        data = hdu.to_tensor("cpu")
    return _image_hdu_dict_for_fits_write(data, header, native=native)


def _prepare_table_hdu_for_payload(hdu: Any) -> Optional[_TableWriteProxy]:
    """Normalize a table HDU into a ``_TableWriteProxy`` for the native writer.

    Materializes ``TableHDURef`` to CPU; handles ``TableHDU`` and any
    object with ``_raw_data`` + ``header`` attributes. Returns ``None``
    when *hdu* is not a table HDU (the caller must treat it as an image).
    """
    if isinstance(hdu, TableHDURef):
        hdu = hdu.materialize(device="cpu")

    if (
        getattr(hdu, "_replay", None) is not None
        and hasattr(hdu, "_raw_data")
        and hasattr(hdu, "_schema")
    ):
        # Internal write proxy: already normalized with schema-derived cards
        # (TSCAL/TZERO/TNULL) and a card-faithful replay header. Re-preparing
        # its raw data would drop those cards.
        return _TableWriteProxy(
            hdu._raw_data,
            hdu._replay,
            hdu._schema,
            getattr(hdu, "_logical_nulls", None),
            getattr(hdu, "_unnamed", False),
        )

    if _is_table_hdu_instance(hdu) or (
        hasattr(hdu, "_raw_data") and hasattr(hdu, "header")
    ):
        raw_data = dict(getattr(hdu, "_raw_data", {}))
        # select(), drop_columns() and add_column() keep the source header:
        # its column cards go to the columns of their names.
        source = _aligned_table_header(hdu.header, list(raw_data))
        # The header's TZEROn decides an unsigned column's storage, as
        # TableHDU.to_fits (table.write) decides it. String cells are one
        # string per row under a TDIM, as table.write stores them.
        from .._table._cell_shape import shape_rows_for_write, widths_of_texts

        raw_data, cell_schema = shape_rows_for_write(raw_data)
        raw_data, schema, _ = _prepare_unsigned_table_data_for_write(
            raw_data, cell_schema, header=source
        )
        scale_cards = _table_schema_scale_header_cards(schema)
        # Source TFORMn spellings (astropy bare 'J'/'I', exotic '8X'/'PJ') are
        # re-added verbatim only for the same column with the same cell
        # layout; decoded scaled columns re-derive instead. Bit and
        # wide string spellings are laid down by the writer via the schema.
        preserved, formats, stale = _preserved_table_tform_cards(source, raw_data)
        raw_data, formats = _char_matrices_as_strings(
            raw_data, formats, widths_of_texts(source) if source else {}
        )
        if formats:
            schema = {
                name: {
                    **(schema or {}).get(name, {}),
                    **({"format": formats[name]} if name in formats else {}),
                }
                for name in raw_data
            }
        header = _merge_fits_write_header(
            _merge_fits_write_header(
                _filter_header_cards(
                    _sanitize_table_header_for_write(source), frozenset(stale)
                ),
                preserved,
            ),
            scale_cards,
        )
        raw_data = _normalize_cpp_table_data(raw_data, fixed_strings=True)
        header = _without_unfit_column_cards(header, raw_data, schema, source=source)
        unnamed = is_unnamed_table(source)
        return _TableWriteProxy(raw_data, header, schema, unnamed=unnamed)

    return None


def _write_hdus_uncompressed(path: str, hdus: List[Any], overwrite: bool) -> None:
    """Write an HDU sequence through the uncompressed native writer.

    The native writers receive commentary-free header mappings plus the
    full card list (HISTORY/COMMENT included, ``_cards``), which they write
    in the same handle.
    """
    from torchfits import _native

    guard_fits_path(path)
    payload = _uncompressed_payload(hdus)
    invalidate_path_caches(path)
    _native.write_file(path, payload)
    invalidate_path_caches(path)


def _uncompressed_payload(hdus: List[Any]) -> List[Any]:
    """What the native writer takes for these HDUs."""
    if not hdus:
        # A FITS file must contain at least a primary HDU. The native writer
        # accepts an empty payload and writes a 2880-byte file whose only card
        # is END -- not a FITS file, which no reader can open. Measured: this
        # is what delete_hdu(path, 0) did to a single-HDU file (5760 valid
        # bytes replaced by 2880 unreadable ones, no error raised), and what
        # write(path, HDUList([])) left behind. The atomic-rename wrapper
        # faithfully replaced a good file with an invalid one, so the refusal
        # belongs here, below the rewrite paths rather than in each caller.
        #
        # write()'s image branch already refused an empty payload with
        # "At least one writable HDU is required"; this is the same contract
        # for the branches that had drifted past it.
        raise ValueError("At least one writable HDU is required")
    payload: List[Any] = []
    for idx, hdu in enumerate(hdus):  # noqa: B007
        table_proxy = _prepare_table_hdu_for_payload(hdu)
        if table_proxy is not None:
            payload.append(table_proxy)
            continue

        if not isinstance(hdu, TensorHDU):
            raise ValueError(
                f"Unsupported HDU type for write at index {idx}: {type(hdu).__name__}"
            )

        if _is_header_only_image_hdu(hdu):
            payload.append(
                _header_only_hdu_dict(getattr(hdu, "header", None), native=True)
            )
            continue
        payload.append(_image_write_payload(hdu, native=True))
    return payload


# Reuse the write-boundary CompImage drop sets instead of restating them here.
# This private copy had already drifted by one card -- it lacked ZCHECKSUM,
# which is exactly the class of stale keyword this module exists to prevent.
_COMPRESSION_HEADER_KEYS = _COMPRESSION_CARD_KEYS
_COMPRESSION_HEADER_PREFIXES = _COMPRESSION_CARD_PREFIXES


def _strip_compression_cards(header: Header) -> Header:
    """Drop CompImage Z* cards so an uncompressed rewrite cannot lie.

    The prefixed cards are indexed (ZVAL1, ZFORM2), and only those match: a
    keyword that just starts like one, such as ZVALUE or ZFORMAT, is the
    user's own and stays.
    """
    return _filter_header_cards(
        header, _COMPRESSION_HEADER_KEYS, _COMPRESSION_HEADER_PREFIXES
    )


# Cards that describe how the original pixels were stored (scaling, null
# code, value range, checksums), stale once the data is replaced.
_STORAGE_CARDS = frozenset(
    {
        "BSCALE",
        "BZERO",
        "BLANK",
        "DATAMIN",
        "DATAMAX",
        "DATASUM",
        "CHECKSUM",
    }
)


def without_storage_cards(header: Any) -> Header:
    """Copy of *header* without its storage and CompImage cards.

    For a header kept over new data: e.g. an unsigned-convention BZERO=32768
    replayed over different pixels makes every reader misinterpret them.
    """
    source = header if isinstance(header, Header) else Header(header)
    kept = [card for card in source.cards if card[0] not in _STORAGE_CARDS]
    return _strip_compression_cards(Header._from_cards(kept))


def _reject_64bit_integer_tile_compression(data: Any, algorithm: str, idx: int) -> None:
    """No tile codec takes BITPIX=64. Say so before anything is written."""
    if algorithm.strip().upper() == "NONE":
        return
    name = dtype_name(data) if hasattr(data, "dtype") else ""
    if name in ("int64", "uint64"):
        # A uint64 image arrives as its int64 storage (BZERO = 2**63): the
        # message names both rather than a dtype the caller did not pass.
        raise ValueError(
            "tile compression does not support 64-bit integer images "
            f"(HDU {idx} holds int64 or uint64 pixels); "
            "write uncompressed or convert to int32/float64"
        )


def _reject_plio_float(idx: int) -> None:
    """PLIO_1 stores integers only; refuse a float image like the other
    codec/dtype refusals (``ValueError``, still a ``RuntimeError``)."""
    raise _CodecRefusedError(
        "PLIO_1 compression algorithm does not support floating-point image "
        f"data (HDU {idx}); use RICE_1, GZIP_1 or another compress= codec"
    )


def _reject_small_default_hcompress_tile(data: Any, algorithm: str, idx: int) -> None:
    """HCOMPRESS_1 codes 2-D tiles of at least 4x4 pixels. The default tile
    (whole rows, 16 at a time) of an image narrower or shorter than that is
    refused before anything is written; an explicit ``tile_shape`` is checked by ``resolve_tile_dims``."""
    if algorithm.strip().upper() not in {"H", "HCOMPRESS", "HCOMPRESS_1"}:
        return
    if not hasattr(data, "dtype") or numel(data) == 0:
        return  # an empty image is stored uncompressed
    shape = tuple(data.shape)
    if len(shape) < 2 or min(shape[-1], shape[-2]) < 4:
        raise ValueError(
            "HCOMPRESS_1 needs 2-D tiles of at least 4x4 pixels, but image HDU "
            f"{idx} has shape {shape}; use another compress= codec"
        )


def _write_hdus_with_optional_compression(
    path: str,
    hdus: List[Any],
    compress: Union[bool, str] = False,
    *,
    overwrite: bool = True,
    options: Optional[CompressionOptions] = None,
) -> None:
    """Rewrite HDUs, optionally with tile-compressed images.

    ``options`` (tile geometry, ...) apply to every image HDU written.

    Like the uncompressed writer, the native writer gets commentary-free header
    mappings and the cards. BSCALE and BZERO, which the mapping of a compressed
    image omits, because the writer would scale the pixels with them, are written
    behind the others when the pixels are in the file (at index j+1: the compressed
    writer always emits its own empty primary).
    """
    guard_fits_path(path)
    algorithm = _resolve_compression_algorithm(compress)
    if algorithm is None:
        _write_hdus_uncompressed(path, hdus, overwrite=overwrite)
        return

    from torchfits import _native

    payload: list[Any] = []
    primary_header: Any = None
    any_float = False
    for idx, hdu in enumerate(hdus):  # noqa: B007
        table_proxy = _prepare_table_hdu_for_payload(hdu)
        if table_proxy is not None:
            payload.append(table_proxy)
            continue

        if not isinstance(hdu, TensorHDU):
            raise ValueError(
                f"Unsupported HDU type for rewrite at index {idx}: {type(hdu).__name__}"
            )

        # A compressed FITS file uses an empty primary HDU followed by compressed
        # image extensions; skip this placeholder to avoid duplicating it.
        if _is_skippable_empty_primary(idx, hdu):
            # Its user cards still belong on the primary the writer emits,
            # through the boundary every other header takes.
            given = getattr(hdu, "header", None)
            primary_header = _write_boundary_header(given) if given else None
            continue

        if _is_header_only_image_hdu(hdu):
            raise ValueError(
                f"HDU {idx} has a header but no data: a header-only HDU "
                "cannot be tile-compressed; give it data or write it "
                "without compress="
            )
        if _has_no_axes(hdu):
            payload.append(_image_write_payload(hdu, native=True))
            continue
        hdu_dict = _image_write_payload(hdu)
        _reject_64bit_integer_tile_compression(hdu_dict.get("data"), algorithm, idx)
        if options is None or options.tile_shape is None:
            _reject_small_default_hcompress_tile(hdu_dict.get("data"), algorithm, idx)
        converted = (
            options is not None
            and options.int_to_float
            and integer_image_as_float(hdu_dict)
        )
        replay_header = _payload_replay_header(hdu_dict)
        if replay_header is not None:
            header, now, later = cards_for_compressed_write(replay_header)
            hdu_dict.update(header=header, _cards=now, _later=later)
        if algorithm and algorithm.upper() in {"P", "PLIO", "PLIO_1"}:
            d: Any = hdu_dict.get("data")
            if hasattr(d, "dtype") and is_floating(d):
                _reject_plio_float(idx)
            # The scale cards as written: a "bzero" or "BSCALE " card is the
            # BZERO or BSCALE card the file gets.
            scale = written_values(
                replay_header if replay_header is not None else {}, _SCALE_NAMES
            )
            if (
                hasattr(d, "dtype")
                and dtype_name(d) == "int16"
                and scale.get("BZERO") == CONVENTION_OFFSET["I"]
                and scale.get("BSCALE", 1) == 1
            ):
                # PLIO only stores values in [0, 2**24): hand over the
                # physical uint16 pixels instead of the signed -32768 codes.
                flip = -CONVENTION_OFFSET["I"]  # the int16 sign bit
                if is_tensor(d):
                    hdu_dict["data"] = (d ^ flip).view(torch.uint16)
                else:
                    hdu_dict["data"] = (d ^ np.int16(flip)).view(np.uint16)
            stored: Any = hdu_dict.get("data")
            # int8 and uint8/uint16 pixels always land in range (CFITSIO
            # offsets signed bytes itself); int16/int32 storage may not.
            if (
                hasattr(stored, "dtype")
                and dtype_name(stored) in ("int16", "int32")
                and numel(stored)
            ):
                lo = int(stored.min())
                # No int16 is too large, so its maximum is only for the message.
                needs_max = lo < 0 or dtype_name(stored) == "int32"
                hi = int(stored.max()) if needs_max else 0
                if lo < 0 or hi >= 2**24:
                    # Say why before anything is written.
                    unsigned32 = (
                        dtype_name(stored) == "int32"
                        and scale.get("BZERO") == CONVENTION_OFFSET["J"]
                        and scale.get("BSCALE", 1) == 1
                    )
                    note = (
                        " (uint32 images are stored offset by -2**31)"
                        if unsigned32
                        else ""
                    )
                    raise ValueError(
                        "PLIO_1 can only store pixel values 0..2**24-1, but "
                        f"HDU {idx} holds stored values {lo}..{hi}{note}; use "
                        "RICE_1 or GZIP_1"
                    )
        if options is not None:
            data = hdu_dict["data"]
            any_float = any_float or is_floating(data)
            hdu_dict["_compression"] = options.image_options(
                data, idx, converted=converted
            )
        payload.append(hdu_dict)
    require_quantizable_image(options, any_float)

    invalidate_path_caches(path)
    _native.write_file(path, payload, algorithm=algorithm)
    # Structural cards (SIMPLE/NAXIS/...) are skipped by the card writer.
    _write_header_cards_if_supported(path, 0, primary_header, invalidate=False)
    for j, item in enumerate(payload):
        if isinstance(item, _TableWriteProxy):
            continue  # its ``_cards`` are in the file already
        if item.get("_later"):
            _native.write_cards(path, j + 1, item["_later"])
    invalidate_path_caches(path)


def _new_hdu_from_args(data: Any, header: Optional[Dict[str, Any]]) -> Any:
    from ..hdu import TableHDU

    if isinstance(data, (TableHDU, TableHDURef, TensorHDU)):
        # Never mutate the caller's HDU: build a header-replaced copy.
        return _hdu_with_header(data, Header(header)) if header is not None else data
    if isinstance(data, dict):
        if "data" in data and set(data) <= {"data", "header"}:
            # write() reads this dict as an image; taken as a table here it
            # turned an image extension into a BINTABLE without a word. A
            # dict without "data" ({"header": column} too) is a table to both.
            raise ValueError(
                "a dict with only a 'data' key (and 'header') is ambiguous: "
                "write() reads it as an image. Pass the image itself (with "
                "header=), or TableHDU({'data': ...}) for a table with a "
                "column named 'data'"
            )
        # A column dict, "data" column included among others (TableHDU
        # makes its Series and Arrow arrays the columns write() makes).
        return TableHDU(data, header=Header(header or {}))
    if is_tensor(data):
        return TensorHDU(data=data, header=Header(header or {}))
    if isinstance(data, np.ndarray) and data.dtype.names is None:
        # A NumPy image, as write() writes one (refused here before):
        # TensorHDU keeps the array, and an HDU is written from it as
        # write() writes the array.
        return TensorHDU(data=cast(Any, data), header=Header(header or {}))
    columns = _normalize_table_input(data)
    if columns is not data and isinstance(columns, dict):
        # An Arrow table or batch, a pandas or polars DataFrame or an astropy
        # Table: the table write() writes from it.
        from .._table.described import header_of, units_of, with_unit_cards

        described = header_of(header, data)
        described = with_unit_cards(described, units_of(data), list(columns))
        return TableHDU(columns, header=Header(described or {}))
    raise ValueError(f"Unsupported HDU data type: {type(data)}")


def _is_table_hdu(hdu: Any) -> bool:
    return (
        _is_table_hdu_instance(hdu)
        or isinstance(hdu, TableHDURef)
        or hasattr(hdu, "_raw_data")
    )


def _require_primary_capable(new_hdu: Any, compress: Union[bool, str]) -> None:
    """Refuse a new HDU that cannot be the primary HDU (index 0)."""
    if _is_table_hdu(new_hdu):
        raise ValueError(
            "A table cannot be the primary HDU (index 0): the file would gain an "
            "empty primary and every HDU would shift by one. Insert or replace "
            "the table at index >= 1, or keep an HDU in front of it."
        )
    if _resolve_compression_algorithm(compress) is not None:
        raise ValueError(
            "compress= cannot apply at index 0: a tile-compressed image is stored "
            "as a binary-table extension and cannot be the primary HDU. Write it "
            "at index >= 1, or without compress=."
        )


@contextlib.contextmanager
def _scratch_hdu(
    new_hdu: Any,
    compress: Union[bool, str],
    options: Optional[CompressionOptions],
) -> Iterator[Tuple[str, int, int]]:
    """Write ``new_hdu`` alone to a scratch file; yield ``(path, start, end)``
    of its bytes, which come behind an empty primary.
    """
    # The writer creates it, and only if nothing has the name.
    name = f"torchfits-hdu-{os.urandom(8).hex()}.fits"
    scratch = os.path.join(tempfile.gettempdir(), name)
    try:
        empty = TensorHDU(data=torch.empty(0), header=Header({"NAXIS": 0}))
        from . import write_api

        write_api._write_hdus_with_optional_compression(  # type: ignore[attr-defined]
            scratch,
            [empty, new_hdu],
            compress=compress,
            overwrite=False,
            options=options,
        )
        start, _data, end = hdu_byte_spans(scratch)[1]
        yield scratch, start, end
    finally:
        invalidate_path_caches(scratch)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(scratch)


def _publish_with(
    path: str,
    new_hdu: Any,
    before: List[Piece],
    after: List[Piece],
    *,
    at: int,
    compress: Union[bool, str] = False,
    options: Optional[CompressionOptions] = None,
    restamp: Sequence[int] = (),
) -> None:
    """Atomically replace ``path`` with ``new_hdu`` between these pieces. One of an opened
    file keeps its bytes.

    ``restamp`` is that of :func:`publish_spliced`, and ``at`` the number that the HDU gets.
    """
    if _resolve_compression_algorithm(compress) is not None:
        with _scratch_hdu(new_hdu, compress, options) as piece:
            pieces = _nonempty([*before, piece, *after])
            publish_spliced(path, pieces, restamp=restamp)
        return
    from torchfits import _native
    from ._hdu_copies import with_copy

    def publish(
        copy: Optional[List[Piece]], is_stale: bool, check: Callable[[], None]
    ) -> None:
        payload = _uncompressed_payload([new_hdu]) if copy is None else []
        with edited_copy(path) as temp_path:
            if before:
                _native.assemble_file(temp_path, before)
            # Straight to its place, so that no second copy of it is ever made.
            if copy is None:
                _native.write_file(temp_path, payload, at_end=bool(before))
            else:
                _native.assemble_file(temp_path, copy, at_end=bool(before))
            _native.assemble_file(temp_path, _nonempty(after), at_end=True)
            restamp_hdus(temp_path, {*restamp, at} if is_stale else restamp)
            check()

    with_copy(new_hdu, publish, is_first=not before)


@one_move_at_a_time
@in_a_copy
def insert_hdu(
    path: str,
    data: Any,
    index: int = 1,
    header: Optional[Dict[str, Any]] = None,
    compress: Union[bool, str] = False,
    *,
    tile_shape: Optional[Sequence[int]] = None,
    quantize_level: Optional[float] = None,
    quantize_method: Optional[str] = None,
    dither_seed: Optional[int] = None,
    int_to_float: bool = False,
) -> None:
    """Insert a new HDU into an existing FITS file.

    Only the new HDU is written (``compress=`` and the tile-compression
    keywords of :func:`torchfits.write` apply to it alone); every other HDU
    is copied byte-for-byte. Inserting at index 0 turns the old
    primary into an IMAGE extension (header cards converted, data unchanged).
    """
    index = as_hdu(index)  # an int, whatever library its type is of
    if isinstance(index, bool) or not isinstance(index, int):
        raise TypeError("index must be an integer HDU position")
    options = compression_options(
        compress,
        tile_shape=tile_shape,
        quantize_level=quantize_level,
        quantize_method=quantize_method,
        dither_seed=dither_seed,
        int_to_float=int_to_float,
    )
    new_hdu = _new_hdu_from_args(data, header)
    path = edit_path(path)
    hdus = _file_hdus(path)
    if index < 0 or index > len(hdus):
        error = HDUNotFoundError.for_request(path, index, len(hdus))
        error.add_note(f"insert_hdu positions are 0..{len(hdus)}")
        raise error
    stamp = _has_checksums(hdus)
    end = None  # through EOF: keeps bytes after the last HDU

    if index == 0:
        _require_primary_capable(new_hdu, compress)
        _start, old_data, _end, old_raw = hdus[0]
        converted = primary_as_image_extension(old_raw)
        restamp = [0] if stamp else []
        if header_has_card(old_raw, *_CHECKSUM_KEYS):
            restamp.append(1)
        after: List[Piece] = [converted, (path, old_data, end)]
        _publish_with(path, new_hdu, [], after, at=0, restamp=restamp)
    else:
        cut = hdus[index - 1][2]
        _publish_with(
            path,
            new_hdu,
            [(path, 0, cut)],
            [(path, cut, end)],
            at=index,
            compress=compress,
            options=options,
            restamp=[index] if stamp else [],
        )
    hdus_moved(path, lambda at: at + (at >= index))


@one_move_at_a_time
@in_a_copy
def replace_hdu(
    path: str,
    hdu: int | str | tuple[str, int],
    data: Any,
    header: Optional[Dict[str, Any]] = None,
    compress: Union[bool, str] = False,
    *,
    tile_shape: Optional[Sequence[int]] = None,
    quantize_level: Optional[float] = None,
    quantize_method: Optional[str] = None,
    dither_seed: Optional[int] = None,
    int_to_float: bool = False,
) -> None:
    """Replace an HDU by index or EXTNAME.

    Only the replacement is written (``compress=`` and the tile-compression
    keywords of :func:`torchfits.write` apply to it alone); every other HDU
    is copied byte-for-byte.
    """
    options = compression_options(
        compress,
        tile_shape=tile_shape,
        quantize_level=quantize_level,
        quantize_method=quantize_method,
        dither_seed=dither_seed,
        int_to_float=int_to_float,
    )
    preserve_header = header is None and not (
        isinstance(data, (TableHDURef, TensorHDU)) or _is_table_hdu_instance(data)
    )
    new_hdu = _new_hdu_from_args(data, header)
    path = edit_path(path)
    hdus = _file_hdus(path)
    target = _resolve_target(path, len(hdus), hdu)

    if preserve_header:
        # Keep the original header (e.g. EXTNAME/WCS) unless the caller
        # overrides it. Scaling and checksum keys describe the REPLACED
        # payload's storage: replaying e.g. an unsigned-convention BZERO=32768
        # over different data makes every reader misinterpret the new bytes,
        # so they are dropped and the writer emits canonical keywords.
        preserved = without_storage_cards(_file_header(path, target))
        if isinstance(new_hdu, TensorHDU):
            new_hdu._header = preserved
        else:
            new_hdu.header = preserved

    stamp = _has_checksums(hdus)
    if target == 0:
        _require_primary_capable(new_hdu, compress)
    start, _data, stop, _raw = hdus[target]
    _publish_with(
        path,
        new_hdu,
        [] if target == 0 else [(path, 0, start)],
        [(path, stop, None)],
        at=target,
        compress=compress,
        options=options,
        restamp=[target] if stamp else [],
    )
    hdus_moved(path, lambda at: None if at == target else at)
