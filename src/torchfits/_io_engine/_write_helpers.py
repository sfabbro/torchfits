"""Write-path normalization helpers for FITS I/O."""

from __future__ import annotations

import logging
import math
import warnings
from typing import Any, Dict, Iterator, List, Optional, TYPE_CHECKING

from .._native_arrays import LazyModule, dtype_name, is_floating, is_tensor, numel

if TYPE_CHECKING:
    import numpy as np
    import torch
    from torch import Tensor
else:
    # Torch-free at import: rewriting file-backed images moves numpy arrays
    # (``_native_arrays``); torch loads only for tensor payloads.
    torch = LazyModule("torch")

from ..hdu import Header
from .._hdu.card import _COMMENTARY_KEYS as _COMMENTARY_HEADER_KEYS
from ._file_ops import (
    _invalidate_path_caches,
)
from .._errors import QuantizeError as QuantizeError
from ._caller_offset import caller_zero, store_with_caller_offset
from ._blank_code import blank_as_stored_code
from .._errors import TorchFitsError
from .quantize import (
    parse_image_quantize_spec,
    parse_table_quantize_spec,
    quantize_int16_robust,
)


_log = logging.getLogger(__name__)


class UInt64WriteError(ValueError, TorchFitsError):
    """Kept for compatibility; uint64 is now written with the FITS 4.0
    BZERO/TZERO = 2**63 convention and this is no longer raised."""


# The two-line COMMENT block CFITSIO stamps on every primary HDU it creates.
_CFITSIO_STANDARD_COMMENTS = frozenset(
    {
        "FITS (Flexible Image Transport System) format is defined in 'Astronomy",
        "and Astrophysics', volume 376, page 359; bibcode: 2001A&A...376..359H",
    }
)

# CHECKSUM/DATASUM describe one payload byte-for-byte; replaying a copy from a
# source header makes a freshly written file fail verification. Fresh keywords
# are stamped by write(..., checksum=True) / restamp after rewrites.
_STALE_CHECKSUM_KEYS = frozenset({"CHECKSUM", "DATASUM"})

# Table cards the writer derives from the payload (column names/formats and
# TSCAL/TZERO rescale). A stale copy in a user header -- typically one read
# from a different table -- must never override the derived cards: a wrong
# TFORM relabels the stored bytes and a wrong NAXIS2 forges rows. TUNIT/TDIM/
# TNULL are annotations the writer does not derive and are kept.
_TABLE_DERIVED_KEYS = frozenset(
    {
        "SIMPLE",
        "XTENSION",
        "BITPIX",
        "NAXIS",
        "EXTEND",
        "PCOUNT",
        "GCOUNT",
        "TFIELDS",
        "THEAP",
    }
)
_TABLE_DERIVED_KEY_PREFIXES = ("NAXIS", "TTYPE", "TFORM", "TSCAL", "TZERO")

# CompImage compression metadata: the compressed writer derives these from the
# tiles it stores. A compressed image extension read back as raw cards carries
# Z* and tile-column TFORM/TTYPE cards of its bintable skeleton; replaying them
# onto a fresh write corrupts the new tile layout (the reader then surfaces the
# mangled extension as a table).
_COMPRESSION_CARD_KEYS = frozenset(
    {
        "ZIMAGE",
        "ZCMPTYPE",
        "ZBITPIX",
        "ZNAXIS",
        "ZPCOUNT",
        "ZGCOUNT",
        "ZCHECKSUM",
        "ZHECKSUM",
        "ZDATASUM",
        "ZQUANTIZ",
        "ZBLANK",
    }
)
# ZDITHER<n> is the subtractive-dither offset CFITSIO stamps for the
# SUBTRACTIVE_DITHER_1 quantizer. It is neither in the exact set nor covered by
# any other prefix, so reading a tile-compressed MEF and writing it back
# uncompressed used to leave a ZDITHER0 card on an IMAGE extension that has no
# tiles and no dither. Drop it as a prefix so every n is covered.
_COMPRESSION_CARD_PREFIXES = ("ZNAXIS", "ZTILE", "ZNAME", "ZVAL", "ZDITHER")

_WRITE_BOUNDARY_DROP_KEYS = (
    _STALE_CHECKSUM_KEYS | _TABLE_DERIVED_KEYS | _COMPRESSION_CARD_KEYS
)
_WRITE_BOUNDARY_DROP_PREFIXES = _TABLE_DERIVED_KEY_PREFIXES + _COMPRESSION_CARD_PREFIXES


def _filter_header_cards(
    header: Any,
    drop_keys: frozenset[str],
    drop_prefixes: tuple[str, ...] = (),
) -> Header:
    """Card-faithful copy of *header* minus the matching cards (duplicates and
    card order preserved)."""
    source = header if isinstance(header, Header) else Header(header or {})
    # One bulk Header build (a 100k-card HISTORY block): appending
    # card by card cost ~3 us per card.
    return Header(
        [
            card
            for card in source.cards
            if not (
                (key_u := str(card.key).upper()) in drop_keys
                or _is_indexed_header_key(key_u, drop_prefixes)
            )
        ]
    )


def _is_indexed_header_key(key: str, prefixes: tuple[str, ...]) -> bool:
    """Match indexed FITS names like NAXIS2 without matching NAXISERR."""
    return bool(
        prefixes and key[-1:].isdigit() and key.rstrip("0123456789") in prefixes
    )


def _write_boundary_header(header: Any) -> Header:
    """Write-boundary header for one HDU.

    Cards the writer derives from the payload are dropped so stale copies in
    a user header can never relabel or rescale the new data: the structural
    block, CHECKSUM/DATASUM, CompImage Z* metadata and the table column
    descriptors (TTYPE/TFORM/TSCAL/TZERO). HISTORY/COMMENT cards are kept
    here (the replay step writes them faithfully). Rewrites re-add the source
    TFORM spelling per column via _preserved_table_tform_cards.
    """
    kept = _filter_header_cards(
        header, _WRITE_BOUNDARY_DROP_KEYS, _WRITE_BOUNDARY_DROP_PREFIXES
    )
    if "" in kept and any(
        card.key == "" and not isinstance(card.value, str) for card in kept.cards
    ):
        raise ValueError("a header keyword is empty and has no commentary text")
    for key in {str(card.key) for card in kept.cards}:
        _check_keyword_name(key)
    return kept


def _check_keyword_name(key: str) -> None:
    """Refuse a ``header=`` keyword CFITSIO would rewrite (``BAD=K`` -> ``BADK``).

    The same rule as ``update_header`` / ``torchfits setkey``, except that a
    short name with a ``.`` is accepted (it is written as a ``HIERARCH``
    card, and ``read_header`` returns such cards under their bare name).
    """
    from ._header_edit import normalize_keyword

    bare = key.strip()
    if key == "" or bare.upper() in {"HISTORY", "COMMENT", "CONTINUE"}:
        return
    if not bare:
        raise ValueError("a header keyword is empty")
    try:
        normalize_keyword(bare)
    except ValueError:
        if "." in bare and len(bare) <= 8 and " " not in bare:
            normalize_keyword(f"HIERARCH {bare}")
            return
        raise


def _prepared_tform_code(value: Any) -> Optional[str]:
    """TFORM type char matching a prepared column's storage, or None when the
    storage is not a plain numeric/bool cell (strings, VLA, bits)."""
    import numpy as np

    if is_tensor(value):
        mapping: Dict[Any, str] = {
            torch.int8: "B",
            torch.uint8: "B",
            torch.int16: "I",
            torch.int32: "J",
            torch.int64: "K",
            torch.float32: "E",
            torch.float64: "D",
            torch.bool: "L",
            torch.complex64: "C",
            torch.complex128: "M",
        }
        return mapping.get(value.dtype)
    if isinstance(value, np.ndarray):
        mapping = {
            np.dtype("int8"): "B",
            np.dtype("uint8"): "B",
            np.dtype("int16"): "I",
            np.dtype("int32"): "J",
            np.dtype("int64"): "K",
            np.dtype("float32"): "E",
            np.dtype("float64"): "D",
            np.dtype("bool"): "L",
            np.dtype("complex64"): "C",
            np.dtype("complex128"): "M",
        }
        return mapping.get(value.dtype)
    return None


_VLA_SIGNATURE_CODES: Dict[Any, str] = {
    ("b", 1): "L",
    ("u", 1): "B",
    ("i", 1): "B",
    ("i", 2): "I",
    ("i", 4): "J",
    ("i", 8): "K",
    ("f", 4): "E",
    ("f", 8): "D",
    ("c", 8): "C",
    ("c", 16): "M",
}

# Per-column annotation cards: they describe column n by position, so they
# are stale once column n is a different column. TDIM/TNULL also describe
# the cell layout/type and go stale when that changes.
_TABLE_COLUMN_ANNOTATION_PREFIXES = (
    "TUNIT",
    "TDISP",
    "TCTYP",
    "TCUNI",
    "TCRPX",
    "TCRVL",
    "TCDLT",
    "TCROT",
    "TLMIN",
    "TLMAX",
    "TDMIN",
    "TDMAX",
)


def _parse_binary_tform(tform: Any) -> Optional[tuple[int, str, str]]:
    """(repeat, code, rest) of a binary-table TFORM, or None if malformed."""
    import re

    m = re.fullmatch(r"\s*(\d*)\s*([A-Za-z])(.*?)\s*", str(tform))
    if m is None:
        return None
    return (int(m.group(1)) if m.group(1) else 1, m.group(2).upper(), m.group(3))


def _derived_column_layout(value: Any) -> Optional[tuple[str, int, str]]:
    """(kind, repeat, code) the table writer derives for a prepared column.

    ``kind`` is 'num' (fixed-width numeric/bool), 'str' (repeat = max string
    length) or 'vla' (repeat = max row length). None when unknown.
    """
    import numpy as np

    code = _prepared_tform_code(value)
    if code is not None:
        shape = tuple(value.shape)
        repeat = 1
        for size in shape[1:]:
            repeat *= int(size)
        return ("num", repeat, code)
    if isinstance(value, np.ndarray) and value.dtype.kind in {"U", "S"}:
        lengths = [len(x) for x in value.reshape(-1).tolist()]
        return ("str", max([1, *lengths]), "A")
    if isinstance(value, (list, tuple)) or (
        isinstance(value, np.ndarray) and value.dtype == np.object_
    ):
        items = list(value)
        if any(isinstance(x, (str, bytes, np.str_, np.bytes_)) for x in items):
            lengths = [len(x) for x in items if x is not None]
            return ("str", max([1, *lengths]), "A")
        sig = None
        max_len = 0
        for item in items:
            s = _vla_item_signature(item)
            if s is None:
                return None
            if s == ("none",):
                continue
            n = int(np.asarray(item).size) if not is_tensor(item) else item.numel()
            max_len = max(max_len, n)
            if n and sig is None:
                sig = s
        letter = _VLA_SIGNATURE_CODES.get(sig) if sig is not None else None
        return ("vla", max_len, letter) if letter else None
    return None


def _preserved_table_tform_cards(
    source_header: Any, prepared_data: Dict[str, Any]
) -> tuple[Dict[str, Any], Dict[str, str], set[str]]:
    """Source ``TFORMn`` spellings a rewrite may keep, by column.

    Returns ``(tform_cards, schema_formats, stale_keys)``:

    * ``tform_cards`` -- source TFORMn kept verbatim (astropy spells repeat-1
      formats as bare 'J'; the writer derives '1J'). A source spelling is
      kept only when TTYPEn names the same column and it describes exactly
      the cells the writer lays down: the same repeat and type code, so a
      6J column replaced by a scalar, or a 10A column replaced by int64,
      never gets relabeled (the replay step writes these cards verbatim). A
      column whose data left its storage domain (TSCAL/TZERO-scaled ints
      decoded to floats) does not keep its TFORM either.
    * ``schema_formats`` -- spellings the writer must lay down itself
      because the derived layout differs in bytes: 'rX' bits from a bool
      payload, a wider 'wA' than the longest string.
    * ``stale_keys`` -- per-column annotation cards (TDIM/TNULL/TUNIT/...)
      describing a column that is no longer at that position or whose cells
      changed.
    """

    src = (
        source_header
        if isinstance(source_header, Header)
        else Header(source_header or {})
    )
    cards: Dict[str, Any] = {}
    formats: Dict[str, str] = {}
    stale: set[str] = set()
    ncols = len(prepared_data)
    for key in src.keys():
        ku = str(key).upper()
        for prefix in ("TDIM", "TNULL", *_TABLE_COLUMN_ANNOTATION_PREFIXES):
            suffix = ku[len(prefix) :]
            if ku.startswith(prefix) and suffix.isdigit() and int(suffix) > ncols:
                stale.add(ku)

    for i, (name, value) in enumerate(prepared_data.items(), start=1):
        source_name = src.get(f"TTYPE{i}")
        # No TTYPEn: a hand-built header annotating the new columns.
        same_column = (
            source_name is None or str(source_name).strip() == str(name).strip()
        )
        if not same_column:
            stale.update(
                f"{prefix}{i}"
                for prefix in ("TDIM", "TNULL", *_TABLE_COLUMN_ANNOTATION_PREFIXES)
            )
            continue
        tform = src.get(f"TFORM{i}")
        if tform is None:
            continue  # nothing describes the old cells; annotations stand
        parsed = _parse_binary_tform(tform)
        derived = _derived_column_layout(value)
        keep = False
        if parsed is not None and derived is not None:
            s_repeat, s_code, s_rest = parsed
            kind, d_repeat, d_code = derived
            is_u8_matrix = d_code == "B" and getattr(value, "ndim", 1) == 2
            if kind == "num":
                if s_code == d_code and s_repeat == d_repeat and not s_rest:
                    keep = True
                elif s_code == "A" and is_u8_matrix and s_repeat == d_repeat:
                    # Strings read back as (rows, width) uint8: same bytes.
                    keep = True
                elif s_code == "X" and d_code == "L" and s_repeat == d_repeat:
                    keep = True
                    formats[str(name)] = str(tform).strip()
            elif kind == "str":
                if s_code == "A" and s_repeat >= d_repeat and not s_rest:
                    keep = True
                    formats[str(name)] = str(tform).strip()
            elif kind == "vla":
                rest = s_rest.strip().upper()
                if s_code == "P" and s_repeat in (0, 1) and rest[:1] == d_code:
                    bound = rest[1:].strip()
                    keep = bound == "" or bound == f"({d_repeat})"
        if keep:
            cards[f"TFORM{i}"] = tform
        else:
            # Cell type/shape changed: TNULL and TDIM no longer describe it.
            stale.update((f"TNULL{i}", f"TDIM{i}"))
            if (
                parsed is not None
                and derived is not None
                and derived[0] == "num"
                and parsed[0] == derived[1]
            ):
                # Same element count (e.g. scaled ints decoded to floats):
                # TDIM still describes the cell shape.
                stale.discard(f"TDIM{i}")
    return cards, formats, stale


def _cpp_header_mapping(header: Header) -> Dict[str, Any]:
    """Mapping view of a write-boundary header for the C++ dict writers.

    HISTORY/COMMENT are excluded: the C++ ``fits_update_key`` loop mangles
    them into value cards (the replay step writes them properly).
    """
    out = dict(header)
    for key in list(out):
        if str(key).upper() in _COMMENTARY_HEADER_KEYS:
            del out[key]
    return out


def _merged_write_header(base: Any, overlay: Any) -> Header:
    """Card-faithful header merge for write(header=) semantics.

    Overlay value cards replace the base's, HISTORY/COMMENT cards append
    (they legitimately repeat); card order and comments are preserved.
    """
    merged = Header(base) if isinstance(base, Header) else Header(base or {})
    user = overlay if isinstance(overlay, Header) else Header(overlay or {})
    for card in user.cards:
        if str(card.key).upper() in _COMMENTARY_HEADER_KEYS:
            merged.append(card)
        else:
            merged.remove(str(card.key), ignore_missing=True, remove_all=True)
            merged.append(card)
    return merged


def _require_image_hdu_dict_keys(item: Dict[str, Any]) -> None:
    """Image dict-HDUs carry exactly 'data' and 'header'; extra keys would be
    silently dropped from the written file."""
    extra = sorted(str(k) for k in item if k != "data" and k != "header")
    if extra:
        raise ValueError(
            "HDU dictionary may contain only 'data' and 'header' keys; "
            f"unexpected keys: {extra!r}"
        )


def _ndarray_to_tensor(arr: Any) -> Tensor:
    """``torch.as_tensor`` for numpy images; torch cannot view negative
    strides (``a[::-1]``), so those are copied to a contiguous array first."""
    if any(stride < 0 for stride in getattr(arr, "strides", ())):
        import numpy as np

        arr = np.ascontiguousarray(arr)
    return torch.as_tensor(_native_byte_order(arr))


def _native_byte_order(arr: Any) -> Any:
    """*arr* in native byte order (one copy for a big-endian ``>f4`` array,
    e.g. data read by astropy); native arrays are returned unchanged.

    FITS stores big-endian, but CFITSIO swaps from native order itself, so
    the payload must be native: torch refuses non-native arrays outright.
    """
    dtype: Any = getattr(arr, "dtype", None)
    if getattr(dtype, "isnative", True):  # native numpy, a tensor, a list
        return arr
    return arr.astype(dtype.newbyteorder("="))


# The numpy image dtypes the writers take: the ones torch.as_tensor accepts
# (numpy images used to be converted with it), so both routes refuse alike.
_NUMPY_IMAGE_DTYPES = frozenset(
    {
        "bool",
        "uint8",
        "int8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
        "float16",
        "float32",
        "float64",
        "complex64",
        "complex128",
    }
)


def _ndarray_for_write(arr: Any) -> Any:
    """A numpy image as the native writer takes it, without importing torch.

    Same dtypes as the former ``torch.as_tensor`` conversion
    (``_NUMPY_IMAGE_DTYPES``); a big-endian array is swapped to native order
    and the payload is then made C-contiguous by
    ``_host_tensor_for_fits_write``.
    """
    name = dtype_name(arr)
    if arr.dtype.kind == "O" or name not in _NUMPY_IMAGE_DTYPES:
        raise TypeError(
            f"can't convert np.ndarray of type numpy.{arr.dtype.type.__name__}. "
            "The only supported types are: float64, float32, float16, complex64, "
            "complex128, int64, int32, int16, int8, uint64, uint32, uint16, "
            "uint8, and bool."
        )
    return _native_byte_order(arr)


def _host_tensor_for_fits_write(tensor: Tensor) -> Tensor:
    """Move image tensors to CPU and make them contiguous for CFITSIO writes.

    ``fits_write_img`` consumes ``nelements`` contiguous elements, so a sliced,
    transposed, or negative-stride view must be materialized first (torch handles
    any ndim, unlike the C++ 1D/2D copy helper). GPU tensors are unsupported.
    A numpy image (a file-backed HDU read without torch) is made C-contiguous.
    """
    if not is_tensor(tensor):
        import numpy as np

        return np.ascontiguousarray(tensor)  # type: ignore[return-value]
    if tensor.device.type != "cpu":
        tensor = tensor.detach().cpu()
    return tensor.contiguous()


def _element_nulls(pa: Any, column: Any) -> bool:
    """A list column holds a null below its own cells (an element, or an
    inner cell of a nested list)."""
    arr = column
    while (
        pa.types.is_list(arr.type)
        or pa.types.is_large_list(arr.type)
        or (pa.types.is_fixed_size_list(arr.type))
    ):
        arr = arr.flatten()  # the values of the non-null cells
        if arr.null_count:
            return True
    return False


def _arrow_column_values(column: Any, field: Any = None) -> Any:
    """One Arrow column as the writer's column value.

    A fixed-size list of numbers or booleans with no nulls -- how every
    torchfits reader returns a vector column (TFORM ``rX``) -- becomes a 2-D
    array, so it is written back as a fixed-width vector column instead of a
    variable-length one. Nested fixed-size lists and ``fixed_shape_tensor``
    columns (N-D cells) become ``(nrows, *cell)`` arrays, as does a vector
    column whose ``field`` carries ``fits_tdim`` metadata; the writer stores
    those with ``TDIM``. Anything else goes through ``to_numpy`` (nullable
    integers widen to float with NaN, string nulls are blank) or, failing
    that, ``to_pylist``.
    """
    from .._table._cell_shape import (
        _has_nulls,
        arrow_cell_values,
        arrow_metadata_cells,
        arrow_unnest,
        flat_slots,
    )

    try:
        import pyarrow as pa

        inner = column.type
        levels = []
        while pa.types.is_fixed_size_list(inner) or pa.types.is_list(inner):
            levels.append(getattr(inner, "list_size", None))
            inner = inner.value_type
        if pa.types.is_boolean(inner):
            name = field.name if field is not None else "?"
            if isinstance(column, pa.ChunkedArray):
                column = column.combine_chunks()
            if None in levels:
                # A variable-length axis: its null cells are empty cells (the
                # variable-length path below); a null element has no form.
                if _element_nulls(pa, column):
                    raise _variable_logical_nulls_error(name)
            elif _has_nulls(pa, column):
                # Scalar, vector or N-D cells: nulls become FITS logical nulls
                # (see logical_with_nulls); a TDIM in the metadata still shapes
                # a flat vector.
                import numpy as np

                values, missing = flat_slots(pa, column)
                truth = values.fill_null(False).to_numpy(zero_copy_only=False)
                shape = [len(column), *(int(n) for n in levels if n is not None)]
                encoded = logical_nulls(
                    np.asarray(truth, dtype=bool).reshape(shape),
                    np.asarray(missing, dtype=bool).reshape(shape),
                )
                return arrow_metadata_cells(encoded, field)
        cells = arrow_cell_values(pa, column, field)
        if cells is not None:
            return cells
        column = arrow_unnest(pa, column)
    except ImportError:
        pass
    return arrow_metadata_cells(_arrow_flat_column_values(column), field)


def _arrow_flat_column_values(column: Any) -> Any:
    try:
        import pyarrow as pa
    except ImportError:  # not an Arrow column after all
        return column.to_numpy(zero_copy_only=False)
    # Conversion failures of this column (types to_numpy cannot express);
    # anything else is a real error and propagates.
    conversion_errors = (pa.ArrowException, ValueError, TypeError, NotImplementedError)
    try:
        typ = column.type
        if (
            pa.types.is_fixed_size_list(typ)
            and column.null_count == 0
            and (
                pa.types.is_integer(typ.value_type)
                or pa.types.is_floating(typ.value_type)
                or pa.types.is_boolean(typ.value_type)
            )
        ):
            arr = (
                column.combine_chunks() if hasattr(column, "combine_chunks") else column
            )
            flat = arr.flatten()
            if flat.null_count == 0:
                return flat.to_numpy(zero_copy_only=False).reshape(
                    len(arr), typ.list_size
                )
    except conversion_errors:
        _log.debug("fixed-size-list fast path failed; using to_numpy", exc_info=True)
    typ = getattr(column, "type", None)
    if (
        typ is not None
        and (
            pa.types.is_string(typ)
            or pa.types.is_large_string(typ)
            or pa.types.is_binary(typ)
            or pa.types.is_large_binary(typ)
        )
        and len(column) == 0
    ):
        # to_numpy gives an empty object array, from which the writer cannot
        # tell a character column (std::bad_cast before).
        import numpy

        return numpy.array([], dtype="<U1")
    try:
        return column.to_numpy(zero_copy_only=False)
    except conversion_errors:
        return column.to_pylist()


def _normalize_table_input(data: Any) -> Any:
    """Normalize Table/DataFrame inputs (Astropy, Arrow, Polars, Pandas) into a columnar dict."""
    if isinstance(data, dict):
        return data
    # Astropy Table / QTable
    if hasattr(data, "colnames") and hasattr(data, "columns"):
        return {str(col): data[col] for col in data.colnames}
    # PyArrow Table / RecordBatch
    if hasattr(data, "column_names") and hasattr(data, "column"):
        fields = getattr(data, "schema", None)
        return {
            name: _arrow_column_values(
                data.column(i), fields.field(i) if fields is not None else None
            )
            for i, name in enumerate(data.column_names)
        }
    # Polars DataFrame
    if hasattr(data, "columns") and hasattr(data, "to_dict"):
        try:
            return {col: _frame_column(data[col]) for col in data.columns}
        except Exception:
            # Polars errors derive from Exception only (PolarsError), so no
            # narrower clause catches a column to_numpy cannot express.
            _log.debug("DataFrame to_numpy failed; using to_dict", exc_info=True)
            return dict(data.to_dict(as_series=False))
    # Pandas DataFrame
    if hasattr(data, "columns") and hasattr(data, "to_dict"):
        return {col: _frame_column(data[col]) for col in data.columns}
    return data


def _frame_column(series: Any) -> Any:
    """A pandas / polars column as numpy. A nullable boolean column with
    nulls comes back encoded as logical nulls (see :func:`logical_with_nulls`)
    straight from its dtype, so a column of nulls only stays logical."""
    import numpy as np

    values = series.to_numpy()
    if str(getattr(series, "dtype", "")).lower() != "boolean":
        return values
    if not (isinstance(values, np.ndarray) and values.dtype == np.object_):
        return values  # no nulls: a plain bool array
    nulls = [_is_null(v) for v in values]
    return logical_nulls([not m and bool(v) for v, m in zip(values, nulls)], nulls)


def _merge_fits_write_header(
    header: Optional[Dict[str, Any]], extra: Dict[str, Any]
) -> Header:
    """Copy a header and overlay write-time FITS convention metadata."""
    out = Header(header or {})
    for key, value in extra.items():
        out[key] = value
    return out


def _unsigned_image_storage_for_fits_write(
    tensor: Tensor,
) -> tuple[Tensor, Dict[str, Any]]:
    """Convert unsigned image tensors to FITS-standard signed storage.

    FITS image HDUs do not have native uint16/uint32 BITPIX values. Astropy and
    fitsio represent those logical dtypes with signed storage plus BSCALE/BZERO.
    Convert before delegating to the C++ writer so torchfits emits files those
    libraries read back as unsigned data.
    """
    tensor = _host_tensor_for_fits_write(tensor)
    name = dtype_name(tensor)
    cards = _UNSIGNED_OFFSET_CARDS.get(name)
    if cards is None:
        return tensor, {}
    if not is_tensor(tensor):
        import numpy as np

        # Same sign-bit flip on a numpy image: uint64 -> int64 ^ -2**63, ...
        array: Any = tensor
        signed: Any = {"uint16": np.int16, "uint32": np.int32, "uint64": np.int64}
        storage = signed[name]
        return array.view(storage) ^ storage(np.iinfo(storage).min), dict(cards)
    if tensor.dtype == torch.uint64:
        # Subtracting 2**63 modulo 2**64 is flipping the sign bit.
        raw: Tensor = tensor.view(torch.int64) ^ torch.iinfo(torch.int64).min
    elif tensor.dtype == torch.uint16:
        raw = tensor.view(torch.int16) ^ -32768
    else:
        raw = tensor.view(torch.int32) ^ -2147483648
    return raw, dict(cards)


# FITS stores unsigned images as signed storage offset by BZERO. The exact
# integer 2**63 card (not a float spelling) is what FITS 4.0 §5.3 and other
# readers write; the native card writer takes big ints.
# Keyed by dtype name (``_native_arrays.dtype_name``): tensor or numpy image.
_UNSIGNED_OFFSET_CARDS: Dict[str, Dict[str, Any]] = {
    "uint16": {"BSCALE": 1.0, "BZERO": 32768.0},
    "uint32": {"BSCALE": 1.0, "BZERO": 2147483648.0},
    "uint64": {"BSCALE": 1.0, "BZERO": 2**63},
}


_INTEGER_STORAGE_SCALE_KEYS = ("BSCALE", "BZERO", "BLANK")

# BITPIX each tensor dtype is stored with (unsigned/int8 via their BZERO
# conventions), keyed by dtype name.
_STORAGE_BITPIX = {
    "uint8": 8,
    "int8": 8,
    "int16": 16,
    "uint16": 16,
    "int32": 32,
    "uint32": 32,
    "int64": 64,
    "uint64": 64,
    "float32": -32,
    "float64": -64,
}


def _without_cards(header: Any, names: tuple[str, ...]) -> Header:
    """A copy of *header* without the cards *names* (any key spelling the
    writer would upper-case to one of them)."""
    out = Header(header)
    for key in [k for k in out.keys() if str(k).strip().upper() in names]:
        del out[key]
    return out


def _without_float_blank(header: Any) -> Any:
    """*header* without ``BLANK``, which FITS forbids on a floating-point
    image (NaN marks its undefined pixels; fitsverify rejects the file).

    Dropped silently when the header's own ``BITPIX`` is an integer one (a
    header copied from integer data, whose scale cards go the same way),
    with a ``UserWarning`` otherwise.
    """
    keys = [k for k in header.keys() if str(k).strip().upper() == "BLANK"]
    if not keys:
        return header
    getter = getattr(header, "get", None)
    bitpix = getter("BITPIX") if getter is not None else None
    try:
        integer_source = bitpix is not None and int(bitpix) > 0
    except (TypeError, ValueError):
        integer_source = False
    if not integer_source:
        warnings.warn(
            "dropped BLANK from the header of a floating-point image: FITS "
            "allows BLANK only on integer images (NaN marks undefined pixels)",
            UserWarning,
            stacklevel=4,
        )
    return _without_cards(header, ("BLANK",))


def _stale_int8_scale_cards(header: Any) -> Iterator[str]:
    """BSCALE/BZERO cards of *header* that are not int8's own (1 and -128)."""
    own = {"BSCALE": 1, "BZERO": -128}
    for key, value in header.items():
        name = str(key).strip().upper()
        if name in own:
            try:
                if float(value) == own[name] and not isinstance(value, bool):
                    continue
            except (TypeError, ValueError):
                pass
            yield name


def _drop_stale_integer_scale_cards(
    header: Optional[Dict[str, Any]],
    tensor: Tensor,
) -> Optional[Dict[str, Any]]:
    """Drop scale cards copied from a header whose storage the tensor left.

    CFITSIO applies BSCALE/BZERO to every payload. Replaying a quantized
    source header (BITPIX=16 plus a tiny BSCALE) onto physical floats
    double-scales on the next read, and a uint16 header's BZERO=32768 on an
    int32 tensor (user arithmetic promoted the dtype) shifts every value. So
    BSCALE/BZERO/BLANK go whenever the header BITPIX is not the tensor's
    storage BITPIX; the unsigned/int8 conventions then add their own cards.
    Float headers (BITPIX < 0) keep an explicit BSCALE on floats; quantize
    stamps BITPIX=16 on its own header, so those writes keep the cards.

    An int8 tensor always loses the header's BSCALE/BZERO: its storage is
    the signed-byte convention (BITPIX = 8, BZERO = -128) that CFITSIO
    writes itself, and a replayed ``BZERO = 0`` (a header copied from a
    uint8 file) would shift every value by 128 -- the unsigned dtypes'
    convention cards override the header the same way.

    A ``BLANK`` given in an int8/unsigned tensor's own values becomes the
    stored code first (``_blank_code``), while the header's ``BZERO`` still
    tells which domain it is in.
    """
    if header is None:
        return header
    header = blank_as_stored_code(header, tensor)
    name = dtype_name(tensor)
    floating = is_floating(tensor)
    if name == "int8" and header:
        header = _without_cards(header, tuple(_stale_int8_scale_cards(header)))
    if floating and header:
        header = _without_float_blank(header)
    getter = getattr(header, "get", None)
    bitpix = getter("BITPIX") if getter is not None else None
    try:
        bp = int(bitpix) if bitpix is not None else None
    except (TypeError, ValueError):
        bp = None
    if bp is None:
        return header
    if floating:
        if bp < 0:
            return header
    elif _STORAGE_BITPIX.get(name, bp) == bp:
        return header
    out = Header(header)
    # BITPIX goes too: it no longer describes this payload, and a later pass
    # on the converted storage must not mistake the convention cards for
    # stale ones.
    for key in (*_INTEGER_STORAGE_SCALE_KEYS, "BITPIX"):
        if key in out:
            del out[key]
    return out


def _apply_image_quantize(
    tensor: Tensor,
    header: Optional[Dict[str, Any]],
    quantize: Any,
) -> tuple[Tensor, Optional[Dict[str, Any]]]:
    """Opt-in robust int16 pack for float images (any NAXIS).

    Returns storage int16 codes plus BSCALE/BZERO. Default ``quantize=None``
    leaves float tensors as BITPIX=-32/-64.
    """
    opts = parse_image_quantize_spec(quantize)
    if opts is None:
        return tensor, header
    if not is_tensor(tensor):
        raise QuantizeError("quantize= requires a torch.Tensor image")
    if not tensor.is_floating_point():
        raise QuantizeError(
            f"quantize= requires a floating-point image tensor, got dtype={tensor.dtype}"
        )
    packed = quantize_int16_robust(
        tensor, lo_q=opts.lo_q, hi_q=opts.hi_q, keep_zero=opts.keep_zero
    )
    extra = {"BITPIX": 16, "BSCALE": packed.scale, "BZERO": packed.zero}
    if packed.blank_code is not None:
        extra["BLANK"] = int(packed.blank_code)
    return packed.codes, _merge_fits_write_header(header, extra)


def _image_hdu_dict_for_fits_write(
    tensor: Tensor,
    header: Optional[Dict[str, Any]] = None,
    *,
    quantize: Any = None,
    native: bool = False,
) -> Dict[str, Any]:
    """The payload dict for one image HDU.

    ``native=True`` is for the uncompressed writer (``write_fits_file``): it
    stores unsigned tensors with their BZERO offset itself (no signed copy of
    the image) and writes ``_cards`` -- the full card list -- in the same
    handle, so the caller must not replay ``_replay`` again. Without it the
    payload holds signed storage and the caller replays ``_replay``.
    """
    tensor, header = _apply_image_quantize(tensor, header, quantize)
    header = _drop_stale_integer_scale_cards(header, tensor)
    if native:
        data = _host_tensor_for_fits_write(tensor)
        extra_header = dict(_UNSIGNED_OFFSET_CARDS.get(dtype_name(data), {}))
    else:
        data, extra_header = _unsigned_image_storage_for_fits_write(tensor)
    full = _merge_fits_write_header(_write_boundary_header(header), extra_header)
    hdu_dict: Dict[str, Any] = {"data": data}
    if full.cards:
        # C++ dict writers see the mapping (no HISTORY/COMMENT); the full
        # card list goes after it, faithfully (``_cards`` in-handle, or the
        # caller's replay of ``_replay``).
        hdu_dict["header"] = _cpp_header_mapping(full)
        hdu_dict["_replay"] = full
        if native:
            hdu_dict["_cards"] = _replay_cards(full)
    return hdu_dict


def _is_header_only_image_hdu(hdu: Any) -> bool:
    """True for a ``TensorHDU(header=...)`` built without data or a file.

    Such an HDU has no pixels to read; it is written as ``NAXIS = 0``. A
    header that declares axes (``NAXIS`` > 0) with no data is refused rather
    than written without the data it describes.
    """
    if getattr(hdu, "_data", None) is not None:
        return False
    for attr in ("_source_path", "_file_handle", "_lazy_handle"):
        if getattr(hdu, attr, None):
            return False
    if not hasattr(hdu, "_read_native"):
        return False
    header = getattr(hdu, "header", None) or {}
    try:
        naxis = int(header.get("NAXIS", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        naxis = 0
    if naxis > 0:
        raise ValueError(
            f"TensorHDU has no data but its header declares NAXIS = {naxis}; "
            "pass the pixels as data=, or drop the NAXIS cards to write a "
            "header-only HDU"
        )
    return True


def _header_only_hdu_dict(header: Any, *, native: bool = False) -> Dict[str, Any]:
    """The payload dict for an image HDU with no data (``NAXIS = 0``)."""
    full = _write_boundary_header(header or {})
    hdu_dict: Dict[str, Any] = {}
    if full.cards:
        hdu_dict["header"] = _cpp_header_mapping(full)
        hdu_dict["_replay"] = full
        if native:
            hdu_dict["_cards"] = _replay_cards(full)
    return hdu_dict


def _payload_replay_header(payload: Any) -> Optional[Header]:
    """Full replay header stashed on a write payload (see _replay)."""
    if isinstance(payload, dict):
        return payload.get("_replay")
    return getattr(payload, "_replay", None)


def _prepare_quantized_table_data_for_write(
    table_dict: Dict[str, Any],
    quantize: Any,
    schema: Optional[Dict[str, Dict[str, Any]]] = None,
) -> tuple[Dict[str, Any], Optional[Dict[str, Dict[str, Any]]], bool]:
    """Pack selected float columns to int16 + TSCAL/TZERO via robust quantize."""
    if quantize is None or quantize is False:
        return table_dict, schema, False

    columns = [str(name) for name in table_dict.keys()]
    per_col = parse_table_quantize_spec(quantize, columns, data=table_dict)
    if not per_col:
        return table_dict, schema, False

    out: Dict[str, Any] = dict(table_dict)
    prepared_schema: Dict[str, Dict[str, Any]] = {
        str(name): dict(meta or {}) for name, meta in (schema or {}).items()
    }
    changed = False

    for name, opts in per_col.items():
        value = out[name]
        if is_tensor(value):
            tensor = value
        else:
            import numpy as np

            arr = np.asarray(value)
            if not np.issubdtype(arr.dtype, np.floating):
                raise TypeError(
                    f"quantize column {name!r} must be floating-point, got dtype={arr.dtype}"
                )
            tensor = torch.as_tensor(arr, dtype=torch.float64)
        if not tensor.is_floating_point():
            raise TypeError(
                f"quantize column {name!r} must be floating-point, got dtype={tensor.dtype}"
            )
        packed = quantize_int16_robust(
            tensor, lo_q=opts.lo_q, hi_q=opts.hi_q, keep_zero=opts.keep_zero
        )
        out[name] = packed.codes
        meta = prepared_schema.setdefault(name, {})
        meta["format"] = _unsigned_table_tform(packed.codes, "I")
        meta["bscale"] = float(packed.scale)
        meta["bzero"] = float(packed.zero)
        if packed.blank_code is not None:
            # C++ writer emits TNULLn from this key (B4).
            meta["null"] = int(packed.blank_code)
        changed = True

    if not changed:
        return table_dict, schema, False

    ordered_schema: Dict[str, Dict[str, Any]] = {}
    for name in out:
        ordered_schema[name] = prepared_schema.get(name, {})
    return out, ordered_schema, True


def _is_skippable_empty_primary(idx: int, hdu: Any) -> bool:
    """True for a leading empty primary HDU the compressed writer re-creates itself.

    The compressed writer always emits its own empty primary at HDU 0, so a
    leading empty primary in the input -- a ``NAXIS=0`` header card, or
    in-memory 0-/1-D data with no elements such as
    ``TensorHDU(torch.empty(0))`` --
    must be skipped both when writing and when replaying per-HDU header cards;
    otherwise the output HDU indices shift by one and header-card replay runs
    off the end ("Could not move to HDU").
    """
    if idx != 0:
        return False
    hdr = getattr(hdu, "header", {}) or {}
    if str(hdr.get("XTENSION", "")).strip().upper():
        return False
    try:
        naxis = int(hdr.get("NAXIS", -1))
    except (TypeError, ValueError, OverflowError):
        naxis = -1
    if naxis == 0 or _is_header_only_image_hdu(hdu):
        return True
    data = getattr(hdu, "_data", None)
    if data is None or not hasattr(data, "dtype") or numel(data) != 0:
        return False
    # Only a shapeless placeholder (``torch.empty(0)``): an image that
    # declares more axes, such as ``torch.zeros(3, 0, 12)``, is data whose
    # shape must survive (it is stored uncompressed, like fpack does).
    return len(data.shape) <= 1


def _replay_cards(header: Optional[Dict[str, Any]]) -> Optional[List[Any]]:
    """The cards of ``header`` to write after the payload, or None."""
    if not header:
        return None
    header_obj = header if isinstance(header, Header) else Header(header)
    # CFITSIO writes its standard COMMENT block into every primary it
    # creates; replaying the source copy appended one more per rewrite.
    cards = [
        card
        for card in header_obj.cards
        if not (
            str(card.key).upper() == "COMMENT"
            and str(card.value).strip() in _CFITSIO_STANDARD_COMMENTS
        )
    ]
    return cards or None


def _write_header_cards_if_supported(
    path: str,
    hdu: int,
    header: Optional[Dict[str, Any]],
    *,
    invalidate: bool = True,
) -> None:
    """Replay header cards for one HDU via CFITSIO.

    ``invalidate=False`` defers cache invalidation to the caller — multi-HDU
    writers batch the path invalidation once after their loop instead of
    paying two full invalidations per HDU.
    """
    cards = _replay_cards(header)
    if not cards:
        return
    import torchfits._C as cpp

    writer = cpp.write_hdu_header_cards
    if invalidate:
        # Invalidate both before and after the C++ header-card write:
        #  - Before: ensure no stale handle/metadata races with writing new cards.
        #  - After:  ensure the next reader picks up the freshly-written header.
        _invalidate_path_caches(path)
        writer(path, int(hdu), cards)
        _invalidate_path_caches(path)
        return
    writer(path, int(hdu), cards)


def _delete_header_key_if_supported(path: str, hdu: int, key: str) -> None:
    """Delete one non-structural header keyword via CFITSIO ``fits_delete_key``."""
    import torchfits._C as cpp

    deleter = cpp.delete_hdu_header_key
    _invalidate_path_caches(path)
    deleter(path, int(hdu), str(key))
    _invalidate_path_caches(path)


def _vla_item_signature(item: Any) -> tuple[Any, ...] | None:
    """Return a comparable dtype signature for a ragged/VLA column item.

    Signatures are ``(kind, itemsize)`` tuples (plus ``("str",)``/``("none",)``
    markers) so callers can enforce a single dtype per VLA column — the C++
    writer infers the CFITSIO column type from the first non-empty row and
    reinterprets any mismatching row buffer byte-wise otherwise. ``None``
    means the item type is unsupported.
    """
    import numpy as np

    if item is None:
        return ("none",)
    if isinstance(item, (str, bytes, np.str_, np.bytes_)):
        return ("str",)
    if is_tensor(item):
        mapping = {
            torch.bool: ("b", 1),
            torch.uint8: ("u", 1),
            torch.int8: ("i", 1),
            torch.int16: ("i", 2),
            torch.int32: ("i", 4),
            torch.int64: ("i", 8),
            torch.float32: ("f", 4),
            torch.float64: ("f", 8),
            torch.complex64: ("c", 8),
            torch.complex128: ("c", 16),
        }
        if item.dim() > 1:
            return None
        return mapping.get(item.dtype)
    if isinstance(item, (list, tuple, np.ndarray)):
        try:
            arr = np.asarray(item)
        except (TypeError, ValueError):  # ragged / non-numeric sequence
            return None
        if arr.ndim > 1 or arr.dtype == np.object_:
            return None
        kind = arr.dtype.kind
        itemsize = arr.dtype.itemsize
        if kind == "b":
            return ("b", 1)
        if kind == "c" and itemsize in (8, 16):
            return ("c", itemsize)
        if kind == "u" and itemsize == 1:
            return ("u", 1)
        if kind == "i" and itemsize in (1, 2, 4, 8):
            return ("i", itemsize)
        if kind == "f" and itemsize in (4, 8):
            return ("f", itemsize)
    return None


def _vla_column_items_ok(items: Any) -> bool:
    """Validate ragged/VLA column items: supported types, 1-D, uniform dtype.

    String items are only allowed when *every* non-None item is a string
    (CFITSIO has no string VLA); array items must all share one dtype so the
    C++ writer never reinterprets a row buffer under a foreign type.
    """
    saw_str = False
    saw_data = False
    sig: tuple[Any, ...] | None = None
    for item in items:
        s = _vla_item_signature(item)
        if s is None:
            return False
        if s == ("none",):
            continue
        if s == ("str",):
            saw_str = True
            if saw_data:
                return False
            continue
        saw_data = True
        if saw_str:
            return False
        if sig is None:
            sig = s
        elif s != sig:
            return False
    return True


def _decode_col_string(x: Any) -> str:
    """Decode an object/string-column entry to a plain str for the C++ writer."""
    import numpy as np

    if x is None:
        return ""
    if isinstance(x, bytes):
        return x.decode("ascii", "replace")
    if isinstance(x, np.bytes_):
        return bytes(x).decode("ascii", "replace")
    return str(x)


def _is_null(value: Any) -> bool:
    """A null cell or element: ``None``, ``pandas.NA``, or a float NaN (how
    pandas marks a missing value in an object column)."""
    if value is None or type(value).__name__ == "NAType":
        return True
    return isinstance(value, float) and value != value  # np.float64 too


# A boolean column with nulls travels to the native writers as a plain bool
# array (a null's value is False) and a null mask: in Python as a
# LogicalNulls array (a numpy masked array of the private type below, so a
# user's own masked array keeps being written as its values, as astropy and
# fitsio write it), and across the binding as the writers' ``logical_nulls``
# argument (see split_logical_nulls). The FITS logical null is byte 0.
_LOGICAL_NULLS_TYPE: Any = None


def _logical_nulls_type() -> Any:
    """The carrier type, created on first use (numpy.ma costs ~5 ms to
    import, and most writes never hold a boolean null)."""
    global _LOGICAL_NULLS_TYPE
    if _LOGICAL_NULLS_TYPE is None:
        import numpy.ma as ma

        class LogicalNulls(ma.MaskedArray):
            """A boolean column holding FITS logical nulls (masked
            elements); ``numpy.asarray`` of it is its values, False at a
            null -- what every reader returns for one."""

        _LOGICAL_NULLS_TYPE = LogicalNulls
    return _LOGICAL_NULLS_TYPE


def logical_nulls(values: Any, nulls: Any) -> Any:
    """A boolean column with logical nulls: *values* (bool) where *nulls*
    (bool, same shape) is False, a null where it is True."""
    import numpy as np

    mask = np.asarray(nulls, dtype=bool)
    data = np.where(mask, False, np.asarray(values, dtype=bool))
    return _logical_nulls_type()(data, mask=mask.copy())


def is_logical_nulls(value: Any) -> bool:
    """*value* is a boolean column carrying logical nulls."""
    cls = _LOGICAL_NULLS_TYPE
    return cls is not None and isinstance(value, cls)


def split_logical_nulls(
    table_dict: Dict[str, Any],
) -> tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """The native writers' arguments for *table_dict*: its columns, a
    logical-null column as its plain values (contiguous bool, False at a
    null), and ``{name: null mask}`` for those columns (``None`` when there
    are none)."""
    import numpy as np

    if _LOGICAL_NULLS_TYPE is None:
        return table_dict, None
    nulls: Dict[str, Any] = {}
    out: Dict[str, Any] = {}
    for name, value in table_dict.items():
        if is_logical_nulls(value):
            out[name] = np.ascontiguousarray(value.filled(False), dtype=bool)
            nulls[name] = np.ascontiguousarray(
                np.ma.getmaskarray(value), dtype=bool
            ).reshape(out[name].shape)
        else:
            out[name] = value
    return (out, nulls) if nulls else (table_dict, None)


def _boolean_nulls_error(name: str) -> ValueError:
    return ValueError(
        f"column {name!r}: booleans with nulls are written as FITS logical "
        "nulls only when every value is a bool or a null (None, pandas.NA, "
        "NaN), in cells of one shape; fill the nulls or write the column as "
        "an integer type"
    )


def _variable_logical_nulls_error(name: str) -> ValueError:
    return ValueError(
        f"column {name!r}: a null inside a variable-length boolean cell cannot "
        "be written (a whole null cell is written as an empty cell); fill the "
        "nulls, or give every cell one shape (a NumPy array, or an Arrow "
        "fixed_size_list) to write them as FITS logical nulls"
    )


def _logical_cell(item: Any) -> tuple[Any, tuple[int, ...], bool, bool] | None:
    """``(codes, shape, has_null, has_bool)`` of one list / array cell of
    booleans and nulls (any depth, one shape; codes 0 false, 1 true, 2
    null), or ``None`` when it holds anything else or is ragged."""
    import numpy as np

    if is_logical_nulls(item):
        carried = np.where(np.ma.getmaskarray(item), 2, item.filled(False))
        return carried.astype(np.uint8).ravel(), item.shape, bool(item.mask.any()), True
    if isinstance(item, np.ndarray) and item.dtype == np.bool_:
        return item.astype(np.uint8).ravel(), item.shape, False, item.size > 0
    codes: list[int] = []
    has_null = has_bool = False

    def walk(node: Any) -> tuple[int, ...] | None:
        nonlocal has_null, has_bool
        if isinstance(node, (list, tuple, np.ndarray)):
            shapes = {walk(child) for child in node}
            if len(shapes) > 1 or None in shapes:
                return None
            inner = shapes.pop() if shapes else ()
            return (len(node), *(inner or ()))
        if isinstance(node, (bool, np.bool_)):
            codes.append(int(node))
            has_bool = True
        elif _is_null(node):
            codes.append(2)
            has_null = True
        else:
            return None
        return ()

    shape = walk(item)
    if shape is None:
        return None
    return np.asarray(codes, dtype=np.uint8), shape, has_null, has_bool


def logical_with_nulls(value: Any, name: str = "?") -> Any:
    """A boolean column holding nulls as a :func:`logical_nulls` array, else None.

    ``value`` is a list / object array whose values are all booleans or
    nulls (``None``, ``pandas.NA``, NaN): scalars, or cells of one fixed
    shape (lists or bool arrays, any depth), where a null cell nulls every
    element. The result is ``(n, *cell shape)``; the native writers store its
    nulls as the FITS logical null (byte 0), as CFITSIO's
    ``fits_write_colnull`` does. Readers (torchfits, astropy, fitsio) read it
    back as ``False``.

    ``None`` -- the column is not this function's -- when there is no null,
    no boolean, or only whole cells of array values are null (a
    variable-length column's empty cells). A column of booleans and nulls
    mixed with other values, or with ragged cells holding null elements,
    raises a ``ValueError`` naming *name*. One pass over the values.
    """
    import numpy as np

    if isinstance(value, np.ndarray) and value.dtype != np.object_:
        return None
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) == 0:
        return None
    scalars: list[int] = []
    cells: list[Any] = []  # (codes, shape) per vector cell, None per null cell
    any_bool = element_null = cell_null = other = False
    shapes: set[tuple[int, ...]] = set()
    for item in value:
        if isinstance(item, (bool, np.bool_)):
            scalars.append(int(item))
            any_bool = True
        elif _is_null(item):
            scalars.append(2)
            cells.append(None)
            cell_null = True
        elif isinstance(item, (list, tuple, np.ndarray)):
            found = _logical_cell(item)
            if found is None:
                other = True
                continue
            codes, shape, has_null, has_bool = found
            cells.append((codes, shape))
            shapes.add(shape)
            element_null |= has_null
            any_bool |= has_bool
        else:
            other = True
    vector = any(c is not None for c in cells)
    if not any_bool or not (cell_null or element_null):
        return None  # no nulls, or nothing says the column is boolean
    if vector and not element_null and not other:
        return None  # only whole cells null: a variable-length column
    n_scalars = len(value) - len(cells)
    if other or (vector and n_scalars):
        raise _boolean_nulls_error(name)
    if len(shapes) > 1:
        raise _variable_logical_nulls_error(name)
    if not vector:
        codes = np.asarray(scalars, dtype=np.uint8)
        return logical_nulls(codes == 1, codes == 2)
    (shape,) = shapes
    out = np.full((len(value), int(np.prod(shape))), 2, dtype=np.uint8)
    for row, cell in enumerate(cells):
        if cell is not None:
            out[row] = cell[0]
    out = out.reshape((len(value), *shape))
    return logical_nulls(out == 1, out == 2)


def encode_logical_nulls(table_dict: Dict[str, Any]) -> Dict[str, Any]:
    """*table_dict* with its boolean columns holding nulls encoded once (see
    :func:`logical_with_nulls`), before the writer checks and normalizes it."""
    out = dict(table_dict)
    for name, value in table_dict.items():
        encoded = logical_with_nulls(value, name)
        if encoded is not None:
            out[name] = encoded
    return out


def _can_use_cpp_table_writer(table_dict: Dict[str, Any]) -> bool:
    """Return True when all table columns can use the fast C++ writer.

    A boolean column with nulls is accepted (see :func:`logical_with_nulls`).
    """
    import numpy as np

    if not table_dict:
        return False

    for name, value in table_dict.items():
        if logical_with_nulls(value, name) is not None:
            continue
        if is_tensor(value):
            if value.dim() > 2:
                return False
            if value.is_complex():
                if value.dtype not in {torch.complex64, torch.complex128}:
                    return False
                continue
            if value.dtype not in {
                torch.bool,
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.float32,
                torch.float64,
            }:
                return False
            continue

        if isinstance(value, (list, tuple)):
            try:
                arr = np.asarray(value)
            except ValueError:
                arr = np.asarray(value, dtype=object)
            if arr.dtype != np.object_:
                value = arr
            else:
                if not _vla_column_items_ok(value):
                    return False
                continue

        if not isinstance(value, np.ndarray):
            return False
        if value.ndim > 2:
            return False
        if np.iscomplexobj(value):
            if value.dtype not in (np.complex64, np.complex128):
                return False
            continue
        if value.dtype == np.object_:
            if value.ndim == 1 and _vla_column_items_ok(value):
                continue
            return False
        if value.dtype.kind in {"U", "S"}:
            continue
        kind = value.dtype.kind
        itemsize = value.dtype.itemsize
        if kind == "b":
            continue
        if kind == "u" and itemsize == 1:
            continue
        if kind == "i" and itemsize in (1, 2, 4, 8):
            continue
        if kind == "f" and itemsize in (4, 8):
            continue
        return False

    return True


def _normalize_vla_item(item: Any) -> np.ndarray:
    """Normalize a single VLA item."""
    import numpy as np

    if is_tensor(item):
        t = item.detach()
        if t.device.type != "cpu":
            t = t.cpu()
        if t.dim() == 0:
            t = t.reshape(1)
        out = np.ascontiguousarray(t.numpy())
    elif isinstance(item, np.ndarray):
        out = np.ascontiguousarray(item)
    elif item is None:
        return np.asarray([], dtype=np.float32)
    elif isinstance(item, (str, bytes, np.str_, np.bytes_)):
        raise ValueError(
            "VLA columns accept numeric/bool/complex array items, not strings; "
            "mixed string/array columns are not writable"
        )
    else:
        out = np.asarray(item)
        if out.ndim == 0:
            out = out.reshape(1)
        out = np.ascontiguousarray(out)
    if not out.flags.writeable:
        out = out.copy()
    return out


def _normalize_list_sequence(items: list[Any]) -> Any:
    """Normalize a list or tuple sequence."""
    import numpy as np

    if not items:
        return np.asarray(items)
    has_str = any(isinstance(item, (str, bytes, np.str_, np.bytes_)) for item in items)
    has_array = any(
        isinstance(item, (list, tuple, np.ndarray)) or is_tensor(item) for item in items
    )
    if has_str and has_array:
        raise ValueError(
            "Mixed string and array items in one table column are not writable"
        )
    if has_str:
        return [_decode_col_string(item) for item in items]
    if has_array or all(item is None for item in items):
        return [_normalize_vla_item(item) for item in items]
    return np.asarray(items)


class _FixedWidthStrings:
    """A 1-D ASCII numpy string column for the native table writer.

    ``_fits_fixed_bytes`` is a ``(rows, itemsize)`` uint8 view of the cells
    (trailing NULs are padding, as in numpy), so ``write_table_hdu`` packs
    the rows without a Python ``str`` -- and a ``std::string`` -- per cell.
    ``tolist()`` is the list of ``str`` the generic string path takes.
    """

    __slots__ = ("_array", "_fits_fixed_bytes")

    def __init__(self, array: np.ndarray):
        import numpy as np

        self._array = array
        self._fits_fixed_bytes = array.view(np.uint8).reshape(
            array.shape[0], array.dtype.itemsize
        )

    def __len__(self) -> int:
        return int(self._array.shape[0])

    def tolist(self) -> list[str]:
        values: list[str] = self._array.astype(str).tolist()
        return values

    def str_lengths(self) -> np.ndarray:
        import numpy as np

        return np.char.str_len(self._array)


def _fixed_width_strings(value: np.ndarray) -> Optional[_FixedWidthStrings]:
    """``value`` as fixed-width ASCII bytes, or None for the generic path
    (non-ASCII text keeps raising the error it always raised)."""
    import numpy as np

    if value.ndim != 1 or value.dtype.itemsize == 0:
        return None
    if value.dtype.kind == "U":
        try:
            value = value.astype(f"S{value.dtype.itemsize // 4}")
        except UnicodeEncodeError:
            return None
    value = np.ascontiguousarray(value)
    if value.size and int(value.view(np.uint8).max()) >= 128:
        return None
    return _FixedWidthStrings(value)


def _normalize_ndarray_column(value: np.ndarray, *, fixed_strings: bool = False) -> Any:
    """Normalize an ndarray column.

    ``fixed_strings``: return ASCII ``S``/``U`` columns as
    :class:`_FixedWidthStrings` (only ``write_table_hdu`` takes them).
    """
    import numpy as np

    if value.dtype == np.object_:
        if value.ndim == 1 and all(
            isinstance(x, (str, bytes, np.str_, np.bytes_)) or x is None for x in value
        ):
            return [_decode_col_string(x) for x in value]
        return [_normalize_vla_item(item) for item in value]
    if value.dtype.kind in {"U", "S"}:
        fixed = _fixed_width_strings(value) if fixed_strings else None
        return fixed if fixed is not None else value.astype(str).tolist()
    if not value.flags.writeable:
        return np.ascontiguousarray(value).copy()
    return np.ascontiguousarray(value)


def _unsigned_table_storage_for_fits_write(value: Any) -> tuple[Any, str, float] | None:
    """Return storage column data plus FITS format/TZERO for the offset
    conventions: uint16/32/64 in signed storage, int8 in unsigned bytes
    (FITS has no signed-byte TFORM; storage is value XOR 0x80, TZERO=-128)."""
    import numpy as np

    if is_tensor(value):
        if value.dtype == torch.int8:
            raw = value.detach().contiguous().view(torch.uint8) ^ 0x80
            return raw, "B", -128.0
        # value - 2**(bits-1) in signed storage is a sign-bit flip: one
        # output buffer, no widened temporaries.
        if value.dtype == torch.uint16:
            raw = value.detach().contiguous().view(torch.int16) ^ -32768
            return raw, "I", 32768.0
        if value.dtype == torch.uint32:
            raw = value.detach().contiguous().view(torch.int32) ^ -2147483648
            return raw, "J", 2147483648.0
        if value.dtype == torch.uint64:
            raw = (
                value.detach().contiguous().view(torch.int64)
                ^ torch.iinfo(torch.int64).min
            )
            return raw, "K", 9223372036854775808.0
        return None

    if isinstance(value, np.ndarray):
        if value.dtype == np.int8:
            raw_u8 = np.ascontiguousarray(value).view(np.uint8) ^ np.uint8(0x80)
            return np.ascontiguousarray(raw_u8), "B", -128.0
        if value.dtype == np.uint16:
            raw_i2 = np.ascontiguousarray(value).view(np.int16) ^ np.int16(-32768)
            return raw_i2, "I", 32768.0
        if value.dtype == np.uint32:
            raw_i4 = np.ascontiguousarray(value).view(np.int32) ^ np.int32(-2147483648)
            return raw_i4, "J", 2147483648.0
        if value.dtype == np.uint64:
            raw_np = np.ascontiguousarray(value).view(np.int64) ^ np.iinfo(np.int64).min
            return np.ascontiguousarray(raw_np), "K", 9223372036854775808.0
        return None

    return None


_ASCII_SIGNED_WIDER = {"int8": "int16", "uint16": "int32", "uint32": "int64"}


def _ascii_signed_integer_column(name: str, value: Any) -> Any | None:
    """An int8/uint16/uint32/uint64 column in a signed dtype that holds its
    values, for an ASCII table; None for any other column."""
    import numpy as np

    if is_tensor(value):
        if value.dtype not in (torch.int8, torch.uint16, torch.uint32, torch.uint64):
            return None
        value = value.detach().cpu().numpy()
    elif not isinstance(value, np.ndarray):
        return None
    dtype = value.dtype
    if dtype.name == "uint64":
        if value.size and int(value.max()) > np.iinfo(np.int64).max:
            raise ValueError(
                f"column {name!r}: an ASCII table holds integers up to "
                f"{np.iinfo(np.int64).max}; write a binary table "
                "(table_type='binary') for larger uint64 values"
            )
        return value.astype(np.int64)
    wider = _ASCII_SIGNED_WIDER.get(dtype.name)
    return None if wider is None else value.astype(wider)


def _signed_byte_vla_storage(value: Any) -> list[Any] | None:
    """Variable-length int8 cells in the signed-byte convention of a fixed
    int8 column: unsigned bytes, value XOR 0x80, stored under TZERO = -128."""
    import numpy as np

    if not isinstance(value, (list, tuple)) or not value:
        return None
    cells = []
    for cell in value:
        if is_tensor(cell) and cell.dtype == torch.int8:
            cell = cell.detach().cpu().numpy()
        if not isinstance(cell, np.ndarray) or cell.dtype != np.int8:
            return None
        cells.append(np.ascontiguousarray(cell).view(np.uint8) ^ np.uint8(0x80))
    return cells


def _unsigned_table_tform(value: Any, code: str) -> str:
    """Infer a TFORM repeat for an unsigned column that was converted to signed storage."""
    import numpy as np

    if is_tensor(value):
        if value.dim() <= 1:
            repeat = 1
        else:
            repeat = 1
            for size in value.shape[1:]:
                repeat *= int(size)
        return code if repeat == 1 else f"{repeat}{code}"

    arr = np.asarray(value)
    if arr.ndim <= 1:
        repeat = 1
    else:
        repeat = int(np.prod(arr.shape[1:]))
    return code if repeat == 1 else f"{repeat}{code}"


_SCHEMA_NUMERIC_FIELDS = {
    "null": "TNULL",
    "tnull": "TNULL",
    "bscale": "TSCAL",
    "tscal": "TSCAL",
    "bzero": "TZERO",
    "tzero": "TZERO",
}


def _validate_schema_numerics(name: str, meta: Dict[str, Any]) -> None:
    """Reject a non-numeric TNULL/TSCAL/TZERO before the native writer sees it.

    ``null``/``tnull`` must be an integer (or an integer string, as header
    cards give it) within int64, or within uint64 when it is a value of an
    unsigned column (:func:`_check_stored_tnull` checks the stored card once
    the column's layout is known); ``bscale``/``bzero`` must be a number or a
    numeric string. The native writer only raised an unnamed RuntimeError.
    """
    import numbers

    for field, card in _SCHEMA_NUMERIC_FIELDS.items():
        if field not in meta or meta[field] is None:
            continue
        value = meta[field]
        what = f"{field}={value!r} ({card}) for column {name!r}"
        if isinstance(value, bool):
            raise ValueError(f"{what} must be a number, not a bool")
        if card == "TNULL":
            parsed: Any = None
            if isinstance(value, numbers.Integral):
                parsed = int(value)
            elif isinstance(value, numbers.Real) and float(value).is_integer():
                parsed = int(float(value))
            elif isinstance(value, str):
                try:
                    parsed = int(value.strip())
                except ValueError:
                    parsed = None
            if parsed is None:
                raise ValueError(f"{what} must be an integer")
            if not -(2**63) <= parsed < 2**64:
                raise ValueError(f"{what} is outside the 64-bit integer range")
        else:
            try:
                ok = isinstance(value, (numbers.Real, str)) and math.isfinite(
                    float(value)
                )
            except ValueError:
                ok = False
            if not ok:
                raise ValueError(f"{what} must be a finite number")


def _check_stored_tnull(name: str, meta: Dict[str, Any]) -> None:
    """Reject a TNULL card value outside int64 (the native card type).

    Runs after unsigned-convention columns moved their TNULL to the stored
    domain, so only a value no column dtype can hold is left to fail here.
    """
    for key in ("null", "tnull"):
        value = meta.get(key)
        if value is None:
            continue
        stored = int(str(value).strip()) if isinstance(value, str) else int(value)
        if not -(2**63) <= stored < 2**63:
            raise ValueError(
                f"{key}={value!r} (TNULL) for column {name!r} is outside the "
                "64-bit integer range"
            )


def _unsigned_tnull_to_stored(name: str, tnull: Any, code: str, bzero: float) -> int:
    """Stored TNULL for a column written from unsigned (or int8) values.

    ``TNULLn`` is compared with the raw stored integer, before ``TZEROn``
    (FITS standard). The schema gives it in the column's own value domain, as
    the data is, so it moves by the same offset (``TNULL = value - TZERO``).
    """
    bits = {"B": 8, "I": 16, "J": 32, "K": 64}[code]
    low, high = (-128, 127) if code == "B" else (0, (1 << bits) - 1)
    value = int(tnull)
    if not low <= value <= high:
        raise ValueError(
            f"TNULL {tnull!r} for column '{name}' is outside the column's "
            f"value range [{low}, {high}]"
        )
    return value - int(bzero)


def _string_column_width(value: Any) -> Optional[int]:
    """Character width of a 1-D numpy 'S'/'U' column's dtype, else None.

    The dtype is the declared width: ``np.array(['ab', 'c'], dtype='S3')``
    is a 3-character column even though no cell uses all 3 characters, and
    a 0-row column has no cell to infer from at all.
    """
    import numpy as np

    if not (
        isinstance(value, np.ndarray)
        and value.dtype.kind in {"U", "S"}
        and value.ndim == 1
    ):
        return None
    chars = int(value.dtype.itemsize) // (4 if value.dtype.kind == "U" else 1)
    return max(1, chars)


def _warn_clipped_string_columns(
    data: Dict[str, Any], schema: Optional[Dict[str, Any]], *, stacklevel: int = 3
) -> None:
    """Warn when a string value is longer than its column's schema width.

    CFITSIO clips such a value to the ``TFORM`` width (``'3A'`` binary,
    ``'A3'`` ASCII). The row mutations already warn when they clip; the
    whole-table writers (``table.write`` with ``schema=``, ``insert_column`` /
    ``replace_column`` with ``format=``, the first streamed batch) clipped
    silently. ``data`` is the normalized payload (string columns are
    lists of ``str``).
    """
    import warnings

    from ..fits_schema import parse_tform

    if not schema:
        return
    for name, value in data.items():
        fixed = isinstance(value, _FixedWidthStrings)
        if not (fixed or isinstance(value, list)) or not len(value):
            continue
        meta = schema.get(name) or {}
        tform = meta.get("format") or meta.get("tform")
        if not tform:
            continue
        info = parse_tform(str(tform))
        if info.vla or info.code != "A":
            continue
        width = info.repeat
        if fixed:
            clipped = int((value.str_lengths() > width).sum())
        else:
            clipped = sum(
                1 for text in value if isinstance(text, str) and len(text) > width
            )
        if clipped:
            warnings.warn(
                f"Column '{name}' has width {width}: "
                f"{clipped} value(s) were silently clipped to fit. "
                "Shorten values or widen the column to silence.",
                RuntimeWarning,
                stacklevel=stacklevel,
            )


def _check_ascii_table_columns(
    table_dict: Dict[str, Any], schema: Dict[str, Dict[str, Any]]
) -> None:
    """Refuse what an ASCII table (``XTENSION = 'TABLE'``) cannot store.

    Its cells are single values in fixed-width text: a vector or N-D cell
    (CFITSIO wrote its elements as extra rows) and a ``TDIM`` are not part
    of the format, and a NaN or infinity is written as text that no FITS
    reader -- torchfits included -- can parse back. A binary table stores
    all of them.
    """
    import numpy as np

    hint = "; write a binary table (table_type='binary') instead"
    for name, value in table_dict.items():
        meta = schema.get(str(name)) or {}
        if meta.get("dim") is not None or meta.get("tdim") is not None:
            raise ValueError(
                f"column {name!r}: ASCII tables have no TDIM (cell shape){hint}"
            )
        shape = getattr(value, "shape", None)
        if shape is not None and len(shape) > 1:
            raise ValueError(
                f"column {name!r}: ASCII tables hold one value per cell, got "
                f"cells of shape {tuple(shape[1:])}{hint}"
            )
        if is_tensor(value):
            bad = value.is_floating_point() and not bool(torch.isfinite(value).all())
        elif isinstance(value, np.ndarray):
            bad = value.dtype.kind == "f" and not bool(np.isfinite(value).all())
        elif isinstance(value, (list, tuple)):
            bad = any(
                isinstance(v, (float, np.floating)) and not math.isfinite(v)
                for v in value
            )
        else:
            continue
        if bad:
            raise ValueError(
                f"column {name!r}: an ASCII table cannot store NaN or infinite "
                f"values (they read back as unparseable text){hint}"
            )


def _ascii_table_header(header: Any) -> Any:
    """*header* without ``TDIMn`` cards, which an ASCII table may not carry
    (a header copied from a binary table has them); warns when it drops one."""
    if not header:
        return header
    stale = [
        k
        for k in header.keys()
        if str(k).strip().upper().startswith("TDIM") and str(k).strip()[4:].isdigit()
    ]
    if not stale:
        return header
    warnings.warn(
        f"dropped {', '.join(str(k) for k in stale)} from the header: ASCII "
        "tables have no TDIM (cell shape) keywords",
        UserWarning,
        stacklevel=3,
    )
    out = Header(header)
    for key in stale:
        if key in out:
            del out[key]
    return out


def _prepare_unsigned_table_data_for_write(
    table_dict: Dict[str, Any],
    schema: Optional[Dict[str, Dict[str, Any]]] = None,
    *,
    ascii_table: bool = False,
    header: Any = None,
) -> tuple[Dict[str, Any], Optional[Dict[str, Dict[str, Any]]], bool]:
    """Convert uint16/uint32 table columns to FITS pseudo-unsigned storage.

    A ``TZERO`` the caller set (schema ``bzero`` or a ``TZEROn`` card in
    ``header``) replaces the convention offset (see ``_caller_offset``).
    Also types 0-row numpy string columns, which carry no cell to infer from.
    """
    out: Dict[str, Any] = {}
    prepared_schema: Dict[str, Dict[str, Any]] = {
        str(name): dict(meta or {}) for name, meta in (schema or {}).items()
    }
    for col_name, meta in prepared_schema.items():
        _validate_schema_numerics(col_name, meta)
    if ascii_table:
        _check_ascii_table_columns(table_dict, prepared_schema)
    changed = False

    for name, value in table_dict.items():
        col_name = str(name)
        value = _native_byte_order(value)  # a big-endian (astropy) column
        width = _string_column_width(value)
        if width is not None:
            # The dtype width is the column's TFORM (inferring from the cells
            # shrank 'S3' holding ['ab', 'c'] to 2A, and a 0-row column has no
            # cell at all: the writer raised std::bad_cast).
            out[col_name] = value
            meta = prepared_schema.setdefault(col_name, {})
            if "format" not in meta and "tform" not in meta:
                meta["format"] = f"A{width}" if ascii_table else f"{width}A"
            changed = True
            continue
        if ascii_table:
            # An ASCII field is text: it takes the values themselves in an
            # 'Iw' wide enough, not the binary TZERO convention ('I', 'B').
            widened = _ascii_signed_integer_column(col_name, value)
            if widened is not None:
                out[col_name] = widened
                prepared_schema.setdefault(col_name, {})
                changed = True
                continue
        converted = _unsigned_table_storage_for_fits_write(value)
        vla_cells = _signed_byte_vla_storage(value) if converted is None else None
        if vla_cells is not None:
            converted = (vla_cells, "B", -128.0)
        if converted is None:
            out[col_name] = value
            # Register every column in the synthesized schema: the C++ writer
            # requires schema size == data size when a schema is present.
            prepared_schema.setdefault(col_name, {})
            continue

        raw, code, bzero = converted
        meta = prepared_schema.setdefault(col_name, {})
        zero = caller_zero(meta, header, len(out) + 1)
        if (
            zero is not None
            and zero != bzero
            and not ascii_table
            and vla_cells is None
        ):
            out[col_name] = store_with_caller_offset(col_name, value, meta, zero)
            changed = True
            continue
        out[col_name] = raw
        if "format" not in meta and "tform" not in meta and vla_cells is None:
            meta["format"] = _unsigned_table_tform(value, code)
        meta.setdefault("bscale", 1.0)
        # 2**63 does not fit the native int64 card path; it is exact as a float.
        meta.setdefault("bzero", int(bzero) if bzero < 2**63 else bzero)
        for key in ("null", "tnull"):
            if meta.get(key) is not None:
                meta[key] = _unsigned_tnull_to_stored(col_name, meta[key], code, bzero)
        changed = True

    for col_name, meta in prepared_schema.items():
        _check_stored_tnull(col_name, meta)

    if schema is None and not changed:
        return out, None, False

    # Keep schema column order aligned with input data for callers that did not
    # provide a complete schema.
    ordered_schema: Dict[str, Dict[str, Any]] = {}
    for name in out:
        if name in prepared_schema:
            ordered_schema[name] = prepared_schema[name]
        elif schema is not None:
            ordered_schema[name] = {}
    return out, ordered_schema if (changed or schema is not None) else None, changed


def _table_schema_scale_header_cards(
    schema: Optional[Dict[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Convert table scaling schema metadata into header cards for HDU-list writes."""
    if not schema:
        return {}
    out: Dict[str, Any] = {}
    for idx, meta in enumerate(schema.values(), start=1):
        if "bscale" in meta:
            out[f"TSCAL{idx}"] = float(meta["bscale"])
        if "bzero" in meta:
            bzero = meta["bzero"]
            # Integral offsets (including the uint64 offset 2**63, beyond long
            # long) are written as exact integer cards by the native writer.
            out[f"TZERO{idx}"] = (
                int(bzero)
                if float(bzero).is_integer() and abs(float(bzero)) <= 2**63
                else float(bzero)
            )
        if "null" in meta:
            out[f"TNULL{idx}"] = int(meta["null"])
    return out


def _normalize_cpp_table_data(
    table_dict: Dict[str, Any], *, fixed_strings: bool = False
) -> Dict[str, Any]:
    """Normalize table data for the C++ writer (strings/VLA/object arrays).

    ``fixed_strings=True`` is for payloads bound for ``write_table_hdu``
    (``write_fits_table``, ``write_fits_file*``), which take numpy string
    columns as fixed-width bytes; the row mutations take lists of ``str``.
    """
    import numpy as np

    out: Dict[str, Any] = {}
    for name, value in table_dict.items():
        logical = value if is_logical_nulls(value) else logical_with_nulls(value, name)
        if logical is not None:
            out[name] = logical
        elif isinstance(value, (list, tuple)):
            out[name] = _normalize_list_sequence(list(value))
        elif is_tensor(value):
            if value.device.type != "cpu":
                value = value.detach().cpu()
            out[name] = value
        elif isinstance(value, np.ndarray) or hasattr(value, "__array__"):
            arr = _native_byte_order(np.asarray(value))
            if not arr.flags.writeable or not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr.copy())
            out[name] = _normalize_ndarray_column(arr, fixed_strings=fixed_strings)
        else:
            out[name] = value
    return out


class _TableHDUWriteProxy:
    """Small table-HDU proxy for internal writer paths.

    ``header`` is the mapping view for the C++ dict writers; ``_replay``
    carries the full card list for the replay step.
    """

    def __init__(self, raw_data: Dict[str, Any], header: Any, quantize: Any = None):
        prepared, schema, _ = _prepare_unsigned_table_data_for_write(dict(raw_data))
        prepared, schema, _ = _prepare_quantized_table_data_for_write(
            prepared, quantize, schema
        )
        # Logical nulls go to the native writer as their own mapping.
        self._raw_data, self._logical_nulls = split_logical_nulls(
            _normalize_cpp_table_data(prepared, fixed_strings=True)
        )
        self._schema = schema
        full = _merge_fits_write_header(
            _write_boundary_header(header),
            _table_schema_scale_header_cards(schema),
        )
        self._replay = full
        self.header = _cpp_header_mapping(full)

    def _with_header(self, overlay: Any) -> "_TableHDUWriteProxy":
        """Header-replaced shallow copy (never mutates the caller's data)."""
        clone = _TableHDUWriteProxy.__new__(_TableHDUWriteProxy)
        clone._raw_data = self._raw_data
        clone._logical_nulls = self._logical_nulls
        clone._schema = self._schema
        full = _merge_fits_write_header(
            _write_boundary_header(_merged_write_header(self._replay, overlay)),
            _table_schema_scale_header_cards(self._schema),
        )
        clone._replay = full
        clone.header = _cpp_header_mapping(full)
        return clone


def _hdu_with_header(hdu: Any, header: Any) -> Any:
    """Shallow copy of an HDU carrying a replacement header.

    User HDU objects are never mutated; internal write proxies copy by
    value.
    """
    from ..hdu import TableHDU, TableHDURef, TensorHDU

    if isinstance(hdu, TensorHDU):
        return TensorHDU(data=hdu.to_tensor("cpu"), header=header)
    if isinstance(hdu, TableHDU):
        return TableHDU(dict(getattr(hdu, "_raw_data", {})), header=header)
    if isinstance(hdu, TableHDURef):
        mat = hdu.materialize(device="cpu")
        return TableHDU(dict(getattr(mat, "_raw_data", {})), header=header)
    if isinstance(hdu, _TableHDUWriteProxy):
        return hdu._with_header(header)
    if isinstance(hdu, dict):
        out = dict(hdu)
        out["header"] = header
        return out
    raise TypeError(f"cannot replace the header of {type(hdu).__name__}")


def _coerce_compressed_hdu_item(item: Any) -> Any:
    """Normalize compressed-write inputs to TensorHDU/TableHDU objects."""
    from ..hdu import TableHDU, TableHDURef, TensorHDU

    if isinstance(item, (TensorHDU, TableHDU)):
        return item
    if isinstance(item, TableHDURef):
        return item.materialize(device="cpu")
    if is_tensor(item):
        img, img_header = _unsigned_image_storage_for_fits_write(item)
        return TensorHDU(data=img, header=Header(img_header))
    if isinstance(item, dict):
        if "data" in item:
            _require_image_hdu_dict_keys(item)
            img = item["data"]
            if not is_tensor(img):
                try:
                    import numpy as np

                    if isinstance(img, np.ndarray):
                        img = _ndarray_to_tensor(img)
                    elif isinstance(img, (list, tuple)):
                        img = torch.tensor(img)
                    else:
                        img = torch.as_tensor(img)
                except Exception:
                    # Translated, not swallowed: torch raises TypeError,
                    # ValueError or RuntimeError for unconvertible payloads.
                    raise NotImplementedError(
                        "Compressed FITS writing supports tensor image payloads"
                        " for dict HDUs. Could not convert"
                        f" {type(img).__name__} to a tensor."
                    ) from None
            header = _drop_stale_integer_scale_cards(item.get("header", {}), img)
            img, img_header = _unsigned_image_storage_for_fits_write(img)
            return TensorHDU(
                data=img,
                header=_merge_fits_write_header(
                    _write_boundary_header(header), img_header
                ),
            )
        return _TableHDUWriteProxy(item, Header())
    raise NotImplementedError(
        f"Unsupported HDU payload for compressed write: {type(item)}"
    )
