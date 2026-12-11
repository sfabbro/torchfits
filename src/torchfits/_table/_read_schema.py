"""Schema inference and full-read capability checks for table reads."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .time_columns import TimeColumnsSpec

from typing import Any, Optional

from .. import fits_schema
from .._errors import UnknownColumnError
from .._table.utils import _require_pyarrow
from .._table.write import _resolve_table_hdu_index_and_columns
from .._table_engine import validate_table_backend


def _column_tform_code_and_repeat(tform: Any) -> tuple[str, int] | None:
    return fits_schema.tform_code_and_repeat(tform)


def _fits_tform_is_bit(tform: Any) -> bool:
    return fits_schema.tform_is_bit(tform)


def _row_slice_from_start_num(start_row: int, num_rows: int) -> Optional[slice]:
    if start_row == 1 and num_rows == -1:
        return None
    start0 = start_row - 1
    if num_rows == -1:
        return slice(start0, None)
    return slice(start0, start0 + num_rows)


def _empty_table_with_schema(
    pa: Any,
    path: str,
    hdu: int,
    columns: Optional[list[str]],
    decode_bytes: bool,
    include_fits_metadata: bool = False,
) -> Any:
    """Build an empty Arrow table preserving column names/types from the FITS header.

    Falls back to null-typed columns when ``columns`` is set but the header
    cannot be fully typed (VLA / unknown TFORM), or to ``pa.table({})`` when
    neither schema nor column names are available.

    When ``columns`` is provided, the returned table preserves the *requested*
    column order, not the FITS file order.
    """
    header_schema = _schema_from_header(
        path, hdu, columns, decode_bytes, include_fits_metadata
    )
    if header_schema is None:
        # VLA columns are not typed from the header alone; take the schema
        # from a one-row scan so an empty window keeps every column typed.
        scanned = schema(
            path,
            hdu,
            columns,
            decode_bytes=decode_bytes,
            include_fits_metadata=include_fits_metadata,
        )
        if scanned.names:
            header_schema = scanned
    if header_schema is not None:
        # Reorder fields to match the requested column order when specified.
        if columns is not None:
            ordered_fields = []
            for name in columns:
                idx = header_schema.get_field_index(name)
                if idx >= 0:
                    ordered_fields.append(header_schema.field(idx))
                else:
                    # Known-but-untypable names stay visible as null columns
                    # (r5a-03/04): an empty result never silently drops a
                    # requested column that a non-empty read would return.
                    ordered_fields.append(pa.field(name, pa.null()))
            if ordered_fields:
                ordered_schema = pa.schema(
                    ordered_fields,
                    metadata=header_schema.metadata,
                )
                return pa.Table.from_arrays(
                    [pa.array([], type=f.type) for f in ordered_schema],
                    schema=ordered_schema,
                )
        return pa.Table.from_arrays(
            [pa.array([], type=field.type) for field in header_schema],
            schema=header_schema,
        )
    # NOTE: VLA / unknown TFORM — keep requested names as null columns;
    # upgrade path is a typed scan-based empty schema when VLA decode is cheap.
    if columns:
        null_schema = pa.schema([pa.field(name, pa.null()) for name in columns])
        return pa.Table.from_arrays(
            [pa.array([], type=pa.null()) for _ in columns],
            schema=null_schema,
        )
    return pa.table({})


# The FITS keywords recorded per column when ``include_fits_metadata=True``.
# The data path and the header-only path must publish the same set, or the
# same read answers differently depending on whether it returned rows
# (TE-005). TUNIT has no field on TableColumnMeta, so it is read from the
# header by index like the other index-keyed cards.
_COLUMN_FITS_META_FIELDS: tuple[str, ...] = (
    "tform",
    "tunit",
    "tdim",
    "tnull",
    "tscal",
    "tzero",
)


def _column_fits_metadata(header: Any, col: Any) -> dict[str, str]:
    """FITS keywords for one column, as the single source of truth.

    Every metadata producer goes through this, so a non-empty read, an empty
    read and :func:`schema` cannot drift apart again.
    """
    si = str(col.index)
    values = {
        "tform": col.tform,
        "tunit": header.get("TUNIT" + si),
        "tdim": col.tdim,
        "tnull": col.tnull,
        "tscal": col.tscal,
        "tzero": col.tzero,
    }
    out: dict[str, str] = {}
    for key in _COLUMN_FITS_META_FIELDS:
        value = values[key]
        if value is None or value == "":
            continue
        out["fits_" + key] = str(value)
    return out


def _all_table_columns(header: Any, selected: Optional[set[str]] = None) -> list[Any]:
    """Every column in file order, honouring *selected*.

    ``iter_table_columns`` yields TTYPE-less columns under their ``COL<i>``
    auto-name, so nothing is left to supplement here. This used to append an
    unnamed-column pass of its own, which (once the shared walker stopped
    dropping those columns) listed every nameless column twice and gave filtered
    or sliced reads a duplicate field.
    """
    return list(fits_schema.iter_table_columns(header, selected=selected))


def _attach_fits_metadata(
    pa: Any, table: Any, header: Any, include_fits_metadata: bool
) -> Any:
    """Publish header-derived FITS metadata on an already-built table.

    The data paths know each column's Arrow type but not the FITS keywords
    behind it, and ``pa.Table.from_arrays(..., names=...)`` publishes fields
    carrying no metadata at all. So a read whose predicate matched zero rows
    would otherwise answer differently from the same read with rows -- the
    defect recorded as TE-005. Zero-copy: the existing column buffers are
    reused and only the schema is rebuilt.
    """
    if not include_fits_metadata or table.num_columns == 0:
        return table
    by_name = {
        col.name: _column_fits_metadata(header, col)
        for col in _all_table_columns(header)
    }
    fields = []
    changed = False
    for field in table.schema:
        entry = by_name.get(field.name)
        if not entry:
            fields.append(field)
            continue
        fields.append(
            field.with_metadata(
                {
                    key.encode("utf-8"): value.encode("utf-8")
                    for key, value in entry.items()
                }
            )
        )
        changed = True
    if not changed:
        return table
    return pa.Table.from_arrays(
        [table.column(field.name) for field in fields],
        schema=pa.schema(fields, metadata=table.schema.metadata),
    )


def _build_fits_metadata(
    path: str,
    hdu: int,
    selected_columns: Optional[set[str]] = None,
    header: Any = None,
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    if header is None:
        import torchfits

        header = torchfits.read_header(path, hdu)
    field_meta: dict[str, dict[str, str]] = {}
    table_meta: dict[str, str] = {
        "fits_hdu": str(hdu),
    }
    for col in _all_table_columns(header, selected_columns):
        entry = _column_fits_metadata(header, col)
        if entry:
            field_meta[col.name] = entry
    return field_meta, table_meta


def _column_tforms_for_decode(
    path: str,
    hdu: int,
    selected_columns: Optional[set[str]],
    header: Any = None,
) -> dict[str, str]:
    """Delegates to fits_schema for TFORM lookup."""
    if header is None:
        import torchfits

        try:
            header = torchfits.read_header(path, hdu)
        except (OSError, ValueError):
            # Probe contract: an unreadable header degrades to "no info", so
            # capability/metadata probes never raise on their own.
            return {}
    out: dict[str, str] = {}
    for col in fits_schema.iter_table_columns(header, selected=selected_columns):
        out[col.name] = col.tform
    return out


def _unsigned_column_dtypes(
    path: str,
    hdu: int,
    selected_columns: Optional[set[str]],
    header: Any = None,
) -> dict[str, str]:
    """Delegates to fits_schema.unsigned_column_dtypes_from_header."""
    if header is None:
        import torchfits

        try:
            header = torchfits.read_header(path, hdu)
        except (OSError, ValueError):
            # Probe contract: an unreadable header degrades to "no info".
            return {}
    dtype_names = fits_schema.unsigned_column_dtype_names_from_header(header)
    return {
        col: dtype_name
        for col, dtype_name in dtype_names.items()
        if selected_columns is None or col in selected_columns
    }


_FULL_READ_SUPPORTED_CODES = frozenset({"L", "B", "I", "J", "K", "E", "D"})


def _can_use_full_read_path(
    path: str,
    hdu: int,
    columns: Optional[list[str]],
    *,
    reject_scaled: bool,
    header: Any = None,
) -> bool:
    """Whether all selected columns are scalar (repeat==1) rows of supported codes.

    ``reject_scaled`` additionally bails out on TSCAL/TZERO columns (needed by the
    raw mmap row path, which cannot apply scaling; the torch table path can).
    """
    if header is None:
        import torchfits

        try:
            header = torchfits.read_header(path, hdu)
        except (OSError, ValueError):
            return False
    if str(header.get("XTENSION", "")).strip().upper() == "TABLE":
        # ASCII tables store cells as fixed-width text with no binary row
        # layout; the raw/mmap row path cannot decode them, so reject it.
        return False
    try:
        tf_count = int(header.get("TFIELDS", 0))
    except (TypeError, ValueError):
        return False
    if tf_count <= 0:
        return False

    selected = set(columns) if columns else None
    any_selected = False

    from ..fits_schema import _reader_column_name

    seen: set[str] = set()
    for i in range(1, tf_count + 1):
        si = str(i)
        # TTYPE-less (and repeated-name) columns surface in the readers as
        # COL<i> and still constrain the scalar-only fast paths.
        name = _reader_column_name(header.get("TTYPE" + si), i, seen)
        if selected is not None and name not in selected:
            continue
        any_selected = True

        if reject_scaled and (
            header.get("TSCAL" + si) is not None or header.get("TZERO" + si) is not None
        ):
            return False

        parsed = _column_tform_code_and_repeat(header.get("TFORM" + si))
        if parsed is None:
            return False
        code, repeat = parsed
        if code not in _FULL_READ_SUPPORTED_CODES:
            return False
        if repeat != 1:
            return False

    return any_selected


def _can_use_mmap_row_path_for_full_read(
    path: str,
    hdu: int,
    selected_columns: Optional[list[str]],
    header: Any = None,
) -> bool:
    return _can_use_full_read_path(
        path, hdu, selected_columns, reject_scaled=True, header=header
    )


def _can_use_torch_table_path_for_full_read(
    path: str,
    hdu: int,
    selected_columns: Optional[list[str]],
    header: Any = None,
) -> bool:
    return _can_use_full_read_path(
        path, hdu, selected_columns, reject_scaled=False, header=header
    )


def _arrow_type_from_tform(
    code: str, repeat: int, *, decode_bytes: bool, pa: Any
) -> Any | None:
    """Map a scalar FITS TFORM code + repeat to a pyarrow type, or None if unhandled.

    Bit columns (X) map to bool_(); for repeat > 1 the result is a
    FixedSizeList of bools, matching what the data path produces via
    ``_uint8_matrix_to_fixed_bool_list``.
    """
    _SCALAR: dict[str, Any] = {
        "L": pa.bool_(),
        "X": pa.bool_(),
        "B": pa.uint8(),
        "I": pa.int16(),
        "J": pa.int32(),
        "V": pa.uint32(),  # CFITSIO's unsigned 32-bit code
        "K": pa.int64(),
        "E": pa.float32(),
        "D": pa.float64(),
    }
    if code == "A":
        # TFORM 'rA' is one r-character string per row: the repeat is the
        # character width, not a vector length, so this is always a scalar
        # string/bytes value (the data path decodes each row to one string).
        return pa.utf8() if decode_bytes else pa.binary(max(int(repeat), 1))
    if code in ("C", "M"):
        # Complex columns (C/M) have no scalar Arrow equivalent that matches
        # the data path (complex64/complex128); returning a float type here
        # made the header-only schema disagree with scan results. Report None
        # so callers fall back to the data-driven schema, per the contract.
        return None
    base = _SCALAR.get(code)
    if base is None:
        return None
    if repeat == 1:
        return base
    return pa.list_(base, repeat)


def _ascii_field_code(tform: str) -> str | None:
    """The binary TFORM code whose dtype the readers give an ASCII-table field.

    CFITSIO types an ASCII field by its width (``ffasfm``): ``Iw`` is 16-bit
    up to ``I4`` and 32-bit up to ``I9`` (the reader takes ``I10`` and wider as
    int64), ``Fw.d`` is double past 7 characters, ``Ew.d`` past 6 decimals.
    """
    import re

    match = re.fullmatch(r"\s*([AIFED])\s*(\d+)(?:\.(\d+))?\s*", str(tform).upper())
    if match is None:
        return None
    letter, width, decimals = (
        match.group(1),
        int(match.group(2)),
        int(match.group(3) or 0),
    )
    if letter == "A":
        return "A"
    if letter == "I":
        return "I" if width <= 4 else "J" if width < 10 else "K"
    if letter == "F":
        return "D" if width > 7 else "E"
    if letter == "E":
        return "D" if decimals > 6 else "E"
    return "D"


def _column_arrow_type(
    col: Any,
    *,
    decode_bytes: bool,
    pa: Any,
    has_scale_cards: bool = False,
    ascii_table: bool = False,
) -> Any | None:
    """Arrow type for one table column: TFORM shape plus TSCAL/TZERO conventions.

    Must agree with the dtypes the data readers produce: the standard unsigned
    conventions keep integer storage (uint16/uint32), any other TSCAL/TZERO
    scaling reads as float64 (table scaling is float64). Raw integer TNULL
    without scaling keeps its integer type (the sentinel stays a sentinel),
    but a TNULL next to identity TSCAL/TZERO cards (``has_scale_cards``) is
    scaled like any other: it reads as float64 with the TNULL cells as NaN.
    """
    info = col.tform_info
    code, repeat = info.code or "", info.repeat
    if ascii_table:
        field_code = _ascii_field_code(col.tform)
        if field_code is not None and field_code != "A":
            code, repeat = field_code, 1
    arrow_type = _arrow_type_from_tform(code, repeat, decode_bytes=decode_bytes, pa=pa)
    if arrow_type is None or code not in {"B", "I", "J", "K", "E", "D"}:
        return arrow_type
    tscal = col.tscal if col.tscal is not None else 1.0
    tzero = col.tzero if col.tzero is not None else 0.0
    is_list = pa.types.is_fixed_size_list(arrow_type)
    if abs(tscal - 1.0) > 1e-5:
        new_elem = pa.float64()
    elif code == "B" and tzero == -128.0:
        new_elem = pa.int8()
    elif code == "I" and abs(tzero - 32768.0) < 1e-5:
        new_elem = pa.uint16()
    elif code == "J" and abs(tzero - 2147483648.0) < 1e-5:
        new_elem = pa.uint32()
    elif code == "K" and tzero == 9223372036854775808.0:
        new_elem = pa.uint64()
    elif tzero != 0.0 or (has_scale_cards and col.tnull is not None):
        new_elem = pa.float64()
    else:
        return arrow_type
    return pa.list_(new_elem, arrow_type.list_size) if is_list else new_elem


def _reader_column_list(header: Any) -> list[str]:
    """All column names a reader can serve for this header (incl. ``COL<i>``), in order."""
    from ..fits_schema import _reader_column_name

    names: set[str] = set()
    try:
        tf_count = int(header.get("TFIELDS", 0))
    except (TypeError, ValueError):
        tf_count = 0
    return [
        _reader_column_name(header.get("TTYPE" + str(i)), i, names)
        for i in range(1, tf_count + 1)
    ]


def _require_table_header(header: Any, path: Any, hdu: Any) -> None:
    """Raise :class:`HDUTypeError` for an image HDU that holds data.

    A table reader pointed at an image used to fail deep in the native
    reader ("Failed to get table dimensions") or return an empty schema.
    A data-less primary (``NAXIS = 0``) still reads as an empty table, and a
    tile-compressed image (a ``BINTABLE``) still reads its raw columns.
    """
    xtension = str(header.get("XTENSION", "")).strip().upper()
    if xtension in ("BINTABLE", "TABLE", "A3DTABLE", "3DTABLE"):
        return
    try:
        naxis = int(header.get("NAXIS", 0))
    except (TypeError, ValueError):
        return
    if naxis == 0 or header.get("GROUPS") is True:
        return
    from .._errors import HDUTypeError

    raise HDUTypeError.for_hdu(
        path,
        hdu,
        "IMAGE",
        "table",
        hint=f"read it with torchfits.read(path, hdu={hdu!r}), or pass the index "
        "or EXTNAME of a table HDU (torchfits info lists them)",
    )


def _validate_projection_columns(
    header: Any,
    columns: Optional[list[str]],
    *,
    path: Any = None,
    hdu: Any = None,
) -> Optional[list[str]]:
    """Normalize and validate the projected column names (dict-like contract).

    ``columns=[]`` projects like ``columns=None`` (the engine convention:
    an empty selection means all columns). Unknown names raise
    :class:`UnknownColumnError` naming the column, file and HDU, identically
    for empty and non-empty results. With ``path`` given, an image
    HDU raises :class:`HDUTypeError`.
    """
    if path is not None:
        _require_table_header(header, path, hdu)
    if not columns:
        return None
    ordered = _reader_column_list(header)
    known = set(ordered)
    missing = [name for name in columns if name not in known]
    if missing:
        raise UnknownColumnError.for_names(missing, ordered, path=path, hdu=hdu)
    return list(columns)


def _validate_where_columns(header: Any, where: Any, *, path: Any, hdu: Any) -> None:
    """Raise :class:`UnknownColumnError` for a ``where=`` column the table lacks.

    An unparseable expression raises its ``ValueError`` here too, so both
    mistakes surface before any row is read.
    """
    if not isinstance(where, str) or not where.strip():
        return
    from .._where import parse_where_expression, where_columns_from_ast

    referenced = where_columns_from_ast(parse_where_expression(where))
    ordered = _reader_column_list(header)
    known = set(ordered)
    missing = [name for name in referenced if name not in known]
    if missing:
        raise UnknownColumnError.for_names(
            missing, ordered, path=path, hdu=hdu, prefix=f"where={where!r}: "
        )


def _schema_from_header(
    path: str,
    hdu: int,
    columns: Optional[list[str]],
    decode_bytes: bool,
    include_fits_metadata: bool,
) -> Any | None:
    """Build a pyarrow schema from FITS header cards only (no data rows read).

    Returns ``None`` when the header cannot be read, or when VLA columns,
    complex types, or unknown TFORM codes are present — callers must fall
    back to the scan-based schema path in those cases.
    """
    import torchfits

    try:
        header = torchfits.read_header(path, hdu)
    except (OSError, ValueError):
        # Probe contract: returns None when the header cannot be read; the
        # callers' scan-based fallback surfaces any real IO error.
        return None

    pa = _require_pyarrow()
    columns = _validate_projection_columns(header, columns, path=path, hdu=hdu)
    selected = set(columns) if columns else None
    fields = []
    any_vla = False

    table_meta: dict[str, str] = {"fits_hdu": str(hdu)}

    # Named columns plus TTYPE-less ones (auto-named COL<i>), in file order.
    cols = _all_table_columns(header, selected)

    for col in cols:
        info = col.tform_info
        if info.vla or info.code is None:
            any_vla = True
            continue
        arrow_type = _column_arrow_type(
            col,
            decode_bytes=decode_bytes,
            pa=pa,
            has_scale_cards=header.get(f"TSCAL{col.index}") is not None
            or header.get(f"TZERO{col.index}") is not None,
            ascii_table=str(header.get("XTENSION", "")).strip().upper() == "TABLE",
        )
        if arrow_type is None:
            any_vla = True
            continue

        metadata = None
        if include_fits_metadata:
            # Same keys as the data path -- see _column_fits_metadata (TE-005).
            meta = {
                key.encode("utf-8"): value.encode("utf-8")
                for key, value in _column_fits_metadata(header, col).items()
            }
            if meta:
                metadata = meta

        fields.append(pa.field(col.name, arrow_type, metadata=metadata))

    if not fields and not any_vla:
        return pa.schema([], metadata=table_meta if include_fits_metadata else None)
    if any_vla:
        return None
    if columns is not None:
        # Match the data path: read(columns=[...]) returns fields in the
        # requested order, so the header-only schema must agree.
        by_name = {f.name: f for f in fields}
        fields = [by_name[name] for name in dict.fromkeys(columns) if name in by_name]
    return pa.schema(fields, metadata=table_meta if include_fits_metadata else None)


def _time_header(path: Any, hdu: Any) -> Any:
    """The table header whose time keywords ``time_columns=`` interprets.

    A name resolves as the table read resolves it, to the first *table* HDU
    of that name: an image HDU of the same name must not lend its MJDREF or
    TIMEUNIT to the rows.
    """
    import torchfits

    from .._io_engine.paths import is_remote_read_url

    if isinstance(hdu, str) and not is_remote_read_url(path):
        hdu = _resolve_table_hdu_index_and_columns(path, hdu)[0]
    return torchfits.read_header(path, hdu)


def schema(
    path: str,
    hdu: int | str = 1,
    columns: Optional[list[str]] = None,
    where: Optional[str] = None,
    decode_bytes: bool = True,
    encoding: str = "ascii",
    strip: bool = True,
    include_fits_metadata: bool = False,
    apply_fits_nulls: bool = False,
    backend: str = "auto",
    *,
    decode_errors: str = "strict",
    shape_cells: bool = False,
    time_columns: TimeColumnsSpec = None,
) -> Any:
    from .time_columns import check_spec

    if check_spec(time_columns):
        # The schema table.read(..., time_columns=) returns: convert an
        # empty table of the stored schema with the HDU's time keywords.
        from .time_columns import convert_time_columns

        stored = schema(
            path,
            hdu,
            columns,
            where,
            decode_bytes,
            encoding,
            strip,
            include_fits_metadata,
            apply_fits_nulls,
            backend,
            decode_errors=decode_errors,
            shape_cells=shape_cells,
        )
        header = _time_header(path, hdu)
        return convert_time_columns(stored.empty_table(), header, time_columns).schema
    result = _schema_unshaped(
        path,
        hdu,
        columns,
        where,
        decode_bytes,
        encoding,
        strip,
        include_fits_metadata,
        apply_fits_nulls,
        backend,
        decode_errors=decode_errors,
    )
    if not shape_cells or not result.names:
        return result
    import torchfits

    from ._cell_shape import header_cell_shapes, shape_arrow_schema

    from . import ztable

    path, hdu = ztable.localize(path, hdu, row_ranges=[])
    if isinstance(hdu, str):
        hdu = _resolve_table_hdu_index_and_columns(path, hdu)[0]
    shapes = header_cell_shapes(torchfits.read_header(path, hdu), set(result.names))
    return shape_arrow_schema(_require_pyarrow(), result, shapes)


def _schema_unshaped(
    path: str,
    hdu: int | str = 1,
    columns: Optional[list[str]] = None,
    where: Optional[str] = None,
    decode_bytes: bool = True,
    encoding: str = "ascii",
    strip: bool = True,
    include_fits_metadata: bool = False,
    apply_fits_nulls: bool = False,
    backend: str = "auto",
    *,
    decode_errors: str = "strict",
) -> Any:
    from .._string_decode import DecodeSpec

    pa = _require_pyarrow()
    backend = validate_table_backend(backend)
    encoding = DecodeSpec(encoding, decode_errors)
    from . import ztable

    # A tile-compressed table: its uncompressed header (and, for the
    # data-based fallback below, its first row tile) from a decoded copy.
    path, hdu = ztable.localize(path, hdu, columns=columns, row_ranges=[(0, 1)])
    if isinstance(hdu, str):
        hdu = _resolve_table_hdu_index_and_columns(path, hdu)[0]

    # Fast path: when no WHERE filter, infer schema from header cards only.
    if where is None:
        header_schema = _schema_from_header(
            path, hdu, columns, decode_bytes, include_fits_metadata
        )
        if header_schema is not None:
            return header_schema

    scan_backend = backend
    from . import read as _read_mod

    iterator = _read_mod.scan(
        path,
        hdu=hdu,
        columns=columns,
        where=where,
        batch_size=1,
        decode_bytes=decode_bytes,
        encoding=encoding,
        strip=strip,
        include_fits_metadata=include_fits_metadata,
        apply_fits_nulls=apply_fits_nulls,
        backend=scan_backend,
        decode_errors=decode_errors,
    )
    first = next(iterator, None)
    if first is None and where is not None:
        # A table with no rows: scan yields no batch at all. Answer with what
        # read(where=...) returns -- its typed empty table, or its error for a
        # bad predicate -- instead of the empty schema this used to return.
        return _read_mod.read(
            path,
            hdu=hdu,
            columns=columns,
            where=where,
            decode_bytes=decode_bytes,
            encoding=encoding,
            strip=strip,
            include_fits_metadata=include_fits_metadata,
            apply_fits_nulls=apply_fits_nulls,
            backend=backend,
            decode_errors=decode_errors,
        ).schema
    if first is None:
        # A table with no rows: the C++ chunk reader still returns typed
        # (empty) columns, including VLA lists the header cannot type.
        from ._read_scan import _read_cpp_table_chunk

        chunk = _read_cpp_table_chunk(
            path=path,
            hdu=hdu,
            columns=columns,
            row_slice=None,
            rows=None,
            where=None,
            mmap=False,
            decode_bytes=decode_bytes,
            encoding=encoding,
            strip=strip,
            include_fits_metadata=include_fits_metadata,
            apply_fits_nulls=apply_fits_nulls,
        )
        if chunk is not None:
            return chunk.schema
    if first is None:
        return pa.schema([])
    return first.schema
