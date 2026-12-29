"""FITS table HDU with tensor columns and Arrow/Polars interchange."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, Optional, cast

import torch
from torch import Tensor


from .._errors import (
    ColumnExistsError,
    FITSFileNotFoundError,
    FITSPermissionError,
    TruncatedFITSError,
    UnknownColumnError,
)
from ._repr import render_html_table
from .header import Header, naxis2_row_count
from .._int_codes import CODE_DTYPE, OFFSET_CONVENTION, shifted_range
from .._numpy import array_tensor, np, tensor_array

# The code of the integers that a column stores as they are.
CODE_OF = {name: code for code, name in CODE_DTYPE.items()}


def _row_aligned_count(value: Any) -> Optional[int]:
    """Row count of a column value, or ``None`` when it is not row-shaped.

    One definition of "has one entry per row", shared by every method that
    slices or masks columns (:meth:`TableHDU.filter`, :meth:`TableHDU.head`)
    so the row-aligned set cannot drift between the two halves of an
    operation -- a table whose mask was built from one column set and applied
    to another silently produced a misaligned result.
    """
    if isinstance(value, torch.Tensor):
        return int(value.shape[0]) if value.dim() > 0 else None
    if hasattr(value, "ndim"):  # numpy array, without importing numpy here
        if value.ndim > 0:
            return int(value.shape[0])
        return None
    if isinstance(value, (list, tuple)):
        return len(value)
    return None


def _squeeze_scalar_columns(data: Dict[str, Any]) -> Dict[str, Any]:
    """Columns with one value in each row have one axis, except for text, which has
    as many bytes in each row as it is wide."""
    return {
        name: value.reshape(-1)
        if isinstance(value, torch.Tensor)
        and value.dim() == 2
        and value.shape[1] == 1
        and value.dtype != torch.uint8
        else value
        for name, value in data.items()
    }


def _that_fit(name: str, values: Any, kind: str) -> Any:
    """``values`` as an array of the type ``kind``. A ValueError if the column with this
    type cannot hold one of them. Floating-point numbers are rounded."""
    from .._table._mutation_coerce import _exact_int_list

    if isinstance(values, np.ma.MaskedArray) and np.ma.getmaskarray(values).any():
        raise TypeError(
            f"Column '{name}' holds {kind}; got a masked array, in which a value is "
            "missing"
        )
    # NumPy alone makes float64 of [2**63, 1].
    given = np.asarray(_exact_int_list(values))
    if given.dtype.name == kind:
        return given
    if given.dtype.kind not in "biufc":
        raise TypeError(
            f"Column '{name}' holds {kind}; got {given.dtype.name} values, or a "
            "missing one"
        )
    fits: Any
    if kind == "bool":
        fits = (given == 0) | (given == 1)
    elif given.dtype.kind == "c" and not kind.startswith("complex"):
        fits = np.zeros(given.shape, dtype=bool)
    elif kind.startswith(("float", "complex")):
        with np.errstate(over="ignore"):
            rounded = given.astype(kind)
        fits = np.isfinite(rounded) | ~np.isfinite(given)
    else:
        code, offset = OFFSET_CONVENTION.get(kind) or (CODE_OF[kind], 0)
        low, high = shifted_range(code, offset)
        if given.dtype.kind == "f":
            # Both limits are exact: the higher one is a power of two.
            exact = given.astype(np.float64)
            fits = (exact >= low) & (exact < float(high + 1))
            fits &= exact == np.trunc(exact)
        elif not given.size or low <= int(given.min()) and int(given.max()) <= high:
            fits = np.ones(given.shape, dtype=bool)
        else:
            fits = (given.astype(np.float64) >= low) & (given <= high)
    if not bool(fits.all()):
        wrong = given.reshape(-1)[~fits.reshape(-1)]
        raise ValueError(
            f"Column '{name}' holds {kind}: {len(wrong)} of the new values do not fit, "
            f"such as {wrong[:1].tolist()[0]!r}"
        )
    return given.astype(kind)


def _characters(name: str, values: Any, width: int) -> Any:
    """Texts as a matrix with ``width`` bytes in each row, as text columns are in memory.
    Anything else comes back as it is."""
    texts = values.tolist() if isinstance(values, np.ndarray) else values
    if not isinstance(texts, (list, tuple)) or not all(
        isinstance(text, (str, bytes)) for text in texts
    ):
        return values
    from .._table._mutation_coerce import (
        _clip_strings_to_width,
        _coerce_table_string_values,
    )

    texts = _clip_strings_to_width(
        name, _coerce_table_string_values(name, list(texts)), width
    )
    joined = bytearray("".join(text.ljust(width) for text in texts), "ascii")
    if not joined:
        return torch.empty((len(texts), width), dtype=torch.uint8)
    return torch.frombuffer(joined, dtype=torch.uint8).reshape(len(texts), width)


class TableDataAccessor:
    def __init__(self, table_hdu: Any) -> None:
        self._table = table_hdu

    def __getitem__(self, key: str) -> Any:
        if hasattr(self._table, "_raw_data") and key in self._table._raw_data:
            value = self._table._raw_data[key]
            # A packed uint8 FITS string column is a (rows, width) char-code
            # tensor, not a scalar column: it keeps its 2-D shape here as it
            # does in TableHDU.__getitem__, in _squeeze_scalar_columns and in
            # get_string_column. A squeeze that ignored the uint8 exception
            # collapsed a 1-character string column to bare char codes, so the
            # same column read as (N,) through .data and (N, 1) through
            # every other accessor.
            is_packed_string = isinstance(value, torch.Tensor) and (
                value.dtype == torch.uint8
            )
            if (
                not is_packed_string
                and hasattr(value, "ndim")
                and value.ndim == 2
                and value.shape[1] == 1
            ):
                return value.reshape(-1)
            return value
        raise self._table._unknown([key])

    def __contains__(self, key: str) -> bool:
        return key in self._table._raw_data

    def keys(self) -> Any:
        return self._table._raw_data.keys()

    @property
    def columns(self) -> list[str]:
        return list(self.keys())

    def __len__(self) -> int:
        return int(self._table.num_rows)


class TableHDU:
    """In-memory binary table HDU with tensor columns.

    ``header``, ``source_path`` and ``source_hdu`` are keyword-only: the
    pre-1.3 signature had ``col_stats`` in the second position, so positional
    callers would otherwise bind a header as ``source_path`` and silently
    drop the header cards on write.

    A ``header`` given as a dict or a list of cards is read into a
    :class:`Header` when the HDU is built, as the columns are snapshotted.
    A non-empty ``Header`` is kept as given and an empty one is replaced:
    set later keys on ``hdu.header``.
    """

    def __init__(
        self,
        tensor_dict: dict[str, Any],
        *,
        header: Optional[Header] = None,
        source_path: Optional[str] = None,
        source_hdu: Optional[int] = None,
    ):
        from .._io_engine._write_helpers import _normalize_table_input

        # The table forms table.write takes: a pandas, polars or Arrow table,
        # and pandas or polars Series or Arrow arrays in a dict, as the
        # columns those writers write (a Series counted as one row, and a
        # polars boolean column with nulls was written as variable-length
        # cells).
        given = tensor_dict
        tensor_dict = _normalize_table_input(given)
        if not isinstance(tensor_dict, dict):
            raise TypeError("tensor_dict must be a dictionary of table columns")
        row_counts: dict[str, int] = {}
        for name, value in tensor_dict.items():
            if isinstance(value, torch.Tensor):
                row_counts[str(name)] = int(value.shape[0]) if value.dim() else 1
            elif isinstance(value, np.ndarray):
                row_counts[str(name)] = int(value.shape[0]) if value.ndim else 1
            elif isinstance(value, (list, tuple)):
                row_counts[str(name)] = len(value)
            elif not isinstance(value, dict):
                row_counts[str(name)] = 1
        distinct_counts = set(row_counts.values())
        if len(distinct_counts) > 1:
            detail = ", ".join(f"{name}={count}" for name, count in row_counts.items())
            raise ValueError(f"table columns must have equal row counts; {detail}")

        # Snapshot the caller's dict: a live alias makes num_rows/columns
        # disagree after post-construction mutation (r6b).
        self._raw_data = dict(tensor_dict) if tensor_dict else {}
        self._source_path = source_path
        self._source_hdu = source_hdu
        if header is not None and not isinstance(header, Header):
            # A dict, a list or a header of another library is read as cards (the writers and
            # the header caches read a Header's cards and version), once:
            # later changes to the caller's dict do not reach the HDU.
            header = Header(header or None)
        from .._table.described import header_of, units_of, with_unit_cards

        header = header or Header(header_of(None, given))
        header = with_unit_cards(header, units_of(given), list(tensor_dict))
        self.header = header or Header()

    def _derived_header(self, num_rows: Optional[int] = None) -> Header:
        """Independent copy of this table's header for derived TableHDUs.

        select/filter/head/add_column/drop_columns/rename_column/append_rows
        hand their result a *copy* so mutating the derived table's header
        (e.g. setkey-style edits) never corrupts the source table's header.
        ``num_rows`` (head/filter) rewrites a copied ``NAXIS2``: a later
        drop of every column reads the row count from it.
        """
        header = Header(self.header)
        if num_rows is not None and "NAXIS2" in header:
            header["NAXIS2"] = int(num_rows)
        return header

    def _get_string_columns(self, header: Optional[Header]) -> set[str]:
        if not header:
            return set()
        from ..fits_schema import string_column_names

        return set(string_column_names(header, selected=self._present_columns()))

    def _present_columns(self) -> Optional[set[str]]:
        """Columns this table holds, or ``None`` for a header-only table.

        select/drop_columns keep the source header, whose column cards also
        describe the columns they left out.
        """
        return {str(name) for name in self._raw_data} if self._raw_data else None

    # Cache string column derivation and schema builds, invalidated when the
    # header is mutated (Header._version bumps on every change) or replaced.
    def _cached(self, name: str, compute: Callable[[], Any]) -> Any:
        header = self.header
        key = (id(header), header._version)
        cached = getattr(self, name, None)
        # Hold a strong ref to the header used for the key: id() alone can be
        # reused after the old header is GC'd and would alias stale caches.
        if cached is not None and getattr(self, "_cache_header_ref", None) is header:
            if cached[0] == key:
                return cached[1]
        value = compute()
        setattr(self, name, (key, value))
        self._cache_header_ref = header
        return value

    @property
    def string_columns(self) -> List[str]:
        return cast(
            List[str],
            self._cached(
                "_string_columns_cache",
                lambda: sorted(self._get_string_columns(self.header)),
            ),
        )

    @property
    def schema(self) -> Dict[str, Any]:
        return cast(Dict[str, Any], self._cached("_schema_cache", self._build_schema))

    def _build_schema(self) -> Dict[str, Any]:
        from ..fits_schema import build_table_schema_dict

        present = self._present_columns()
        return build_table_schema_dict(
            self.header, selected_columns=None if present is None else sorted(present)
        )

    def get_vla_column(self, name: str) -> List[Tensor]:
        value = self._raw_data.get(name)
        if isinstance(value, list):
            return value
        raise KeyError(f"Column '{name}' is not a VLA list")

    def get_vla_lengths(self, name: str) -> List[int]:
        values = self.get_vla_column(name)
        lengths: List[int] = []
        for item in values:
            if isinstance(item, torch.Tensor):
                lengths.append(int(item.numel()))
            elif hasattr(item, "__len__"):
                lengths.append(len(item))
            else:
                lengths.append(1)
        return lengths

    @property
    def vla_lengths(self) -> Dict[str, List[int]]:
        out: Dict[str, List[int]] = {}
        for col in self.schema.get("vla_columns", []):
            try:
                out[col] = self.get_vla_lengths(col)
            except KeyError:
                # schema/data disagreement skips the column; real errors from
                # the column read must propagate (r6b).
                continue
        return out

    def get_string_column(
        self,
        name: str,
        encoding: str = "ascii",
        strip: bool = True,
        *,
        decode_errors: str = "strict",
    ) -> List[str]:
        """Decode string column *name*; see ``decode_errors`` in ``table.read``."""
        value = self._raw_data.get(name)
        if not isinstance(value, torch.Tensor):
            raise KeyError(f"Column '{name}' is not a tensor string column")
        if value.dtype != torch.uint8:
            raise TypeError(f"Column '{name}' is not uint8 encoded")
        if value.dim() != 2:
            raise ValueError(f"Column '{name}' must be 2D (rows, width)")

        # Numpy-free decode via shared helper.
        from .._string_decode import DecodeSpec, decode_byte_tensor
        from .._table._cell_shape import widths_of_texts

        return decode_byte_tensor(
            value,
            encoding=DecodeSpec(encoding, decode_errors),
            strip=strip,
            column=name,
            each=widths_of_texts(self.header).get(name),
        )

    # ⚡ Bolt: Cache row count extraction to prevent scanning all column tensors
    # and re-evaluating shapes on every length check.
    @property
    def name(self) -> str:
        """``EXTNAME``, or ``""`` without one."""
        return str(self.header.get("EXTNAME", ""))

    @property
    def num_rows(self) -> int:
        # Cached through _cached so it is keyed on the header exactly like every
        # other header-derived accessor on this class. As a
        # functools.cached_property it was frozen for the object's lifetime, and
        # a columnless table reads its row count from the header's NAXIS2 -- so
        # a later header edit (setkey-style) left num_rows/len()/repr() on the
        # pre-edit value while head() disagreed with all three.
        return cast(
            int,
            self._cached("_num_rows_cache", self._compute_num_rows),
        )

    def _compute_num_rows(self) -> int:
        if hasattr(self, "_raw_data") and self._raw_data:
            for value in self._raw_data.values():
                if isinstance(value, torch.Tensor):
                    return value.shape[0] if value.dim() > 0 else 1
                if isinstance(value, np.ndarray):
                    return int(value.shape[0]) if value.ndim > 0 else 1
                if isinstance(value, (list, tuple)):
                    return len(value)
            return 0
        if self.header:
            return naxis2_row_count(self.header, None)
        return 0

    @property
    def data(self) -> TableDataAccessor:
        return TableDataAccessor(self)

    @property
    def columns(self) -> List[str]:
        return [str(k) for k in self._raw_data.keys()]

    @property
    def col_names(self) -> List[str]:
        return self.columns

    @property
    def feat_types(self) -> Dict[str, str]:
        types = {}
        for name, value in self._raw_data.items():
            if isinstance(value, torch.Tensor):
                if value.dtype.is_floating_point or value.dtype.is_complex:
                    types[str(name)] = "numerical"
                else:
                    types[str(name)] = "categorical"
            else:
                types[str(name)] = "categorical"
        return types

    def select(self, cols: str | List[str]) -> "TableHDU":
        wanted = {cols} if isinstance(cols, str) else {str(c) for c in cols}
        missing = sorted(name for name in wanted if name not in self._raw_data)
        if missing:
            raise self._unknown(missing)
        selected_dict = {k: v for k, v in self._raw_data.items() if str(k) in wanted}
        return TableHDU(
            selected_dict,
            header=self._derived_header(),
            source_path=self._source_path,
            source_hdu=self._source_hdu,
        )

    def filter(self, condition: str) -> "TableHDU":
        if not isinstance(condition, str) or not condition.strip():
            raise ValueError("condition must be a non-empty string")

        data_map = self._raw_data
        if not data_map:
            # A zero-column table still has a row count (its header's NAXIS2,
            # see num_rows) and a where condition can only name a column, so
            # say so rather than silently returning every row -- which is what
            # a typo'd column name on a columnless table used to do.
            raise ValueError(
                "cannot filter a table with no columns: a where condition must "
                "name a column and this table has none"
            )

        num_rows = self.num_rows
        if num_rows <= 0:
            return self

        from .._table.rows import matching_rows, take_rows

        # The columns that have a value for each row. The others stay as they are.
        rows_of = {
            name: value
            for name, value in data_map.items()
            if _row_aligned_count(value) == num_rows
        }
        try:
            rows = matching_rows(rows_of, condition, self.header)
        except UnknownColumnError as exc:
            missing = list(exc.columns)
            if any(name in data_map for name in missing):
                raise ValueError(
                    "No row-aligned columns available for filtering"
                ) from exc
            raise UnknownColumnError.for_names(
                missing,
                self.columns,
                path=self._source_path,
                hdu=self._source_hdu,
                prefix=f"where={condition!r}: ",
            ) from exc
        filtered = {**data_map, **take_rows(rows_of, rows)}

        return TableHDU(
            filtered,
            header=self._derived_header(len(rows)),
            source_path=self._source_path,
            source_hdu=self._source_hdu,
        )

    def head(self, n: int) -> "TableHDU":
        """Return the first ``n`` rows as a new in-memory TableHDU.

        ``n`` must be >= 0; successive calls narrow monotonically because the
        data is already truncated.
        """
        if n < 0:
            raise ValueError("head(n) requires n >= 0")
        current_rows = self.num_rows
        keep = max(0, min(current_rows, n))

        if self._raw_data:
            new_dict: Dict[str, Any] = {}
            for k, v in self._raw_data.items():
                if _row_aligned_count(v) is not None:
                    new_dict[k] = v[:keep]
                else:
                    new_dict[k] = v
            return TableHDU(new_dict, header=self._derived_header(keep))
        # A zero-column table has no column data to slice, but its row count
        # still comes from the header's NAXIS2 (see num_rows), so the only way
        # to honour head() is to narrow the derived header. Returning self
        # handed back a `current_rows`-row table from head(keep) -- on a
        # 6-row zero-column BINTABLE, head(2) reported 6 rows.
        if keep >= current_rows:
            return self
        derived = self._derived_header()
        derived["NAXIS2"] = keep
        return TableHDU({}, header=derived)

    @staticmethod
    def _value_num_rows(value: Any) -> int:
        if isinstance(value, torch.Tensor):
            return int(value.shape[0]) if value.dim() > 0 else 1
        if isinstance(value, np.ndarray):
            return int(value.shape[0]) if value.ndim > 0 else 1
        if isinstance(value, (list, tuple)):
            return len(value)
        raise TypeError(f"Unsupported column type: {type(value)}")

    @staticmethod
    def _append_column_values(name: str, old_value: Any, new_value: Any) -> Any:
        if isinstance(old_value, torch.Tensor):
            kind = str(old_value.dtype).removeprefix("torch.")
            if isinstance(new_value, torch.Tensor):
                if new_value.dtype == torch.bfloat16 != old_value.dtype:
                    new_value = new_value.float()  # NumPy does not know the type
            elif old_value.dtype == torch.uint8 and old_value.dim() == 2:
                new_value = _characters(name, new_value, old_value.shape[1])
            if not isinstance(new_value, torch.Tensor) or (
                new_value.dtype != old_value.dtype
            ):
                if isinstance(new_value, torch.Tensor):
                    new_value = tensor_array(new_value.detach().cpu())
                if kind == "bfloat16":
                    kind = "float32"
                new_value = array_tensor(_that_fit(name, new_value, kind))
            if old_value.device.type != new_value.device.type:
                new_value = new_value.to(old_value.device)

            if old_value.dim() == 0:
                old_value = old_value.reshape(1)
            if new_value.dim() == 0:
                new_value = new_value.reshape(1)
            if old_value.dim() == 2 and new_value.dim() == 1:
                new_value = new_value.unsqueeze(1)
            if (
                old_value.dim() == 1
                and new_value.dim() == 2
                and new_value.shape[1] == 1
            ):
                new_value = new_value.squeeze(1)
            if old_value.dim() != new_value.dim():
                raise ValueError(
                    f"Column '{name}' rank mismatch: {old_value.dim()} vs {new_value.dim()}"
                )
            if old_value.dim() > 1 and tuple(old_value.shape[1:]) != tuple(
                new_value.shape[1:]
            ):
                raise ValueError(
                    f"Column '{name}' shape mismatch: {tuple(old_value.shape[1:])} vs {tuple(new_value.shape[1:])}"
                )
            return torch.cat([old_value, new_value.to(dtype=old_value.dtype)], dim=0)

        if isinstance(old_value, np.ndarray):
            if isinstance(new_value, torch.Tensor):
                new_value = tensor_array(new_value.detach().cpu())
            if old_value.dtype.kind in "biufc":
                new_arr = _that_fit(name, new_value, old_value.dtype.name)
            elif old_value.dtype.kind in "SU":
                # As wide as the longest of all.
                new_arr = np.asarray(new_value, dtype=old_value.dtype.kind)
            else:
                new_arr = np.asarray(new_value, dtype=old_value.dtype)
            old_arr = old_value
            if old_arr.ndim == 0:
                old_arr = old_arr.reshape(1)
            if new_arr.ndim == 0:
                new_arr = new_arr.reshape(1)
            if old_arr.ndim == 2 and new_arr.ndim == 1:
                new_arr = np.expand_dims(new_arr, axis=1)
            if old_arr.ndim == 1 and new_arr.ndim == 2 and new_arr.shape[1] == 1:
                new_arr = np.squeeze(new_arr, axis=1)
            if old_arr.ndim != new_arr.ndim:
                raise ValueError(
                    f"Column '{name}' rank mismatch: {old_arr.ndim} vs {new_arr.ndim}"
                )
            if old_arr.ndim > 1 and tuple(old_arr.shape[1:]) != tuple(
                new_arr.shape[1:]
            ):
                raise ValueError(
                    f"Column '{name}' shape mismatch: {tuple(old_arr.shape[1:])} vs {tuple(new_arr.shape[1:])}"
                )
            return np.concatenate([old_arr, new_arr], axis=0)

        if isinstance(old_value, list):
            if not isinstance(new_value, (list, tuple)):
                raise ValueError(
                    f"Column '{name}' expects a list/tuple for append; got {type(new_value)}"
                )
            return list(old_value) + list(new_value)

        raise TypeError(
            f"Unsupported column type for append in '{name}': {type(old_value)}"
        )

    def add_column(self, name: str, values: Any, overwrite: bool = False) -> "TableHDU":
        if not isinstance(name, str) or not name:
            raise ValueError("name must be a non-empty string")

        raw = dict(self._raw_data) if hasattr(self, "_raw_data") else {}
        if name in raw and not overwrite:
            raise ColumnExistsError.for_names(
                [name],
                path=self._source_path,
                hdu=self._source_hdu,
                hint="choose a new name, or pass overwrite=True to replace it",
            )

        nrows = self.num_rows
        new_rows = self._value_num_rows(values)
        if nrows > 0 and new_rows != nrows:
            raise ValueError(f"Column '{name}' has {new_rows} rows, expected {nrows}")
        raw[name] = values
        return TableHDU(
            raw,
            header=self._derived_header(),
            source_path=self._source_path,
            source_hdu=self._source_hdu,
        )

    def drop_columns(self, columns: List[str]) -> "TableHDU":
        if not columns:
            return self
        to_drop = {str(c) for c in columns}
        raw = dict(self._raw_data) if hasattr(self, "_raw_data") else {}
        missing = [name for name in to_drop if name not in raw]
        if missing:
            raise self._unknown(sorted(missing))
        kept = {k: v for k, v in raw.items() if k not in to_drop}
        return TableHDU(
            kept,
            header=self._derived_header(),
            source_path=self._source_path,
            source_hdu=self._source_hdu,
        )

    def rename_column(self, old_name: str, new_name: str) -> "TableHDU":
        if not isinstance(old_name, str) or not old_name:
            raise ValueError("old_name must be a non-empty string")
        if not isinstance(new_name, str) or not new_name:
            raise ValueError("new_name must be a non-empty string")
        if old_name == new_name:
            return self

        raw = dict(self._raw_data) if hasattr(self, "_raw_data") else {}
        if old_name not in raw:
            raise self._unknown([old_name])
        if new_name in raw:
            raise ColumnExistsError.for_names(
                [new_name],
                path=self._source_path,
                hdu=self._source_hdu,
                hint="choose a new name, or drop the existing column first",
            )

        renamed: Dict[str, Any] = {}
        for key, value in raw.items():
            renamed[new_name if key == old_name else key] = value
        header = self._derived_header()
        from .._io_engine._write_helpers import _header_column_positions

        # Keep the header's column naming in step with the data, so the
        # column's own cards (TUNITn, TDISPn, ...) still follow it on write.
        # The TTYPEn renamed is the one the writers give the column: past
        # TFIELDS too, and matched without case or outer blanks. Only the
        # TTYPEn of columns 1 to TFIELDS that spelled the name exactly was,
        # and the renamed column lost its cards.
        found = _header_column_positions(header, [str(name) for name in raw])
        if found is not None:
            positions, ttypes, _ = found
            place = list(raw).index(old_name) + 1
            for index, target in positions.items():
                if target == place and index in ttypes:
                    header[f"TTYPE{index}"] = new_name
        return TableHDU(
            renamed,
            header=header,
            source_path=self._source_path,
            source_hdu=self._source_hdu,
        )

    def append_rows(self, rows: Dict[str, Any]) -> "TableHDU":
        if not isinstance(rows, dict) or not rows:
            raise ValueError("rows must be a non-empty dictionary")

        raw = dict(self._raw_data) if hasattr(self, "_raw_data") else {}
        if not raw:
            return TableHDU(
                dict(rows),
                header=self._derived_header(),
                source_path=self._source_path,
                source_hdu=self._source_hdu,
            )

        current_cols = set(raw.keys())
        incoming_cols = set(rows.keys())
        if incoming_cols != current_cols:
            missing = sorted(current_cols - incoming_cols)
            extra = sorted(incoming_cols - current_cols)
            message = (
                "append_rows requires exactly matching columns; "
                f"missing={missing}, extra={extra}"
            )
            if extra:
                raise UnknownColumnError(message)
            raise ValueError(message)

        appended: Dict[str, Any] = {}
        append_rows_count: Optional[int] = None
        for name in raw.keys():
            new_count = self._value_num_rows(rows[name])
            if append_rows_count is None:
                append_rows_count = new_count
            elif new_count != append_rows_count:
                raise ValueError(
                    f"All appended columns must have same row count; column '{name}' has {new_count}, expected {append_rows_count}"
                )
            appended[name] = self._append_column_values(name, raw[name], rows[name])

        return TableHDU(
            appended,
            header=self._derived_header(),
            source_path=self._source_path,
            source_hdu=self._source_hdu,
        )

    def __getitem__(self, col_name: str) -> Any:
        if col_name in self._raw_data:
            value = self._raw_data[col_name]
            if (
                isinstance(value, torch.Tensor)
                and value.dim() == 2
                and value.shape[1] == 1
                and value.dtype != torch.uint8
            ):
                # Same scalar-column normalization as every reader boundary
                # (see _squeeze_scalar_columns).
                return value.reshape(-1)
            return value
        raise self._unknown([col_name])

    def _unknown(self, names: List[str]) -> UnknownColumnError:
        """The standard unknown-column error for this table (file and HDU if known)."""
        return UnknownColumnError.for_names(
            names, self.columns, path=self._source_path, hdu=self._source_hdu
        )

    def materialize(self) -> "TableHDU":
        return self

    def to_tensor_dict(self) -> Dict[str, Any]:
        squeezed = _squeeze_scalar_columns(dict(self._raw_data))
        return {str(k): v for k, v in squeezed.items() if isinstance(v, torch.Tensor)}

    def iter_rows(self, batch_size: int = 1000) -> Iterator[dict[str, Any]]:
        # range(0, n, -1) is empty, so a non-positive batch size silently
        # yielded *no rows at all*; the lazy sibling TableHDURef.iter_rows
        # refuses the same argument with this message (stream_table's guard).
        if batch_size < 1:
            raise ValueError("batch_size must be > 0")

        if not self._raw_data:
            return
        rows = self.num_rows
        columns = {
            str(name): column
            for name, column in _squeeze_scalar_columns(self._raw_data).items()
        }
        # PyTorch cuts a tensor into many batches at once in half the time. These share
        # the memory of the column like any slice, only the history that is there for
        # gradients does not know that. So it is for tensors without one.
        tensors = {
            name: column
            for name, column in columns.items()
            if isinstance(column, torch.Tensor)
            and not column.requires_grad
            and column.dim()
        }
        # Anything else that has rows. What has none comes whole with every batch.
        others = {
            name: column
            for name, column in columns.items()
            if name not in tensors and _row_aligned_count(column) is not None
        }
        # If there are very many batches, this makes some of them at a time.
        step = batch_size * 64
        for first in range(0, rows, step):
            if step < rows:
                cut = [
                    column[first : first + step].unsafe_split(batch_size)
                    for column in tensors.values()
                ]
            elif batch_size < rows:
                cut = [column.unsafe_split(batch_size) for column in tensors.values()]
            else:
                cut = [(column.detach(),) for column in tensors.values()]
            for i, start in enumerate(
                range(first, min(first + step, rows), batch_size)
            ):
                batch = dict(columns)
                batch.update(zip(tensors, [pieces[i] for pieces in cut]))
                for name, column in others.items():
                    batch[name] = column[start : start + batch_size]
                yield batch

    @classmethod
    def from_fits(cls, file_path: str, hdu_index: int = 1) -> "TableHDU":
        from torchfits._io_engine.paths import coerce_fits_path

        file_path = coerce_fits_path(file_path)
        if not file_path or not isinstance(file_path, str):
            raise ValueError("file_path must be a non-empty string")

        if not isinstance(hdu_index, int):
            raise ValueError("hdu_index must be a non-negative integer")

        import os

        from torchfits._io_engine._hdu_lookup import raise_hdu_index_error
        from torchfits._io_engine.paths import guard_fits_path, is_remote_read_url

        guard_fits_path(file_path)
        if not is_remote_read_url(file_path) and not os.path.exists(file_path):
            raise FITSFileNotFoundError(f"FITS file not found: {file_path}")
        if hdu_index < 0:
            raise_hdu_index_error(file_path, hdu_index)

        try:
            from torchfits import table

            tensor_dict, header = table.read_torch(
                file_path, hdu=hdu_index, return_header=True
            )

            return cls(
                tensor_dict,
                header=header,
                source_path=file_path,
                source_hdu=hdu_index,
            )
        except (FITSPermissionError, TruncatedFITSError):
            raise
        except (IOError, RuntimeError) as e:
            from ..logging import logger

            logger.error(
                f"Failed to read table from {file_path}[{hdu_index}]: {str(e)}"
            )
            raise RuntimeError(
                f"Failed to read table from {file_path}[{hdu_index}]: {e}"
            ) from e
        except Exception as e:
            from ..logging import logger

            logger.critical(
                f"Unexpected error reading {file_path}[{hdu_index}]: {str(e)}"
            )
            raise

    def to_fits(self, file_path: str, overwrite: bool = False) -> None:
        from .._table._cell_shape import widths_of_texts
        from .._table.write import write as write_table

        payload = (
            dict(self._raw_data)
            if hasattr(self, "_raw_data")
            else self.to_tensor_dict()
        )
        # The writer takes the bytes of cells with several texts, which the header lays
        # out.
        for name in set(self.string_columns) - set(widths_of_texts(self.header)):
            value = payload.get(name)
            if (
                isinstance(value, torch.Tensor)
                and value.dtype == torch.uint8
                and value.dim() == 2
            ):
                from .._string_decode import decode_byte_tensor

                payload[name] = decode_byte_tensor(
                    value, encoding="ascii", strip=True, column=name
                )

        from .card import written_cards

        header = self.header
        header = header if isinstance(header, Header) else Header(header or None)
        # A keyword in two spellings becomes the one card the writers leave:
        # the column cards are renumbered under their written names, and of
        # two cards so named ("TUNIT1" then "tunit1") the replay kept the
        # earlier one, where the writer keeps the later spelling's value.
        header = Header._from_cards(written_cards(header.cards))
        # drop_columns/select/add_column keep the source header: the table
        # writer gives its column cards (TUNITn, TNULLn, TDISPn, ...) to the
        # written columns of their names and drops those of columns no
        # longer present (_aligned_table_header), as every table writer does.
        # The table writer: torchfits.write reads a dict with a "data" key
        # as the image form {"data", "header"}, so a column of that name
        # became a primary image (or, next to other columns, an error).
        write_table(file_path, payload, header=header, overwrite=overwrite)

    def __repr__(self) -> str:
        name = self.header.get("EXTNAME", "TABLE")
        return (
            f"TableHDU(name='{name}', rows={self.num_rows}, cols={len(self.columns)})"
        )

    def _repr_html_(self) -> str:
        return render_html_table(
            "TableHDU",
            ["Name", "Rows", "Columns"],
            [[self.header.get("EXTNAME", "TABLE"), self.num_rows, len(self.columns)]],
        )
