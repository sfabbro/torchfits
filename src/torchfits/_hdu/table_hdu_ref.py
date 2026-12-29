"""Lazy file-backed table handle: metadata-only view with out-of-core streaming."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from itertools import chain, islice
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Union, cast

from .._errors import UnknownColumnError
from ._repr import render_html_table
from .header import Header, naxis2_row_count
from .open_file import OpenFile, read_of

if TYPE_CHECKING:
    from torch import Tensor

    from .card import Card
    from .table_hdu import TableHDU


class _TableHDURefDataWrapper:
    def __init__(self, parent: "TableHDURef"):
        self._parent = parent

    def __getitem__(self, key: str) -> Any:
        return self._parent[key]

    def __contains__(self, key: str) -> bool:
        return key in self._parent.columns

    def keys(self) -> list[str]:
        return self._parent.columns


_FORWARDED_KWARGS = ("hdu", "columns", "row_slice")


def _reject_forwarded_kwargs(method: str, kwargs: Dict[str, Any]) -> None:
    for name in _FORWARDED_KWARGS:
        if name in kwargs:
            raise TypeError(
                f"{method}() got a duplicate argument {name!r}: {name} is "
                f"forwarded from this TableHDURef's projection; use select()/"
                f"head() to change the projection instead"
            )


class TableHDURef:
    def __init__(
        self,
        *,
        header: Optional[Header] = None,
        source_path: Optional[str] = None,
        source_hdu: Optional[int] = None,
        columns: str | Sequence[str] | None = None,
        row_slice: Optional[slice | tuple[int, int]] = None,
    ):
        # A ref built from its source alone reads the header on first use, so
        # len()/columns describe the same table read() returns.
        self._header: Optional[Header] = header
        self._source_path = source_path
        self._first_hdu = source_hdu
        # ``columns=[]`` is a request for *no* columns, not for every column:
        # the read path treats an empty projection as unset
        # (_read_schema._validate_projection_columns), so accepting one here
        # made select([]) silently return the unprojected table while
        # ``columns`` reported all of them.
        if isinstance(columns, str):
            columns = (columns,)
        selected = tuple(columns) if columns is not None else None
        if selected is not None and not selected:
            raise ValueError(
                "columns must name at least one column; an empty list reads "
                "every column, so it cannot express the requested projection"
            )
        self._columns: Optional[tuple[str, ...]] = selected
        self._row_slice = row_slice
        # The file of the list that has this HDU.
        self._opened: OpenFile | None = None
        # The names of the columns, and the cards that say them.
        self._names: tuple[tuple[Card, ...] | None, list[str]] = (None, [])

    def __getstate__(self) -> dict[str, Any]:
        # Another process does not have that list.
        here: dict[str, Any] = {
            "_opened": None,
            "_first_hdu": self._source_hdu,
            "_names": (None, []),
        }
        return {**self.__dict__, **here}

    @property
    def _source_hdu(self) -> int | None:
        """The number that this HDU has in its file now."""
        file, first = self._opened, self._first_hdu
        return first if file is None or first is None else file.place(first)

    def _place_in(self) -> tuple[Any, int] | None:
        """The open file, and the number of this HDU when it was opened."""
        file, first = self._opened, self._first_hdu
        return None if file is None or first is None else (file, first)

    def _of_same_header(self, work: Callable[[str, int], Any]) -> Any:
        """What ``work(path, hdu)`` reads, as long as the file still has this header."""

        def read() -> Any:
            return work(*self._require_source())

        return read_of(self._opened, self._first_hdu or 0, read)

    def _narrowed(self, **projection: Any) -> TableHDURef:
        """This table with another projection."""
        ref = TableHDURef(
            header=self.header,
            source_path=self._source_path,
            source_hdu=self._first_hdu,
            **projection,
        )
        ref._opened = self._opened
        return ref

    @property
    def header(self) -> Header:
        if self._header is None:
            if self._source_path and self._source_hdu is not None:
                from ..io import read_header

                self._header = read_header(self._source_path, int(self._source_hdu))
            else:
                self._header = Header()
        return self._header

    @header.setter
    def header(self, value: Header) -> None:
        self._header = value

    def _require_source(self) -> tuple[str, int]:
        if not self._source_path or self._source_hdu is None:
            raise RuntimeError("This TableHDURef is not associated with a FITS file")
        return self._source_path, int(self._source_hdu)

    @property
    def name(self) -> str:
        """``EXTNAME``, or ``""`` without one."""
        return str(self.header.get("EXTNAME", ""))

    @property
    def num_rows(self) -> int:
        # A header that cannot be read (file gone, HDU missing, I/O error)
        # propagates: a 0-row answer would hide it. Only a missing NAXIS2
        # means zero rows; a malformed one is a corrupt header.
        total = naxis2_row_count(self.header, self._source_path)
        if self._row_slice is None:
            return max(0, total)
        # One definition of the row window, shared with read()/iter_rows()
        # (r5c-15 dedupe). This property used to re-derive it with weaker rules:
        # a negative start became 0, a negative stop became 0 rows, step was
        # ignored and a non-2-tuple raised a raw unpacking error -- so len(ref)
        # reported 10 rows for a window read() refused, 0 for another, and 3 for
        # slice(0, 3, 2) which read() also refuses. The lazy import keeps the
        # un-windowed metadata path (which never needed _table.utils) free of
        # it; it costs ~15 ms on first use.
        from .._table.utils import _normalize_row_slice

        start_row, count = _normalize_row_slice(self._row_slice)
        start = max(0, start_row - 1)
        if total <= 0 or start >= total:
            return 0
        if count == -1:
            return total - start
        return max(0, min(int(count), total - start))

    def __len__(self) -> int:
        return self.num_rows

    @property
    def columns(self) -> list[str]:
        if self._columns is not None:
            return list(self._columns)
        return self._file_columns()

    def _file_columns(self) -> list[str]:
        """Every column of the HDU in file order, ignoring the projection."""
        header = self.header
        # A tuple of cards never changes. The header gets others when somebody changes it.
        cards = getattr(header, "_cards", None)
        is_fixed = type(cards) is tuple
        if is_fixed and cards is self._names[0]:
            return list(self._names[1])
        from ..fits_schema import table_column_names

        names = table_column_names(header)
        if is_fixed:
            self._names = (cards, list(names))
        return names

    @property
    def string_columns(self) -> List[str]:
        from ..fits_schema import string_column_names

        selected = set(self._columns) if self._columns is not None else None
        return string_column_names(self.header, selected=selected)

    @property
    def schema(self) -> Dict[str, Any]:
        from ..fits_schema import build_table_schema_dict

        return build_table_schema_dict(
            self.header,
            selected_columns=(
                list(self._columns) if self._columns is not None else None
            ),
        )

    def select(self, cols: str | List[str]) -> "TableHDURef":
        cols = [cols] if isinstance(cols, str) else cols
        if not isinstance(cols, list) or not all(isinstance(c, str) for c in cols):
            raise TypeError("cols must be a list[str]")
        if not cols:
            # Refused by __init__ (an empty projection reads every column);
            # said here so the error names the call that made it.
            raise ValueError(
                "select() requires at least one column; an empty list reads "
                "every column, so it cannot express the requested projection"
            )
        return self._narrowed(columns=cols, row_slice=self._row_slice)

    def head(self, n: int) -> "TableHDURef":
        current_rows = self.num_rows
        keep = current_rows + n if n < 0 else min(current_rows, n)
        keep = max(0, keep)

        existing = self._row_slice
        if existing is None:
            new_slice: slice | tuple[int, int] = slice(0, keep)
        elif isinstance(existing, tuple):
            start = int(existing[0])
            new_slice = (start, start + keep)
        else:
            start = 0 if existing.start is None else int(existing.start)
            new_slice = slice(start, start + keep)

        columns = list(self._columns) if self._columns is not None else None
        return self._narrowed(columns=columns, row_slice=new_slice)

    def filter(self, condition: str) -> "TableHDU":
        return self.materialize().filter(condition)

    def _is_ascii_table(self) -> bool:
        try:
            return str(self.header.get("XTENSION", "")).strip().upper() == "TABLE"
        except (AttributeError, TypeError):
            # A header object without a usable .get(); a header that cannot
            # be read raises here as it would from the read itself.
            return False

    def read(
        self,
        *,
        columns: str | Sequence[str] | None = None,
        row_slice: Optional[slice | tuple[int, int]] = None,
        mmap: bool = True,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        import torchfits

        if columns is None:
            columns = list(self._columns) if self._columns is not None else None
        if row_slice is None:
            row_slice = self._row_slice
        # Shared row-window normalization (r5c-15 dedupe); lazy import —
        # _table.utils pulls in the table I/O package at module import time.
        from .._table.utils import _normalize_row_slice

        start_row, num_rows = _normalize_row_slice(row_slice)
        effective_mmap = bool(mmap)
        if effective_mmap and self._is_ascii_table():
            effective_mmap = False
        read = partial(
            torchfits.read,
            columns=columns,
            start_row=start_row,
            num_rows=num_rows,
            mmap=effective_mmap,
            device=device,
            cache_capacity=0,
        )
        return cast("Dict[str, Any]", self._of_same_header(read))

    def materialize(self, *, mmap: bool = True, device: str = "cpu") -> "TableHDU":
        from .table_hdu import TableHDU

        data = self.read(mmap=mmap, device=device)
        return TableHDU(
            data,
            # A copy: editing the materialized table's header (NAXIS2 = 0)
            # changed this ref's num_rows too.
            header=Header(self.header),
            source_path=self._source_path,
            source_hdu=self._source_hdu,
        )

    def iter_rows(
        self, batch_size: int = 65536, *, mmap: bool = True
    ) -> Iterator[dict[str, Any]]:
        if batch_size < 1:
            raise ValueError("batch_size must be > 0")
        from .._table.read import tensor_reader
        from .._table.rows import Scan, window_in

        columns = list(self._columns) if self._columns is not None else None

        def begin(
            path: str, hdu: int
        ) -> tuple[list[dict[str, Any]], Iterator[dict[str, Any]]]:
            scan = Scan(path, hdu, tensor_reader(columns))
            rows = scan.parts(window_in(self._row_slice), batch_size)
            return list(islice(rows, 1)), rows

        first, others = self._of_same_header(begin)
        yield from chain(first, others)

    def __getitem__(self, col_name: str) -> Any:
        known = self._file_columns()
        if known and col_name not in known:
            raise UnknownColumnError.for_names(
                [col_name], known, path=self._source_path, hdu=self._source_hdu
            )
        data = self.read(columns=[col_name])
        if col_name not in data:
            raise UnknownColumnError.for_names(
                [col_name], known or None, path=self._source_path, hdu=self._source_hdu
            )
        return data[col_name]

    def get_string_column(
        self,
        name: str,
        encoding: str = "ascii",
        strip: bool = True,
        *,
        decode_errors: str = "strict",
    ) -> List[str]:
        """Decode string column *name*; see ``decode_errors`` in ``table.read``."""
        import torch

        value = self[name]
        if not isinstance(value, torch.Tensor):
            raise KeyError(f"Column '{name}' is not a tensor string column")
        if value.dtype != torch.uint8 or value.dim() != 2:
            raise TypeError(
                f"Column '{name}' is not a uint8 (rows,width) encoded string column"
            )
        from .._string_decode import DecodeSpec, decode_byte_tensor
        from .._table._cell_shape import widths_of_texts

        return decode_byte_tensor(
            value,
            encoding=DecodeSpec(encoding, decode_errors),
            strip=strip,
            column=name,
            each=widths_of_texts(self.header).get(name),
        )

    def get_vla_column(self, name: str) -> List[Tensor]:
        value = self[name]
        if isinstance(value, list):
            return value
        raise KeyError(f"Column '{name}' is not a VLA list")

    def get_vla_lengths(self, name: str) -> List[int]:
        import torch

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
                # schema/data disagreement skips the column; IO errors from
                # the column read must propagate (r6b).
                continue
        return out

    @property
    def data(self) -> _TableHDURefDataWrapper:
        return _TableHDURefDataWrapper(self)

    def to_arrow(self, **kwargs: Any) -> Any:
        """Return this projection as a pyarrow Table via ``torchfits.table.read``.

        ``hdu``, ``columns``, and ``row_slice`` are forwarded from this
        TableHDURef and MUST NOT be passed here — a duplicate raises
        ``TypeError`` naming it. Narrow the projection with :meth:`select` or
        :meth:`head`; every other keyword is forwarded verbatim.
        """
        _reject_forwarded_kwargs("to_arrow", kwargs)
        import torchfits

        read = partial(
            torchfits.table.read,
            columns=list(self._columns) if self._columns is not None else None,
            row_slice=self._row_slice,
            **kwargs,
        )
        return self._of_same_header(read)

    def scan_arrow(self, **kwargs: Any) -> Any:
        """Yield this projection as Arrow batches via ``torchfits.table.scan``.

        ``hdu``, ``columns``, and ``row_slice`` are forwarded from this
        TableHDURef and MUST NOT be passed here — a duplicate raises
        ``TypeError`` naming it. Narrow the projection with :meth:`select` or
        :meth:`head`; every other keyword is forwarded verbatim.
        """
        _reject_forwarded_kwargs("scan_arrow", kwargs)
        import torchfits

        scan = partial(
            torchfits.table.scan,
            columns=list(self._columns) if self._columns is not None else None,
            row_slice=self._row_slice,
            **kwargs,
        )
        return self._of_same_header(scan)

    def reader_arrow(self, **kwargs: Any) -> Any:
        """Return this projection as a batch reader via ``torchfits.table.reader``.

        ``hdu``, ``columns``, and ``row_slice`` are forwarded from this
        TableHDURef and MUST NOT be passed here — a duplicate raises
        ``TypeError`` naming it. Narrow the projection with :meth:`select` or
        :meth:`head`; every other keyword is forwarded verbatim.
        """
        _reject_forwarded_kwargs("reader_arrow", kwargs)
        import torchfits

        reader = partial(
            torchfits.table.reader,
            columns=list(self._columns) if self._columns is not None else None,
            row_slice=self._row_slice,
            **kwargs,
        )
        return self._of_same_header(reader)

    def _refresh_file_view(self, columns: Optional[List[str]] = None) -> "TableHDURef":
        import torchfits
        from .._io_engine.caches import invalidate_path_caches
        from .._io_engine.paths import guard_fits_path

        path, hdu = self._require_source()
        guard_fits_path(path)
        invalidate_path_caches(path)
        header = torchfits.read_header(path, hdu)
        return TableHDURef(
            header=header, source_path=path, source_hdu=hdu, columns=columns
        )

    def append_rows_file(self, rows: Dict[str, Any]) -> "TableHDURef":
        import torchfits

        path, hdu = self._require_source()
        torchfits.table.append_rows(path, rows, hdu=hdu)
        return self._refresh_file_view()

    def insert_column_file(
        self,
        name: str,
        values: Any,
        *,
        index: Optional[int] = None,
        format: Optional[str] = None,
        unit: Optional[str] = None,
        dim: Optional[str] = None,
        tnull: Optional[Any] = None,
        tscal: Optional[float] = None,
        tzero: Optional[float] = None,
    ) -> "TableHDURef":
        import torchfits

        path, hdu = self._require_source()
        view = self.columns
        if index is not None and (
            not isinstance(index, int) or index < 0 or index > len(view)
        ):
            raise ValueError(f"index must be in [0, {len(view)}]")
        # ``index`` is a position in this view; the file may hold more
        # columns than a select()ed view, so resolve it to a file position.
        file_columns = self._file_columns()
        if index is None:
            file_index = len(file_columns)
        elif index < len(view):
            file_index = file_columns.index(view[index])
        else:
            file_index = file_columns.index(view[-1]) + 1 if view else 0

        torchfits.table.insert_column(
            path,
            name,
            values,
            hdu=hdu,
            index=file_index,
            format=format,
            unit=unit,
            dim=dim,
            tnull=tnull,
            tscal=tscal,
            tzero=tzero,
        )
        new_view = list(view)
        new_view.insert(len(view) if index is None else index, name)
        return self._refresh_file_view(new_view if self._columns is not None else None)

    def replace_column_file(
        self,
        name: str,
        values: Any,
        *,
        format: Optional[str] = None,
        unit: Optional[str] = None,
        dim: Optional[str] = None,
        tnull: Optional[Any] = None,
        tscal: Optional[float] = None,
        tzero: Optional[float] = None,
    ) -> "TableHDURef":
        import torchfits

        path, hdu = self._require_source()
        torchfits.table.replace_column(
            path,
            name,
            values,
            hdu=hdu,
            format=format,
            unit=unit,
            dim=dim,
            tnull=tnull,
            tscal=tscal,
            tzero=tzero,
        )
        return self._refresh_file_view(
            list(self._columns) if self._columns is not None else None
        )

    def insert_rows_file(self, rows: Dict[str, Any], *, row: int) -> "TableHDURef":
        import torchfits

        path, hdu = self._require_source()
        torchfits.table.insert_rows(path, rows, row=row, hdu=hdu)
        return self._refresh_file_view()

    def delete_rows_file(
        self, row_slice: Union[int, slice, tuple[int, int]]
    ) -> "TableHDURef":
        import torchfits

        path, hdu = self._require_source()
        torchfits.table.delete_rows(path, row_slice, hdu=hdu)
        return self._refresh_file_view()

    def update_rows_file(
        self,
        rows: Dict[str, Any],
        row_slice: Union[slice, tuple[int, int]],
        *,
        mmap: Union[bool, str] = "auto",
    ) -> "TableHDURef":
        import torchfits

        path, hdu = self._require_source()
        torchfits.table.update_rows(path, rows, row_slice=row_slice, hdu=hdu, mmap=mmap)
        return self._refresh_file_view()

    def rename_columns_file(self, mapping: Dict[str, str]) -> "TableHDURef":
        import torchfits

        path, hdu = self._require_source()
        torchfits.table.rename_columns(path, mapping, hdu=hdu)
        return self._refresh_file_view()

    def drop_columns_file(self, columns: List[str]) -> "TableHDURef":
        import torchfits

        path, hdu = self._require_source()
        torchfits.table.drop_columns(path, columns, hdu=hdu)
        return self._refresh_file_view()

    def __repr__(self) -> str:
        name = self.header.get("EXTNAME", "TABLE")
        return f"TableHDURef(name='{name}', rows={self.num_rows}, cols={len(self.columns)})"

    def _repr_html_(self) -> str:
        return render_html_table(
            "TableHDURef",
            ["Name", "Rows", "Columns"],
            [[self.header.get("EXTNAME", "TABLE"), self.num_rows, len(self.columns)]],
        )
