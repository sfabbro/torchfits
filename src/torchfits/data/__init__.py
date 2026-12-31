"""ML-native FITS datasets and DataLoader integration.

Provides :class:`torch.utils.data.Dataset` and
:class:`~torch.utils.data.IterableDataset` implementations that wrap
``read_tensor`` / ``table.read``, plus ``fits_collate_fn`` and ``make_loader``.

Basic usage::

    from torchfits.data import FitsImageDataset, make_loader

    ds = FitsImageDataset("observations/*.fits", label_key="CLASS")
    loader = make_loader(ds, batch_size=32, num_workers=4)
    for images, labels in loader:
        ...

See [API Reference — Data Module](api.md#data-module).
"""

from __future__ import annotations

import functools
import itertools
import logging
import os
import platform
import random
from collections.abc import MutableSequence
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence, TypeVar

import torch
from torchfits import _native
from torch.utils.data import DataLoader, Dataset, IterableDataset

from .._errors import FileChangedError, HDUNotFoundError, HDUTypeError
from .._io_engine.device import move_table_columns, to_device, validate_device
from .._io_engine.one_version import (
    Changed,
    ScanWatch,
    Watch,
    is_same,
    require_open,
    until_same,
)
from .._io_engine.paths import cfitsio_base_path, coerce_fits_path
from .datasets import (
    Name,
    BandInfo,
    FitsCubeDataset,
    FitsCubeIterableDataset,
    FitsImageDataset,
    FitsImageIterableDataset,
    FitsSpectrumDataset,
    FitsSpectrumIterableDataset,
    FitsStagedCutoutIterableDataset,
    FitsTensorDataset,
    FitsTensorIterableDataset,
    _buffered_shuffle,
    _check_return_label,
    _decoded_entry,
    _label_tensor,
    _EpochStream,
    _Passes,
    discover_bands,
)
from .._sources.base import redact_uri
from .._table.read import _begin_scan, _parts_of, read_torch, tensor_reader
from .._table.utils import Columns, column_list
from .._table.rows import OpenTable, Scan, matching_rows, open_table, take_rows
from .._worker_threads import number_of_workers, ranks_here, share_cpus_in_worker
from .collate import ShapeBucketBatchSampler, ShuffledSampler, fits_collate_fn
from ._made import MadeBatch, asked_for_batch, asked_for_items
from ._packed import PackingCollate
from .multiband import Band, Ext, FitsMultiBandDataset
from .prefetch import DevicePrefetcher
from .remote import resolve_local_path

_log = logging.getLogger(__name__)
_T = TypeVar("_T")

# ---------------------------------------------------------------------------
# FitsTableDataset — row-indexable table catalog
# ---------------------------------------------------------------------------


class _LazyLocalPath:
    """``path``: the source's local copy, resolved -- fetched, for a remote
    source -- on first use. A table read its ``blocks`` cache entry serves
    never uses it, so a pruned download is not fetched again and an offline
    run needs only the entry. A copy that has left the cache since then is
    fetched again."""

    _source: str
    _path: str | None

    @property
    def path(self) -> str:
        path = self._path
        if path is None or (
            path != self._source and not os.path.exists(cfitsio_base_path(path))
        ):
            path = self._path = resolve_local_path(self._source)
        return path

    @path.setter
    def path(self, value: str) -> None:
        self._path = value

    def _read_local(self, read: Callable[[str], _T]) -> _T:
        """``read(path)``, which begins again with another copy if somebody removes this
        one before it is open."""
        if self.path == self._source:
            return read(self.path)
        from .._io_engine.remote_partial import read_fetched

        return read_fetched(lambda: (self.path, None), lambda path, _: read(path))

    def _open_local(self, hdu: Any) -> OpenTable:
        return self._read_local(lambda path: open_table(path, hdu))

    def _shown_path(self) -> str:
        return self._path if self._path is not None else redact_uri(self._source)


def _blocks_table_meta(entry: str | None, hdu: Any) -> tuple[int, int, Any] | None:
    """``(index, nrows, header)`` of table *hdu* from a blocks *entry* (see
    :func:`_decoded.blocks_table_meta`), or ``None`` -- ask the source's
    copy -- with no entry, an entry written before it kept the header, or
    one gone or damaged since it was resolved (a damaged one is dropped)."""
    if entry is None:
        return None
    from torchfits import _decoded
    from .._sources.base import IntegrityError

    try:
        return _decoded.blocks_table_meta(entry, hdu)
    except (IntegrityError, ValueError) as exc:  # truncated, bad index
        _decoded.drop_corrupt(Path(entry), exc)
    except OSError:  # gone since it was resolved
        pass
    return None


class FitsTableDataset(_LazyLocalPath, Dataset[Any]):
    """Map-style dataset for row-indexable FITS binary tables.

    Each ``__getitem__`` returns a ``(row_dict, label)`` tuple where *label*
    is a ``torch.long`` tensor (zero when no ``labels`` are provided). Pass
    ``return_label=False`` to get the row dict alone.
    Supports column projection and ``where=`` pushdown for filtered access.
    **Loads the full filtered table at ``__init__``** by default — small/medium
    catalogs only. ``lazy=True`` instead reads aligned blocks of
    ``block_rows`` rows on demand and keeps the last ``cache_blocks`` of them
    (per process, so per DataLoader worker): memory stays bounded for tables
    that do not fit in RAM, at the cost of slower uniformly random access.
    Use :class:`FitsTableIterableDataset` for streaming passes.

    Parameters
    ----------
    path : str
        Path to the FITS file.
    hdu : int
        Table HDU index (default 1).
    columns : list[str] or None
        Column names to read.  None reads all columns.
    where : str or None
        FITS WHERE expression for row filtering (e.g. ``"MAG < 20"``).
    labels : list[int] or None
        Per-row integer labels (default 0 when omitted).
    transform : callable or None
        Optional transform applied to the row dict.
    device : str
        Torch device for tensors.
    mmap : bool or str
        Has no effect any more.
    return_label : bool or None
        ``None`` (default) and ``True`` return ``(row_dict, label)``;
        ``False`` returns the row dict alone (and refuses ``labels``).
    lazy : bool
        Read rows on demand in cached blocks instead of loading the table at
        ``__init__`` (default False). With ``where=`` only the selected row
        numbers are kept in memory.
    block_rows : int
        Rows per cached block in lazy mode (default 256).
    cache_blocks : int
        Blocks kept per process in lazy mode, least recently used evicted
        first (default 64).
    row_slice : slice, (start, stop) or None
        Serve only these table rows: a 0-based ``slice(start, stop)`` or
        ``(start, stop)`` pair, as in :func:`torchfits.table.read`. The
        window is applied before ``where=``; ``len(ds)`` and ``labels``
        count the rows it keeps. From a table on a server, a small part comes
        without the rest of the file, unless ``lazy`` or ``cache_layout`` is set.
    cache_layout : "blocks", "fits" or None
        Read through a decoded cache entry derived on first use: ``"blocks"``
        maps the fixed-width columns and copies out the rows it serves (no
        decode or byte swap; the entry keeps the table's header, so it needs
        no copy of the source), ``"fits"`` reads an uncompressed FITS copy.
        Rows are identical; a read needing a column the entry does not hold
        reads the file.
    """

    def __init__(
        self,
        path: Name,
        hdu: int | str | tuple[str, int] = 1,
        columns: Columns | None = None,
        where: str | None = None,
        labels: list[int] | None = None,
        transform: Callable[..., Any] | None = None,
        device: str = "cpu",
        mmap: bool | str = "auto",
        *,
        return_label: bool | None = None,
        lazy: bool = False,
        block_rows: int = 256,
        cache_blocks: int = 64,
        row_slice: slice | tuple[int, int] | None = None,
        cache_layout: str | None = None,
    ) -> None:
        from .._decoded import check_layout

        self._return_label = _check_return_label(return_label, labels)
        columns = column_list(columns)
        self.cache_layout = check_layout(cache_layout)
        self._source = coerce_fits_path(path)
        rows: dict[str, Any] = dict(columns=columns, row_slice=row_slice, where=where)
        blocks = loaded = None
        if self.cache_layout is not None or lazy:
            self._path, blocks = _table_cache_source(self._source, self.cache_layout)
        else:
            self._path = _whole_file(self._source, hdu, is_once=True, **rows)
            if self._path is None:
                loaded = read_torch(
                    self._source, hdu, device=validate_device(device), **rows
                )
        self.hdu = hdu
        if blocks is not None and not _blocks_cover(blocks, hdu, columns, where):
            blocks = None  # the entry lacks a needed column: read the file
        # The entry's own HDU index, row count and header: a read it serves
        # needs no copy of the source.
        meta = _blocks_table_meta(blocks, hdu)
        self.columns = columns
        self.where = where
        self.transform = transform
        self.device = device
        self.mmap = mmap
        self.lazy = bool(lazy)
        self._lazy_blocks: _TableBlockCache | None = None
        self.row_slice = row_slice

        if self.lazy:
            self._data: dict[str, Any] = {}
            self._lazy_blocks = _TableBlockCache(
                self._path,
                source=self._source,
                meta=meta,
                hdu=self.hdu,
                columns=self.columns,
                where=self.where,
                device=self.device,
                mmap=self.mmap,
                block_rows=block_rows,
                cache_blocks=cache_blocks,
                row_slice=row_slice,
                blocks=blocks,
            )
            self._n_rows = len(self._lazy_blocks)
            self._init_labels(labels)
            return

        # Read all data once and index by row.
        if loaded is not None:
            self._keep(loaded, (0, 0))
        elif blocks is None or not self._load_blocks(blocks, meta):
            self._read_local(lambda path: until_same(path, lambda: self._load(path)))
        self._init_labels(labels)

    def _load(self, path: str) -> None:
        """The rows and their number, from one version of the file."""
        table = open_table(path, self.hdu)
        with Watch(path, table.version):
            window = _table_row_window(self.row_slice, table.num_rows)
            data = table.tensors(
                self.columns, *window, where=self.where, device=self.device
            )
        self._keep(data, window)

    def _load_blocks(self, blocks: str, meta: tuple[int, int, Any] | None) -> bool:
        """The same from a decoded cache entry, or False if that is gone meanwhile."""
        if meta is None:
            table = self._open_local(self.hdu)
            meta = table.hdu, table.num_rows, table.header()
        hdu, count, header = meta
        window = _table_row_window(self.row_slice, count)
        found = _blocks_table_columns(blocks, hdu, self.columns, self.where)
        if found is None:
            return False
        rows = _blocks_rows(
            *found, self._shown_path(), hdu, header, self.columns, self.where, window
        )
        self._keep(_move_table_chunk(rows, self.device), window)
        return True

    def _keep(self, data: dict[str, Any], window: tuple[int, int]) -> None:
        self._data = data
        # A table without columns has rows too, and says how many. Otherwise that is
        # what ``where=`` has left of them.
        self._n_rows = window[1] - window[0]
        for column in data.values():
            if isinstance(column, (torch.Tensor, list)):
                self._n_rows = len(column)
                break

    def _init_labels(self, labels: list[int] | None) -> None:
        if labels is not None:
            if len(labels) != self._n_rows:
                raise ValueError(
                    f"labels length {len(labels)} != n_rows {self._n_rows}"
                )
            self._labels: list[int] | None = list(labels)
        else:
            self._labels = None

    def __len__(self) -> int:
        return self._n_rows

    def __getitem__(self, idx: int) -> Any:
        share_cpus_in_worker()
        if not -self._n_rows <= idx < self._n_rows:
            raise IndexError(f"index {idx} out of range for {self._n_rows} rows")
        if self._lazy_blocks is not None:
            row = self._lazy_blocks.row(idx % self._n_rows)
        else:
            row = {k: v[idx] for k, v in self._data.items()}
        if self.transform is not None:
            row = self.transform(row)
        if not self._return_label:
            return row
        label_val = 0 if self._labels is None else self._labels[idx]
        label = _label_tensor(label_val)
        return row, label

    def __getitems__(self, indices: Sequence[int]) -> Sequence[Any]:
        """Rows *indices* as one batch, for ``DataLoader``'s batched fetch.

        An eager, untransformed dataset gathers each column once for the
        whole batch: :func:`fits_collate_fn` takes the gathered columns as
        they are, and any other ``collate_fn`` still sees an ordinary list
        of per-row items.
        """
        share_cpus_in_worker()
        if type(self).__getitem__ is not FitsTableDataset.__getitem__:
            return [self[i] for i in indices]
        indices, data = list(indices), self._data
        lazy = self._lazy_blocks
        columns = _rows_taken(data, indices) if lazy is None else lazy.rows(indices)
        if columns is None:
            n = self._n_rows
            for i in indices:
                if not -n <= i < n:
                    raise IndexError(f"index {i} out of range for {n} rows")
        # A column of a VLA or of texts is a list.
        is_batch = self.transform is None and list not in map(
            type, (columns or data).values()
        )
        if lazy is None and is_batch:
            return _TableRowBatch(self, indices, columns)
        if columns is None:
            return [self[i] for i in indices]
        if is_batch and asked_for_batch(len(indices)) is not None:
            labels = self._labels_of(indices) if self._return_label else None
            return [MadeBatch(columns, labels)] * len(indices)
        return self._items_of(columns, indices)

    def _items_of(self, columns: dict[str, Any], indices: list[int]) -> list[Any]:
        """The items of these rows, whose columns were gathered already."""
        rows = _rows_of_chunk(columns, 0, len(indices))
        if self.transform is not None:
            rows = [self.transform(row) for row in rows]
        if not self._return_label:
            return rows
        labels = self._labels_of(indices)
        apart = _native.split_tensor(labels, 0, len(rows))
        return list(zip(rows, labels.unbind() if apart is None else apart))

    def _labels_of(self, indices: list[int]) -> torch.Tensor:
        """The labels of these rows, which are 0 if nobody gave any."""
        labels = self._labels
        if labels is None:
            return torch.zeros(len(indices), dtype=torch.long)
        return torch.tensor([labels[i] for i in indices], dtype=torch.long)

    def __repr__(self) -> str:
        lazy = ", lazy=True" if self.lazy else ""
        return (
            f"FitsTableDataset(path={self._shown_path()!r}, hdu={self.hdu}, "
            f"n_rows={self._n_rows}{lazy})"
        )


class _TableRowBatch(MutableSequence):  # type: ignore[type-arg]
    """A batch of ``FitsTableDataset`` rows, gathered per column on demand.

    For any consumer it is a mutable sequence of the dataset's items
    (``row`` or ``(row, label)``) with the ``list`` methods, materialised
    into a real ``list`` on first access; :func:`fits_collate_fn` instead
    asks it for the batch's columns directly (one index per column instead
    of one dict per row and one stack per column). It is deliberately *not*
    a ``list`` subclass: C code reads a list's own storage directly (``==``,
    ``copy``, ``str.join``, ``json``, ``numpy`` ...), and that storage would
    look empty until the rows were built.
    """

    __slots__ = ("_dataset", "_indices", "_columns", "_rows")

    def __init__(
        self,
        dataset: FitsTableDataset,
        indices: list[int],
        columns: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self._dataset = dataset
        self._indices = indices
        self._columns = columns  # gathered already, on the CPU
        self._rows: list[Any] | None = None

    def _list(self) -> list[Any]:
        rows = self._rows
        if rows is None:
            dataset, columns = self._dataset, self._columns
            if columns is None:
                rows = [dataset[i] for i in self._indices]
            else:
                rows = dataset._items_of(columns, self._indices)
            self._rows, self._columns = rows, None
        return rows

    def __len__(self) -> int:
        rows = self._rows
        return len(self._indices) if rows is None else len(rows)

    def __bool__(self) -> bool:
        return len(self) > 0

    def __getitem__(self, item: Any) -> Any:
        return self._list()[item]

    def __setitem__(self, item: Any, value: Any) -> None:
        self._list()[item] = value

    def __delitem__(self, item: Any) -> None:
        del self._list()[item]

    def insert(self, index: int, value: Any) -> None:
        self._list().insert(index, value)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._list())

    def __reversed__(self) -> Iterator[Any]:
        return iter(self._list()[::-1])

    def __contains__(self, value: Any) -> bool:
        return value in self._list()

    def index(self, value: Any, *args: Any) -> int:
        return self._list().index(value, *args)

    def count(self, value: Any) -> int:
        return self._list().count(value)

    def append(self, value: Any) -> None:
        self._list().append(value)

    def extend(self, values: Any) -> None:
        self._list().extend(values)

    def pop(self, index: int = -1) -> Any:
        return self._list().pop(index)

    def remove(self, value: Any) -> None:
        self._list().remove(value)

    def reverse(self) -> None:
        self._list().reverse()

    def clear(self) -> None:
        self._list().clear()

    def sort(self, *, key: Any = None, reverse: bool = False) -> None:
        self._list().sort(key=key, reverse=reverse)

    def copy(self) -> list[Any]:
        return self._list().copy()

    @staticmethod
    def _other(other: Any) -> Any:
        return other._list() if isinstance(other, _TableRowBatch) else other

    def __eq__(self, other: object) -> bool:
        return bool(self._list() == self._other(other))

    def __ne__(self, other: object) -> bool:
        return bool(self._list() != self._other(other))

    __hash__ = None  # type: ignore[assignment]

    def __add__(self, other: Any) -> Any:
        other = self._other(other)
        if not isinstance(other, list):
            return NotImplemented
        return self._list() + other

    def __radd__(self, other: Any) -> Any:
        if not isinstance(other, list):
            return NotImplemented
        return other + self._list()

    def __iadd__(self, other: Any) -> _TableRowBatch:
        self._list().extend(other)
        return self

    def __mul__(self, n: int) -> list[Any]:
        return self._list() * n

    __rmul__ = __mul__

    def __imul__(self, n: int) -> _TableRowBatch:
        self._list()[:] = self._list() * n
        return self

    def __repr__(self) -> str:
        return repr(self._list())

    def __reduce__(self) -> Any:
        # Pickles (DataLoader workers, copy.copy) as the plain list.
        return (list, (self._list(),))

    def _torchfits_collate(self) -> Any:
        """The collated batch ``fits_collate_fn`` would build from the rows,
        or ``None`` once the rows exist (they may have been changed)."""
        if self._rows is not None:
            return None
        ds = self._dataset
        # Only once: the next batch of the same rows gets columns of its own.
        cols, self._columns = self._columns, None
        if cols is None:
            index = torch.tensor(self._indices, dtype=torch.int64)
            # Advanced indexing, not index_select: torch < 2.14 has no
            # index_select kernel for uint16/uint32/uint64 columns.
            cols = {
                name: column[index.to(column.device)]
                for name, column in ds._data.items()
            }
        return (cols, ds._labels_of(self._indices)) if ds._return_label else cols


class _TableBlockCache(_LazyLocalPath):
    """Rows of one table HDU read on demand in aligned blocks, LRU-cached.

    A block is ``block_rows`` consecutive table rows read with one native
    call; the last ``cache_blocks`` blocks stay in memory. The cache belongs
    to one process: a forked DataLoader worker starts from an empty cache
    (and a fresh lock) instead of sharing the parent's, and pickling (spawn
    workers) drops it. With ``where=`` the selected table row numbers are
    resolved once, a window at a time, so only those indices are resident.
    """

    _WHERE_WINDOW_ROWS = 65536

    def __init__(
        self,
        path: str | None,
        *,
        source: str,
        hdu: int | str | tuple[str, int],
        columns: list[str] | None,
        where: str | None,
        device: str,
        mmap: bool | str,
        block_rows: int,
        cache_blocks: int,
        row_slice: Any = None,
        blocks: str | None = None,
        meta: tuple[int, int, Any] | None = None,
    ) -> None:
        for name, value in (("block_rows", block_rows), ("cache_blocks", cache_blocks)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive int, got {value!r}")

        # *path* is None while the source's copy is not needed yet: *meta*
        # (from the blocks entry) answers the index, row count and header.
        self._source = source
        self._path = path
        self._header = None if meta is None else meta[2]
        self.hdu = hdu
        self.columns = list(columns) if columns else []
        self.device = device
        _resolve_table_mmap(mmap)  # validates the value
        self.block_rows = block_rows
        self.cache_blocks = cache_blocks
        # A blocks entry (cache_layout="blocks"): blocks are sliced from its
        # mapped columns instead of read from the file.
        self.blocks = blocks
        # What the file has to be for the rows to have these numbers.
        self._watch: ScanWatch | None = None
        # The machine that has counted them, and the version of the file there.
        self._counted: tuple[str, Any] = ("", None)
        self.total_rows = -1
        self.row_index: torch.Tensor | None = None

        def count(rows: int) -> None:
            self.total_rows = rows
            # The served rows [first, stop) of the table (row_slice=); blocks stay
            # aligned to absolute table rows.
            self.first, self.stop = _table_row_window(row_slice, rows)
            self.row_index = None if where is None else self._where_rows(where)

        def count_in_file() -> None:
            self.hdu, self._watch, self.total_rows = hdu, None, -1
            self._reset()
            table = self._table()
            self.hdu = table.hdu
            count(table.num_rows)

        self._reset()
        if meta is not None:
            self.hdu = meta[0]
            count(meta[1])
        else:
            self._read_local(lambda path: until_same(path, count_in_file))
        # A program can have thousands of these, too many for all of them to be open.
        self._open: OpenTable | None = None
        if self._watch is not None:
            self._watch.follow(None)

    def _reset(self) -> None:
        import os
        import threading
        from collections import OrderedDict

        self._blocks: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._mapped: dict[str, Any] | None = None  # this process's mapping
        self._open = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        for key in ("_blocks", "_lock", "_pid", "_mapped", "_open"):
            state.pop(key, None)
        watch = state.pop("_watch")
        if watch is not None:
            state["_counted"] = platform.node(), watch.version
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._watch = None
        self._reset()

    def __len__(self) -> int:
        if self.row_index is not None:
            return int(self.row_index.numel())
        return self.stop - self.first

    def _where_rows(self, where: str) -> torch.Tensor:
        """0-based table rows selected by *where*."""
        mapped = None
        if self.blocks is not None:
            tested = _tested_columns(self.blocks, self.hdu, where)
            if tested is not None:
                mapped = _mapped_columns(self.blocks, self.hdu, tested)
        if mapped is None:
            found: torch.Tensor = self._ask("find", where, self.first, self.stop)
            return found
        chunk = {k: v[self.first : self.stop] for k, v in mapped.items()}
        header = self._header
        if header is None:
            header = self._table().header()
        rows: torch.Tensor = matching_rows(chunk, where, header)
        return rows + self.first

    def _table(self) -> OpenTable:
        """The table, which stays open. A child process opens it again."""
        if self._open is None:
            try:
                table = self._open_local(self.hdu)
            except (HDUNotFoundError, HDUTypeError) as exc:
                if self.total_rows < 0:
                    raise
                raise self._changed() from exc
            if self._watch is None:
                watch = ScanWatch(table.path, table.version)
                if not self._is_counted(table, watch.version):
                    raise self._changed()
                self._watch = watch
            else:
                self._watch.follow(table.version)
            self._open = table
        return self._open

    def _is_counted(self, table: OpenTable, version: Any) -> bool:
        """Whether this is the table whose rows were counted, or none were so far."""
        node, counted = self._counted
        if node == platform.node():
            return counted is None or is_same(counted, version)
        # Another machine gives the same file other numbers, or has a copy of it.
        return self.total_rows in (-1, table.num_rows)

    def _changed(self) -> FileChangedError:
        return FileChangedError.for_path(
            self.path,
            "the file has changed since this dataset counted its rows; make the "
            "dataset again",
        )

    def _ask(self, method: str, *args: Any, **options: Any) -> Any:
        """Call a method of the table, as long as its rows have the same numbers."""
        table = self._table()
        assert self._watch is not None
        with self._watch:
            return getattr(table, method)(*args, **options)

    def _read(self, *window: int, **options: Any) -> dict[str, Any]:
        """Some rows of the table, for whoever counts on their numbers."""
        try:
            rows: dict[str, Any] = self._ask(
                "tensors", self.columns, *window, device=self.device, **options
            )
        except Changed as changed:
            raise self._changed() from changed.__cause__
        return rows

    def _read_block(self, block: int) -> dict[str, Any]:
        start = block * self.block_rows
        n = min(self.block_rows, self.stop - start)
        if self.blocks is not None:
            if self._mapped is None:
                self._mapped = _mapped_columns(
                    self.blocks, self.hdu, self.columns or None
                )
                if self._mapped is None:
                    self.blocks = None  # not all columns stored: read the file
            if self._mapped is not None:
                # A copy of the block, not a view: a view carries the whole
                # mapped column across DataLoader workers and keeps in-place
                # transforms of one read for the next.
                return _move_table_chunk(
                    {k: v[start : start + n].clone() for k, v in self._mapped.items()},
                    self.device,
                )
        return self._read(start, start + n)

    def _forget_parent(self) -> None:
        """A forked process never uses the cache or the lock of its parent."""
        if self._pid != os.getpid():
            self._reset()

    def row(self, idx: int) -> dict[str, Any]:
        """Row *idx* (0-based, after any ``where=`` selection)."""
        self._forget_parent()
        table_row = (
            self.first + idx if self.row_index is None else int(self.row_index[idx])
        )
        block, offset = divmod(table_row, self.block_rows)
        with self._lock:
            chunk = self._blocks.get(block)
            if chunk is not None:
                self._blocks.move_to_end(block)
        if chunk is None:
            # Read outside the lock: a slow block must not stall cache hits
            # from other threads. Two threads missing the same block both
            # read it; the second insert simply refreshes it.
            chunk = self._read_block(block)
            with self._lock:
                self._blocks[block] = chunk
                self._blocks.move_to_end(block)
                while len(self._blocks) > self.cache_blocks:
                    self._blocks.popitem(last=False)
        return {k: v[offset] for k, v in chunk.items()}

    def rows(self, indices: list[int]) -> dict[str, Any] | None:
        """The columns of these rows (0-based, after any ``where=`` selection),
        read together. ``None`` if :meth:`row` has to take them from a decoded
        cache entry, or if one of them is not there."""
        n = len(self)
        if self.blocks is not None or not all(-n <= i < n for i in indices):
            return None
        if self.row_index is None:
            rows = [self.first + i % n for i in indices]
        else:
            rows = self.row_index[torch.tensor(indices, dtype=torch.long)].tolist()
        self._forget_parent()
        return self._read(rows=rows)


def _mapped_columns(entry: str, hdu: Any, names: Any) -> dict[str, Any] | None:
    """:func:`_decoded.read_blocks_columns`, or ``None`` (read the source)
    when the entry is gone (evicted, pruned) or damaged -- a damaged one is
    dropped, so the next use derives it again."""
    from torchfits import _decoded
    from .._sources.base import IntegrityError

    from .._errors import HDUNotFoundError

    try:
        return _decoded.read_blocks_columns(entry, hdu, names)
    except HDUNotFoundError:
        return None  # the source reports the request's own error
    except (IntegrityError, ValueError) as exc:  # failed CRC, truncated, bad index
        _decoded.drop_corrupt(Path(entry), exc)
    except OSError:  # gone since it was resolved
        pass
    return None


def _tested_columns(entry: str, hdu: Any, where: str) -> list[str] | None:
    """The columns of a table in the blocks *entry* that ``where=`` needs, or None if
    the entry is gone, damaged, or without this table. It can lack some of them."""
    from torchfits import _decoded

    from .._where import columns_for

    try:
        table = _decoded.open_blocks(entry).table(hdu)
    except (ValueError, OSError):  # who maps the columns next drops a damaged one
        return None
    if table is None:
        return None
    return columns_for(where, table.get("column_order") or table.get("columns") or {})


def _blocks_cover(entry: str, hdu: Any, columns: Any, where: Any) -> bool:
    """The blocks *entry* holds every column a read of *columns* (``None``:
    all) with ``where=`` needs from table HDU *hdu*, and passes its check (a
    damaged entry is dropped: the read uses the source)."""
    from torchfits import _decoded
    from .._sources.base import IntegrityError

    predicate: list[str] | None = []
    if where is not None:
        try:
            predicate = _tested_columns(entry, hdu, where)
        except Exception:  # the file read reports a bad predicate
            return False
    try:
        index = _decoded.open_blocks(entry)
        table = index.table(hdu)
        if table is not None:
            _decoded._verify_once(index.path, index)
    except (IntegrityError, ValueError) as exc:  # failed CRC, truncated, bad index
        _decoded.drop_corrupt(Path(entry), exc)
        return False
    except OSError:  # gone since it was resolved
        return False
    if table is None or predicate is None:
        return False
    if not columns and not table.get("complete"):
        return False
    stored = table.get("columns") or {}
    return all(name in stored for name in [*(columns or []), *predicate])


def _table_cache_source(
    source: str, layout: str | None
) -> tuple[str | None, str | None]:
    """``(path to read, blocks entry)`` of a table dataset's file.

    ``cache_layout="fits"`` reads the decoded FITS copy as the table, with no
    need for the source's own copy (a pruned raw entry is not fetched again;
    offline works); with ``"blocks"`` the columns and the table's header come
    from the blocks entry, and the path is ``None``: the source's copy is
    resolved (see :class:`_LazyLocalPath`) only for a read the entry cannot
    serve. Without a layout, or when no entry can be derived, the source's
    local copy is read.
    """
    if layout is None:
        return resolve_local_path(source), None
    entry = _decoded_entry(
        source, layout, cache_dir=None, fetch=lambda _item: resolve_local_path(source)
    )
    if entry is None:
        return resolve_local_path(source), None
    return (entry, None) if layout == "fits" else (None, entry)


def _whole_file(source: str, hdu: Any, **wanted: Any) -> str | None:
    """The local copy of a table dataset's file, or None if the rows that it wants come
    from their server in parts."""
    from .._io_engine.paths import is_remote_read_url

    if not is_remote_read_url(source):
        return resolve_local_path(source)
    from .._io_engine.remote_partial import whole_file_of_dataset

    return whole_file_of_dataset(source, hdu, **wanted)


def _blocks_table_columns(
    entry: str, hdu: int, columns: list[str] | None, where: str | None
) -> tuple[dict[str, Any], list[str]] | None:
    """The mapped columns (zero copy) a read of *columns* with ``where=``
    needs from a blocks entry, and the predicate's columns; ``None`` when the
    entry does not hold all of them (read the file)."""
    pred_cols: list[str] = []
    names = list(columns) if columns else None
    if where is not None:
        tested = _tested_columns(entry, hdu, where)
        if tested is None:
            return None
        pred_cols = tested
        if names is not None:
            names = list(dict.fromkeys(names + pred_cols))
    mapped = _mapped_columns(entry, hdu, names)
    if mapped is None or any(c not in mapped for c in pred_cols):
        return None
    return mapped, pred_cols


def _blocks_rows(
    mapped: dict[str, Any],
    pred_cols: list[str],
    path: str,
    hdu: int,
    header: Any,
    columns: list[str] | None,
    where: str | None,
    window: tuple[int, int] | None,
) -> dict[str, Any]:
    """Rows *window* of mapped columns, ``where=`` applied as the file read
    applies it -- a copy of those rows, never a view of the mapped column
    (which a DataLoader worker would ship whole)."""
    chunk = mapped
    if window is not None:
        chunk = {k: v[window[0] : window[1]] for k, v in chunk.items()}
    if where is None:
        return {k: v.clone() for k, v in chunk.items()}
    chunk = take_rows(chunk, matching_rows(chunk, where, header))
    if columns:
        chunk = {k: v for k, v in chunk.items() if k in columns}
    return chunk


def _table_row_window(row_slice: Any, total: int) -> tuple[int, int]:
    """``row_slice=`` of a table dataset as a 0-based ``(start, stop)`` window
    clipped to the table's *total* rows."""
    if row_slice is None:
        return 0, total
    from .._table.utils import _normalize_row_slice

    start_row, num_rows = _normalize_row_slice(row_slice)
    start = min(start_row - 1, total)
    stop = total if num_rows < 0 else min(start + num_rows, total)
    return start, stop


def _resolve_table_mmap(mmap: bool | str) -> bool:
    """Resolve ``mmap=`` the way image reads do: bool, or the string ``auto``."""
    if isinstance(mmap, str):
        if mmap.strip().lower() != "auto":
            raise ValueError("mmap must be bool or 'auto'")
        return True
    if not isinstance(mmap, bool):
        raise ValueError("mmap must be bool or 'auto'")
    return mmap


def _move_table_chunk(chunk: dict[str, Any], device: str) -> dict[str, Any]:
    # VLA columns (lists of row tensors) follow their sibling columns, as
    # they do in scan_torch / FitsTableIterableDataset.
    return move_table_columns(chunk, device)


# So many rows of a chunk become items at the same time. Rows with more bytes
# than this stay where they are, as views.
_ROWS_AT_ONCE = 256
_BYTES_OF_ROW = 4096


def _rows_of_chunk(chunk: dict[str, Any], first: int, last: int) -> list[Any]:
    """Rows of a chunk as items: a dict for each."""
    if not chunk:
        return [{} for _ in range(first, last)]
    columns: list[Any] = []
    for value in chunk.values():
        rows: Any = None
        if isinstance(value, torch.Tensor):
            if value[:1].nbytes <= _BYTES_OF_ROW:
                rows = _native.split_tensor(value, first, last - first)
            if rows is None:
                rows = [value[row] for row in range(first, last)]
        elif isinstance(value, list):
            rows = value[first:last]
        else:
            rows = [value] * (last - first)
        columns.append(rows)
    return [dict(zip(chunk, row)) for row in zip(*columns)]


def _rows_taken(data: dict[str, Any], rows: list[int]) -> dict[str, Any] | None:
    """These rows of all columns, copied, or ``None`` if that is left to
    PyTorch: for columns on another device, or rows that are no plain integers.
    A row that is not there is an ``IndexError``."""
    taken = _native.take_rows([list(data.values())], rows)
    if taken is not None:
        return dict(zip(data, taken))
    tensors = {k: v for k, v in data.items() if isinstance(v, torch.Tensor)}
    if len(tensors) == len(data):
        return None
    taken = _native.take_rows([list(tensors.values())], rows)
    if taken is None:
        return None
    found = dict(zip(tensors, taken))
    return {
        name: found[name] if name in found else [column[row] for row in rows]
        for name, column in data.items()
    }


def _without(chunk: dict[str, Any], names: set[str]) -> dict[str, Any]:
    if not names:
        return chunk
    return {name: value for name, value in chunk.items() if name not in names}


def _part_of_chunk(
    chunk: dict[str, torch.Tensor], first: int, last: int, count: int
) -> dict[str, torch.Tensor]:
    """Rows of a chunk with *count* of them, for a batch: copies, so that the
    batch does not keep the chunk, and a worker does not send all of it."""
    if first == 0 and last == count:
        return chunk
    rows = {name: column[first:last] for name, column in chunk.items()}
    return {name: column.clone() for name, column in rows.items()}


def _rows_gathered(
    parts: list[dict[str, torch.Tensor]], rows: list[int]
) -> dict[str, torch.Tensor]:
    """These rows of a table that is in several parts, one after the other."""
    taken = _native.take_rows([list(part.values()) for part in parts], rows)
    if taken is None:
        whole, index = _joined(parts), torch.tensor(rows, dtype=torch.long)
        return {name: column[index] for name, column in whole.items()}
    return dict(zip(parts[0], taken))


def _joined(parts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Parts of a table, one after the other."""
    if len(parts) == 1:
        return parts[0]
    return {name: torch.cat([part[name] for part in parts]) for name in parts[0]}


# ---------------------------------------------------------------------------
# FitsTableIterableDataset — constant-memory table streaming
# ---------------------------------------------------------------------------


def _shard_row_range(
    total_rows: int, slot_id: int, total_slots: int
) -> tuple[int, int]:
    """Contiguous, near-equal ``[start, stop)`` row range for one worker slot.

    Unlike ``batch_idx % num_workers`` this is even when ``batch_size``
    dwarfs the row count, and it lets each worker skip unrelated byte ranges
    instead of decoding them.
    """
    if total_rows <= 0 or total_slots <= 1:
        return 0, max(0, total_rows)
    per_slot = total_rows // total_slots
    remainder = total_rows % total_slots
    start = slot_id * per_slot + min(slot_id, remainder)
    size = per_slot + (1 if slot_id < remainder else 0)
    return start, start + size


class FitsTableIterableDataset(_LazyLocalPath, _EpochStream, IterableDataset[Any]):
    """Iterable dataset streaming FITS table rows in constant memory.

    Each DataLoader worker (and each distributed rank) receives a
    **contiguous, near-equal row range** via ``row_slice``, so every row is
    seen exactly once per epoch and no worker decodes rows it will discard.

    Yields one ``dict[str, Tensor]`` per row by default. With
    ``as_batches=True`` it yields the raw ``dict[str, Tensor]`` chunks of
    ``row_slice``/``batch_size`` rows instead — the tensor-space path skips
    Arrow→Python per-row conversion and is markedly faster for wide numeric
    catalogs.

    With ``where=`` the window is applied *before* filtering, so a shard can
    hold a different number of surviving rows; ordering within a shard is
    preserved and no row is duplicated or dropped.

    ``row_slice=`` (a 0-based ``slice(start, stop)`` or ``(start, stop)``, as
    in :func:`torchfits.table.read`) streams only those table rows; workers
    and ranks share that window the same way. ``cache_layout=`` reads through
    a decoded cache entry, as :class:`FitsTableDataset` does.

    The rows of a table on a server come without the rest of its file if they are
    few, or if there is no room for the file on the disk. ``docs/api-remote.md`` says
    when.
    """

    def __init__(
        self,
        path: Name,
        hdu: int | str | tuple[str, int] = 1,
        columns: Columns | None = None,
        where: str | None = None,
        batch_size: int = 65536,
        transform: Callable[..., Any] | None = None,
        device: str = "cpu",
        mmap: bool | str = "auto",
        shuffle_buffer_size: int | None = None,
        seed: int | None = None,
        rank: int | None = None,
        world_size: int | None = None,
        *,
        as_batches: bool = False,
        row_slice: slice | tuple[int, int] | None = None,
        cache_layout: str | None = None,
    ) -> None:
        from .._decoded import check_layout

        columns = column_list(columns)
        self.cache_layout = check_layout(cache_layout)
        # (source, local copy): the decoded entry is re-resolved every epoch,
        # so a rewritten source is never served from a stale entry.
        self._cache_source = self._source = coerce_fits_path(path)
        self.hdu = hdu
        self.row_slice = row_slice
        self.columns = columns
        self.where = where
        self.batch_size = batch_size
        self._blocks_entry = None
        if self.cache_layout is not None:
            self._path, self._blocks_entry = _table_cache_source(
                self._cache_source, self.cache_layout
            )
        else:
            self._path = _whole_file(
                self._source, hdu, columns=columns, row_slice=row_slice, where=where
            )
        # Whether the rows come from their server in parts, without the whole file.
        self._in_parts = self.cache_layout is None and self._path is None
        self._blocks_meta = _blocks_table_meta(self._blocks_entry, hdu)
        self.transform = transform
        self.device = device
        self.mmap = mmap
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        self._passes = _Passes(seed)
        self.rank = rank
        self.world_size = world_size
        self.as_batches = bool(as_batches)

    def _non_numeric_columns(self, header: Any = None) -> set[str]:
        """Character / bit columns that tensor-space batches cannot carry.

        ``scan_torch`` hands character columns back as raw ``uint8`` byte
        matrices, which are indistinguishable by dtype from a genuine ``uint8``
        image column. The schema's ``TFORM`` codes are not ambiguous, so use
        them to make ``as_batches=True`` behave the same on both scanner paths.
        """
        meta = self.__dict__.get("_blocks_meta")
        if header is None and meta is not None:
            header = meta[2]
        try:
            import torchfits

            if header is not None:
                from ..fits_schema import iter_table_columns

                cols = list(iter_table_columns(header))
                info = {
                    "colnames": [col.name for col in cols],
                    "tforms": [col.tform for col in cols],
                }
            else:
                info = torchfits.read_table_info(self.path, self.hdu)
        except (RuntimeError, OSError, ValueError) as exc:
            _log.warning(
                "could not read the column formats of %r hdu %r (%s); "
                "character columns stay in as_batches chunks as uint8 bytes",
                self.path,
                self.hdu,
                exc,
            )
            return set()
        names = list(info.get("colnames") or [])
        tforms = list(info.get("tforms") or [])
        dropped: set[str] = set()
        for name, tform in zip(names, tforms):
            code = "".join(ch for ch in str(tform) if ch.isalpha())
            if code and code[0].upper() in {"A", "X"}:
                dropped.add(str(name))
        return dropped

    def _row_window(self, total: int) -> tuple[int, int]:
        """This slot's ``(start, stop)`` row window in a table with so many rows."""
        rank, world_size = self._part()
        worker_info = torch.utils.data.get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        num_workers = 1 if worker_info is None else worker_info.num_workers

        total_slots = world_size * num_workers
        slot_id = rank * num_workers + worker_id
        first, last = _table_row_window(self.row_slice, total)
        start, stop = _shard_row_range(last - first, slot_id, total_slots)
        return first + start, first + stop

    def _chunks(self) -> Iterator[tuple[dict[str, Any], int]]:
        """What this worker reads, in chunks: their columns, and their rows."""
        cache_source = self.__dict__.get("_cache_source")
        if self.__dict__.get("cache_layout") is not None and cache_source:
            self._source = cache_source
            self._path, self._blocks_entry = _table_cache_source(
                cache_source, self.cache_layout
            )
            self._blocks_meta = _blocks_table_meta(self._blocks_entry, self.hdu)
        blocks = self.__dict__.get("_blocks_entry") and self._blocks_chunks()
        return blocks or self._file_chunks()

    def _file_chunks(self) -> Iterator[tuple[dict[str, Any], int]]:
        """The chunks from one version of the file, which also says how many rows there
        are to share."""
        share_cpus_in_worker()
        _resolve_table_mmap(self.mmap)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        in_parts = self.__dict__.get("_in_parts", False)
        # where= only selects rows: each chunk's window is read once and has just its
        # matching rows, in the exact representation of an unfiltered scan.
        reader = tensor_reader(
            self.columns,
            where=self.where,
            device=validate_device(self.device),
            non_blocking=True,
        )

        def prepare(table: OpenTable) -> Callable[[int, int], Any]:
            read = reader(table)
            skipped = self._skipped_columns(table)
            require_open(table.path, table.version())

            def chunk(first: int, last: int) -> tuple[dict[str, Any], int] | None:
                rows = read(first, last)
                if rows is None:
                    return None
                return _without(rows, skipped), self._count(rows, last - first)

            return chunk

        if not in_parts:
            scan = self._read_local(lambda path: Scan(path, self.hdu, prepare))
            return scan.parts(self._row_window, self.batch_size)
        scan, remote = _begin_scan(
            self._source,
            self.hdu,
            prepare,
            columns=self.columns,
            row_slice=self._row_window,
            where=self.where,
            batch_size=self.batch_size,
            readers=number_of_workers() * min(ranks_here(), self._part()[1]),
        )
        return _parts_of(scan, remote, self._row_window, self.batch_size)

    def _count(self, chunk: dict[str, Any], asked: int) -> int:
        """How many rows a chunk has. One without columns (TFIELDS = 0) does not say
        so, and has all that somebody asked for."""
        for column in chunk.values():
            if isinstance(column, (torch.Tensor, list)):
                return len(column)
        return asked

    def _skipped_columns(self, table: OpenTable | None = None) -> set[str]:
        if not self.as_batches:
            return set()
        return self._non_numeric_columns(None if table is None else table.header())

    def _generate(
        self, chunks: Iterator[tuple[dict[str, Any], int]] | None = None
    ) -> Iterator[dict[str, Any]]:
        chunks = self._chunks() if chunks is None else chunks
        transform = self.transform
        if self.as_batches:
            for chunk, _ in chunks:
                yield chunk if transform is None else transform(chunk)
            return
        chunk, at, count = {}, 0, 0
        while True:
            if at == count:
                following = next(chunks, None)
                if following is None:
                    return
                (chunk, count), at = following, 0
                continue
            ask = asked_for_items() if transform is None else None
            if ask is None or not all(
                isinstance(column, torch.Tensor) for column in chunk.values()
            ):
                last = min(at + _ROWS_AT_ONCE, count)
                for row in _rows_of_chunk(chunk, at, last):
                    yield row if transform is None else transform(row)
                at = last
                continue
            # Nobody sees the rows of this batch, so it takes them as they are.
            parts, missing = [], ask.wanted
            while missing:
                if at == count:
                    following = next(chunks, None)
                    if following is None:
                        break
                    (chunk, count), at = following, 0
                last = min(at + missing, count)
                parts.append(_part_of_chunk(chunk, at, last, count))
                missing -= last - at
                at = last
            batch: Any = MadeBatch(_joined(parts))
            for _ in range(ask.wanted - missing):
                yield batch

    def _blocks_chunks(self) -> Iterator[tuple[dict[str, Any], int]] | None:
        """The chunks from the blocks entry (mapped columns; ``where=`` applied per
        chunk), or ``None`` to scan the file."""
        meta = self.__dict__.get("_blocks_meta")
        if meta is None:
            table = self._open_local(self.hdu)
            meta = table.hdu, table.num_rows, table.header()
        # A ZTABLE's predicate columns are decoded with the stored table's
        # TFORMs, not the compressed HDU's descriptors.
        hdu, total, header = meta
        found = _blocks_table_columns(
            self.__dict__["_blocks_entry"], hdu, self.columns, self.where
        )
        if found is None:
            return None
        first, stop = self._row_window(total)

        def chunks() -> Iterator[tuple[dict[str, Any], int]]:
            skipped = self._skipped_columns()
            for start in range(first, stop, self.batch_size):
                part = (start, min(stop, start + self.batch_size))
                rows = _blocks_rows(
                    *found,
                    self._shown_path(),
                    hdu,
                    header,
                    self.columns,
                    self.where,
                    part,
                )
                if self.where is not None and not any(len(v) for v in rows.values()):
                    continue  # nothing selected here: the file scan skips it too
                rows = _move_table_chunk(rows, self.device)
                yield _without(rows, skipped), self._count(rows, part[1] - part[0])

        return chunks()

    def _generate_shuffled(self, size: int) -> Iterator[dict[str, Any]]:
        """The rows in the order that ``_buffered_shuffle`` gives them.

        Its buffer holds only the numbers of the rows. The rows themselves stay
        in the chunks where they were read, until a batch gathers them.
        """
        chunks = self._chunks()
        chunk, count = next(chunks, ({}, 0))
        if not chunk or not all(
            isinstance(v, torch.Tensor) and v.device.type == "cpu"
            for v in chunk.values()
        ):
            rows = self._generate(itertools.chain([(chunk, count)], chunks))
            yield from _buffered_shuffle(rows, size, self._epoch)
            return
        transform = self.transform
        rng = random.Random(self._epoch)
        # randint(0, size - 1) in fewer steps, with the same answers.
        draw, bits = rng.getrandbits, size.bit_length()
        # The rows of all these chunks are counted through. Those before
        # ``fresh`` were in the buffer already, and the last one is ``held - 1``.
        live, held, fresh = [chunk], count, 0
        buffer: list[int] = []
        last_ones: Iterator[int] | None = None
        while True:
            if held > 2 * (size + count) and last_ones is None:
                # Most of the rows are not wanted any more.
                kept = buffer + list(range(fresh, held))
                live = [_rows_gathered(live, kept)]
                buffer, held, fresh = list(range(len(buffer))), len(kept), len(buffer)
            ask = asked_for_items() if transform is None else None
            wanted = _ROWS_AT_ONCE if ask is None else ask.wanted
            out: list[int] = []
            while len(out) < wanted:
                if last_ones is not None:
                    out.extend(itertools.islice(last_ones, wanted - len(out)))
                    break
                if fresh == held:
                    following = next(chunks, None)
                    if following is None:
                        rng.shuffle(buffer)
                        last_ones = iter(buffer)
                    else:
                        chunk, count = following
                        live.append(chunk)
                        held += count
                    continue
                if len(buffer) < size:
                    last = min(held, fresh + size - len(buffer))
                    buffer.extend(range(fresh, last))
                    fresh = last
                    continue
                last = min(held, fresh + wanted - len(out))
                for row in range(fresh, last):
                    at = draw(bits)
                    while at >= size:
                        at = draw(bits)
                    out.append(buffer[at])
                    buffer[at] = row
                fresh = last
            if not out:
                return
            columns = _rows_gathered(live, out)
            if ask is not None:
                batch: Any = MadeBatch(columns)
                for _ in out:
                    yield batch
                continue
            for item in _rows_of_chunk(columns, 0, len(out)):
                yield item if transform is None else transform(item)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        size = self.shuffle_buffer_size
        if size is None or size <= 1:
            return super().__iter__()
        if self.as_batches:
            raise ValueError(
                "shuffle_buffer_size requires per-row mode (as_batches=False)"
            )
        if type(self)._generate is not FitsTableIterableDataset._generate:
            return super().__iter__()
        self._begin()
        return self._generate_shuffled(size)

    def __repr__(self) -> str:
        return (
            f"FitsTableIterableDataset(path={self._shown_path()!r}, hdu={self.hdu}, "
            f"batch_size={self.batch_size}, as_batches={self.as_batches})"
        )


# ---------------------------------------------------------------------------
# FitsCutoutDataset — patch training from cutout index table
# ---------------------------------------------------------------------------

CutoutSpec = tuple[Name, int | str | tuple[str, int], int, int, int, int]
"""(path, hdu, x1, y1, x2, y2) half-open [x1,x2)x[y1,y2) exclusive upper bounds (matches read_subset)."""


class FitsCutoutDataset(Dataset[Any]):
    """Map-style dataset for fixed cutouts from one or more FITS images.

    An item is one window, as :func:`torchfits.read_subset` returns it. A
    ``DataLoader`` asks for a whole batch at once. Then all windows of one size
    in one image are read in one call, as with :func:`torchfits.read_cutouts`,
    and those of different images at the same time.

    A window that selects no pixels -- ``size <= 0`` in the 5-tuple form, or
    ``x2 <= x1`` / ``y2 <= y1`` in the 6-tuple form -- is rejected here rather
    than handed to ``read_subset``, which clamps it to an empty region. Such a
    sample is a valid 0-pixel tensor, so it stacks through
    :func:`fits_collate_fn` and reaches the model as a ``(B, 1, 0, 0)`` batch.
    A box running off *one* edge still clamps to the overlap, matching the
    ``torchfits cutout --box`` contract.

    With ``fill`` nothing is clamped: a window may reach over any edge, also
    with a negative ``x1`` or ``y1``, every item has the size of its window,
    and the pixels outside of the image get this value.
    """

    def __init__(
        self,
        cutouts: Sequence[
            CutoutSpec | tuple[Name, int | str | tuple[str, int], int, int, int]
        ],
        transform: Callable[..., Any] | None = None,
        device: str = "cpu",
        add_channel_dim: bool = True,
        *,
        fill: float | None = None,
    ) -> None:
        normalized: list[CutoutSpec] = []
        for spec in cutouts:
            path = coerce_fits_path(spec[0])
            if len(spec) == 5:
                _, hdu, x, y, size = spec
                normalized.append((path, hdu, x, y, x + int(size), y + int(size)))
            elif len(spec) == 6:
                normalized.append((path, *spec[1:]))
            else:
                raise ValueError(
                    "cutout must be (path, hdu, x, y, size) or "
                    "(path, hdu, x1, y1, x2, y2)"
                )
        if not normalized:
            # The same rule the sibling loaders already enforce:
            # ``_as_hdu_list`` refuses an empty ``hdu`` and ``_resolve_paths``
            # refuses an empty ``paths``, because an empty selection does not
            # fail on its own -- it builds a zero-length dataset, and whether
            # anything notices then depends on whether the caller passed
            # ``shuffle=`` to ``make_loader``.
            raise ValueError("cutouts must be non-empty; got an empty list")
        for path, hdu, x1, y1, x2, y2 in normalized:
            if fill is None and (x1 < 0 or y1 < 0):
                raise ValueError(
                    f"cutout origin must be non-negative; got ({x1}, {y1}) "
                    f"for {path!r} hdu={hdu!r}; pass fill= to give the pixels "
                    "outside of the image a value"
                )
            # The read truncates each bound to an int: a window of 0.9
            # pixels selects none.
            if int(x2) <= int(x1) or int(y2) <= int(y1):
                raise ValueError(
                    f"cutout {path!r} hdu={hdu!r} selects no pixels: "
                    f"({x1}, {y1}) -> ({x2}, {y2}); a half-open window needs "
                    "x1 < x2 and y1 < y2"
                )
        self.cutouts = normalized
        self.transform = transform
        self.device = device
        self.add_channel_dim = add_channel_dim
        self.fill = fill
        self.files = sorted({str(c[0]) for c in self.cutouts})
        # Where each cutout path sits in ``files``: make_loader(stage=)
        # rewrites ``files``, and the read follows it.
        self._file_index = {f: i for i, f in enumerate(self.files)}

    def __len__(self) -> int:
        return len(self.cutouts)

    def __getitem__(self, idx: int) -> Any:
        share_cpus_in_worker()
        from torchfits import read_cutouts, read_subset

        path, hdu, x1, y1, x2, y2 = self._window(idx)
        # HTTP(S) uncompressed 2D uses Range cutouts; compressed/vos fall back
        # inside read_subset. Do not force full prefetch here.
        if self.fill is None:
            return self._item(read_subset(path, hdu, x1, y1, x2, y2))
        size = y2 - y1, x2 - x1
        return self._item(read_cutouts(path, hdu, [(x1, y1)], size, fill=self.fill)[0])

    def __getitems__(self, indices: Sequence[int]) -> list[Any]:
        """``[self[i] for i in indices]``, for ``DataLoader``'s batched fetch."""
        if type(self).__getitem__ is not FitsCutoutDataset.__getitem__:
            return [self[i] for i in indices]
        share_cpus_in_worker()
        from torchfits import read_cutouts
        from torchfits._io_engine.subset import read_windows

        same: dict[Any, list[int]] = {}
        windows = [self._window(i) for i in indices]
        for place, (path, hdu, x1, y1, x2, y2) in enumerate(windows):
            same.setdefault((path, hdu, y2 - y1, x2 - x1), []).append(place)
        images: list[Any] = [None] * len(windows)
        alone = [places[0] for places in same.values() if len(places) == 1]
        if len(alone) > 1:
            found = read_windows([windows[place] for place in alone], fill=self.fill)
            for place, cutout in zip(alone, found):
                images[place] = cutout
        for (path, hdu, *size), places in same.items():
            if len(places) == 1:
                continue
            corners = [windows[place][2:4] for place in places]
            try:
                cutouts = read_cutouts(
                    path, hdu, corners, size, fill=self.fill, device=self.device
                )
            except ValueError:
                # One of them reaches over an edge, where its item is smaller.
                continue
            for place, cutout in zip(places, cutouts.unbind()):
                images[place] = cutout
        return [
            self[i] if image is None else self._item(image)
            for i, image in zip(indices, images)
        ]

    def _window(self, idx: int) -> tuple[Any, Any, int, int, int, int]:
        path, hdu, x1, y1, x2, y2 = self.cutouts[idx]
        path = self.files[self._file_index[str(path)]]
        return path, hdu, int(x1), int(y1), int(x2), int(y2)

    def _item(self, image: torch.Tensor) -> Any:
        if str(self.device) != "cpu":
            image = to_device(image, self.device)
        if self.add_channel_dim and image.ndim == 2:
            image = image.unsqueeze(0)
        return image if self.transform is None else self.transform(image)

    def __repr__(self) -> str:
        return f"FitsCutoutDataset(n={len(self.cutouts)}, device={self.device!r})"


# ---------------------------------------------------------------------------
# make_loader — DataLoader with torchfits collation, seeding and device prefetch
# ---------------------------------------------------------------------------


def _stage_working_set(dataset: Any, where: bool | str | os.PathLike[str]) -> None:
    """``make_loader(stage=...)``: stage ``dataset.files`` and rewrite them."""
    from torchfits import _cache_store
    from torchfits.staging import stage as stage_files

    from .remote import is_remote_url

    files = getattr(dataset, "files", None)
    if not isinstance(files, list) or not files:
        raise TypeError(
            f"make_loader(stage=...) needs a dataset with a non-empty `files` "
            f"list; {type(dataset).__name__} has none"
        )
    if where is True:
        to = getattr(dataset, "cache_dir", None)
        copy_local = to is None and _cache_store.local_tier_root()[0] is not None
    elif where:
        to = Path(os.fspath(where))
        copy_local = True
    else:
        return
    layout = getattr(dataset, "cache_layout", None)
    wanted = [
        f
        for f in files
        if isinstance(f, str)
        and (is_remote_url(f) or (copy_local and os.path.isfile(cfitsio_base_path(f))))
    ]
    if wanted:
        staged = stage_files(wanted, to=to, pin=True, decode=layout or False)
        local = staged.mapping
        dataset.files = [local.get(f, f) if isinstance(f, str) else f for f in files]
    if layout is None:
        return
    # Files read in place still get their decoded entry before the first
    # epoch, so no epoch pays for the decode.
    from torchfits import _decoded

    staged_set = set(wanted)
    cache_dir = getattr(dataset, "cache_dir", None)
    for f in files:
        if not isinstance(f, str) or f in staged_set:
            continue
        file = cfitsio_base_path(f)
        if os.path.isfile(file):
            _decoded.ensure_derived(
                _decoded.origin_of(file, cache_dir=cache_dir),
                layout,
                cache_dir=cache_dir,
                pin=True,
            )


def make_loader(
    dataset: Dataset[Any] | IterableDataset[Any],
    batch_size: int | None = 32,
    shuffle: bool | None = None,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    prefetch_factor: int = 2,
    drop_last: bool = False,
    *,
    device: str | torch.device | None = None,
    device_transform: Callable[[Any], Any] | None = None,
    non_blocking: bool = True,
    prefetch_depth: int = 1,
    pad: bool = False,
    pad_value: float = 0.0,
    bucket_by: Sequence[Any] | Callable[[int], Any] | None = None,
    seed: int | None = None,
    stage: bool | str | os.PathLike[str] = False,
    **loader_kwargs: Any,
) -> DataLoader[Any] | DevicePrefetcher:
    """Create a DataLoader with sensible defaults.

    Parameters
    ----------
    dataset : Dataset or IterableDataset
        A torchfits dataset instance.
    batch_size : int or None
        Batch size. ``None`` disables automatic batching: each sample is
        yielded as the dataset returns it (use it with datasets that already
        yield batches, such as ``as_batches=True``).
    shuffle : bool or None
        Whether to shuffle. By default, map-style datasets are shuffled, unless there is
        a ``sampler=`` or a ``batch_sampler=``.
    num_workers : int
        Number of DataLoader worker processes.
    pin_memory : bool or None
        Pin host batches for faster CPU→GPU transfers. ``None`` (default)
        pins when ``device`` is a CUDA device and CUDA is available.
    prefetch_factor : int
        Prefetch factor for multi-worker loading.
    drop_last : bool
        Drop the last incomplete batch.
    device : str, torch.device or None
        When set, return a :class:`DevicePrefetcher` that yields batches
        already on this device, copying the next batch while the current one
        is used (CUDA copy stream; MPS one batch ahead; CPU pass-through).
        With workers, each batch's small tensors (up to 256 KiB each, such as
        catalog columns) leave the worker in one shared-memory buffer and
        reach the device as views of one copy of it, instead of one transfer
        per tensor.
    device_transform : callable or None
        Applied to each batch on the device after the copy (requires
        ``device``); for ``(payload, label)`` batches it gets the payload.
    non_blocking : bool
        Asynchronous host-to-device copies (with ``device``), but for MPS.
    prefetch_depth : int
        Batches copied ahead of the one in use (with ``device``).
    pad : bool
        Pad variable-shape samples to the batch maximum and return a validity
        mask (see :func:`fits_collate_fn`).
    pad_value : float
        Fill value for padded flux.
    bucket_by : sequence or callable or None
        One hashable key per dataset index (or a function ``index -> key``);
        each batch then holds samples with one key only (see
        :class:`ShapeBucketBatchSampler`). Map-style datasets only.
    seed : int or None
        Seed the shuffle order (and, through it, each worker's ``torch`` /
        ``random`` / NumPy seeds) so a run replays exactly. An iterable dataset
        shuffles with its own ``seed``, and its workers have that one if there is
        none here.
    stage : bool or path
        Stage the dataset's whole working set (its ``files``) before the
        first epoch with :func:`torchfits.stage`, pinned, then point the
        dataset at the local copies. ``True`` stages remote URLs into the
        cache (the dataset's ``cache_dir`` when set) and, when a node-local
        tier is detected, copies filesystem paths there too; a directory
        stages every file into it. Off by default. For a dataset built with
        ``cache_layout=``, each file's decoded cache entry is derived here
        too (pinned), so no epoch decodes.
    **loader_kwargs :
        Passed through to :class:`torch.utils.data.DataLoader`.

    Returns
    -------
    DataLoader, or DevicePrefetcher when ``device`` is set
    """
    # Without automatic batching DataLoader calls collate_fn on each single
    # sample, not on a list of samples, so fits_collate_fn does not apply;
    # keep DataLoader's own per-sample conversion unless one was passed.
    default_collate: Any = None
    if batch_size is not None:
        default_collate = (
            functools.partial(fits_collate_fn, pad=True, pad_value=pad_value)
            if pad
            else fits_collate_fn
        )
    elif pad:
        raise ValueError("pad=True needs automatic batching (batch_size)")
    collate_fn = loader_kwargs.pop("collate_fn", default_collate)
    if device_transform is not None and device is None:
        raise ValueError("device_transform= needs device= (the batch's device)")
    if stage is not False:
        _stage_working_set(dataset, stage)

    is_iterable = isinstance(dataset, IterableDataset)
    if shuffle is None:
        # Map-style datasets shuffle by default. An IterableDataset has its own order,
        # and a sampler decides about it.
        shuffle = not is_iterable and all(
            loader_kwargs.get(name) is None for name in ("sampler", "batch_sampler")
        )

    if isinstance(dataset, _EpochStream):
        seed = dataset._seed_of_workers(seed)
    if seed is not None and "generator" not in loader_kwargs:
        loader_kwargs["generator"] = torch.Generator().manual_seed(int(seed))

    if bucket_by is not None:
        if is_iterable:
            raise ValueError("bucket_by= needs a map-style dataset")
        if batch_size is None:
            raise ValueError("bucket_by= needs a batch_size")
        n = len(dataset)  # type: ignore[arg-type]
        keys = (
            [bucket_by(i) for i in range(n)] if callable(bucket_by) else list(bucket_by)
        )
        if len(keys) != n:
            raise ValueError(f"bucket_by has {len(keys)} keys for {n} samples")
        if seed is not None:
            bucket_seed = int(seed)
        else:
            bucket_seed = int(torch.empty((), dtype=torch.int64).random_().item())
        loader_kwargs["batch_sampler"] = ShapeBucketBatchSampler(
            keys,
            batch_size,
            shuffle=bool(shuffle),
            drop_last=drop_last,
            seed=bucket_seed,
        )
        batch_size, shuffle, drop_last = 1, False, False

    if pin_memory is None:
        pin_memory = (
            device is not None
            and torch.device(device).type == "cuda"
            and torch.cuda.is_available()
        )

    # prefetch_factor is only valid with num_workers > 0
    if num_workers == 0:
        prefetch_factor = None  # type: ignore[assignment]
        if pin_memory and collate_fn is default_collate and collate_fn is not None:
            # Batches are built in this process: stack them straight into
            # pinned memory (one host copy; the DataLoader's pinning and the
            # DevicePrefetcher then leave them as they are).
            collate_fn = functools.partial(collate_fn, pin_memory=True)

    given = {"sampler", "batch_sampler"} & loader_kwargs.keys()
    if shuffle and not is_iterable and not given:
        loader_kwargs["sampler"] = ShuffledSampler(
            dataset,  # type: ignore[arg-type]
            generator=loader_kwargs.get("generator"),
        )
        shuffle = False

    if num_workers > 0 and device is not None:
        # The DevicePrefetcher below unpacks them: a batch's small tensors
        # (catalog columns) reach this process in one shared buffer instead
        # of one transfer each (see torchfits.data._packed).
        if collate_fn is None:
            # DataLoader's own: default_collate when it batches, else
            # default_convert on each sample.
            batching = batch_size is not None or "batch_sampler" in loader_kwargs
            collate_fn = (
                torch.utils.data.default_collate
                if batching
                else torch.utils.data.default_convert
            )
        collate_fn = PackingCollate(collate_fn)

    loader_args: dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
        drop_last=drop_last,
        collate_fn=collate_fn,
    )
    if "batch_sampler" in loader_kwargs:
        # DataLoader refuses batch_size/shuffle/drop_last next to a batch sampler.
        for key in ("batch_size", "shuffle", "drop_last"):
            loader_args.pop(key)
    loader: DataLoader[Any] = DataLoader(dataset, **loader_args, **loader_kwargs)
    if device is None:
        return loader
    return DevicePrefetcher(
        loader,
        device,
        transform=device_transform,
        non_blocking=non_blocking,
        pin_memory=pin_memory,
        depth=prefetch_depth,
    )


__all__ = [
    "BandInfo",
    "CutoutSpec",
    "discover_bands",
    "FitsTensorDataset",
    "FitsTensorIterableDataset",
    "FitsImageDataset",
    "FitsImageIterableDataset",
    "FitsCubeDataset",
    "FitsCubeIterableDataset",
    "FitsSpectrumDataset",
    "FitsSpectrumIterableDataset",
    "FitsTableDataset",
    "FitsTableIterableDataset",
    "FitsCutoutDataset",
    "FitsStagedCutoutIterableDataset",
    "FitsMultiBandDataset",
    "Band",
    "Ext",
    "fits_collate_fn",
    "make_loader",
    "DevicePrefetcher",
    "ShapeBucketBatchSampler",
]
