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
import logging
import os
from collections.abc import MutableSequence
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from .._io_engine.device import move_table_columns, to_device
from .datasets import (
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
    _check_return_label,
    _decoded_entry,
    _EpochSeed,
    _label_tensor,
    _EpochStream,
    _resolve_rank_and_world_size,
    discover_bands,
)
from .._worker_threads import share_cpus_in_worker
from .collate import ShapeBucketBatchSampler, fits_collate_fn
from ._packed import PackingCollate
from .multiband import Band, Ext, FitsMultiBandDataset
from .prefetch import DevicePrefetcher
from .remote import resolve_local_path

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FitsTableDataset — row-indexable table catalog
# ---------------------------------------------------------------------------


class _LazyLocalPath:
    """``path``: the source's local copy, resolved -- fetched, for a remote
    source -- on first use. A table read its ``blocks`` cache entry serves
    never uses it, so a pruned download is not fetched again and an offline
    run needs only the entry."""

    _source: str
    _path: str | None

    @property
    def path(self) -> str:
        if self._path is None:
            self._path = resolve_local_path(self._source)
        return self._path

    @path.setter
    def path(self, value: str) -> None:
        self._path = value

    def _shown_path(self) -> str:
        return self._path if self._path is not None else self._source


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
        Mmap policy.
    return_label : bool or None
        ``None`` (default) and ``True`` return ``(row_dict, label)``;
        ``False`` returns the row dict alone (and refuses ``labels``).
    lazy : bool
        Read rows on demand in cached blocks instead of loading the table at
        ``__init__`` (default False). With ``where=`` only the selected row
        numbers are kept in memory. ``mmap="auto"`` reads blocks with the
        buffered reader (one mmap per small block costs more than a pread).
    block_rows : int
        Rows per cached block in lazy mode (default 256).
    cache_blocks : int
        Blocks kept per process in lazy mode, least recently used evicted
        first (default 64).
    row_slice : slice, (start, stop) or None
        Serve only these table rows: a 0-based ``slice(start, stop)`` or
        ``(start, stop)`` pair, as in :func:`torchfits.table.read`. The
        window is applied before ``where=``; ``len(ds)`` and ``labels``
        count the rows it keeps.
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
        path: str,
        hdu: int | str = 1,
        columns: list[str] | None = None,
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
        self.cache_layout = check_layout(cache_layout)
        self._source = str(path)
        self._path, blocks = _table_cache_source(self._source, self.cache_layout)
        self.hdu = hdu
        if blocks is not None and not _blocks_cover(blocks, hdu, columns, where):
            blocks = None  # the entry lacks a needed column: read the file
        # The entry's own HDU index, row count and header: a read it serves
        # needs no copy of the source.
        meta = _blocks_table_meta(blocks, hdu)
        if blocks is None:
            # A tile-compressed table (ZTABLE) is served from its decoded
            # copy, kept for the life of the process (DataLoader workers read
            # it too). A blocks entry that covers the read spares that decode.
            self.path, self.hdu = _localized(self.path, hdu, columns, where, row_slice)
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

        # Read all data once and index by row. The native table reader takes
        # an HDU index and reports a missing one as a bare RuntimeError: look
        # an EXTNAME up first and translate a missing HDU or file into the
        # typed errors every other reader raises (as lazy=True already does).
        from .._io_engine._hdu_lookup import call_with_lookup, resolve_hdu_name

        if meta is not None:
            read_hdu: Any = meta[0]
            window = _table_row_window(None, read_hdu, row_slice, total=meta[1])
        else:
            read_hdu = (
                resolve_hdu_name(self.path, self.hdu)
                if isinstance(self.hdu, str)
                else self.hdu
            )
            window = _table_row_window(self.path, read_hdu, row_slice)
        mapped = (
            _blocks_table_chunk(
                blocks,
                None if meta is not None else self.path,
                read_hdu,
                columns,
                where,
                window,
                header=None if meta is None else meta[2],
            )
            if blocks is not None
            else None
        )
        if mapped is None and blocks is not None:  # the entry went away meanwhile
            self.path, self.hdu = _localized(
                self.path, self.hdu, columns, where, row_slice
            )
            read_hdu = (
                resolve_hdu_name(self.path, self.hdu)
                if isinstance(self.hdu, str)
                else self.hdu
            )
        self._data = (
            _move_table_chunk(mapped, device)
            if mapped is not None
            else call_with_lookup(
                self.path,
                read_hdu,
                lambda: _eager_table_columns(
                    self.path,
                    hdu=read_hdu,
                    columns=self.columns,
                    where=self.where,
                    device=self.device,
                    mmap=self.mmap,
                    window=window,
                ),
            )
        )
        # Two authorities, and which one applies depends on the read:
        #   * the data itself, when a ``where=`` filter or a projection means
        #     the materialised columns are the whole truth;
        #   * the table's own NAXIS2, when the read is unfiltered. A
        #     zero-column BINTABLE materialises no columns at all, so the
        #     data route reported 0 rows for a table torchfits itself opens
        #     as ``num_rows = 6`` -- and ``ds[0]`` then handed back an empty
        #     dict instead of raising IndexError.
        import torchfits as _tf

        data_rows = 0
        for v in self._data.values():
            if isinstance(v, (torch.Tensor, list)):
                data_rows = len(v)
                break
        if self._data:
            self._n_rows = data_rows
        elif window is not None:
            self._n_rows = window[1] - window[0]
        elif meta is not None and mapped is not None:
            self._n_rows = meta[1]
        else:
            self._n_rows = int(_tf.read_nrows(self.path, read_hdu))
        self._init_labels(labels)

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
        if self._lazy_blocks is not None or self.transform is not None:
            return [self[i] for i in indices]
        n = self._n_rows
        for i in indices:
            if not -n <= i < n:
                raise IndexError(f"index {i} out of range for {n} rows")
        if any(not isinstance(v, torch.Tensor) for v in self._data.values()):
            return [self[i] for i in indices]  # VLA / string columns
        return _TableRowBatch(self, list(indices))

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

    __slots__ = ("_dataset", "_indices", "_rows")

    def __init__(self, dataset: FitsTableDataset, indices: list[int]) -> None:
        self._dataset = dataset
        self._indices = indices
        self._rows: list[Any] | None = None

    def _list(self) -> list[Any]:
        rows = self._rows
        if rows is None:
            dataset = self._dataset
            rows = self._rows = [dataset[i] for i in self._indices]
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
        index = torch.tensor(self._indices, dtype=torch.int64)
        cols: dict[str, Any] = {}
        for name, column in ds._data.items():
            # Advanced indexing, not index_select: torch < 2.14 has no
            # index_select kernel for uint16/uint32/uint64 columns.
            cols[name] = column[index.to(column.device)]
        if not ds._return_label:
            return cols
        if ds._labels is None:
            labels = torch.zeros(len(self._indices), dtype=torch.long)
        else:
            labels = torch.tensor(
                [ds._labels[i] for i in self._indices], dtype=torch.long
            )
        return cols, labels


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
        hdu: int | str,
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
        import torchfits

        # *path* is None while the source's copy is not needed yet: *meta*
        # (from the blocks entry) answers the index, row count and header.
        self._source = source
        self._path = path
        self._header = None if meta is None else meta[2]
        if meta is not None:
            hdu = meta[0]
        elif isinstance(hdu, str):
            # The native block reader takes an HDU index.
            from .._io_engine._hdu_lookup import resolve_hdu_name

            hdu = resolve_hdu_name(self.path, hdu)
        self.hdu = hdu
        self.columns = list(columns) if columns else []
        self.device = device
        # One mmap of the whole file per small block costs more than a
        # pread of the block, so "auto" means the buffered reader here.
        self.use_mmap = mmap if isinstance(mmap, bool) else False
        _resolve_table_mmap(mmap)  # validates the value
        self.block_rows = block_rows
        self.cache_blocks = cache_blocks
        self.total_rows = (
            meta[1] if meta is not None else int(torchfits.read_nrows(self.path, hdu))
        )
        # The served rows [first, stop) of the table (row_slice=); blocks stay
        # aligned to absolute table rows.
        window = _table_row_window(None, hdu, row_slice, total=self.total_rows)
        self.first, self.stop = (0, self.total_rows) if window is None else window
        self.row_index: torch.Tensor | None = None
        # A blocks entry (cache_layout="blocks"): blocks are sliced from its
        # mapped columns instead of read from the file, which is then not yet
        # localized (a ZTABLE is decoded only for a read the entry cannot
        # serve; see _localize).
        self.blocks = blocks
        self._unlocalized = blocks is not None
        self.where = where
        self.row_slice = row_slice
        if where is not None:
            self.row_index = self._where_rows(where)
        self._reset()

    def _reset(self) -> None:
        import os
        import threading
        from collections import OrderedDict

        self._blocks: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._mapped: dict[str, Any] | None = None  # this process's mapping

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        for key in ("_blocks", "_lock", "_pid", "_mapped"):
            state.pop(key, None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._reset()

    def __len__(self) -> int:
        if self.row_index is not None:
            return int(self.row_index.numel())
        return self.stop - self.first

    def _where_rows(self, where: str) -> torch.Tensor:
        """0-based table rows selected by *where*, resolved a window at a time."""
        import torchfits
        from .._table._read_schema import _all_table_columns
        from .._table._read_where import _where_mask_for_table
        from .._where import parse_where_expression, where_columns_from_ast

        from .._table import ztable

        header = self._header
        if header is None:
            header = ztable.stored_table_header(self.path, self.hdu)
        pred_cols = where_columns_from_ast(parse_where_expression(where))
        known = {col.name for col in _all_table_columns(header)}
        for name in pred_cols:
            if name not in known:
                raise KeyError(f"Column '{name}' not found")
        mapped = None
        if self.blocks is not None:
            mapped = _mapped_columns(self.blocks, self.hdu, pred_cols)
        if mapped is None:
            self._localize()
        picked: list[torch.Tensor] = []
        step = self._WHERE_WINDOW_ROWS
        for start in range(self.first, self.stop, step):
            n = min(step, self.stop - start)
            chunk = (
                {k: v[start : start + n] for k, v in mapped.items()}
                if mapped is not None
                else _native_table_read(
                    self.path, self.hdu, pred_cols, self.use_mmap, window=(start, n)
                )
            )
            if chunk:
                mask = _where_mask_for_chunk(
                    self._shown_path(), self.hdu, header, chunk, where, pred_cols
                )
            else:
                import numpy as np
                import torchfits.table

                pa_mask: Any = _where_mask_for_table(
                    torchfits.table.read(
                        self.path,
                        hdu=self.hdu,
                        columns=pred_cols,
                        row_slice=(start, start + n),
                        mmap=self.use_mmap,
                    ),
                    where,
                )
                mask = torch.from_numpy(
                    np.asarray(pa_mask.to_numpy(zero_copy_only=False), dtype=bool)
                )
            picked.append(mask.nonzero().flatten() + start)
        if not picked:
            return torch.zeros(0, dtype=torch.int64)
        return torch.cat(picked)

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
        self._localize()
        chunk = _native_table_read(
            self.path, self.hdu, self.columns, self.use_mmap, window=(start, n)
        )
        if chunk:
            return _move_table_chunk(chunk, self.device)
        return _pyarrow_table_columns(
            self.path,
            hdu=self.hdu,
            columns=self.columns or None,
            where=None,
            use_mmap=self.use_mmap,
            device=self.device,
            row_slice=(start, start + n),
        )

    def _localize(self) -> None:
        """Read a tile-compressed table (ZTABLE) from its decoded copy (a
        blocks entry spares that decode until a read it cannot serve)."""
        if not self._unlocalized:
            return
        self.path, self.hdu = _localized(
            self.path, self.hdu, self.columns or None, self.where, self.row_slice
        )
        self._unlocalized = False

    def row(self, idx: int) -> dict[str, Any]:
        """Row *idx* (0-based, after any ``where=`` selection)."""
        import os

        if self._pid != os.getpid():
            self._reset()  # forked: never reuse the parent's cache or lock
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


def _localized(
    path: str, hdu: Any, columns: Any, where: Any, row_slice: Any = None
) -> tuple[str, Any]:
    """``(path, hdu)`` to read: a tile-compressed table's decoded copy (the
    projection's and the predicate's columns, the tiles of *row_slice*; kept
    for the process)."""
    from .._table import ztable

    return ztable.localize(
        path, hdu, columns=columns, where=where, row_slice=row_slice, pin=True
    )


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


def _blocks_cover(entry: str, hdu: Any, columns: Any, where: Any) -> bool:
    """The blocks *entry* holds every column a read of *columns* (``None``:
    all) with ``where=`` needs from table HDU *hdu*, and passes its check (a
    damaged entry is dropped: the read uses the source)."""
    from torchfits import _decoded
    from .._sources.base import IntegrityError

    predicate: list[str] = []
    if where is not None:
        from .._where import parse_where_expression, where_columns_from_ast

        try:
            predicate = where_columns_from_ast(parse_where_expression(where))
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
    if table is None or (not columns and not table.get("complete")):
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


def _blocks_table_columns(
    entry: str, hdu: int, columns: list[str] | None, where: str | None
) -> tuple[dict[str, Any], list[str]] | None:
    """The mapped columns (zero copy) a read of *columns* with ``where=``
    needs from a blocks entry, and the predicate's columns; ``None`` when the
    entry does not hold all of them (read the file)."""
    pred_cols: list[str] = []
    names = list(columns) if columns else None
    if where is not None:
        from .._where import parse_where_expression, where_columns_from_ast

        pred_cols = where_columns_from_ast(parse_where_expression(where))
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
    mask = _where_mask_for_chunk(path, hdu, header, chunk, where, pred_cols)
    chunk = _select_table_rows(chunk, mask)  # a copy of the selected rows
    if columns:
        chunk = {k: v for k, v in chunk.items() if k in columns}
    return chunk


def _blocks_table_chunk(
    entry: str,
    path: str | None,
    hdu: int,
    columns: list[str] | None,
    where: str | None,
    window: tuple[int, int] | None,
    header: Any = None,
) -> dict[str, Any] | None:
    """Rows of a table from its blocks entry, or ``None`` (read the file).
    ``where=`` needs the table's *header*, read from *path* when not given."""
    found = _blocks_table_columns(entry, hdu, columns, where)
    if found is None:
        return None
    if where is not None and header is None:
        from .._table import ztable

        assert path is not None
        header = ztable.stored_table_header(path, hdu)
    return _blocks_rows(*found, path or entry, hdu, header, columns, where, window)


def _table_row_window(
    path: str | None, hdu: int | str, row_slice: Any, total: int | None = None
) -> tuple[int, int] | None:
    """``row_slice=`` of a table dataset as a 0-based ``(start, stop)`` window
    clipped to the table's *total* rows (read from *path* when not given), or
    ``None`` for the whole table."""
    if row_slice is None:
        return None
    import torchfits
    from .._table.utils import _normalize_row_slice

    start_row, num_rows = _normalize_row_slice(row_slice)
    if total is None:
        assert path is not None
        total = int(torchfits.read_nrows(path, hdu))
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


def _eager_table_columns(
    path: str,
    *,
    hdu: int,
    columns: list[str] | None,
    where: str | None,
    device: str,
    mmap: bool | str,
    window: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Load a full table into columnar storage (tensors or python lists).

    ``window`` (a 0-based ``(start, stop)``) reads only those rows; ``where=``
    then selects among them.

    ``where=`` selects rows but never changes the representation: the
    selected rows come back exactly as an unfiltered read returns them
    (stored TNULL sentinels, raw ``uint8`` character bytes, VLA columns as
    lists of tensors -- the representation ``FitsTableIterableDataset``
    yields). Only when the native reader rejects the table does it fall back
    to pyarrow (logged at WARNING), where character columns become ``str``.
    """
    use_mmap = _resolve_table_mmap(mmap)
    col_list = list(columns) if columns else []
    pred_cols: list[str] = []
    drop: set[str] = set()
    header: Any = None
    if where is not None:
        # One read either way: the native predicate scan when it can serve the
        # request, else the projection plus the predicate columns, masked in
        # memory (the predicate columns used to be read a second time).
        import torchfits
        from .._table._read_schema import _all_table_columns
        from .._where import parse_where_expression, where_columns_from_ast

        header = torchfits.read_header(path, hdu)
        pred_cols = where_columns_from_ast(parse_where_expression(where))
        known = {col.name for col in _all_table_columns(header)}
        for name in pred_cols:
            if name not in known:
                raise KeyError(f"Column '{name}' not found")
        pushed = (
            _native_filtered_columns(path, hdu, header, col_list, where, use_mmap)
            if window is None
            else None
        )
        if pushed is not None:
            return _move_table_chunk(pushed, device)
        if col_list:
            drop = {name for name in pred_cols if name not in col_list}
            col_list = list(dict.fromkeys(col_list + pred_cols))
    span = None if window is None else (window[0], window[1] - window[0])
    chunk = _native_table_read(path, hdu, col_list, use_mmap, window=span)
    if chunk:
        if where is not None:
            row_mask = _where_mask_for_chunk(path, hdu, header, chunk, where, pred_cols)
            if drop:
                chunk = {k: v for k, v in chunk.items() if k not in drop}
            chunk = _select_table_rows(chunk, row_mask)
        return _move_table_chunk(chunk, device)
    return _pyarrow_table_columns(
        path,
        hdu=hdu,
        columns=columns,
        where=where,
        use_mmap=use_mmap,
        device=device,
        row_slice=window,
    )


def _native_table_read(
    path: str,
    hdu: int,
    col_list: list[str],
    use_mmap: bool,
    window: tuple[int, int] | None = None,
) -> dict[str, Any] | None:
    """Columns of the table (or of a ``(start, num_rows)`` window, 0-based start)
    from the native reader, or None when it rejects the table."""
    import torchfits._C as cpp
    from torchfits._table._read_scan import _reraise_invalid_geometry

    def read(mmap: bool) -> Any:
        if window is None:
            return cpp.read_fits_table(path, hdu, col_list, mmap)
        return cpp.read_fits_table_rows(
            path, hdu, col_list, window[0] + 1, window[1], mmap
        )

    # Only the native reader's own failures (RuntimeError / OSError, the
    # family _read_scan catches) select a fallback; anything else -- a
    # MemoryError, a binding TypeError -- is a bug and must surface.
    try:
        return dict(read(use_mmap))
    except (RuntimeError, OSError) as exc:
        _reraise_invalid_geometry(exc)
        failure: BaseException | None = exc
        if use_mmap:
            # The mmap reader refuses some layouts (e.g. VLA columns); the
            # handle reader serves them in the same representation the
            # iterable dataset's scan_torch uses (VLA -> list of tensors).
            _log.debug("mmap table read failed for %r, retrying: %s", path, exc)
            try:
                return dict(read(False))
            except (RuntimeError, OSError) as retry_exc:
                _reraise_invalid_geometry(retry_exc)
                failure = retry_exc
        _log.warning(
            "native table read failed for %r (%s); falling back to pyarrow, "
            "which returns character columns as str instead of uint8 bytes",
            path,
            failure,
        )
    return None


def _pyarrow_table_columns(
    path: str,
    *,
    hdu: int,
    columns: list[str] | None,
    where: str | None,
    use_mmap: bool,
    device: str,
    row_slice: tuple[int, int] | None = None,
) -> dict[str, Any]:
    import torchfits.table
    import pyarrow.types as pt

    pa_table = torchfits.table.read(
        path,
        hdu=hdu,
        columns=columns,
        where=where,
        row_slice=row_slice,
        mmap=use_mmap,
    )
    result: dict[str, Any] = {}
    for col_name in pa_table.column_names:
        col = pa_table.column(col_name)
        col_type = col.type
        if (
            pt.is_integer(col_type)
            or pt.is_floating(col_type)
            or pt.is_boolean(col_type)
        ):
            # Writable copy: Arrow buffers are often read-only for torch.from_numpy.
            result[col_name] = torch.as_tensor(
                col.to_numpy(zero_copy_only=False).copy()
            )
            if str(device) != "cpu":
                result[col_name] = to_device(result[col_name], device)
        else:
            result[col_name] = col.to_pylist()
    return result


def _native_filtered_columns(
    path: str,
    hdu: int,
    header: Any,
    columns: list[str],
    where: str,
    use_mmap: bool,
) -> dict[str, Any] | None:
    """*where* served by the native predicate scan, or None when it cannot be.

    The scan (``mmap=True`` only) gathers the selected rows as raw cells, in
    the representation ``read_fits_table`` gives an unfiltered read; requests
    it does not serve exactly (scaled or VLA columns, a predicate beyond a
    conjunction of numeric comparisons) return None for the in-memory mask.
    """
    if not use_mmap:
        return None
    import torchfits._C as cpp
    from .._table._read_where import (
        _native_read_failed,
        _native_where_filters,
        _native_where_output_columns,
    )

    out_cols = _native_where_output_columns(header, columns or None)
    if not out_cols:
        return None
    filters = _native_where_filters(header, where, out_cols, apply_fits_nulls=True)
    if filters is None:
        return None
    try:
        return dict(cpp.read_fits_table_filtered(path, hdu, out_cols, filters, 1, -1))
    except (RuntimeError, OSError, ValueError, TypeError) as exc:
        _native_read_failed(exc)
        return None


def _where_mask_for_chunk(
    path: str,
    hdu: int,
    header: Any,
    chunk: dict[str, Any],
    where: str,
    pred_cols: list[str],
) -> torch.Tensor:
    """Boolean row mask for *where* over an already-read columnar chunk.

    The predicate columns are converted to Arrow the way ``table.read``
    converts them (TNULL is NULL, character columns decoded as strict ASCII)
    and evaluated with its full predicate dialect.
    """
    import numpy as np
    import pyarrow as pa

    from .._string_decode import DecodeSpec
    from .._table._read_schema import (
        _build_fits_metadata,
        _column_tforms_for_decode,
        _is_ascii_table,
        _unsigned_column_dtypes,
    )
    from .._table._read_where import _where_mask_for_table
    from .._table.arrow_convert import _chunk_to_record_batch
    from .._where import parse_where_expression

    pred_set = set(pred_cols)
    try:
        null_meta = _build_fits_metadata(path, hdu, pred_set, header=header)[0]
    except ValueError:
        null_meta = {}
    batch = _chunk_to_record_batch(
        {name: chunk[name] for name in pred_cols if name in chunk},
        True,
        DecodeSpec("ascii", "strict"),
        True,
        null_meta=null_meta,
        apply_fits_nulls=True,
        column_tforms=_column_tforms_for_decode(path, hdu, pred_set, header=header),
        unsigned_dtypes=_unsigned_column_dtypes(path, hdu, pred_set, header=header),
        ascii_table=_is_ascii_table(header),
    )
    # A pyarrow BooleanArray (the annotation says ndarray).
    mask: Any = _where_mask_for_table(
        pa.Table.from_batches([batch]), where, parsed_ast=parse_where_expression(where)
    )
    values = mask.to_numpy(zero_copy_only=False)
    return torch.from_numpy(np.asarray(values, dtype=bool).copy())


def _select_table_rows(chunk: dict[str, Any], row_mask: torch.Tensor) -> dict[str, Any]:
    """Keep the rows of a columnar chunk where *row_mask* is True."""
    keep = row_mask.nonzero().flatten()
    picked = keep.tolist()
    out: dict[str, Any] = {}
    for name, value in chunk.items():
        if isinstance(value, torch.Tensor):
            # Advanced indexing, not index_select: torch < 2.14 has no
            # index_select kernel for uint16/uint32/uint64 columns.
            out[name] = value[keep.to(value.device)]
        elif isinstance(value, list):
            out[name] = [value[i] for i in picked]
        else:
            out[name] = value
    return out


def _row_from_torch_chunk(chunk: dict[str, Any], row_idx: int) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for name, value in chunk.items():
        if isinstance(value, torch.Tensor):
            row[name] = value[row_idx]
        elif isinstance(value, list):
            row[name] = value[row_idx]
        else:
            row[name] = value
    return row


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
    """

    def __init__(
        self,
        path: str,
        hdu: int | str = 1,
        columns: list[str] | None = None,
        where: str | None = None,
        batch_size: int = 65536,
        transform: Callable[..., Any] | None = None,
        device: str = "cpu",
        mmap: bool | str = "auto",
        shuffle_buffer_size: int | None = None,
        seed: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
        *,
        as_batches: bool = False,
        row_slice: slice | tuple[int, int] | None = None,
        cache_layout: str | None = None,
    ) -> None:
        from .._decoded import check_layout

        self.cache_layout = check_layout(cache_layout)
        # (source, local copy): the decoded entry is re-resolved every epoch,
        # so a rewritten source is never served from a stale entry.
        self._cache_source = self._source = str(path)
        self._path, self._blocks_entry = _table_cache_source(
            self._cache_source, self.cache_layout
        )
        self._blocks_meta = _blocks_table_meta(self._blocks_entry, hdu)
        self.hdu = hdu
        self.row_slice = row_slice
        self.columns = columns
        self.where = where
        self.batch_size = batch_size
        self.transform = transform
        self.device = device
        self.mmap = mmap
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        self._epoch_seed = _EpochSeed(seed)
        self.rank = rank
        self.world_size = world_size
        self.as_batches = bool(as_batches)

    def _non_numeric_columns(self) -> set[str]:
        """Character / bit columns that tensor-space batches cannot carry.

        ``scan_torch`` hands character columns back as raw ``uint8`` byte
        matrices, which are indistinguishable by dtype from a genuine ``uint8``
        image column. The schema's ``TFORM`` codes are not ambiguous, so use
        them to make ``as_batches=True`` behave the same on both scanner paths.
        """
        meta = self.__dict__.get("_blocks_meta")
        try:
            import torchfits

            if meta is not None:
                from ..fits_schema import iter_table_columns

                cols = list(iter_table_columns(meta[2]))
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

    def _row_window(self) -> tuple[int, int] | None:
        """This slot's ``(start, stop)`` row window, or None for the whole table."""
        rank, world_size = _resolve_rank_and_world_size(self.rank, self.world_size)
        worker_info = torch.utils.data.get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        num_workers = 1 if worker_info is None else worker_info.num_workers

        total_slots = world_size * num_workers
        slot_id = rank * num_workers + worker_id
        if total_slots <= 1 and self.row_slice is None:
            return None

        import torchfits

        # Read per epoch in the worker, as before row_slice=; not at __init__.
        meta = self.__dict__.get("_blocks_meta")
        total = (
            meta[1]
            if meta is not None
            else int(torchfits.read_nrows(self.path, self.hdu))
        )
        window = _table_row_window(None, self.hdu, self.row_slice, total=total)
        if total_slots <= 1:
            return window
        first, last = (0, total) if window is None else window
        start, stop = _shard_row_range(last - first, slot_id, total_slots)
        return (first + start, first + stop)

    def _generate(self) -> Iterator[dict[str, Any]]:
        cache_source = self.__dict__.get("_cache_source")
        if self.__dict__.get("cache_layout") is not None and cache_source:
            self._source = cache_source
            self._path, self._blocks_entry = _table_cache_source(
                cache_source, self.cache_layout
            )
            self._blocks_meta = _blocks_table_meta(self._blocks_entry, self.hdu)
        window = self._row_window()
        if window is not None and window[1] <= window[0]:
            return

        skipped = self._non_numeric_columns() if self.as_batches else set()

        import torchfits.table

        # where= only selects rows: scan_torch reads each chunk's window once
        # and yields just its matching rows, in the exact representation of an
        # unfiltered scan (natively filtered when the predicate allows it).
        # Absolute row of the next chunk, and the end of the scanned range
        # (looked up lazily): a zero-column BINTABLE (TFIELDS = 0) yields
        # ``{}`` chunks that carry no row count, yet holds NAXIS2 rows, which
        # the map-style FitsTableDataset serves as empty row dicts.
        scan_pos = 0 if window is None else window[0]
        scan_end = None if window is None else window[1]
        chunks = self.__dict__.get("_blocks_entry") and self._blocks_chunks(window)
        if not chunks:
            chunks = torchfits.table.scan_torch(
                self.path,
                hdu=self.hdu,
                columns=self.columns,
                row_slice=window,
                batch_size=self.batch_size,
                mmap=_resolve_table_mmap(self.mmap),
                device=self.device,
                where=self.where,
            )
        for chunk in chunks:
            if not chunk:
                if scan_end is None:
                    meta = self.__dict__.get("_blocks_meta")
                    scan_end = (
                        meta[1]
                        if meta is not None
                        else int(torchfits.read_nrows(self.path, self.hdu))
                    )
                # scan_torch chunks are ``min(batch_size, remaining)`` rows.
                n_rows = max(0, min(self.batch_size, scan_end - scan_pos))
                scan_pos += n_rows
                if n_rows == 0:
                    continue
            else:
                n_rows = next(
                    (
                        v.shape[0] if isinstance(v, torch.Tensor) else len(v)
                        for v in chunk.values()
                        if isinstance(v, (torch.Tensor, list))
                    ),
                    0,
                )
                scan_pos += n_rows
            if self.as_batches:
                if skipped:
                    chunk = {k: v for k, v in chunk.items() if k not in skipped}
                if self.transform is not None:
                    chunk = self.transform(chunk)
                yield chunk
                continue
            for row_idx in range(n_rows):
                row = _row_from_torch_chunk(chunk, row_idx)
                if self.transform is not None:
                    row = self.transform(row)
                yield row

    def _blocks_chunks(self, window: tuple[int, int] | None) -> Iterator[Any] | None:
        """``batch_size`` chunks of the window from the blocks entry (mapped
        columns; ``where=`` applied per chunk), or ``None`` to scan the file."""
        import torchfits

        from .._io_engine._hdu_lookup import resolve_hdu_name
        from .._table import ztable

        meta = self.__dict__.get("_blocks_meta")
        if meta is not None:
            hdu = meta[0]
        else:
            hdu = (
                resolve_hdu_name(self.path, self.hdu)
                if isinstance(self.hdu, str)
                else self.hdu
            )
        found = _blocks_table_columns(
            self.__dict__["_blocks_entry"], hdu, self.columns, self.where
        )
        if found is None:
            return None
        mapped, pred_cols = found
        # A ZTABLE's predicate columns are decoded with the stored table's
        # TFORMs, not the compressed HDU's descriptors.
        header = None
        if self.where:
            header = (
                meta[2]
                if meta is not None
                else ztable.stored_table_header(self.path, hdu)
            )
        if window is not None:
            first, stop = window
        else:
            first = 0
            stop = (
                meta[1]
                if meta is not None
                else int(torchfits.read_nrows(self.path, hdu))
            )

        def chunks() -> Iterator[Any]:
            for start in range(first, stop, self.batch_size):
                part = (start, min(stop, start + self.batch_size))
                rows = _blocks_rows(
                    mapped,
                    pred_cols,
                    self._shown_path(),
                    hdu,
                    header,
                    self.columns,
                    self.where,
                    part,
                )
                if self.where is not None and not any(len(v) for v in rows.values()):
                    continue  # nothing selected here: the file scan skips it too
                yield _move_table_chunk(rows, self.device)

        return chunks()

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if self.shuffle_buffer_size is not None and self.shuffle_buffer_size > 1:
            if self.as_batches:
                raise ValueError(
                    "shuffle_buffer_size requires per-row mode (as_batches=False)"
                )
        return super().__iter__()

    def __repr__(self) -> str:
        return (
            f"FitsTableIterableDataset(path={self._shown_path()!r}, hdu={self.hdu}, "
            f"batch_size={self.batch_size}, as_batches={self.as_batches})"
        )


# ---------------------------------------------------------------------------
# FitsCutoutDataset — patch training from cutout index table
# ---------------------------------------------------------------------------

CutoutSpec = tuple[str, int, int, int, int, int]
"""(path, hdu, x1, y1, x2, y2) half-open [x1,x2)x[y1,y2) exclusive upper bounds (matches read_subset)."""


class FitsCutoutDataset(Dataset[Any]):
    """Map-style dataset for fixed cutouts from one or more FITS images.

    An item is one window, as :func:`torchfits.read_subset` returns it. A
    ``DataLoader`` asks for a whole batch at once, and then all windows of one
    size in one image are read in one call, as with
    :func:`torchfits.read_cutouts`.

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
        cutouts: Sequence[CutoutSpec | tuple[str, int, int, int, int]],
        transform: Callable[..., Any] | None = None,
        device: str = "cpu",
        add_channel_dim: bool = True,
        *,
        fill: float | None = None,
    ) -> None:
        normalized: list[CutoutSpec] = []
        for spec in cutouts:
            if len(spec) == 5:
                path, hdu, x, y, size = spec
                normalized.append((path, hdu, x, y, x + int(size), y + int(size)))
            elif len(spec) == 6:
                normalized.append(tuple(spec))  # type: ignore[arg-type]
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
        self.files = sorted({c[0] for c in self.cutouts})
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

        same: dict[Any, list[int]] = {}
        windows = [self._window(i) for i in indices]
        for place, (path, hdu, x1, y1, x2, y2) in enumerate(windows):
            same.setdefault((path, hdu, y2 - y1, x2 - x1), []).append(place)
        images: list[Any] = [None] * len(windows)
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
        path = self.files[self._file_index[path]]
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
        and (is_remote_url(f) or (copy_local and os.path.isfile(f)))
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
        if isinstance(f, str) and f not in staged_set and os.path.isfile(f):
            _decoded.ensure_derived(
                _decoded.origin_of(f, cache_dir=cache_dir),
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
        Whether to shuffle.  Defaults to True for map-style datasets.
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
        Asynchronous host-to-device copies (with ``device``).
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
        ``random`` / NumPy seeds) so a run replays exactly.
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
        # Map-style datasets shuffle by default; IterableDataset must not
        shuffle = not is_iterable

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
