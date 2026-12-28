"""Table I/O with Arrow as the contract and tensors as one destination.

FITS tables are dataframes on disk. The namespace is ``table`` (FITS name);
destinations are Arrow (``read`` / ``read_arrow``), tensor columns
(``read_torch``), or Polars (``read_polars``).

On the format question: Arrow is the *contract*, not the native representation.
torchfits._native links no libtorch and exposes Python-owned raw column buffers.
Arrow builds arrays from those buffers in Python; explicit tensor destinations
hand the buffers to PyTorch as DLPack capsules
(``torch.utils.dlpack.from_dlpack``), which is the first point PyTorch is
imported. Importing this namespace and using Arrow metadata/data paths
therefore does not load PyTorch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._table.interop import (
    FITSPolarsFrame,
    duckdb_query,
    read_astropy,
    read_polars,
    scan_polars,
    to_astropy,
    to_duckdb,
    to_pandas,
    to_polars,
    write_csv,
    write_ipc,
    write_parquet,
    write_votable,
)
from ._table.read import (
    dataset,
    read,
    read_torch,
    reader,
    scan,
    scan_torch,
    scanner,
    schema,
)
from ._table.grouping import GroupMember, group_members
from ._table.write import write, writer
from ._table.write_stream import TableWriter
from ._table_engine import TABLE_BACKENDS

if TYPE_CHECKING:
    from ._table.mutation import (
        append_rows,
        delete_rows,
        drop_columns,
        insert_column,
        insert_rows,
        rename_columns,
        replace_column,
        update_rows,
    )

# Mutation accepts Arrow/numpy as well as tensor values and has a large
# coercion graph. Keep it behind the explicit mutation call so importing the
# table namespace or using Arrow reads does not initialize the tensor runtime.
_MUTATION_EXPORTS = frozenset(
    {
        "append_rows",
        "delete_rows",
        "drop_columns",
        "insert_column",
        "insert_rows",
        "rename_columns",
        "replace_column",
        "update_rows",
    }
)


def __getattr__(name: str) -> Any:
    if name in _MUTATION_EXPORTS:
        from ._table import mutation

        value = getattr(mutation, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Explicit Arrow synonym of ``read`` (destination-qualified symmetry).
read_arrow = read


def clear_cache() -> None:
    """Clear torchfits I/O caches (no per-table handle cache after Option A)."""
    from .cache import clear_cache as _clear_all

    _clear_all()


__all__ = [
    "TABLE_BACKENDS",
    "TableWriter",
    "append_rows",
    "clear_cache",
    "FITSPolarsFrame",
    "GroupMember",
    "dataset",
    "delete_rows",
    "drop_columns",
    "duckdb_query",
    "group_members",
    "insert_column",
    "insert_rows",
    "read",
    "read_arrow",
    "read_astropy",
    "read_polars",
    "read_torch",
    "reader",
    "rename_columns",
    "replace_column",
    "scan",
    "scan_polars",
    "scan_torch",
    "scanner",
    "schema",
    "to_astropy",
    "to_duckdb",
    "to_pandas",
    "to_polars",
    "update_rows",
    "write",
    "writer",
    "write_csv",
    "write_ipc",
    "write_parquet",
    "write_votable",
]
