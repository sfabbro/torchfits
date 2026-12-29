import os
from typing import TYPE_CHECKING, Any, Dict, cast

import torch
from torchfits import _native

from ._string_decode import DecodeSpec
from ._string_decode import decode_byte_tensor as _decode_byte_tensor
from ._tensor_buffer import tensor_to_arrow_array as _tensor_to_arrow_array

if TYPE_CHECKING:
    from ._table.time_columns import TimeColumnsSpec
    import pandas as pd
    import polars as pl
    import pyarrow as pa


# -- public interop functions ----------------------------------------------------


def to_pandas(
    data: Dict[str, Any],
    decode_bytes: bool = False,
    encoding: str = "ascii",
    strip: bool = True,
    vla_policy: str = "object",
    *,
    decode_errors: str = "strict",
    time_columns: "TimeColumnsSpec" = None,
    header: Any = None,
) -> "pd.DataFrame":
    """
    Convert a dictionary of PyTorch tensors to a Pandas DataFrame.

    Routes through :func:`to_arrow` then ``pyarrow.Table.to_pandas`` so no
    numpy hop is required.  Zero-copy is used where possible for numeric
    columns.

    Args:
        data: Dictionary mapping column names to PyTorch tensors or lists of tensors (VLA).
        decode_errors: How ``decode_bytes=True`` handles a byte the encoding
            cannot decode: ``"strict"`` (raise ``UnicodeDecodeError`` naming
            the column and row), ``"replace"`` or ``"ignore"``.

    Returns:
        pd.DataFrame: A Pandas DataFrame containing the data.
    """
    try:
        import pandas as pd  # noqa: F401
    except ImportError:
        raise ImportError("Pandas is required for to_pandas conversion.") from None

    # Map pandas VLA policies to Arrow VLA policies.
    if vla_policy == "object":
        arrow_vla = "list"
    elif vla_policy == "drop":
        arrow_vla = "drop"
    else:
        raise ValueError("vla_policy must be 'object' or 'drop'")
    arrow_table = to_arrow(
        data,
        decode_bytes=decode_bytes,
        encoding=encoding,
        strip=strip,
        vla_policy=arrow_vla,
        decode_errors=decode_errors,
        time_columns=time_columns,
        header=header,
    )
    from ._table.interop import _pandas_with_time_scales

    return _pandas_with_time_scales(arrow_table, {})


def to_polars(
    data: Dict[str, Any],
    decode_bytes: bool = False,
    encoding: str = "ascii",
    strip: bool = True,
    vla_policy: str = "list",
    *,
    rechunk: bool = False,
    decode_errors: str = "strict",
    time_columns: "TimeColumnsSpec" = None,
    header: Any = None,
) -> "pl.DataFrame":
    """
    Convert a dictionary of PyTorch tensors to a Polars DataFrame.

    Same arguments as :func:`to_arrow`. Polars uses the numbers where they are, as
    Arrow does. Only columns with something else than numbers go through PyArrow.

    Args:
        rechunk: When True (default False), force Polars to concatenate chunks
            into a single contiguous block.  Leaving False avoids an unnecessary
            copy when the Arrow data is already a single chunk.
    """
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError("Polars is required for to_polars conversion.") from exc

    _, convert_times = _check_options(
        vla_policy, encoding, decode_errors, time_columns, header
    )
    numbers = _numbers_of(data, decode_bytes)
    if len(numbers) == len(data) and not convert_times:
        rows = _native.tensors_to_arrow(numbers)
        if rows is not None:
            return pl.DataFrame(rows)
    return cast(
        "pl.DataFrame",
        pl.from_arrow(
            to_arrow(
                data,
                decode_bytes=decode_bytes,
                encoding=encoding,
                strip=strip,
                vla_policy=vla_policy,
                decode_errors=decode_errors,
                time_columns=time_columns,
                header=header,
            ),
            rechunk=rechunk,
        ),
    )


def to_astropy(
    data: Dict[str, Any] | str | os.PathLike[str],
    decode_bytes: bool = False,
    encoding: str = "ascii",
    strip: bool = True,
    vla_policy: str = "list",
    *,
    decode_errors: str = "strict",
) -> Any:
    """Convert a dictionary of PyTorch tensors, or a FITS table path, to Astropy.

    A file path (``str`` or ``os.PathLike``) uses
    :func:`torchfits.table.to_astropy` (MaskedColumn / TUNIT).
    A tensor dict is a numpy Table without FITS TNULL/TUNIT metadata; Arrow
    nulls become :class:`astropy.table.MaskedColumn` and fixed-size vector
    tensors keep their ``(N, repeat)`` shape. The table has copies of the numbers.
    """
    from torchfits._table.interop import arrow_to_astropy
    from torchfits._table.interop import to_astropy as table_to_astropy

    if isinstance(data, (str, os.PathLike)):
        # A file's string columns are always decoded; ``encoding``, ``strip``
        # and ``decode_errors`` apply to them as in torchfits.table.read.
        return table_to_astropy(
            os.fspath(data),
            encoding=encoding,
            strip=strip,
            decode_errors=decode_errors,
        )

    # _native copies the numbers of all columns at once, into memory that it has had
    # before. Astropy would do it one by one, and each time wait for new memory.
    numbers = _numbers_of(data, decode_bytes)
    copies = _native.copy_tensors(
        [column.detach().cpu().contiguous() for column in numbers.values()]
    )
    arrow_table = to_arrow(
        {**data, **dict(zip(numbers, copies))},
        decode_bytes=decode_bytes,
        encoding=encoding,
        strip=strip,
        vla_policy=vla_policy,
        decode_errors=decode_errors,
    )
    # Arrow uses arrays of NumPy where they are, and makes everything else anew.
    own = all(isinstance(column, (torch.Tensor, list)) for column in data.values())
    return arrow_to_astropy(arrow_table, {}, own=own)


def _check_options(
    vla_policy: str,
    encoding: str,
    decode_errors: str,
    time_columns: "TimeColumnsSpec",
    header: Any,
) -> tuple[DecodeSpec, bool]:
    """Refuse a wrong option also if no column needs it. The answer is how to
    decode text, and whether there are times to convert."""
    if vla_policy not in ("list", "drop"):
        raise ValueError("vla_policy must be 'list' or 'drop'")
    spec = DecodeSpec(encoding, decode_errors)
    from ._table.time_columns import check_spec

    convert_times = check_spec(time_columns)
    if convert_times and header is None:
        raise TypeError(
            "time_columns= needs header=, the table HDU's header (for example "
            "read_torch(path, return_header=True))"
        )
    return spec, convert_times


def _is_text(column: Any, decode_bytes: bool) -> bool:
    """Whether a tensor has the bytes of texts, which somebody wants decoded."""
    return bool(decode_bytes and column.dtype == torch.uint8 and column.dim() == 2)


def _are_texts(column: list[Any]) -> bool:
    """Whether a list has texts, and not the cells of a column with variable length."""
    return all(isinstance(cell, (str, bytes)) or cell is None for cell in column)


def _numbers_of(data: Dict[str, Any], decode_bytes: bool) -> Dict[str, torch.Tensor]:
    """The tensors that stay numbers."""
    return {
        name: column
        for name, column in data.items()
        if isinstance(column, torch.Tensor) and not _is_text(column, decode_bytes)
    }


def to_arrow(
    data: Dict[str, Any],
    decode_bytes: bool = False,
    encoding: str = "ascii",
    strip: bool = True,
    vla_policy: str = "list",
    *,
    decode_errors: str = "strict",
    time_columns: "TimeColumnsSpec" = None,
    header: Any = None,
) -> "pa.Table":
    """
    Convert a dictionary of PyTorch tensors to a PyArrow Table.

    Arrow uses numbers where they are, so mutations to the source tensor are
    visible in the table. Truth values and texts are copies.

    Args:
        data: Dictionary mapping column names to PyTorch tensors or lists of tensors (VLA).
        decode_errors: How ``decode_bytes=True`` handles a byte the encoding
            cannot decode: ``"strict"`` (raise ``UnicodeDecodeError`` naming
            the column and row), ``"replace"`` or ``"ignore"``.
        time_columns: ``True`` or column names: convert FITS time columns to
            Arrow timestamps from the time keywords of ``header`` (the table
            HDU's header, required with it); see ``torchfits.table.read``.
        header: The table HDU's header, for ``time_columns=`` and for the places of
            the texts in cells that have several.

    Returns:
        pa.Table: A PyArrow Table containing the data.
    """
    try:
        import pyarrow as pa
    except ImportError:
        raise ImportError("PyArrow is required for to_arrow conversion.") from None

    encoding, convert_times = _check_options(
        vla_policy, encoding, decode_errors, time_columns, header
    )

    # All of them in one call takes much less time than one call for each. It is None
    # if there is something to do or to say about one of them.
    numbers = _numbers_of(data, decode_bytes)
    rows = _native.tensors_to_arrow(numbers)
    if rows is not None and len(numbers) == len(data):
        table = pa.table(rows)
    else:
        from ._table._cell_shape import widths_of_texts

        widths = {} if header is None else widths_of_texts(header)
        columns = {}
        if rows is not None:
            columns = dict(zip(numbers, pa.record_batch(rows).columns))
        arrays = []
        names = []
        for key, value in data.items():
            if (
                isinstance(value, list)
                and vla_policy == "drop"
                and not _are_texts(value)
            ):
                continue
            names.append(key)
            if key in columns:
                arrays.append(columns[key])
            elif isinstance(value, torch.Tensor):
                if _is_text(value, decode_bytes):
                    # Decode fixed-width byte column to strings (pure Python).
                    # Without the header, a zero may end one text of several.
                    each = 1 if header is None else widths.get(key)
                    value = _decode_byte_tensor(
                        value, encoding=encoding, strip=strip, column=key, each=each
                    )
                    arrays.append(pa.array(value))
                else:
                    arrays.append(_tensor_to_arrow_array(value, pa))
            else:
                if isinstance(value, list):
                    value = [
                        t.tolist() if isinstance(t, torch.Tensor) else t for t in value
                    ]
                arrays.append(pa.array(value))
        table = pa.Table.from_arrays(arrays, names=names)
    if convert_times:
        from ._table.time_columns import convert_time_columns

        table = convert_time_columns(table, header, time_columns)
    return table
