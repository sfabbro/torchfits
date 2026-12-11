import os
from typing import TYPE_CHECKING, Any, Dict, cast

import torch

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
    Convert a dictionary of PyTorch tensors to a Polars DataFrame (via PyArrow).

    Same arguments as :func:`to_arrow`; uses :func:`polars.from_arrow` on the
    intermediate table so the result stays Arrow-backed.

    Args:
        rechunk: When True (default False), force Polars to concatenate chunks
            into a single contiguous block.  Leaving False avoids an unnecessary
            copy when the Arrow data is already a single chunk.
    """
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError("Polars is required for to_polars conversion.") from exc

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
    tensors keep their ``(N, repeat)`` shape.
    """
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

    arrow_table = to_arrow(
        data,
        decode_bytes=decode_bytes,
        encoding=encoding,
        strip=strip,
        vla_policy=vla_policy,
        decode_errors=decode_errors,
    )
    return table_to_astropy(arrow_table)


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

    Uses zero-copy ``pa.Array.from_buffers`` over the tensor's NumPy view for
    numeric columns (mutations to the source tensor are visible in the Arrow
    buffer) and pure-Python byte decoding for string columns.

    Args:
        data: Dictionary mapping column names to PyTorch tensors or lists of tensors (VLA).
        decode_errors: How ``decode_bytes=True`` handles a byte the encoding
            cannot decode: ``"strict"`` (raise ``UnicodeDecodeError`` naming
            the column and row), ``"replace"`` or ``"ignore"``.
        time_columns: ``True`` or column names: convert FITS time columns to
            Arrow timestamps from the time keywords of ``header`` (the table
            HDU's header, required with it); see ``torchfits.table.read``.
        header: The table HDU's header, for ``time_columns=``.

    Returns:
        pa.Table: A PyArrow Table containing the data.
    """
    try:
        import pyarrow as pa
    except ImportError:
        raise ImportError("PyArrow is required for to_arrow conversion.") from None

    # Checked once, up front: the old per-column check only fired when a
    # VLA column was actually reached, so a misspelled policy was accepted
    # silently by every table without one -- including through to_polars,
    # which forwards the value here untouched. to_pandas validates its own
    # 'object'/'drop' spelling and maps it below.
    if vla_policy not in ("list", "drop"):
        raise ValueError("vla_policy must be 'list' or 'drop'")
    # Validated up front too (and an unknown encoding refused), like the
    # table readers' decode_errors=.
    encoding = DecodeSpec(encoding, decode_errors)
    from ._table.time_columns import check_spec

    convert_times = check_spec(time_columns)
    if convert_times and header is None:
        raise TypeError(
            "time_columns= needs header=, the table HDU's header (for example "
            "read_torch(path, return_header=True))"
        )

    arrays = []
    names = []

    for key, value in data.items():
        names.append(key)
        if isinstance(value, torch.Tensor):
            if decode_bytes and value.dtype == torch.uint8 and value.dim() == 2:
                # Decode fixed-width byte column to strings (pure Python).
                decoded = _decode_byte_tensor(
                    value, encoding=encoding, strip=strip, column=key
                )
                arrays.append(pa.array(decoded))
            else:
                arrays.append(_tensor_to_arrow_array(value, pa))
        elif isinstance(value, list) and not all(
            isinstance(v, (str, bytes)) or v is None for v in value
        ):
            # Handle VLA (list of tensors). A list of strings is a text
            # column, not variable-length cells: it is kept under 'drop'.
            if vla_policy == "list":
                converted_list = [
                    t.tolist() if isinstance(t, torch.Tensor) else t for t in value
                ]
                arrays.append(pa.array(converted_list))
            elif vla_policy == "drop":
                names.pop()
            else:  # unreachable: vla_policy is checked before the loop
                raise ValueError("vla_policy must be 'list' or 'drop'")
        else:
            arrays.append(pa.array(value))

    table = pa.Table.from_arrays(arrays, names=names)
    if convert_times:
        from ._table.time_columns import convert_time_columns

        table = convert_time_columns(table, header, time_columns)
    return table
