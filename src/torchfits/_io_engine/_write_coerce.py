"""Coerce ``torchfits.write`` inputs into the HDU lists the writers take.

``write_api._write_new_file`` performs the writes; the functions here only
turn the caller's ``data`` / ``header`` / ``quantize`` into HDUs and raise
the argument errors (``QuantizeError``, ``TypeError``, ``ValueError``,
``NotImplementedError``) before any byte is written.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .._native_arrays import is_tensor
from ..hdu import HDUList, Header, TensorHDU
from ._write_helpers import (
    _header_only_hdu_dict,
    _is_header_only_image_hdu,
    QuantizeError,
    _TableHDUWriteProxy,
    _apply_image_quantize,
    _coerce_compressed_hdu_item,
    _drop_stale_integer_scale_cards,
    _hdu_with_header,
    _image_hdu_dict_for_fits_write,
    _merge_fits_write_header,
    _merged_write_header,
    _ndarray_for_write,
    _ndarray_to_tensor,
    _require_image_hdu_dict_keys,
    _unsigned_image_storage_for_fits_write,
)
from .._numpy import np

HeaderArg = Optional[Header | Dict[str, Any]]

_MULTI_HDU_QUANTIZE = (
    "quantize= is supported for a single image tensor or dict table, "
    "not multi-HDU sequences"
)
_HDULIST_QUANTIZE = (
    "quantize= is ignored for HDUList writes; quantize each "
    "image tensor before assembling the list"
)


def _with_header_on_first(hdus: List[Any], header: HeaderArg) -> List[Any]:
    """Merge the ``header=`` overlay into the first HDU's header."""
    if header and hdus:
        first = hdus[0]
        # A write proxy's header is the one it wrote its columns with (their
        # TZEROn included): the overlay goes on the header it was given.
        base = (
            first._given
            if isinstance(first, _TableHDUWriteProxy)
            else getattr(first, "header", None)
        )
        hdus[0] = _hdu_with_header(first, _merged_write_header(base, header))
    return hdus


def refuse_quantize(quantize: Any) -> None:
    """Raise if it is given for an :class:`HDUList`."""
    if quantize is not None:
        raise QuantizeError(_HDULIST_QUANTIZE)


def hdulist_hdus_for_write(
    data: HDUList, header: HeaderArg, quantize: Any
) -> List[Any]:
    """The HDUs of an :class:`HDUList` for a write that compresses them."""
    refuse_quantize(quantize)
    return _with_header_on_first(list(getattr(data, "_hdus", [])), header)


def compressed_hdus_for_write(
    data: Any, header: HeaderArg, quantize: Any, *, as_table: bool = False
) -> List[Any]:
    """HDUs for a tile-compressed write of a tensor, table, dict or HDU list.

    ``as_table`` marks a column dict made from a table object, which is a
    table even with a column named ``data``.
    """
    if is_tensor(data) or isinstance(data, np.ndarray):
        if isinstance(data, np.ndarray):
            data = _image_payload(data, quantize)
        data, header = _apply_image_quantize(data, header, quantize)
        header = _drop_stale_integer_scale_cards(header, data)
        img, img_header = _unsigned_image_storage_for_fits_write(data)
        return [
            TensorHDU(
                data=img,
                header=_merge_fits_write_header(header, img_header),
            )
        ]
    if isinstance(data, HDUList):
        return hdulist_hdus_for_write(data, header, quantize)
    if isinstance(data, dict):
        if "data" in data and not as_table:
            item: Dict[str, Any] = dict(data)
            _require_image_hdu_dict_keys(item)
            if header:
                item["header"] = _merged_write_header(item.get("header"), header)
            if quantize is not None:
                q_img, q_hdr = _apply_image_quantize(
                    item["data"], item.get("header"), quantize
                )
                item["data"] = q_img
                item["header"] = q_hdr
            return [_coerce_compressed_hdu_item(item)]
        return [_TableHDUWriteProxy(data, header, quantize=quantize)]
    if isinstance(data, (list, tuple)):
        if quantize is not None:
            raise QuantizeError(_MULTI_HDU_QUANTIZE)
        hdus = [_coerce_compressed_hdu_item(item) for item in data]
        return _with_header_on_first(hdus, header)
    raise NotImplementedError(
        "Compressed FITS writing supports tensors, tables, or HDU lists."
    )


def _image_payload(arr: Any, quantize: Any = None) -> Any:
    """A numpy image for the native writer: as is (no torch import), or as
    a tensor when ``quantize=`` must pack it (the quantizer is torch code)."""
    if quantize is not None:
        return _ndarray_to_tensor(arr)
    return _ndarray_for_write(arr)


def image_hdu_dicts_for_write(
    data: Any, header: HeaderArg, quantize: Any
) -> List[Dict[str, Any]]:
    """Native HDU dicts for an uncompressed image write (``write_fits_file``).

    ``data`` is a tensor, an ndarray, an image dict ``{"data", "header"}``
    or an iterable of those (or of objects with a tensor ``.data``); dict
    tables and :class:`HDUList` take their own writers. Numpy images go to
    the native writer as they are, so writing one never imports torch.
    """
    hdus_to_write: List[Dict[str, Any]] = []
    if is_tensor(data):
        hdus_to_write.append(
            _image_hdu_dict_for_fits_write(data, header, quantize=quantize, native=True)
        )

    elif isinstance(data, np.ndarray):
        hdus_to_write.append(
            _image_hdu_dict_for_fits_write(
                _image_payload(data, quantize), header, quantize=quantize, native=True
            )
        )

    elif isinstance(data, dict):
        # Image dict-HDU form: exactly {"data": ..., "header": ...}.
        _require_image_hdu_dict_keys(data)
        payload = data["data"]
        if isinstance(payload, np.ndarray):
            payload = _image_payload(payload, quantize)
        elif not is_tensor(payload):
            raise TypeError("HDU dictionary 'data' must be a torch.Tensor")
        base = (
            _merged_write_header(data.get("header"), header)
            if header
            else data.get("header")
        )
        hdus_to_write.append(
            _image_hdu_dict_for_fits_write(
                payload, base, quantize=quantize, native=True
            )
        )

    elif hasattr(data, "__iter__") and not isinstance(data, str):
        if quantize is not None:
            raise QuantizeError(_MULTI_HDU_QUANTIZE)
        for n, item in enumerate(data):
            overlay = header if (n == 0 and header) else None
            if isinstance(item, dict):
                if "data" in item:
                    _require_image_hdu_dict_keys(item)
                    payload = item["data"]
                    if isinstance(payload, np.ndarray):
                        payload = _ndarray_for_write(payload)
                    if is_tensor(payload) or isinstance(payload, np.ndarray):
                        base = (
                            _merged_write_header(item.get("header"), overlay)
                            if overlay
                            else item.get("header")
                        )
                        hdus_to_write.append(
                            _image_hdu_dict_for_fits_write(payload, base, native=True)
                        )
                    else:
                        raise TypeError("HDU dictionary 'data' must be a torch.Tensor")
                else:
                    raise ValueError("HDU dictionaries must contain a 'data' tensor")
            elif is_tensor(item):
                hdus_to_write.append(
                    _image_hdu_dict_for_fits_write(
                        item,
                        _merged_write_header(None, overlay) if overlay else None,
                        native=True,
                    )
                )
            elif isinstance(item, TensorHDU):
                base = (
                    _merged_write_header(item.header, overlay)
                    if overlay
                    else item.header
                )
                if _is_header_only_image_hdu(item, base):
                    hdus_to_write.append(_header_only_hdu_dict(base, native=True))
                else:
                    from ._hdu_rewrite import _image_write_payload

                    hdus_to_write.append(
                        _image_write_payload(item, header=base, native=True)
                    )
            elif hasattr(item, "data") and is_tensor(item.data):
                base = (
                    _merged_write_header(getattr(item, "header", None), overlay)
                    if overlay
                    else getattr(item, "header", None)
                )
                hdus_to_write.append(
                    _image_hdu_dict_for_fits_write(item.data, base, native=True)
                )
            else:
                raise TypeError(f"Unsupported HDU item type: {type(item).__name__}")
    else:
        raise ValueError(f"Unsupported data type for FITS writing: {type(data)}")

    if not hdus_to_write:
        raise ValueError("At least one writable HDU is required")
    return hdus_to_write
