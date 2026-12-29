"""Low-level deterministic FITS image reads."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Sequence, Tuple, Union

from torchfits import _native

from .._native_arrays import LazyModule

if TYPE_CHECKING:
    import torch
    from torch import Tensor
else:
    # Torch-free at import: inside ``_native_arrays.numpy_export()`` a read
    # returns numpy (the CLI's pixel-moving commands never load torch).
    torch = LazyModule("torch")

from .._hdu.card import Card
from ..hdu import Header
from .device import (
    batch_to_device as batch_to_device,
    to_device as to_device,
    validate_device as validate_device,
)
from ._hdu_lookup import (
    call_with_lookup,
    raise_hdu_index_error,
    raise_lookup_failures,
)
from .one_version import of_one_version
from .paths import (
    coerce_fits_path,
    guard_fits_path,
    is_remote_read_url,
)
from .which_hdu import is_auto, which_hdu


def validate_read_image_args(
    path: str, hdu: int | str | tuple[str, int], mmap: bool, device: str
) -> None:
    """Validate arguments for low-level read_image."""
    if not isinstance(path, str) or not path:
        raise ValueError("path must be a non-empty string")
    if not isinstance(hdu, (int, str)):
        raise ValueError("hdu must be an integer or string")
    if isinstance(hdu, int) and hdu < 0:
        raise_hdu_index_error(path, hdu)
    if not isinstance(mmap, bool):
        raise ValueError("read_image requires explicit mmap=True/False")
    validate_device(device)


def _read_images_and_headers(
    path: str, hdus: Sequence[Any], raw_scale: bool = False
) -> tuple[list[Tensor], list[Header]]:
    """The images in some HDUs, and their headers as ``read_header`` gives them.

    All from one version of the file, which another program can replace at any time.
    """
    return _native.read_images_and_headers(
        path, list(hdus), Header, Card, raw=raw_scale
    )


def read_image(
    path: str,
    hdu: int | str | tuple[str, int] = 0,
    device: str = "cpu",
    mmap: bool = True,
    fp16: bool = False,
    bf16: bool = False,
    raw_scale: bool = False,
    return_header: bool = False,
    fallback_get_header: Callable[[str, Any], Header] | None = None,
) -> Union[Tensor, Tuple[Tensor, Header]]:
    """Read image data through a direct low-level path."""
    path, hdu = which_hdu(coerce_fits_path(path), hdu)
    if is_auto(hdu) and isinstance(path, str):
        from .hdu_api import chosen_hdu

        guard_fits_path(path)
        hdu = chosen_hdu(path, hdu)
    validate_read_image_args(path, hdu, mmap, device)
    guard_fits_path(path)
    if is_remote_read_url(path):
        from .remote_partial import localize_read, read_fetched

        return read_fetched(
            lambda: localize_read(path, hdu, mode="image"),
            lambda path, hdu: _read_image(
                path,
                hdu,
                device,
                fp16,
                bf16,
                raw_scale,
                return_header,
                fallback_get_header,
            ),
        )
    return _read_image(
        path, hdu, device, fp16, bf16, raw_scale, return_header, fallback_get_header
    )


def _read_image(
    path: str,
    hdu: Any,
    device: str,
    fp16: bool,
    bf16: bool,
    raw_scale: bool,
    return_header: bool,
    fallback_get_header: Callable[[str, Any], Header] | None,
) -> Union[Tensor, Tuple[Tensor, Header]]:
    """:func:`read_image` for a local file."""

    def read() -> tuple[Tensor, Header | None]:
        if return_header and fallback_get_header is None:
            images, headers = _read_images_and_headers(path, [hdu], raw_scale)
            return images[0], headers[0]
        there = (
            device if str(device).startswith("cuda") and not (fp16 or bf16) else None
        )
        return _native.read_image(path, hdu, raw=raw_scale, device=there), None

    if fallback_get_header is None or not return_header:
        data, header = call_with_lookup(path, hdu, read, expect="image")
    else:
        get_header = fallback_get_header

        def read_both() -> tuple[Tensor, Header]:
            image, _ = call_with_lookup(path, hdu, read, expect="image")
            return image, get_header(path, hdu)

        data, header = of_one_version(path, read_both)

    if fp16:
        data = data.to(torch.float16)
    elif bf16:
        data = data.to(torch.bfloat16)

    if str(device) != "cpu" and data.device.type == "cpu":
        data = to_device(data, device)

    return data if header is None else (data, header)


def read_hdus(
    path: str,
    hdus: Sequence[int | str | tuple[str, int]],
    *,
    device: str = "cpu",
    mmap: bool | str = "auto",
    return_header: bool = False,
) -> Any:
    """Read multiple image HDUs from one file in one native call."""
    path = coerce_fits_path(path)
    if not isinstance(path, str):
        raise ValueError("path must be a string")
    guard_fits_path(path)
    if not isinstance(hdus, (list, tuple)) or len(hdus) == 0:
        raise ValueError("hdus must be a non-empty list/tuple of HDU indices or names")
    places = [which_hdu(path, hdu) for hdu in hdus]
    path, hdus = places[0][0], [hdu for _, hdu in places]
    validate_device(device)
    if not isinstance(mmap, bool) and not (
        isinstance(mmap, str) and mmap.strip().lower() == "auto"
    ):
        raise ValueError("mmap must be bool or 'auto'")
    if is_remote_read_url(path) and all(
        isinstance(h, (int, str)) and not isinstance(h, bool) for h in hdus
    ):
        from .remote_partial import localize_read, read_fetched

        return read_fetched(
            lambda: localize_read(path, list(hdus), mode="image"),
            lambda path, hdus: _read_hdus(path, hdus, device, return_header),
        )
    return _read_hdus(path, hdus, device, return_header)


def _read_hdus(path: str, hdus: list[Any], device: str, return_header: bool) -> Any:
    """:func:`read_hdus` for a local file."""
    for hdu in hdus:
        if not isinstance(hdu, (int, str)):
            raise ValueError("each item in hdus must be an int or str")
        if isinstance(hdu, int) and hdu < 0:
            raise_hdu_index_error(path, hdu)

    headers: list[Header] = []
    try:
        if return_header:
            data, headers = _read_images_and_headers(path, hdus)
        else:
            data = _native.read_hdus(path, hdus)
    except Exception as exc:
        raise_lookup_failures(path, hdus, exc)
        raise
    if str(device) != "cpu":
        data = batch_to_device(data, device)
    return (data, headers) if return_header else data
