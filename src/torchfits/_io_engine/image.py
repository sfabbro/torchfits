"""Low-level deterministic FITS image reads."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Sequence, Tuple, Union

import torchfits._C as _cpp

from .._native_arrays import LazyModule

if TYPE_CHECKING:
    import torch
    from torch import Tensor
else:
    # Torch-free at import: inside ``_native_arrays.numpy_export()`` a read
    # returns numpy (the CLI's pixel-moving commands never load torch).
    torch = LazyModule("torch")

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
    resolve_hdu_name,
)
from .paths import (
    coerce_fits_path,
    guard_fits_path,
    is_remote_read_url,
)


def validate_read_image_args(
    path: str, hdu: int | str, mmap: bool, device: str
) -> None:
    """Validate arguments for low-level read_image."""
    if not isinstance(path, str) or not path:
        raise ValueError("path must be a non-empty string")
    if not isinstance(hdu, (int, str)):
        raise ValueError("hdu must be an integer or string")
    if isinstance(hdu, int) and hdu < 0:
        raise_hdu_index_error(path, hdu)
    if isinstance(hdu, str) and hdu.strip().lower() == "auto":
        # "auto" is the autodetect sentinel accepted by read()/read_header();
        # read_image()/read_tensor() require an explicit HDU index or name.
        raise ValueError(
            "read_tensor requires an explicit non-negative integer HDU index "
            "or a named EXTNAME (got hdu='auto'); use read() for autodetection"
        )
    if not isinstance(mmap, bool):
        raise ValueError("read_image requires explicit mmap=True/False")
    validate_device(device)


def read_image(
    path: str,
    hdu: int | str = 0,
    device: str = "cpu",
    mmap: bool = True,
    fp16: bool = False,
    bf16: bool = False,
    raw_scale: bool = False,
    return_header: bool = False,
    fallback_get_header: Callable[[str, int], Header] | None = None,
) -> Union[Tensor, Tuple[Tensor, Header]]:
    """Read image data through a direct low-level path."""
    path = coerce_fits_path(path)
    validate_read_image_args(path, hdu, mmap, device)
    guard_fits_path(path)
    if is_remote_read_url(path):
        from .remote_partial import localize_read

        path, hdu = localize_read(path, hdu, mode="image")

    if isinstance(hdu, str):
        hdu = resolve_hdu_name(path, hdu)

    data = call_with_lookup(
        path, hdu, lambda: _cpp.read_full(path, hdu, raw=raw_scale), expect="image"
    )

    if fp16:
        data = data.to(torch.float16)
    elif bf16:
        data = data.to(torch.bfloat16)

    if str(device) != "cpu" and data.device.type == "cpu":
        data = to_device(data, device)

    if return_header:
        # Prefer the typed getter. read_header_dict() hands back raw CFITSIO
        # strings, so using it first made read_tensor(..., return_header=True)
        # report '17'/'T'/'2.5' for a file whose read_header() reports
        # 17/True/2.5 -- same file, same process, different types.
        if fallback_get_header is not None:
            return data, fallback_get_header(path, hdu)
        return data, Header(_cpp.read_header_dict(path, hdu))
    return data


def read_hdus(
    path: str,
    hdus: Sequence[Union[int, str]],
    *,
    device: str = "cpu",
    mmap: bool | str = "auto",
    return_header: bool = False,
    fallback_get_header: Callable[[str, int], Header] | None = None,
) -> Any:
    """Read multiple image HDUs from one file in one native call."""
    path = coerce_fits_path(path)
    if not isinstance(path, str):
        raise ValueError("path must be a string")
    guard_fits_path(path)
    if not isinstance(hdus, (list, tuple)) or len(hdus) == 0:
        raise ValueError("hdus must be a non-empty list/tuple of HDU indices or names")
    validate_device(device)
    if not isinstance(mmap, bool) and not (
        isinstance(mmap, str) and mmap.strip().lower() == "auto"
    ):
        raise ValueError("mmap must be bool or 'auto'")
    if is_remote_read_url(path) and all(
        isinstance(h, (int, str)) and not isinstance(h, bool) for h in hdus
    ):
        from .remote_partial import localize_read

        path, localized = localize_read(path, list(hdus), mode="image")
        hdus = list(localized)

    resolved_hdus: list[int] = []
    for hdu in hdus:
        if isinstance(hdu, int):
            if hdu < 0:
                raise_hdu_index_error(path, hdu)
            resolved_hdus.append(int(hdu))
            continue
        if isinstance(hdu, str):
            resolved_hdus.append(resolve_hdu_name(path, hdu))
            continue
        raise ValueError("each item in hdus must be an int or str")

    try:
        data = _cpp.read_hdus_batch(path, resolved_hdus)
    except Exception as exc:
        raise_lookup_failures(path, resolved_hdus, exc)
        raise
    if len(data) != len(resolved_hdus):
        # Never pair tensors with the wrong headers.
        raise RuntimeError(
            f"read_hdus_batch returned {len(data)} of {len(resolved_hdus)} "
            f"results for {path!r} hdus={resolved_hdus}"
        )
    if str(device) != "cpu":
        data = batch_to_device(data, device)

    if not return_header:
        return data

    if fallback_get_header is not None:
        headers = [fallback_get_header(path, hdu_num) for hdu_num in resolved_hdus]
    else:
        # Raw-dict last resort: only reached when the caller supplied no typed
        # getter. Values here are CFITSIO strings, not real header types.
        headers = [
            Header(_cpp.read_header_dict(path, hdu_num)) for hdu_num in resolved_hdus
        ]
    return data, headers
