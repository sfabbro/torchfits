"""Batch FITS image read helpers."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any, Callable

from torchfits import _native

from .._errors import HDUNotFoundError, TruncatedFITSError
from .device import batch_to_device, validate_device
from .paths import coerce_fits_path

if TYPE_CHECKING:
    from torch import Tensor

_KNOWN_BY_TYPE = (
    HDUNotFoundError,
    FileNotFoundError,
    PermissionError,
    TruncatedFITSError,
)


def read_batch(
    read_func: Callable[..., Tensor],
    read_exc_types: tuple[type[BaseException], ...],
    log: logging.Logger,
    file_paths: list[str],
    hdu: int = 0,
    device: str = "cpu",
    *,
    strict: bool = False,
) -> list[Tensor]:
    """Read multiple FITS files in batch.

    Every path is attempted and the returned list is always one tensor per
    input path, in input order. A path that cannot be read raises: a missing
    file (``FileNotFoundError``) or HDU (``HDUNotFoundError``) and a file that ends
    too early (``TruncatedFITSError``) keep their type;
    with ``strict=False`` (the default) any other failure is re-raised as a
    ``RuntimeError`` naming the path and how many files read before it; with
    ``strict=True`` the original exception propagates unchanged.
    """
    file_paths = coerce_fits_path(file_paths)
    if not file_paths:
        return []

    validate_device(device)

    from .paths import guard_fits_path
    from .which_hdu import as_hdu, is_auto, names_no_hdu, which_hdu

    # A path that is refused fails before any file is read.
    for path in file_paths:
        guard_fits_path(path)
        which_hdu(path, hdu)
    hdu = as_hdu(hdu)
    names_one = hdu >= 0 if isinstance(hdu, int) else isinstance(hdu, str)
    try:
        # URLs are read one by one below, each partially (headers and the
        # HDU's bytes only) instead of downloaded whole.
        if names_one and not is_auto(hdu) and all(map(names_no_hdu, file_paths)):
            if str(device).startswith("cuda"):
                there: list[Tensor] | None = _native.bring_images(
                    list(file_paths), hdu, device
                )
                if there is not None:
                    return there
            tensors: list[Tensor] = _native.read_images(list(file_paths), hdu)
            if str(device) != "cpu":
                tensors = batch_to_device(tensors, device)
            return tensors
    except read_exc_types as exc:
        # The batch error names neither the failing path reliably nor its
        # type (a missing file or HDU is a RuntimeError there), and the
        # batch reader serves images only. Re-read per file in both modes:
        # the first path that fails raises what a single read() of it raises
        # (strict=True) and a table HDU reads as it does with strict=False.
        # strict=True used to translate the batch error against *every* path,
        # so a missing file later in the list replaced the real failure.
        log.debug(
            "read_batch: reading all at once failed, falling back per file: %s", exc
        )

    results = []
    for path in file_paths:
        try:
            tensor = read_func(path, hdu=hdu, device=device, return_header=False)
            results.append(tensor)
        except read_exc_types as exc:
            if strict:
                raise
            log.debug("read_batch: %r failed: %s", path, exc, exc_info=True)
            if isinstance(exc, _KNOWN_BY_TYPE):
                # They keep their type (the message already names the path);
                # only the batch position is added.
                exc.add_note(
                    f"read_batch: {len(results)} of {len(file_paths)} files "
                    "read before the failure"
                )
                raise
            raise RuntimeError(
                f"read_batch: failed to read {path!r} ({len(results)} of "
                f"{len(file_paths)} files read before the failure): {exc}"
            ) from exc
    return results


def get_batch_info(file_paths: list[str]) -> dict[str, Any]:
    """Get information about a batch of FITS files.

    ``existing_files`` counts paths present on disk (``os.path.exists``); it does
    not open or validate FITS structure. CFITSIO extended-syntax spellings are
    counted by their base file -- ``read``/``read_batch`` both succeed on
    ``frame.fits[1]``, so the file ``paths.local_read_path`` names (the base
    file, not the filter) is the one checked. URLs are never counted as
    existing. Private/loopback URLs are rejected before the exists scan.
    """
    from .paths import guard_fits_path, local_read_path

    file_paths = coerce_fits_path(file_paths)
    existing_files = 0
    for path in file_paths:
        guard_fits_path(path)
        try:
            # local_read_path, not path: a filter spelling such as
            # "frame.fits[1]" is not a filesystem entry, so os.path.exists
            # reported 0 existing for files that read fine.
            if os.path.exists(local_read_path(path)):
                existing_files += 1
        except OSError:
            continue

    return {"num_files": len(file_paths), "existing_files": existing_files}
