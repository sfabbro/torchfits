"""Whole-file compression of a FITS file (gzip, bzip2, ...), by its first bytes.

Not tile compression (``compress=``), which lives inside the FITS file.
_native decompresses a gzip, bzip2 or Unix compress file whole into memory, and
names the other formats below when it refuses them. The
Python readers stream gzip and bzip2 (:func:`open_wrapped`). An offset into a
wrapped file is not a FITS offset, so in-place edits refuse every wrapper.
"""

from __future__ import annotations

import os
from typing import IO, Optional, Union, cast

# The same magic numbers that CFITSIO recognizes (drvrfile.c).
_MAGIC = {
    b"\x1f\x8b": "gzip",
    b"BZh": "bzip2",
    b"\x1f\x9d": "compress (.Z)",
    b"PK\x03\x04": "zip",
    b"\x1f\x1e": "pack",
    b"\x1f\xa0": "LZH",
}

#: Every magic number above, for ``bytes.startswith``.
WRAPPER_MAGIC = tuple(_MAGIC)

#: The leading bytes :func:`wrapper_of` looks at.
MAGIC_BYTES = 4

#: The wrappers :func:`open_wrapped` reads and writes.
STREAMED = ("gzip", "bzip2")

#: The wrappers that _native decompresses.
READABLE = ("gzip", "bzip2", "compress (.Z)")


def wrapper_of(head: bytes) -> Optional[str]:
    """The wrapper of a file whose first bytes are *head* (``"gzip"``,
    ``"bzip2"``, ``"compress (.Z)"``, ``"zip"``, ``"pack"`` or ``"LZH"``), or
    ``None`` for a file that is not compressed as a whole."""
    if head.startswith(WRAPPER_MAGIC):  # one C-level test for a plain file
        for magic, name in _MAGIC.items():
            if head.startswith(magic):
                return name
    return None


def sniff(path: Union[str, "os.PathLike[str]"]) -> Optional[str]:
    """:func:`wrapper_of` the file at *path* (``OSError`` propagates)."""
    with open(path, "rb", buffering=0) as handle:
        return wrapper_of(handle.read(MAGIC_BYTES))


def open_wrapped(
    path: Union[str, "os.PathLike[str]"], wrapper: Optional[str]
) -> Optional[IO[bytes]]:
    """*path* opened to read what a gzip or bzip2 *wrapper* holds; ``None`` for any
    other *wrapper*."""
    if wrapper == "gzip":
        import gzip

        return cast(IO[bytes], gzip.open(path))
    if wrapper == "bzip2":
        import bz2

        return bz2.open(path)
    return None
