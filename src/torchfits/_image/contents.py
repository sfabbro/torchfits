"""What is in a FITS file, for choosing an HDU: `torchfits.image.info`."""

from __future__ import annotations

import ctypes
import io
import os
import sys
from typing import NamedTuple

from . import core
from .. import _posix
from .._io_engine.paths import coerce_fits_path
from .._io_engine.which_hdu import whole_file

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import IO, Any

KINDS = {
    "IMAGE": "image",
    "BINARY_TABLE": "table",
    "ASCII_TABLE": "ascii table",
    "RANDOM_GROUPS": "random groups",
}


class Hdu(NamedTuple):
    """One HDU of a file.

    number: counted from 0, as `torchfits.open_image` wants it
    name: EXTNAME, or HDUNAME if there is only that, or None
    version: EXTVER, which is 1 in a header without it
    kind: "image", "table", "ascii table", or "random groups"
    shape: the sides of an image, the fastest axis last, and nothing for one without
        pixels. The rows and columns of a table
    type: the type that can hold all values of an image, as in `Image.dtype`. None for
        other HDUs, and for an image that `torchfits.open_image` cannot read
    compression: the codec of a compressed image, such as "RICE_1", or those of the
        columns of a compressed table, such as "GZIP_2, RICE_1". None without
        compression
    """

    number: int
    name: str | None
    version: int
    kind: str
    shape: tuple[int, ...]
    type: str | None
    compression: str | None

    def __str__(self) -> str:
        """A line for people."""
        name = (
            ""
            if self.name is None
            else self.name
            if self.version == 1
            else f"{self.name}, {self.version}"
        )
        name = "".join(letter if letter.isprintable() else "?" for letter in name)
        if self.kind.endswith("table"):
            what = "{} rows, {} columns".format(*self.shape)
        else:
            what = " x ".join(map(str, self.shape)) or "no pixels"
        return f"{self.number:4}  {name:24} {self.kind:14} {what:24} {self.type or '':8} {self.compression or ''}".rstrip()


def info(path: str | os.PathLike[str] | IO[bytes] | Any) -> list[Hdu]:
    """All HDUs of a file.

    This reads their headers, and the tables of compressed images.

    If one of them is damaged, nobody knows what follows, and the `OSError` says what is
    wrong and lists those before it.

    path: the name of a FITS file, a file that is open for reading in binary mode, or
        the bytes of a file, as in `torchfits.open_image`. If gzip or bzip2 has packed
        the whole file, all of it is unpacked once.
    """
    from torchfits import _native

    if isinstance(path, (str, os.PathLike)):
        path = whole_file(coerce_fits_path(path), "torchfits.image.info")
    path = path.getvalue() if isinstance(path, io.BytesIO) else path
    opened = core.source_of(path)
    source: str | bytes
    if isinstance(opened, str):
        source = name = opened  # the second one is for errors
    elif isinstance(opened, int):
        name = str(getattr(path, "name", path))
        source = f"/dev/fd/{opened}"  # which every system but Windows has for it
        if sys.platform == "win32":
            is_named = os.path.exists(name) and os.path.samestat(
                os.stat(name), os.fstat(opened)
            )
            size = os.fstat(opened).st_size
            source = name if is_named else _posix.pread_all(opened, size, 0)
    elif isinstance(path, bytes):
        source, name = path, ""
    else:
        source, name = ctypes.string_at(opened.address, opened.size), ""
    try:
        found, wrong = _native.contents(source)
    except (RuntimeError, ValueError) as why:
        if isinstance(source, str):
            os.stat(source)  # raises FileNotFoundError or PermissionError
        found, wrong = [], str(why)
    hdus = [
        Hdu(number, title, version, KINDS[kind], tuple(shape), dtype, codec)
        for number, (title, version, kind, shape, dtype, codec) in enumerate(found)
    ]
    if wrong is None:
        return hdus
    if isinstance(source, str):
        wrong = wrong.replace(source, name)
    raise OSError(
        "\n".join([f"{wrong}. Before it are:", *map(str, hdus)] if hdus else [wrong])
    )
