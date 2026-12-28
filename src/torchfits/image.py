"""Images: cutouts from open ones for any framework, and new ones piece by piece.

:func:`open` opens an image, compressed or not, and reads only what a cutout
needs. Its pixels become tensors of PyTorch, or arrays of JAX or NumPy, and
PyTorch is loaded only if they are its own. :func:`cutouts` reads from many open
images at once, and :func:`info` lists the HDUs of a file.

:func:`writer` opens an :class:`ImageWriter` that builds one image HDU section
by section -- row bands, planes of a cube, or boxes anywhere in an
uncompressed image -- without ever holding the whole image, and publishes the
file atomically on a clean close. It is the image counterpart of
:func:`torchfits.table.writer`. In-place updates of an existing file's image
use :func:`torchfits.write_subset`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._image.contents import Hdu, info
from ._image.core import Image, cutouts, keep_unpacked, open
from ._image.tensors import Numbers

if TYPE_CHECKING:
    from ._io_engine.image_stream import ImageWriter, writer

__all__ = [
    "Hdu",
    "Image",
    "ImageWriter",
    "Numbers",
    "cutouts",
    "info",
    "keep_unpacked",
    "open",
    "writer",
]


def __getattr__(name: str) -> Any:
    # The writer takes tensors and loads PyTorch. Whoever only reads does not wait for that.
    if name not in ("ImageWriter", "writer"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from ._io_engine import image_stream

    return globals().setdefault(name, getattr(image_stream, name))


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
