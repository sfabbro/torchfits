"""Problems with known answers, one class per operation. Probes make them, the gate poses them, engines solve them."""

from dataclasses import dataclass

import numpy as np

PADDING = 8  # BL_PADDING in rust/tiles/include/kernels.h


@dataclass
class CellBatch:
    """Cells for `rice_cells`. All of them have n_px pixels.

    `data` holds one stream after the other, each followed by at least PADDING bytes. Several cells can share a stream.
    The answers are None when the streams are damaged and no answer is known.
    """

    bytepix: int
    block: int
    n_px: int
    data: np.ndarray  # uint8
    start: np.ndarray  # int64 [n], where the stream of each cell starts in data
    length: np.ndarray  # uint32 [n], bytes in that stream
    bit: np.ndarray  # uint32 [n], state at the start of each cell
    last: np.ndarray  # int32 [n]
    pixels: np.ndarray | None  # int32 [n, n_px]
    end_bit: np.ndarray | None  # uint32 [n]
    end_last: np.ndarray | None  # int32 [n]


@dataclass
class BoxBatch:
    """Boxes for `hcompress_boxes`, whose pixels go to different places of one array.

    `data` holds the streams as in a CellBatch, and several boxes can share one. The pixels are None when a stream is
    damaged.
    """

    flags: int  # BL_SMOOTH, BL_WIDE
    data: np.ndarray  # uint8
    start: np.ndarray  # int64 [n]
    length: np.ndarray  # uint32 [n]
    tile: np.ndarray  # int32 [n, 2], rows and columns of the tile of each box
    corner: np.ndarray  # int32 [n, 2], (y, x) of the first pixel of the box in its tile
    size: np.ndarray  # int32 [n, 2], height and width of the box
    at: np.ndarray  # int64 [n], where this pixel goes in the array
    pitch: np.ndarray  # int64 [n], pixels from one row to the next in the array
    pixels: np.ndarray | None  # int32, all boxes one after the other, each row by row

    def places(self):
        """The place in the array for each of `pixels`."""
        boxes = zip(self.at.tolist(), self.pitch.tolist(), self.size.tolist(), strict=True)
        return np.concatenate(
            [(at + pitch * np.arange(h)[:, None] + np.arange(w)).ravel() for at, pitch, (h, w) in boxes]
        )

    def room(self):
        """How many pixels the array has. It ends with the last pixel of a box."""
        height, width = self.size.T
        return int((self.at + (height - 1) * self.pitch + width).max())


@dataclass
class ScaleBatch:
    """Stored integers for `to_float32`."""

    stored: np.ndarray  # int32 [n]
    scale: float
    zero: float
    dither: np.ndarray | None  # float32 [n]
    blank: int
    flags: int  # BL_HAS_BLANK, BL_EXACT_ZERO
    values: np.ndarray  # float32 [n]


@dataclass
class CutoutBatch:
    """Cutouts for `image_cutouts`, all of one size and from one image."""

    path: str
    hdu: int
    corners: np.ndarray  # int64 [n, 2], (y, x) of the lowest pixel of each cutout
    height: int
    width: int
    values: np.ndarray | None  # float32 [n, height, width], None when the file is damaged


def boxes_of_cutout(corner, size, tile, shape):
    """The boxes that make up a cutout from an image of this shape, one for each tile that it touches.

    All arguments are arrays (y, x). Returns the tiles as an array of (row, column) in the grid of tiles, and those
    fields of a BoxBatch that say where the boxes are.
    """
    end = corner + size
    rows, columns = (np.arange(a // t, -(-b // t)) for a, b, t in zip(corner, end, tile, strict=True))
    tiles = np.stack(np.meshgrid(rows, columns, indexing="ij"), axis=-1).reshape(-1, 2)
    origin = tiles * tile
    first, last = np.maximum(origin, corner), np.minimum(origin + tile, end)
    return tiles, {
        "tile": np.minimum(tile, shape - origin).astype("i4"),
        "corner": (first - origin).astype("i4"),
        "size": (last - first).astype("i4"),
        "at": (first - corner) @ (size[1], 1),
        "pitch": np.full(len(tiles), size[1]),
    }


def same_bits(a, b):
    """Which elements of two float32 arrays are equal in the sense of the contract: same bits, or both NaN."""
    return (a.view(np.uint32) == b.view(np.uint32)) | (np.isnan(a) & np.isnan(b))
