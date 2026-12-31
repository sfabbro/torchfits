"""The functions of the crates in `rust`. They can change in every version.

An array is what `set_library` asks for: a tensor of PyTorch, an array of JAX or NumPy,
    or an `Array`. This file does
not import any of them, so arrays are `Any` here.

All corners here are (x, y): the first column, and then the first row, both counted from
0. The images and cutouts that come out have the axes rows and columns, as always in
Python. `torchfits.open_image` and `torchfits.image.cutouts` differ: their corners are (y, x).

What is there of a file that was cut can be read. If the file was packed as a whole,
with gzip or bzip2, its checksum is missing too. Then whatever opens it gives a
`UserWarning`, once for each version of the file.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from os import PathLike
from types import TracebackType
from typing import Any, Literal, Self, TypeAlias, TypeVar, final

_Array: TypeAlias = Any
# An HDU by its number or its name.
_Hdu: TypeAlias = int | str | tuple[str, int]
# `st_dev`, `st_ino`, `st_size`, `st_mtime_ns` and `st_ctime_ns`.
_Version: TypeAlias = tuple[int, int, int, int, int]
# What `torchfits.where.parse_where_expression` returns.
_Where: TypeAlias = tuple[Any, ...]
_Library: TypeAlias = Literal["torch", "jax", "numpy"]

_Header = TypeVar("_Header")
_Card = TypeVar("_Card")

@final
class Array:
    def __dlpack__(
        self,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...
    @property
    def address(self) -> int: ...
    @property
    def dtype(self) -> str: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def shape(self) -> tuple[int, ...]: ...

@final
class Batch:
    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]: ...

@final
class FitsFile:
    # The name of a file, or the bytes of one.
    def __new__(cls, path: str | bytes) -> Self: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
        /,
    ) -> None: ...
    @property
    def closed(self) -> bool: ...
    @property
    def name(self) -> str: ...
    def bitpix(self, hdu: int) -> int: ...
    def close(self) -> None: ...
    def colnames(self, hdu: int) -> list[str]: ...
    # `key` is what stands in `image[...]`: the rows, and then the columns.
    def cut(self, hdu: int, key: Any) -> _Array | None: ...
    def find(self, name: _Hdu) -> int: ...
    def find_table(self, name: _Hdu) -> int: ...
    def first_with_data(self) -> int | None: ...
    def first_table(self) -> int | None: ...
    def hdu_type(self, hdu: int) -> str: ...
    def header(self, hdu: int, header: type[_Header], card: type[Any]) -> _Header: ...
    def header_text(self, hdu: int) -> str: ...
    def header_values(self, hdu: int) -> dict[str, str]: ...
    def image_info(self, hdu: int) -> tuple[int, int, tuple[int, ...]]: ...
    def is_compressed_image(self, hdu: int) -> bool: ...
    def is_packed(self) -> bool: ...
    def keywords(self, hdu: int, keys: Sequence[str]) -> dict[str, Any]: ...
    def nrows(self, hdu: int) -> int: ...
    def num_hdus(self) -> int: ...
    def read_image(self, hdu: int, *, raw: bool = False) -> _Array: ...
    # Columns x1 to x2 and rows y1 to y2, without x2 and y2 themselves.
    def read_window(self, hdu: int, x1: int, y1: int, x2: int, y2: int) -> _Array: ...
    def scale_info(self, hdu: int) -> tuple[bool, bool, float, float]: ...
    def shape(self, hdu: int) -> list[int]: ...
    def table(self, hdu: int) -> Table: ...
    def table_info(self, hdu: int) -> dict[str, Any]: ...
    def version(self) -> _Version | None: ...

@final
class ImageReader:
    def __new__(cls, filename: str, hdu: _Hdu = 0, shares: bool = False) -> Self: ...
    @property
    def hdu(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def width(self) -> int: ...
    def close(self) -> None: ...
    # Columns x1 to x2 and rows y1 to y2, without x2 and y2 themselves.
    def read(self, x1: int, y1: int, x2: int, y2: int) -> _Array: ...
    # The corners are (x, y), as a list or as an array of shape (n, 2).
    def read_cutouts(
        self,
        corners: _Array | list[tuple[int, int]],
        width: int,
        height: int,
        out: _Array | None = None,
        threads: int = 0,
        device: Any = None,
    ) -> _Array | None: ...
    def version(self) -> _Version | None: ...

@final
class ImageStream:
    def __new__(
        cls,
        path: str,
        shape: Sequence[int],
        dtype: str,
        algorithm: str,
        options: dict[str, Any] | None = None,
        header: dict[str, Any] | None = None,
        reserve: int = 0,
        *,
        cards: Sequence[tuple[Any, ...]] | None = None,
    ) -> Self: ...
    @property
    def tile_rows(self) -> int: ...
    def close(self) -> None: ...
    def write(self, block: _Array, first: int) -> None: ...

@final
class ProgressSlot:
    def __new__(cls) -> Self: ...
    def counters(self) -> tuple[int, int]: ...

@final
class Table:
    # With None, it is the first table.
    def __new__(cls, path: str, hdu: _Hdu | None = None) -> Self: ...
    @property
    def closed(self) -> bool: ...
    @property
    def columns(self) -> list[str]: ...
    @property
    def hdu(self) -> int: ...
    @property
    def num_rows(self) -> int: ...
    @property
    def row_bytes(self) -> int: ...
    @property
    def version(self) -> _Version | None: ...
    def close(self) -> None: ...
    def header_text(self) -> str: ...
    def find(
        self,
        where: _Where,
        start: int = 0,
        stop: int | None = None,
        *,
        rows: _Array | None = None,
        nulls: bool = True,
        strip: bool = True,
    ) -> _Array: ...
    # A column with arrays of different lengths gives all values, and where those of
    # each row begin.
    def read(
        self,
        columns: Sequence[str] | None = None,
        start: int = 0,
        stop: int | None = None,
        *,
        rows: _Array | None = None,
        where: _Where | None = None,
        nulls: bool = True,
        strip: bool = True,
        device: Any = None,
    ) -> dict[str, _Array | tuple[_Array, _Array]]: ...
    def read_arrow(
        self,
        columns: Sequence[str] | None = None,
        start: int = 0,
        stop: int | None = None,
        *,
        rows: _Array | None = None,
        where: _Where | None = None,
        nulls: bool = True,
        strip: bool = True,
        encoding: str | None = None,
    ) -> Batch: ...

@final
class TableStream:
    def __new__(cls, path: str, hdu: int) -> Self: ...
    @property
    def num_rows(self) -> int: ...
    @property
    def row_bytes(self) -> int: ...
    def close(self) -> None: ...
    def write(
        self, columns: dict[str, Any], logical_nulls: dict[str, Any] | None = None
    ) -> None: ...
    def write_bytes(self, rows: _Array) -> None: ...

def append_csv(
    path: str | PathLike[str], rows: Any, *, delimiter: str = ",", names: bool = False
) -> bool: ...
def append_plain(
    path: str, hdu: int, columns: dict[str, Any], *, atomic: bool = False
) -> bool: ...
def append_rows(
    path: str,
    hdu: int,
    columns: dict[str, Any],
    *,
    logical_nulls: dict[str, Any] | None = None,
    stored: Sequence[str] = (),
    may_widen: bool = True,
    most_heap: int = ...,
    atomic: bool = False,
) -> bool: ...
def append_votable_rows(
    path: str | PathLike[str], rows: Any, missing: Sequence[str | None]
) -> None: ...
def format_cards(cards: Iterable[Any]) -> list[bytes]: ...
def places_of_cards(header: bytes) -> list[tuple[int, int]]: ...
def arrive(message: bytes, parcel: Any) -> Any: ...
def assemble_file(
    path: str, pieces: Iterable[Any], *, at_end: bool = False
) -> None: ...
def bring_images(
    paths: Sequence[str], hdu: _Hdu | None, device: Any
) -> list[Any] | None: ...
def check_open_name(filename: str) -> None: ...
def refuse_programs(filename: str) -> None: ...
def block_sums(
    tensor: Any, block: tuple[int, int], keep: Any = None
) -> tuple[Any, Any] | None: ...
def changed_columns(
    path: str, hdu: int, other_path: str, other_hdu: int
) -> list[str] | None: ...

# Statistics leave out what is not finite and what is not to `keep`, and give None for a
# tensor or a type that they cannot work with. This one also takes it out of `keep`. The
# mean of nothing is 0 here, and in all others NaN.
def clip_by_deviation(
    tensor: Any, keep: Any, limit: float, passes: int
) -> Any | None: ...
def clipped_medians(
    tensor: Any, keep: Any, limit: float, passes: int
) -> Any | None: ...

# Name, version, type, shape, type of the values, and codec of each HDU. The text says
# what is wrong with the next one.
def contents(
    source: str | bytes,
) -> tuple[
    list[tuple[str | None, int, str, list[int], str | None, str | None]], str | None
]: ...
def copy_tensors(tensors: Sequence[Any]) -> list[Any]: ...

# The corners are (x, y), and `size` is one number or (height, width).
def cut_if_there(
    filename: object,
    hdu: object,
    corners: object,
    size: object,
    threads: object = None,
    device: Any = None,
) -> _Array | None: ...
def decode_text(cells: _Array, encoding: str, *, strip: bool = True) -> Batch: ...
def delete_key(
    path: str, hdu: int, key: str, *, is_alone: bool = False, atomic: bool = False
) -> None: ...
def delete_rows(
    path: str, hdu: int, first: int, count: int, *, atomic: bool = False
) -> None: ...
def drop_columns(
    path: str, hdu: int, names: Sequence[str], *, atomic: bool = False
) -> None: ...
def count_differences(
    one: Any, other: Any, *, relative: float = 0.0, absolute: float = 0.0
) -> int | None: ...
def extremes(tensor: Any, keep: Any = None) -> tuple[Any, Any] | None: ...
def find_hdu(filename: str, name: _Hdu) -> int: ...
def find_table(filename: str, name: _Hdu | None = None) -> int | None: ...
def first_with_data(filename: str) -> int | None: ...
def forget_all_files() -> None: ...
def forget_file(path: str | PathLike[str]) -> None: ...
def give_memory_back() -> None: ...

# How many numbers are not finite, and the least, the greatest, the mean, the deviation
# and the median of all others. For more than 2**20 of them, the last digits of the mean
# can differ from those of NumPy.
def image_statistics(
    tensor: Any,
) -> (
    tuple[int, float | None, float | None, float | None, float | None, float | None]
    | None
): ...

class HeldFile:
    def release(self) -> None: ...

def hold_file(path: str | PathLike[str], patience: float) -> HeldFile | None: ...
def insert_rows(
    path: str,
    hdu: int,
    first: int,
    columns: dict[str, Any],
    *,
    logical_nulls: dict[str, Any] | None = None,
    stored: Sequence[str] = (),
    may_widen: bool = True,
    most_heap: int = ...,
    atomic: bool = False,
) -> bool: ...

# It is 0 for a variance that is not finite and greater than 0. In `float32`, there is
# no room for the inverse of variances below 3e-39, which is a sigma of 5e-20: it is
# infinite, or 0 if the square of the sigma was too small. Both are weights that count
# nowhere, so images in such units need `float64`, or another unit.
def inverse_variances(tensor: Any, are_sigmas: bool) -> Any | None: ...
def is_plain(filename: object) -> bool: ...
def keep_files(files: int, bytes: int | None = None) -> None: ...
def keep_memory(bytes: int) -> None: ...
def keep_unpacked(bytes: int) -> None: ...
def kept_or(tensor: Any, keep: Any, fill: Any) -> Any | None: ...
def leaving(batch: Any, make: Callable[..., Any] | None = None) -> Any: ...
def list_texts(
    cells: Any, *, strip: bool = True, each: int | None = None
) -> list[str] | None: ...
def look_ahead(filenames: Sequence[str]) -> None: ...
def lupton_rgb(
    red: Any, green: Any, blue: Any, q: float, stretch: float, minimum: float
) -> Any | None: ...
def mark_sizes(
    sizes: Sequence[Sequence[int]],
    shape: Sequence[int],
    room: Callable[[tuple[int, ...], str], Any] | None = None,
) -> Any: ...
def matching_rows(
    columns: Mapping[Any, Any],
    where: _Where,
    missing: Mapping[Any, int] | None = None,
    *,
    strip: bool = True,
) -> _Array: ...

# The deviation is infinite if it is too large for the type.
def median_and_deviation(tensor: Any, keep: Any = None) -> tuple[Any, Any] | None: ...
def mixed_rgb(
    bands: Sequence[Any],
    factors: Sequence[float],
    offsets: Sequence[float],
    stretches: Sequence[float],
    q: float,
    saturation: float,
) -> Any | None: ...
def open_files() -> int: ...
def pack_gzip(path: str | PathLike[str], target: str | PathLike[str]) -> None: ...
def pack_table(
    path: str, hdu: int, out: str, at: int, codecs: Sequence[str], rows: int
) -> tuple[int, int, int, list[int], list[str]]: ...
def join_tensors(tensors: list[Any], library: str) -> tuple[Any, Any] | None: ...
def numbers_of_list(list: list[Any], library: Any) -> Any | None: ...
def pad_arrow_texts(offsets: _Array, bytes: _Array) -> _Array | None: ...
def pad_tensors(
    tensors: list[Any],
    gap: Any | None = None,
    room: Callable[[tuple[int, ...], str], Any] | None = None,
) -> Any | None: ...
def pad_texts(texts: object) -> _Array | None: ...
def parse_header(
    text: str, card: type[_Card], mapping: dict[str, Any]
) -> list[_Card]: ...
def processors() -> int: ...
def publish_file(
    path: str | PathLike[str],
    target: str | PathLike[str],
    *,
    replace: bool,
    lasts: bool = False,
) -> None: ...

# What is missing is NaN, and the list says how many are there in each row. It is an
# error if a row has no such place.
def picked(
    tensor: Any, places: Any, keep: Any = None
) -> tuple[Any, list[int]] | None: ...
def quantile_neighbours(
    tensor: Any, q: Sequence[float], keep: Any = None
) -> tuple[Any, Any, Any] | None: ...
def read_colnames(filename: str, hdu: int | str | tuple[str, int]) -> list[str]: ...

# Fills `out` and returns None. Without `out`, it returns a new array. It also does that
# if `out` has a type that the pixels would have to be cast to, and leaves `out` as it
# was: the caller casts them. Another shape is an error. The corners are (x, y), as a
# list or as an array of shape (n, 2).
def read_cutouts(
    filename: str,
    hdu: _Hdu,
    corners: _Array | list[tuple[int, int]],
    width: int,
    height: int,
    out: _Array | None = None,
    threads: int = 0,
    device: Any = None,
) -> _Array | None: ...
def read_hdu_type(filename: str, hdu: int | str | tuple[str, int]) -> str: ...
def read_hdus(path: str, hdus: Sequence[_Hdu]) -> list[_Array]: ...
def read_header(
    filename: str,
    hdu: _Hdu,
    header: type[_Header],
    card: type[Any],
    stored: bool = False,
) -> _Header: ...
def read_header_and_version(
    filename: str, hdu: _Hdu
) -> tuple[str, _Version | None]: ...
def read_header_dict(
    filename: str, hdu: int | str | tuple[str, int]
) -> list[tuple[str, str, str]]: ...
def read_header_string(filename: str, hdu: int | str | tuple[str, int]) -> str: ...
def read_headers(
    filename: str, header: type[_Header], card: type[Any]
) -> list[tuple[str, _Header, str | None]]: ...
def read_if_image(
    filename: object, hdu: _Hdu | None, *, raw: bool = False, device: Any = None
) -> _Array | None: ...
def read_image(
    filename: str, hdu: _Hdu, *, raw: bool = False, device: Any = None
) -> _Array: ...
def read_image_and_header(
    filename: object, hdu: _Hdu | None, header: type[_Header], card: type[Any]
) -> tuple[_Array, _Header] | None: ...
def read_images(paths: Sequence[str], hdu: _Hdu | None) -> list[_Array]: ...
def read_images_and_headers(
    path: str,
    hdus: Sequence[_Hdu],
    header: type[_Header],
    card: type[Any],
    *,
    raw: bool = False,
) -> tuple[list[_Array], list[_Header]]: ...
def read_keys(
    filename: str,
    hdu: int | str | tuple[str, int],
    keys: Sequence[str],
    missing_ok: bool = False,
) -> dict[str, Any]: ...
def read_keys_of_files(
    filenames: Sequence[str], hdu: _Hdu, keys: Sequence[str]
) -> list[dict[str, Any]] | None: ...
def read_nrows(filename: str, hdu: int | str | tuple[str, int]) -> int: ...
def read_num_hdus(filename: str) -> int: ...
def read_places(
    path: str, *, to_change: bool = False
) -> list[tuple[int, int, int, bytes]]: ...

# `read_padded` and `read_stack` return None if anything about the files is not as
# usual, whatever the reason. The caller then reads each file for itself, and that has
# the result, or the reason why there is none.
def read_padded(
    paths: Sequence[str],
    hdu: _Hdu | Sequence[_Hdu],
    room: Callable[[tuple[int, ...], str], Any] | None = None,
    *,
    marks: bool = False,
) -> tuple[_Array, _Array | None, list[tuple[int, ...]]] | None: ...
def read_shape(filename: str, hdu: _Hdu) -> tuple[int, tuple[int, ...]]: ...
def read_stack(
    paths: Sequence[str],
    hdu: _Hdu | Sequence[_Hdu],
    room: Callable[[tuple[int, ...], str], Any] | None = None,
    *,
    apart: bool = False,
    rows: tuple[int, int] | None = None,
) -> _Array | list[_Array] | None: ...
def read_table_info(
    filename: str, hdu: int | str | tuple[str, int]
) -> dict[str, Any]: ...

# Columns x1 to x2 and rows y1 to y2, without x2 and y2 themselves. Each of the
# `windows` is a name, an HDU, and then x1, y1, x2 and y2. If one of them cannot be
# read, `read_windows` returns None.
def read_window(
    filename: str, hdu: _Hdu, x1: int, y1: int, x2: int, y2: int
) -> _Array: ...
def read_windows(
    windows: Sequence[tuple[str, _Hdu, int, int, int, int]],
) -> list[_Array] | None: ...
def rename_columns(
    path: str, hdu: int, names: Mapping[str, str], *, atomic: bool = False
) -> None: ...
def room(shape: Sequence[int], dtype: str) -> Any | None: ...
def scaled(
    tensor: Any,
    *,
    offset: Any = None,
    scale: Any = None,
    least: Any = None,
    most: Any = None,
    keep: Any = None,
) -> Any | None: ...
def scaled_back(
    tensor: Any,
    scale: Any,
    offset: Any,
    *,
    none: int | None = None,
    keep: Any = None,
    is_strict: bool = True,
    wide: bool = False,
) -> Any | None: ...
def scaled_ivar(
    tensor: Any, ivar: Any, square: Any, *, keep: Any = None
) -> Any | None: ...
def send(tensor: Any, device: Any) -> Any: ...
def set_library(library: _Library | None) -> _Library | None: ...
def set_progress_slot(slot: ProgressSlot | None) -> None: ...
def set_thread_limit(threads: int) -> None: ...
def set_threads(threads: int) -> None: ...
def shared_room(shape: Sequence[int], dtype: str) -> Any | None: ...
def sigmas(tensor: Any, are_inverse: bool) -> Any | None: ...
def split_tensor(tensor: Any, first: int, count: int) -> list[Any] | None: ...
def names_of_hdus(filename: str) -> str: ...
def split_name(filename: str) -> tuple[str, _Hdu] | None: ...
def split_value(text: str) -> tuple[str, str]: ...
def stack_tensors(
    tensors: list[Any], room: Callable[[tuple[int, ...], str], Any] | None = None
) -> Any | None: ...
def stretched(
    tensor: Any,
    curve: str,
    factor: float = 1.0,
    norm: float = 1.0,
    least: float = 0.0,
    *,
    keep: Any = None,
) -> Any | None: ...
def stretched_ivar(
    tensor: Any,
    ivar: Any,
    curve: str,
    factor: float = 1.0,
    norm: float = 1.0,
    least: float = 0.0,
    *,
    keep: Any = None,
) -> Any | None: ...
def valid(
    tensor: Any, above: float | None = None, *, keep: Any = None
) -> Any | None: ...
def votable_rows(rows: Any, missing: Sequence[str | None]) -> bytes: ...
def weighted_clipped_medians(
    tensor: Any, weights: Any, limit: float, passes: int, keep: Any = None
) -> Any | None: ...
def weighted_deviations(
    tensor: Any, weights: Any, centres: Any, keep: Any = None
) -> Any | None: ...

# Weights that are not finite and greater than 0 count as 0. The quantile at 1 is the
# greatest number that has a weight.
def weighted_quantiles(
    tensor: Any, weights: Any, parts: Sequence[float], keep: Any = None
) -> Any | None: ...

# A window is the place of its first pixel, and the steps to its next row and to its
# next column, all in pixels as they follow each other in the image. `size` is (rows,
# columns).
def windows_of(
    tensor: Any, windows: list[tuple[int, int, int]], size: tuple[int, int]
) -> Any | None: ...
def take_rows(parts: Sequence[Sequence[Any]], rows: Any) -> list[Any] | None: ...
def tensors_to_arrow(tensors: dict[str, Any]) -> Batch | None: ...
def threads() -> int: ...

# A tile has NaN if fewer than `least` of its pixels are there. That does not matter if
# all are taken `together`.
def tile_medians(
    tensor: Any,
    rows: Sequence[int],
    columns: Sequence[int],
    places: Any,
    limit: float,
    passes: int,
    least: int,
    *,
    keep: Any = None,
    together: bool = False,
) -> Any | None: ...
def type_value(text: str, keyword: str) -> tuple[Any, bool]: ...
def unpack_table(path: str, hdu: int, out: str, at: int) -> int: ...
def update_rows(
    path: str,
    hdu: int,
    first: int,
    columns: dict[str, Any],
    *,
    logical_nulls: dict[str, Any] | None = None,
    stored: Sequence[str] = (),
    may_widen: bool = True,
    most_heap: int = ...,
    atomic: bool = False,
) -> bool: ...
def verify_checksums(path: str, hdu: int) -> tuple[int, int]: ...
def with_noise(
    tensor: Any, ivar: Any, noise: Any, scale: float, *, keep: Any = None
) -> Any | None: ...
def without_flags(tensor: Any, bad: int, good: int) -> Any | None: ...
def write_box(
    path: str, hdu: int | str | tuple[str, int], start: Sequence[int], pixels: Any
) -> int | None: ...
def write_cards(
    path: str,
    hdu: int,
    cards: Iterable[Any],
    *,
    is_alone: bool = False,
    atomic: bool = False,
) -> None: ...
def write_checksums(
    path: str,
    hdu: int,
    *,
    only_header: bool = False,
    is_alone: bool = False,
    atomic: bool = False,
) -> None: ...
def write_datasum(path: str, hdu: int, sum: str, *, atomic: bool = False) -> None: ...
def write_file(
    path: str,
    hdus: Iterable[Any],
    *,
    checksum: bool = False,
    algorithm: str | None = None,
    replace: bool | None = None,
    lasts: bool = False,
    at_end: bool = False,
) -> None: ...
def write_table(
    path: str,
    columns: dict[str, Any],
    header: dict[str, Any] | None = None,
    *,
    schema: dict[str, Any] | None = None,
    ascii: bool = False,
    cards: Iterable[Any] | None = None,
    checksum: bool = False,
    logical_nulls: dict[str, Any] | None = None,
    replace: bool | None = None,
    lasts: bool = False,
    unnamed: bool = False,
) -> None: ...
def zscale(
    tensor: Any, contrast: float, samples: int, keep: Any = None
) -> tuple[Any, Any] | None: ...
