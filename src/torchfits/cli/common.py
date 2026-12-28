"""Shared CLI helpers: paths, HDU selection, structured output, exit codes."""

from __future__ import annotations

from torchfits._errors import TorchFitsError
import contextlib
import math
import os
import sys
import threading
import unicodedata
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence, TextIO, TypeVar

from torchfits._fits_structure import BINARY_TABLE_XTENSIONS
from torchfits._io_engine.one_version import Changed, Watch
from torchfits._io_engine.paths import cfitsio_base_path

EXIT_OK = 0
EXIT_DIFF = 1
EXIT_USAGE = 2
EXIT_IO = 3
EXIT_VERIFY_FAIL = 4
EXIT_INTERNAL = 5
EXIT_INTERRUPT = 130

_REMOTE_PREFIXES = ("http://", "https://", "vos://", "vos:", "vault:")
_EMIT_FORMATS = ("text", "json", "jsonl")
_SPLIT_MODES = ("file", "hdu")
_FILES_AHEAD = 64
_JOBS_HELP = (
    "threads for PyTorch ops and for tile compression/decompression "
    "(default: 0 = CPU count). Use -J/--file-jobs for multi-file fan-out."
)
_FILE_JOBS_HELP = (
    "parallel file workers via a Python thread pool (default: 0 = CPU count "
    "when ≥2 files, else 1). Caps PyTorch intra-op threads to 1 per worker."
)

T = TypeVar("T")
R = TypeVar("R")


class CliError(TorchFitsError):
    """Base CLI error with a stable exit code."""

    exit_code = EXIT_USAGE

    def __init__(self, message: str, *, exit_code: int | None = None) -> None:
        super().__init__(message)
        if exit_code is not None:
            self.exit_code = exit_code


class UsageError(CliError):
    exit_code = EXIT_USAGE


class IoError(CliError):
    """I/O or FITS-structure failure (exit 3).

    Command bodies catch ``Exception`` at each file boundary and re-raise it
    as ``IoError`` (after letting ``CliError`` through): that is the exit-3
    contract in docs/cli.md. ``main`` maps anything that escapes to exit 5.
    """

    exit_code = EXIT_IO

    def __init__(self, message: str, *, exit_code: int | None = None) -> None:
        super().__init__(_named_once(str(message)), exit_code=exit_code)


def _named_once(message: str) -> str:
    """``<path>: <path> is not a FITS file`` without the prefix that the commands add:
    the typed errors of the library name the file themselves."""
    head, sep, rest = message.partition(": ")
    if sep and head and rest.startswith((head + " ", head + ":")):
        return rest
    return message


def is_remote_path(path: str) -> bool:
    """True when *path* names a remote resource (http/https/vos/vault).

    Deliberately broader than ``data.remote.is_http_url``, which is strictly
    http(s). The two look like duplicates -- identical bodies -- but carry
    different prefix sets, so they must not be merged.
    """
    lowered = path.lower()
    return lowered.startswith(_REMOTE_PREFIXES)


def _hdu_width(indices: list[int]) -> int:
    """Zero-pad width for ``_hduNN`` (at least 2 so names sort as ``_hdu00``...)."""
    if not indices:
        return 2
    return max(2, len(str(max(indices))))


def resolve_paths(paths: list[str] | None, *, use_stdin: bool) -> list[str]:
    resolved = [p for p in (paths or []) if p]
    if use_stdin or (not resolved and not sys.stdin.isatty()):
        for line in sys.stdin:
            item = line.strip()
            if item:
                resolved.append(item)
    if not resolved:
        raise UsageError("no input paths (argv or stdin)")
    return resolved


def parse_hdu_list(hdu: str | None) -> list[int] | None:
    if hdu is None:
        return None
    out: list[int] = []
    for part in hdu.split(","):
        piece = part.strip()
        if not piece:
            continue
        try:
            out.append(int(piece))
        except ValueError as exc:
            raise UsageError(f"invalid HDU index: {piece!r}") from exc
    if not out:
        raise UsageError("--hdu requires at least one HDU index")
    # A repeated index is a selection whose length no longer matches the
    # number of selected HDUs: `arith -e 0,0` writes a 2-HDU MEF from a
    # 1-HDU selection and `-e 0,1,0,1` a 4-HDU one, because those commands
    # emit one output per *listed* index. The sibling batch guards
    # (ensure_unique_basenames / ensure_unique_split_stems) already refuse
    # the duplicate analogue for --out-dir collisions; refuse it here too.
    seen: set[int] = set()
    for idx in out:
        if idx in seen:
            raise UsageError(f"duplicate HDU index in --hdu: {idx}")
        seen.add(idx)
    return out


def hdu_out_of_range(path: str | None, idx: int, num_hdus: int) -> UsageError:
    """Usage error for ``-e idx``; the text matches the library's HDUNotFoundError."""
    from torchfits._errors import HDUNotFoundError

    where = path if path else "the input"
    return UsageError(str(HDUNotFoundError.for_request(where, idx, num_hdus)))


def selected_hdu_indices(
    num_hdus: int, hdu: str | None, *, path: str | None = None
) -> list[int]:
    if num_hdus <= 0:
        return []
    wanted = parse_hdu_list(hdu)
    if wanted is None:
        return list(range(num_hdus))
    for idx in wanted:
        if idx < 0 or idx >= num_hdus:
            raise hdu_out_of_range(path, idx, num_hdus)
    return wanted


_COMPRESSION_CARDS = ("ZIMAGE", "ZCMPTYPE", "ZBITPIX", "ZNAXIS", "ZTILE1")


def _header_truthy(value: Any) -> bool:
    """FITS logical truthiness: ``T``/``TRUE``/``1``/``YES``/``Y``, else False."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().upper() in {"T", "TRUE", "1", "YES", "Y"}
    try:
        return bool(int(value))
    except (TypeError, ValueError):
        return bool(value)


def is_compressed_image_header(header: Any) -> bool:
    """True when *header* marks a tile-compressed image (``ZIMAGE`` / ZCARDS).

    A tile-compressed image is stored as a ``BINTABLE`` of tiles, so the
    ``XTENSION`` test alone reports it as a catalog. The rest of the package
    already separates the two by looking for ``ZIMAGE`` and the ``ZCMPTYPE`` /
    ``ZBITPIX`` / ``ZNAXIS`` / ``ZTILE1`` cards (see ``data.datasets``); the
    CLI needs the same discriminator or it labels science images as tables.
    """
    try:
        if _header_truthy(header.get("ZIMAGE")):
            return True
    except AttributeError:
        return False
    return any(card in header for card in _COMPRESSION_CARDS[1:])


def compressed_image_geometry(header: Any) -> tuple[tuple[int, ...], str] | None:
    """``(shape, dtype_name)`` of the *image* a compressed HDU stores.

    A tile-compressed HDU's ordinary ``NAXIS*`` / ``BITPIX`` describe the tile
    table, so an inventory that trusted them would report the tile geometry
    for a science image. The image geometry lives in ``ZNAXIS*`` / ``ZBITPIX``.
    The shape is row-major (``ZNAXISn`` first, ``ZNAXIS1`` last), the same
    order as ``read_tensor`` and uncompressed HDUs' shapes.
    Returns ``None`` for a header that is not a compressed image or whose Z
    cards are incomplete, so callers keep their existing fallback.
    """
    if not is_compressed_image_header(header):
        return None
    from .._hdu.dataview import _BITPIX_TO_KIND

    try:
        naxis = int(header.get("ZNAXIS", 0))
        if naxis < 1:
            return None
        shape = tuple(int(header[f"ZNAXIS{axis}"]) for axis in range(naxis, 0, -1))
        dtype = _BITPIX_TO_KIND.get(int(header.get("ZBITPIX")))
    except (KeyError, TypeError, ValueError):
        return None
    if dtype is None:
        return None
    return shape, dtype


def hdu_type_name(header: Any, hdu_obj: Any) -> str:
    from .._hdu.table_hdu_ref import TableHDURef

    # ZIMAGE is definitive, so it outranks both the TableHDURef test and
    # XTENSION=BINTABLE: torchfits.read_tensor decompresses such an HDU.
    if is_compressed_image_header(header):
        return "IMAGE"
    if isinstance(hdu_obj, TableHDURef):
        return "TABLE"
    xtension = str(header.get("XTENSION", "")).strip().upper()
    if xtension == "TABLE" or xtension in BINARY_TABLE_XTENSIONS:
        return "TABLE"
    if xtension == "IMAGE":
        return "IMAGE"
    from .._hdu.groups_header import is_random_groups_header

    if is_random_groups_header(header):
        return "RANDOM_GROUPS"
    naxis = header.get("NAXIS")
    try:
        if naxis is not None and int(naxis) > 0:
            return "IMAGE"
    except (TypeError, ValueError):
        pass
    return "UNKNOWN"


def header_extname(header: Any, index: int) -> str:
    name = header.get("EXTNAME")
    if name:
        return str(name)
    return "PRIMARY" if index == 0 else f"HDU{index}"


def json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def _json_safe(value: Any) -> Any:
    """Make ``value`` valid JSON for dumps(..., allow_nan=False).

    NaN/Inf become ``null``; NumPy scalars/arrays normalize via ``tolist()``
    first, so numpy-typed non-finite values (e.g. ``np.float32("nan")``) also
    become ``null`` instead of tripping ``allow_nan=False``. Complex numbers
    become ``{"re": ..., "im": ...}`` and bytes a UTF-8 decoded string with
    undecodable bytes replaced by U+FFFD (not their Python ``str()`` repr).
    """
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, complex):
        return {"re": _json_safe(value.real), "im": _json_safe(value.imag)}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def drop_data_range_cards(header: Any) -> None:
    """Delete ``DATAMIN``/``DATAMAX`` from a header whose pixels changed.

    They describe the source array's values; after arithmetic or a cutout
    they are stale and would mislead display scaling (``transform`` drops
    them for the same reason).
    """
    for key in ("DATAMIN", "DATAMAX"):
        if key in header:
            del header[key]


def reject_same_path(src: str, dst: str) -> None:
    """Refuse OUTPUT that resolves to the same file as INPUT."""
    src_real = os.path.realpath(cfitsio_base_path(src))
    dst_real = os.path.realpath(dst)
    # Hard links (and other aliases realpath cannot see) share an inode.
    if _same_existing_file(src_real, dst_real):
        raise UsageError(f"refusing same-path rewrite in place: {src}")
    if sys.platform == "darwin":
        src_real = unicodedata.normalize("NFC", src_real)
        dst_real = unicodedata.normalize("NFC", dst_real)
    if _filesystem_is_case_insensitive(dst_real):
        src_real = src_real.casefold()
        dst_real = dst_real.casefold()
    if src_real == dst_real:
        raise UsageError(f"refusing same-path rewrite in place: {src}")


class Inputs:
    """Files that a command reads in several steps, and that have to stay as they are
    until it has everything."""

    def __init__(self, *paths: str) -> None:
        self._watches = [Watch(cfitsio_base_path(path)) for path in paths]

    def check(self) -> None:
        """Fail if one of them has changed so far. Commands ask before they write."""
        try:
            for watch in self._watches:
                watch.check()
        except Changed as changed:
            raise IoError(
                f"{changed}: another program has changed this file while it was read; "
                "run the command again"
            ) from None


@contextlib.contextmanager
def staged_output(path: str, *, gzip_gz: bool = True) -> Iterator[str]:
    """Yield a temp path that is published at ``path`` only on clean exit.

    For commands that build an output in several steps (write, then edit
    cards, then refresh checksums): every step runs on the temp file, so a
    failure at any point leaves an existing ``path`` byte-identical and no
    partial file behind. ``gzip_gz=False`` publishes the bytes verbatim even
    for a '.gz' name (byte copies); otherwise a '.gz' target is gzip-wrapped.
    A leading '!' (CFITSIO clobber syntax) is refused by
    ``atomic_write_target``, as for every library writer: exit 3.
    """
    from torchfits._io_engine._file_ops import (
        _invalidate_written_target,
        atomic_write_target,
    )
    from torchfits._io_engine.caches import invalidate_path_caches

    temp_path: str | None = None
    try:
        with atomic_write_target(path, True, gzip_gz=gzip_gz) as temp_path:
            yield temp_path
    except ValueError as exc:
        if temp_path is None:  # refused before a temp file existed
            raise IoError(str(exc)) from exc
        raise
    finally:
        if temp_path is not None:
            invalidate_path_caches(temp_path)
    _invalidate_written_target(path)


def _same_existing_file(src: str, dst: str) -> bool:
    """True when both paths exist locally and name the same inode (hard links)."""
    try:
        return os.path.samefile(src, dst)
    except (OSError, ValueError):
        return False


def reject_input_output_overlap(pairs: list[tuple[str, str]]) -> None:
    """Protect all batch inputs, including aliases, before opening any output."""
    for src, dst in pairs:
        reject_same_path(src, dst)
    if len(pairs) < 2:
        return

    inputs: dict[tuple[int, int], str] = {}
    for src, _ in pairs:
        if is_remote_path(src):
            continue
        try:
            info = os.stat(cfitsio_base_path(src))
        except OSError:
            continue
        inputs[(info.st_dev, info.st_ino)] = src
    for _, dst in pairs:
        try:
            info = os.stat(dst)
        except OSError:
            continue
        other_input = inputs.get((info.st_dev, info.st_ino))
        if other_input is not None:
            raise UsageError(
                f"refusing to write {dst}: it names batch input {other_input}"
            )


def _filesystem_is_case_insensitive(path: str | Path) -> bool:
    candidate = Path(os.path.abspath(path))
    while not os.path.lexists(candidate):
        parent = candidate.parent
        if parent == candidate:
            return False
        candidate = parent
    name = candidate.name
    for index, character in enumerate(name):
        if character.isalpha():
            alternate = candidate.with_name(
                name[:index] + character.swapcase() + name[index + 1 :]
            )
            try:
                return os.path.samefile(candidate, alternate)
            except (FileNotFoundError, OSError):
                return False
    if candidate.parent != candidate:
        return _filesystem_is_case_insensitive(candidate.parent)
    return False


def _destination_name_key(name: str, directory: str | Path) -> str:
    if sys.platform == "darwin":
        name = unicodedata.normalize("NFC", name)
    return name.casefold() if _filesystem_is_case_insensitive(directory) else name


def add_hdu_arg(
    parser: Any,
    *,
    default: Any = None,
    type: Any = None,
    help: str = "comma-separated HDU indices (default: all)",
) -> None:
    """Add ``-e`` / ``--hdu`` (``-e`` avoids clashing with ``-h`` help)."""
    kwargs: dict[str, Any] = {"help": help}
    if default is not None:
        kwargs["default"] = default
    if type is not None:
        kwargs["type"] = type
    parser.add_argument("-e", "--hdu", **kwargs)


def add_keyword_arg(parser: Any, **kwargs: Any) -> None:
    """Add ``-k`` / ``--keyword`` (append by default)."""
    kwargs.setdefault("action", "append")
    kwargs.setdefault("dest", "keywords")
    kwargs.setdefault(
        "help",
        "filter to keyword(s); repeat for multiple",
    )
    parser.add_argument("-k", "--keyword", **kwargs)


def add_jobs_arg(parser: Any) -> None:
    """Add ``-j`` / ``--jobs`` controlling PyTorch intra-op threads."""
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=0,
        metavar="N",
        help=_JOBS_HELP,
    )


# ``-j`` for PyTorch, applied when torch is imported (see load_torch):
# commands that only move pixels never import it.
_TORCH_THREADS: int | None = None


def configure_torch_jobs(jobs: int) -> int:
    """Resolve ``0`` → CPU count and apply it to PyTorch and the native pool.

    ``torch.set_num_threads`` covers tensor arithmetic; the native cap covers
    torchfits' own parallel loops (tile-compressed image decode and encode,
    table decode), which PyTorch's setting does not reach. PyTorch itself is
    not imported here: the setting applies once ``load_torch()`` imports it
    (or now, if it already is).
    """
    global _TORCH_THREADS
    if jobs < 0:
        raise UsageError("--jobs must be >= 0 (0 = CPU count)")
    from torchfits import _native

    from torchfits._worker_threads import limit_threads

    resolved = _native.processors() if jobs == 0 else jobs
    limit_threads(resolved)
    _TORCH_THREADS = resolved
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.set_num_threads(resolved)
    return resolved


def load_torch() -> Any:
    """Import PyTorch for a command that computes on tensors.

    Applies the ``-j`` thread count ``configure_torch_jobs`` resolved. Only
    commands that do tensor arithmetic (``arith``, ``transform``) call it;
    the others move pixels as numpy arrays and start without torch (~1 s).
    """
    import torch

    if _TORCH_THREADS is not None:
        torch.set_num_threads(_TORCH_THREADS)
    return torch


def add_file_jobs_arg(parser: Any) -> None:
    """Add ``-J`` / ``--file-jobs`` for multi-file ThreadPool fan-out, and
    ``--progress`` (one ``[k/N] input`` line on stderr per finished input)."""
    parser.add_argument(
        "-J",
        "--file-jobs",
        type=int,
        default=0,
        metavar="N",
        help=_FILE_JOBS_HELP,
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="print '[k/N] INPUT' to stderr as each input finishes",
    )


class _ProgressSetting:
    """Whether :func:`run_file_jobs` reports each finished input (``--progress``).

    Set by ``main`` from the parsed arguments of every invocation.
    """

    enabled = False


PROGRESS = _ProgressSetting()


def _report_progress(done: int, total: int, item: Any) -> None:
    if not PROGRESS.enabled:
        return
    label = item[0] if isinstance(item, tuple) and item else item
    print(f"[{done}/{total}] {label}", file=sys.stderr, flush=True)


# Seconds between --progress lines for one long native operation (and before
# the first: a quick one prints nothing beyond its [k/N] line).
NATIVE_PROGRESS_INTERVAL = 1.0


@contextlib.contextmanager
def native_progress(label: str, unit: str) -> Iterator[None]:
    """With ``--progress``, report the native work of the block as it runs.

    The native calls this thread makes inside the block -- tile-compressed
    image writes (in tiles) and checksum verification (in bytes) -- count
    the work they plan and do in a progress slot of this call's own; a thread
    prints ``  LABEL: P% (DONE/PLANNED UNIT)`` to stderr every
    :data:`NATIVE_PROGRESS_INTERVAL` seconds while the block runs. Each
    ``-J`` worker has its own slot, so its lines are its input's.
    """
    import threading

    if not PROGRESS.enabled:
        yield
        return
    from torchfits import _native

    slot = _native.ProgressSlot()
    stop = threading.Event()

    def report() -> None:
        # The native side plans each part (an image, an HDU) as it starts:
        # report the part in progress, so a percentage only rises under one
        # label and a new part gets its own.
        base = seen = part = 0
        while not stop.wait(NATIVE_PROGRESS_INTERVAL):
            done, planned = slot.counters()
            if planned <= 0:
                continue
            if planned != seen:
                base, seen, part = seen, planned, part + 1
            total = planned - base
            current = min(total, max(0, done - base))
            tag = f" (part {part})" if part > 1 else ""
            print(
                f"  {label}{tag}: {100 * current // total}% ({current}/{total} {unit})",
                file=sys.stderr,
                flush=True,
            )

    thread = threading.Thread(target=report, name="torchfits-progress", daemon=True)
    _native.set_progress_slot(slot)
    thread.start()
    try:
        yield
    finally:
        _native.set_progress_slot(None)
        stop.set()
        thread.join()


def resolve_file_jobs(jobs: int, n_paths: int) -> int:
    """Resolve ``-J``: serial for one path; ``0`` → CPU count when multi-file."""
    if jobs < 0:
        raise UsageError("--file-jobs must be >= 0 (0 = CPU count when ≥2 files)")
    if n_paths <= 1:
        return 1
    if jobs == 0:
        from torchfits import _native

        return _native.processors()
    return min(jobs, n_paths)


def run_file_jobs(
    items: list[T],
    fn: Callable[[T], R],
    jobs: int,
    *,
    torch_runtime: bool = False,
    stop: threading.Event | None = None,
) -> list[R]:
    """Run ``fn`` over ``items`` serially or via a thread pool.

    ``torch_runtime=True`` is an explicit pixel/tensor destination marker. It
    initializes torch; metadata-only commands leave it false and therefore
    remain genuinely torch-free. Fan-out (``workers > 1``) additionally caps
    each worker at one intra-op thread, because ``-J`` already saturates the
    cores and the caller's ``-j`` choice is documented to yield to that. The
    serial branch deliberately does NOT cap: with a single worker there is
    nothing to oversubscribe, so the thread count ``configure_torch_jobs``
    resolved from ``-j`` stays in force. Results keep input order. On the
    first worker failure, remaining futures are cancelled (best-effort).
    *stop* is set when the run is interrupted or fails, before the workers
    still running finish: an ``fn`` checks it before an irreversible step
    (deleting an input).
    """
    if not items:
        return []
    workers = max(1, min(jobs, len(items)))
    if torch_runtime:
        # Imported here, once, for the tensor runtime the callee needs (with
        # the -j thread count the caller configured).
        torch_module = load_torch()
    if workers == 1:
        results = []
        try:
            for done, item in enumerate(items, start=1):
                results.append(fn(item))
                _report_progress(done, len(items), item)
        except BaseException:
            if stop is not None:
                stop.set()
            raise
        return results

    def _worker(item: T) -> R:
        if torch_runtime:
            torch_module.set_num_threads(1)
        return fn(item)

    from concurrent.futures import ThreadPoolExecutor, as_completed

    # torchfits' native pool (tile decode/encode) is not capped here: it is
    # one process-wide pool, so the workers share its threads instead of
    # multiplying them the way per-thread PyTorch intra-op pools would.
    ordered: dict[int, R] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_worker, item): idx for idx, item in enumerate(items)}
        try:
            for done, fut in enumerate(as_completed(futures), start=1):
                ordered[futures[fut]] = fut.result()
                _report_progress(done, len(items), items[futures[fut]])
        except BaseException:
            if stop is not None:
                stop.set()
            for pending in futures:
                pending.cancel()
            raise
    return [ordered[i] for i in range(len(items))]


def ensure_unique_basenames(
    paths: list[str], *, directory: str | Path, label: str = "inputs"
) -> None:
    """Reject multi-file batches whose basenames would collide under ``--out-dir``."""
    seen: dict[str, str] = {}
    for path in paths:
        name = Path(cfitsio_base_path(path)).name
        key = _destination_name_key(name, directory)
        prior = seen.get(key)
        if prior is not None:
            raise UsageError(
                f"duplicate basename under --out-dir for {label}: {name!r} "
                f"({prior} and {path})"
            )
        seen[key] = path


def ensure_unique_split_stems(
    paths: list[str], *, directory: str | Path, label: str = "inputs"
) -> None:
    """Reject ``--split hdu`` batches whose ``{stem}_hduNN`` outputs would collide."""
    seen: dict[str, str] = {}
    for path in paths:
        stem = Path(cfitsio_base_path(path)).stem
        key = _destination_name_key(stem, directory)
        prior = seen.get(key)
        if prior is not None:
            raise UsageError(
                f"duplicate stem under --split hdu for {label}: {stem!r} "
                f"({prior} and {path})"
            )
        seen[key] = path


def expand_at_list_paths(paths: list[str]) -> list[str]:
    """Expand classic ``@file`` path lists (one path per line, ``#`` comments)."""
    expanded: list[str] = []
    for item in paths:
        if not item.startswith("@") or len(item) == 1:
            expanded.append(item)
            continue
        list_path = item[1:]
        try:
            text = Path(list_path).read_text(encoding="utf-8")
        except OSError as exc:
            raise IoError(f"cannot read path list {list_path}: {exc}") from exc
        for line in text.splitlines():
            entry = line.strip()
            if entry and not entry.startswith("#"):
                expanded.append(entry)
    if not expanded:
        raise UsageError("no input paths after expanding @list files")
    return expanded


def resolve_batch_io_pairs(
    paths: list[str],
    *,
    out: str | None,
    out_dir: str | None,
    positional_output: str | None = None,
    refuse_same_path: bool = False,
    out_name: Callable[[str], str] | None = None,
) -> list[tuple[str, str]]:
    """Resolve ``INPUT [OUTPUT]``, ``-o``, or multi-input ``--out-dir`` pairs.

    ``out_name`` maps an input basename to its ``--out-dir`` file name
    (``compress`` adds ``.fz``, ``decompress`` drops it, as fpack/funpack do).
    """
    if out and positional_output and out != positional_output:
        raise UsageError("conflicting output paths: use either -o/--out or positional")
    out_flag = out or positional_output

    if out_dir and out_flag:
        raise UsageError("use either --out-dir or -o/--out, not both")

    if out_dir:
        directory = Path(out_dir)
        names = [Path(cfitsio_base_path(path)).name for path in paths]
        if out_name is not None:
            names = [out_name(name) for name in names]
        ensure_unique_basenames(
            [str(Path(path).with_name(name)) for path, name in zip(paths, names)]
            if out_name is not None
            else paths,
            directory=directory,
        )
        pairs = [(path, str(directory / name)) for path, name in zip(paths, names)]
    elif out_flag:
        if len(paths) != 1:
            raise UsageError("-o/--out requires exactly one input path")
        pairs = [(paths[0], str(out_flag))]
    elif len(paths) == 2:
        pairs = [(paths[0], paths[1])]
    elif len(paths) == 1:
        raise UsageError("output path required (-o/--out or positional OUTPUT)")
    else:
        raise UsageError("multiple inputs require --out-dir")

    if refuse_same_path:
        reject_input_output_overlap(pairs)
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
    return pairs


def add_split_arg(parser: Any) -> None:
    """Add ``--split {file,hdu}`` for per-file vs per-HDU outputs."""
    parser.add_argument(
        "--split",
        choices=_SPLIT_MODES,
        default="file",
        help="output granularity: one file per input (file) or per image HDU (hdu)",
    )


def add_emit_format_args(parser: Any) -> None:
    """Add ``-f`` / ``--format`` / ``--json`` / ``--jsonl`` to an inventory command."""
    parser.add_argument(
        "-f",
        "--format",
        choices=_EMIT_FORMATS,
        default=None,
        help="output format: text (default), json, or jsonl",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON array (alias)")
    parser.add_argument(
        "--jsonl", action="store_true", help="emit JSONL records (alias)"
    )


def resolve_emit_format(args: Any) -> str:
    """Resolve structured-output format from ``--format`` / ``--json`` / ``--jsonl``."""
    fmt = getattr(args, "format", None)
    json_flag = bool(getattr(args, "json", False))
    jsonl_flag = bool(getattr(args, "jsonl", False))
    if json_flag and jsonl_flag:
        raise UsageError("use only one of --json or --jsonl")
    if jsonl_flag:
        if fmt is not None and fmt != "jsonl":
            raise UsageError("conflicting --format and --jsonl")
        return "jsonl"
    if json_flag:
        if fmt is not None and fmt != "json":
            raise UsageError("conflicting --format and --json")
        return "json"
    return fmt or "text"


def emit_records(
    records: Iterable[dict[str, Any]],
    *,
    format: str = "text",
    stream: TextIO | None = None,
) -> None:
    """Emit inventory records as text, JSON, or JSONL."""
    out = stream or sys.stdout
    items = list(records)
    if format == "text":
        for record in items:
            parts = [f"{key}={record[key]!r}" for key in sorted(record)]
            print(" ".join(parts), file=out)
        return
    import json

    if format == "jsonl":
        for record in items:
            print(
                json.dumps(_json_safe(record), default=json_default, allow_nan=False),
                file=out,
            )
        return
    print(
        json.dumps(_json_safe(items), default=json_default, indent=2, allow_nan=False),
        file=out,
    )


def with_look_ahead(paths: Sequence[str]) -> Iterator[str]:
    """These paths, for a command that opens one file after the other. The headers of
    the next ones are read side by side before it asks for them: a slow disk brings
    many of them in the time of one."""
    from torchfits import _native

    for i, path in enumerate(paths):
        if i % _FILES_AHEAD == 0:
            ahead = paths[i : i + _FILES_AHEAD]
            if len(ahead) > 1 and all(map(_native.is_plain, ahead)):
                _native.look_ahead(ahead)
        yield path


def iter_file_hdu_pairs(
    paths: Sequence[str], hdu: str | None, *, inherit: bool = False
) -> Iterator[tuple[str, int, Any]]:
    import torchfits

    for path in with_look_ahead(paths):
        if is_remote_path(path):
            raise IoError(f"remote paths are not supported: {path}")
        try:
            with torchfits.open(path, inherit=inherit) as hdul:
                for index in selected_hdu_indices(len(hdul), hdu, path=path):
                    yield path, index, hdul[index]
        except CliError:
            raise
        except Exception as exc:
            raise IoError(f"{path}: {exc}") from exc
