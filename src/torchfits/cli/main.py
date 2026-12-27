"""``torchfits`` argparse dispatch."""

from __future__ import annotations

import argparse
import os
import sys
from importlib import import_module
from typing import Any, Callable

from torchfits import __version__


def _lazy(module: str, function: str = "add_parser") -> Callable[[Any], None]:
    """A parser adder that imports its command module only when called."""

    def add(subparsers: Any) -> None:
        getattr(import_module(f"{__package__}.{module}"), function)(subparsers)

    return add


# (command, help, module[, parser function]). Command modules are imported
# only when their command runs (or the full parser is built for help and
# errors): importing all of them costs more than most commands do.
_COMMAND_TABLE: tuple[tuple[str, ...], ...] = (
    ("info", "HDU inventory", "cmds_info"),
    ("header", "dump headers (all HDUs)", "cmds_header"),
    ("verify", "verify checksum keywords", "cmds_verify"),
    ("diff", "compare FITS files", "cmds_diff"),
    ("stats", "image statistics", "cmds_stats"),
    ("table", "table schema/preview", "cmds_table"),
    ("convert", "convert to parquet/csv/tsv/arrow/votable or PNG", "cmds_convert"),
    ("copy", "byte-copy FITS file(s)", "cmds_copy"),
    ("arith", "image ±×÷ scalar or image", "cmds_arith"),
    ("cutout", "pixel cutout", "cmds_cutout"),
    (
        "compress",
        "tile-compress (--out-dir / --split hdu)",
        "cmds_compress",
        "add_compress_parser",
    ),
    (
        "decompress",
        "decompress (--out-dir / --split hdu)",
        "cmds_compress",
        "add_decompress_parser",
    ),
    ("transform", "apply transforms", "cmds_transform"),
    ("probe", "probe files or URLs", "cmds_probe"),
    ("cache", "inspect and manage the remote-file cache", "cmds_cache"),
    ("setkey", "set header keyword", "cmds_setkey"),
)
# (name, parser adder, help): the dispatch table other tools read.
_SUBCOMMANDS: tuple[tuple[str, Callable[[Any], None], str], ...] = tuple(
    (name, _lazy(*where), help_text) for name, help_text, *where in _COMMAND_TABLE
)
_COMMANDS = frozenset(name for name, *_ in _SUBCOMMANDS)


def build_parser(command: str | None = None) -> argparse.ArgumentParser:
    """The CLI parser: every command, or only *command* (what ``main`` runs)."""
    parser = argparse.ArgumentParser(prog="torchfits", description="FITS I/O CLI")
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, add_command, _help in _SUBCOMMANDS:
        if command is None or name == command:
            add_command(subparsers)
    return parser


def _requested_command(argv: list[str]) -> str | None:
    """The command *argv* runs, when it names one before any top-level option.

    ``None`` (``-h``, ``--version``, no command, an unknown one) builds the
    full parser, so top-level help and the missing / unknown command errors
    list every command.
    """
    for token in argv:
        if token.startswith("-"):
            return None
        return token if token in _COMMANDS else None
    return None


def _discard_stdout() -> None:
    """Point stdout at ``os.devnull`` so a later flush cannot fail again.

    ``torchfits info many.fits | head -1`` closes the read end while we are
    still writing. The standard remedy is to redirect the real file
    descriptor: the buffered bytes are lost either way, but the interpreter's
    exit-time flush then succeeds instead of reporting "Exception ignored on
    flushing sys.stdout" and exiting 120.
    """
    from torchfits import _posix

    try:
        devnull = _posix.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
    except (OSError, ValueError):  # detached/closed stdout in embedders
        pass


def main(argv: list[str] | None = None) -> int:
    from .common import (
        PROGRESS,
        CliError,
        EXIT_INTERNAL,
        EXIT_INTERRUPT,
        EXIT_IO,
        EXIT_OK,
    )

    try:
        argv = sys.argv[1:] if argv is None else list(argv)
        # The answer to --version needs none of the commands.
        is_simple = argv[:1] == ["--version"]
        command = "" if is_simple else _requested_command(argv)
        # Tools (and tests) substitute a zero-argument build_parser: pass the
        # command only to a build_parser that takes it.
        code_obj = getattr(build_parser, "__code__", None)
        takes_command = code_obj is not None and code_obj.co_argcount > 0
        parser = (
            build_parser(command)
            if command is not None and takes_command
            else build_parser()
        )
        args = parser.parse_args(argv)
        PROGRESS.enabled = bool(getattr(args, "progress", False))
        code = int(args.func(args))
    except CliError as exc:
        print(exc, file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_INTERRUPT
    except BrokenPipeError:
        _discard_stdout()
        return EXIT_OK
    except OSError as exc:
        print(exc, file=sys.stderr)
        return EXIT_IO
    except Exception:
        import traceback

        traceback.print_exc()
        return EXIT_INTERNAL
    # Flush here rather than leaving it to interpreter shutdown: stdout is
    # block-buffered whenever it is not a TTY, so a closed downstream pipe
    # would otherwise be reported as exit 120 plus shutdown noise, neither of
    # which is in the documented exit-code table. A truncated pipe is not a
    # failure -- the consumer chose to stop reading -- so the command's own
    # exit code is preserved either way.
    try:
        sys.stdout.flush()
    except BrokenPipeError:
        _discard_stdout()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
