"""``torchfits setkey`` — set, rename, or delete FITS header keywords."""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
from pathlib import Path
from typing import Any

import torchfits
from torchfits._io_engine._header_edit import (
    HduPlan,
    HeaderEdit,
    apply_plan,
    plan_edit,
    prepare_edit,
    require_editable_file,
)

from .common import (
    Inputs,
    EXIT_OK,
    IoError,
    UsageError,
    add_file_jobs_arg,
    add_hdu_arg,
    ensure_unique_basenames,
    expand_at_list_paths,
    hdu_out_of_range,
    resolve_file_jobs,
    resolve_paths,
    run_file_jobs,
    staged_output,
)


def add_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "setkey",
        help="set, rename, or delete a FITS header keyword (MEF / multi-file)",
        description=(
            "Set (--key/--value), rename (--rename OLD=NEW), or delete (--delete KEY) "
            "header keywords in place (compressed images stay as they are). "
            "Paths may include @list files. "
            "-J fans out across files; copies use a binary file copy then edit."
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="input FITS path(s); @list expands one path per line; --stdin may be the only source",
    )
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="read paths from stdin (one per line; may be used without positional paths)",
    )
    parser.add_argument(
        "-k",
        "--key",
        help="header keyword to set (supports long / HIERARCH names)",
    )
    parser.add_argument(
        "--value",
        help=(
            "new value when setting --key: true/false -> bool, plain numeric "
            "literals (12, -3, 1.5e3) -> int/float, anything else (e.g. '007', "
            "'1_000') -> string; a non-finite number is a usage error"
        ),
    )
    parser.add_argument(
        "--rename",
        metavar="OLD=NEW",
        help="rename a keyword (e.g. --rename OBJECT=TARGET)",
    )
    parser.add_argument(
        "--delete",
        metavar="KEY",
        action="append",
        default=None,
        help="delete keyword(s); repeatable",
    )
    parser.add_argument(
        "--template",
        metavar="FILE",
        help=(
            "apply the edits listed in FILE, one per line (the syntax of "
            "fthedit and of CFITSIO templates): 'KEY = value / comment' sets, "
            "'-KEY' deletes, '-OLD NEW' renames, 'HISTORY text' / 'COMMENT text' append; "
            "blank lines and lines starting with '#' are skipped"
        ),
    )
    parser.add_argument(
        "--checksum",
        action="store_true",
        help=(
            "write (or update) CHECKSUM/DATASUM on the selected HDUs, after "
            "any other edit (fitscheck --write; use -e all for every HDU)"
        ),
    )
    add_hdu_arg(
        parser,
        default="0",
        help="HDU index, comma list, or 'all' (default: 0)",
    )
    parser.add_argument(
        "-o",
        "--out",
        help="output path when editing a single input (default: in place)",
    )
    parser.add_argument(
        "--out-dir",
        help="write edited copies into this directory (multi-file)",
    )
    add_file_jobs_arg(parser)
    parser.set_defaults(func=run)


# Plain FITS-style numeric literals only: Python's int()/float() also accept
# '1_000', '007', ' 5 ', 'inf' and 'nan', which would silently turn a string
# value (an ID with leading zeros, say) into a number.
_INT_LITERAL = re.compile(r"[+-]?(?:0|[1-9][0-9]*)")
_FLOAT_LITERAL = re.compile(
    r"[+-]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)


def _parse_value(raw: str) -> Any:
    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if _INT_LITERAL.fullmatch(raw):
        return int(raw)
    if _FLOAT_LITERAL.fullmatch(raw):
        value = float(raw)
        if not math.isfinite(value):
            raise UsageError(f"--value {raw!r} overflows a FITS floating-point value")
        return value
    return raw


def _template_value(text: str, where: str) -> tuple[Any, str | None]:
    """``value [/ comment]`` of a template line as (value, comment).

    The value is read as a FITS card value (``_fits_verify.parse_value``):
    a quoted string, ``T``/``F``, an integer, a real (``1.5D0`` too) or a
    complex ``(re, im)``. An unquoted word is a string, as in CFITSIO
    templates.
    """
    from torchfits._fits_verify import parse_value

    stripped = text.strip()
    kind, raw, problem = parse_value(stripped)
    if kind == "undefined" and not raw:
        raise UsageError(f"{where}: no value")
    if problem is not None and not (kind == "undefined" and "illegal value" in problem):
        raise UsageError(f"{where}: {problem}")
    value: Any
    if kind == "string":
        after = stripped[len(raw) + 2 :]
        value = raw.replace("''", "'").rstrip()
    elif kind == "undefined":  # an unquoted word or phrase: a string
        word, slash, comment_text = stripped.partition("/")
        return word.strip(), (comment_text.strip() or None) if slash else None
    else:
        after = stripped[len(raw) :]
        if kind == "logical":
            value = raw == "T"
        elif kind == "integer":
            value = int(raw)
        elif kind == "real":
            value = float(raw.replace("D", "E").replace("d", "e"))
            if not math.isfinite(value):
                raise UsageError(
                    f"{where}: {raw!r} overflows a FITS floating-point value"
                )
        else:  # complex
            re_part, im_part = raw.strip("()").split(",")
            value = complex(float(re_part), float(im_part))
    _, slash, comment_text = after.partition("/")
    return value, (comment_text.strip() or None) if slash else None


def _read_template(path: str) -> list[tuple[str, tuple[Any, ...]]]:
    """The edits of an fthedit / CFITSIO-style template file, in file order,
    each as ``(where, op)`` (``where`` is ``--template FILE:LINE``)."""
    from torchfits._io_engine._header_edit import prepare_ordered_op

    try:
        with open(path, encoding="ascii") as handle:
            lines = handle.read().splitlines()
    except UnicodeDecodeError:
        raise UsageError(
            f"--template {path}: FITS headers hold ASCII text only"
        ) from None
    except OSError as exc:
        raise UsageError(f"--template {path}: {exc.strerror or exc}") from None
    out: list[tuple[str, tuple[Any, ...]]] = []
    for number, line in enumerate(lines, start=1):
        where = f"--template {path}:{number}"
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        op: tuple[Any, ...]
        if line[:8] == " " * 8:
            # CFITSIO: a line whose first 8 columns are blank is a
            # commentary card with a blank keyword.
            op = ("blank", line[8:].rstrip())
        elif text.startswith("-"):
            names = text[1:].split()
            if len(names) == 1:
                op = ("delete", names[0])
            elif len(names) == 2:
                op = ("rename", names[0], names[1])
            else:
                raise UsageError(f"{where}: '-KEY' deletes, '-OLD NEW' renames")
        elif (head := text[:8].strip().upper()) in ("HISTORY", "COMMENT") and text[
            :8
        ].upper().startswith(head):
            # The text starts at column 9, as in CFITSIO ffgthd: a second
            # space after the keyword is part of it.
            op = ("history" if head == "HISTORY" else "comment", text[8:])
        else:
            equals, quote = text.find("="), text.find("'")
            if equals >= 0 and (quote < 0 or equals < quote):
                key, _, rest = text.partition("=")
            else:
                key, _, rest = text.partition(" ")
            key = key.strip()
            if not key:
                raise UsageError(f"{where}: no keyword")
            value, comment = _template_value(rest, where)
            op = ("set", key, value, comment)
        try:
            out.append((where, prepare_ordered_op(op)))
        except (ValueError, TypeError) as exc:
            raise UsageError(f"{where}: {exc}") from None
    return out


def _parse_hdus(spec: str, n_hdus: int, path: str | None = None) -> list[int]:
    text = spec.strip().lower()
    if text in {"all", "*"}:
        return list(range(n_hdus))
    out: list[int] = []
    seen: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            idx = int(part)
        except ValueError as exc:
            raise UsageError(f"invalid HDU index: {part!r}") from exc
        if idx < 0 or idx >= n_hdus:
            raise hdu_out_of_range(path, idx, n_hdus)
        # Same rule as common.parse_hdu_list: a repeated index would plan the
        # same card edits twice. The edits are idempotent today, but the plan
        # length is what other commands turn into an output HDU count.
        if idx in seen:
            raise UsageError(f"duplicate HDU index in --hdu: {idx}")
        seen.add(idx)
        out.append(idx)
    if not out:
        raise UsageError("--hdu must list indices or 'all'")
    return out


def _prepare_edits(
    *,
    key: str | None,
    value: str | None,
    rename: str | None,
    delete_keys: list[str],
    stamp: bool = False,
    template: list[tuple[str, tuple[Any, ...]]] | None = None,
) -> HeaderEdit:
    """Normalize and validate the file-independent parts of an edit request.

    A template's lines apply first, in file order; the flags after them.
    """
    renames: list[tuple[str, str]] = []
    if rename is not None:
        if "=" not in rename:
            raise UsageError("--rename must be OLD=NEW")
        old_raw, _, new_raw = rename.partition("=")
        renames.append((old_raw, new_raw))
    sets: list[tuple[str, Any, str | None]] = []
    if key is not None:
        if value is None:  # unreachable: run() validates --key/--value pairing
            raise UsageError("--key requires --value")
        sets.append((key, _parse_value(value), None))
    ordered = [op for _where, op in template or ()]
    try:
        edit = prepare_edit(
            sets=sets,
            deletes=delete_keys,
            renames=renames,
            stamp=stamp,
            stamp_option="--checksum",
            ordered=ordered,
        )
    except (ValueError, TypeError) as exc:
        raise UsageError(str(exc)) from exc
    return edit


def _plan_edits(path: str, *, hdu_spec: str, edit: HeaderEdit) -> list[HduPlan]:
    """Validate the edit against ``path``'s headers; read-only.

    ``edit.stamp`` (``--checksum``) adds a checksum op to every selected HDU,
    so its CHECKSUM/DATASUM are written whether or not it had them.
    """
    with torchfits.open(path) as hdul:
        n_hdus = len(hdul)
    hdus = _parse_hdus(hdu_spec, n_hdus, path)
    # Nothing is written until the whole batch is known to succeed, so a
    # failed run leaves the file untouched.
    try:
        return plan_edit(path, hdus, edit)
    except (ValueError, KeyError) as exc:  # refused edit / missing keyword
        raise UsageError(str(exc)) from exc


def _same_file(src: str, dest: str) -> bool:
    try:
        return os.path.samefile(src, dest)
    except OSError:
        return False


def _edit_one(job: tuple[str, str, str, HeaderEdit]) -> None:
    src, dest, hdu_spec, edit = job
    try:
        # Validate against the source first: a rejected edit must not leave
        # an unedited copy behind at the destination.
        plan = _plan_edits(src, hdu_spec=hdu_spec, edit=edit)
        if os.path.realpath(src) == os.path.realpath(dest):
            # dest resolves to src (e.g. --out-dir reaching the input's
            # directory through a symlink): edit in place, as with dest == src.
            require_editable_file(src)
            apply_plan(src, plan)
            return
        require_editable_file(src, writable=False)
        # Copy and edit a temp file, published only once every edit landed:
        # a failure never leaves a half-edited copy, nor clobbers an
        # existing dest.
        with staged_output(dest, gzip_gz=False) as temp_path:
            inputs = Inputs(src)
            shutil.copy2(src, temp_path)
            inputs.check()
            apply_plan(temp_path, plan)
    except UsageError:
        raise
    except IoError:
        raise
    except Exception as exc:
        raise IoError(f"{src}: {exc}") from exc


def run(args: argparse.Namespace) -> int:
    delete_keys = list(args.delete or [])
    template = _read_template(args.template) if args.template else None
    if template is not None and not template:
        raise UsageError(f"--template {args.template} lists no edits")
    if (
        not args.key
        and not args.rename
        and not delete_keys
        and not args.checksum
        and not template
    ):
        raise UsageError(
            "provide --key/--value, --rename OLD=NEW, --delete KEY, --template "
            "FILE and/or --checksum"
        )
    if args.key and args.value is None:
        raise UsageError("--value is required with --key")
    if args.value is not None and not args.key:
        raise UsageError("--value requires --key")
    edits = _prepare_edits(
        key=args.key,
        value=args.value,
        rename=args.rename,
        delete_keys=delete_keys,
        stamp=bool(args.checksum),
        template=template,
    )

    paths = expand_at_list_paths(resolve_paths(args.inputs, use_stdin=args.stdin))
    if args.out and len(paths) != 1:
        raise UsageError("--out requires exactly one input path")
    if args.out_dir and args.out:
        raise UsageError("use either --out or --out-dir, not both")

    # In-place parallel edits on the same path race each other.
    if not args.out and not args.out_dir:
        seen: dict[str, str] = {}
        for path in paths:
            key = str(Path(path).resolve()) if Path(path).exists() else path
            prior = seen.get(key)
            if prior is not None:
                raise UsageError(
                    f"duplicate in-place path under -J: {path!r} (also {prior})"
                )
            seen[key] = path

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir is not None:
        ensure_unique_basenames(paths, directory=out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, str, str, HeaderEdit]] = []
    for src in paths:
        if out_dir is not None:
            dest = str(out_dir / Path(src).name)
        elif args.out:
            dest = str(args.out)
        else:
            dest = src
        if os.path.realpath(src) != os.path.realpath(dest) and _same_file(src, dest):
            # A hard link to the input: refused, as copy and arith refuse it.
            raise UsageError(f"refusing same-path rewrite in place: {src}")
        jobs.append((src, dest, args.hdu, edits))

    file_jobs = resolve_file_jobs(int(args.file_jobs), len(jobs))
    run_file_jobs(jobs, _edit_one, file_jobs)
    return EXIT_OK
