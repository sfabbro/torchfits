"""Keyword edits of an existing header: :func:`torchfits.update_header` and
``torchfits setkey`` share this one planner and applier.

An edit is validated against each target HDU's current header before any
byte is written, so a refused edit leaves the file untouched. It is then
applied through card update/delete only -- never a full header
replay, which would duplicate HISTORY/COMMENT blocks -- inside
:func:`._header_space.edit_header_safely`: in place when the new cards fit
in the header's blank padding, else on a copy published atomically. An HDU
that carried ``CHECKSUM``/``DATASUM`` keeps them up to date.

Torch-free: only header metadata and the native card writers are used.
"""

from __future__ import annotations

import functools
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from torchfits import _native

from .._compression import sniff
from .._errors import FITSFileNotFoundError, FITSPermissionError
from .._hdu.card import written_key_name
from .._hdu.header import Header, _normalize_header_value
from ._file_ops import one_change_at_a_time
from ._hdu_lookup import is_local_fits_path
from ._header_space import cards_needed, edit_header_safely
from .checksum_api import _validate_hdu
from .paths import edit_path, guard_fits_path

# Cards that define the HDU's data layout. CFITSIO maintains them; an edit
# would either be dropped silently or corrupt the file, so they are refused.
STRUCTURAL_KEY = re.compile(
    r"^(SIMPLE|XTENSION|BITPIX|NAXIS[0-9]*|PCOUNT|GCOUNT|TFIELDS|TFORM[0-9]+"
    r"|TBCOL[0-9]+|EXTEND|THEAP|END)$"
)
# Tile-compression cards: on a compressed HDU they describe how to rebuild
# the image from the tile table.
COMPRESSION_KEY = re.compile(
    r"^Z(IMAGE|SIMPLE|TENSION|EXTEND|BITPIX|NAXIS[0-9]*|TILE[0-9]+|CMPTYPE"
    r"|NAME[0-9]+|VAL[0-9]+|QUANTIZ|DITHER0|PCOUNT|GCOUNT|BLANK|SCALE|ZERO"
    r"|MASKCMP|HECKSUM|DATASUM|THEAP)$"
)
CHECKSUM_KEYS = frozenset({"CHECKSUM", "DATASUM"})
_COMPRESSION_CARDS = ("ZCMPTYPE", "ZBITPIX", "ZNAXIS", "ZTILE1")
_SHORT_KEY = re.compile(r"[A-Z0-9_-]{1,8}")
_HIERARCH_KEY = re.compile(r"[A-Z0-9_.-]+(?: +[A-Z0-9_.-]+)*")
_NOT_VALUED = frozenset({"HISTORY", "COMMENT", "CONTINUE"})
# Deleting one of these takes away all of its lines.
_TEXTS = frozenset({"HISTORY", "COMMENT"})


def _refuse_unprintable_keyword(raw: str) -> None:
    """Raise as ``detail::require_fits_ascii`` does for a keyword's UTF-8 bytes."""
    for index, byte in enumerate(raw.encode("utf-8", "surrogatepass")):
        if not 32 <= byte <= 126:
            raise ValueError(
                "FITS keyword must contain only printable ASCII characters "
                f"(32..126); unexpected byte {byte} at index {index}"
            )


def normalize_keyword(raw: Any) -> str:
    """The card name for *raw*: short keys uppercased, long ones HIERARCH.

    A name longer than 8 characters or containing a space becomes an
    upper-cased ``HIERARCH`` card (ESO convention), as the writers spell it;
    a ``HIERARCH`` name that fits a short card is that card, as they write it.
    Characters CFITSIO would silently drop (``=``, ``/``, ...) are refused:
    they would make it write a different keyword. So is a name that is not
    printable ASCII, naming the byte as the native writers do: ``strip()``
    took ``"OBJECT\t"`` for OBJECT and ``"bzero\xa0"`` for BZERO, so the
    card was set under another keyword, and ``"HISTORY\t"`` was refused as a
    HISTORY card.
    """
    if not isinstance(raw, str):
        raise TypeError(f"a header keyword must be a str, got {type(raw).__name__}")
    return _normalized(raw)


@functools.lru_cache(maxsize=4096)
def _normalized(raw: str) -> str:
    if not (raw.isascii() and raw.isprintable()):
        _refuse_unprintable_keyword(raw)
    key = raw.strip()
    upper = key.upper()
    if upper.startswith("HIERARCH ") and _SHORT_KEY.fullmatch(
        upper[len("HIERARCH ") :].strip()
    ):
        # The writers drop the token from a name that fits a short card
        # (detail::sanitize_fits_key): "HIERARCH ZNAXIS1" is written as
        # ZNAXIS1, so it is checked, and named, as that keyword. Passed as
        # given, it set a compressed image's ZNAXIS1, and "HIERARCH CONTINUE"
        # added a CONTINUE card on every call.
        key = upper = upper[len("HIERARCH ") :].strip()
    if not key or upper in _NOT_VALUED:
        raise ValueError(
            f"keyword {raw!r} must be a normal FITS card (not HISTORY/COMMENT)"
        )
    if upper.startswith("HIERARCH "):
        bare = upper[len("HIERARCH ") :].strip()
    elif " " in key or len(key) > 8:
        bare = upper
    elif _SHORT_KEY.fullmatch(upper):
        return upper
    else:
        raise ValueError(
            f"keyword {raw!r} is not a valid FITS keyword: a keyword of up to 8 "
            "characters uses only A-Z, 0-9, '-' and '_' (write "
            f"'HIERARCH {key}' for a free-form name)"
        )
    if not _HIERARCH_KEY.fullmatch(bare):
        raise ValueError(
            f"keyword {raw!r} is not a valid HIERARCH keyword: use letters, "
            "digits, '-', '_', '.' and spaces"
        )
    return f"HIERARCH {bare}"


@functools.lru_cache(maxsize=4096)
def reject_structural(key: str, *, compressed: bool = False, where: str = "") -> None:
    """Refuse a card that describes the HDU's layout (``ValueError``)."""
    name = key.upper()
    if STRUCTURAL_KEY.match(name) or (compressed and COMPRESSION_KEY.match(name)):
        prefix = f"{where}: " if where else ""
        raise ValueError(
            f"{prefix}{key} is a structural keyword and cannot be edited "
            "(it follows from the layout of the data)"
        )


def check_value(key: str, value: Any) -> Any:
    """A header value CFITSIO can write, or ``TypeError``/``ValueError``.

    Checked before any card is written, so a bad value in a batch never
    leaves the earlier cards of that batch applied.
    """
    value = _normalize_header_value(value)
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{key}: FITS cannot store the value {value!r}")
        return value
    if isinstance(value, complex):
        if not (math.isfinite(value.real) and math.isfinite(value.imag)):
            raise ValueError(f"{key}: FITS cannot store the value {value!r}")
        return value
    if isinstance(value, str):
        _check_text(key, value)
        return value
    raise TypeError(
        f"{key}: a header value must be str, int, float, bool, complex or None, "
        f"got {type(value).__name__}"
    )


def _check_text(key: str, text: str) -> None:
    if not text.isascii() or not (text.isprintable() or text == ""):
        raise ValueError(f"{key}: FITS header text must be printable ASCII: {text!r}")


def _is_compressed_image(header: Any) -> bool:
    if header.get("ZIMAGE") is True:
        return True
    return any(card in header for card in _COMPRESSION_CARDS)


def _header_key(header: Any, key: str) -> str | None:
    """The spelling under which ``key`` is stored in ``header``, if present.

    :func:`normalize_keyword` spells long keys ``HIERARCH X``, but a parsed
    header stores a HIERARCH card under its bare name ``X``.
    """
    return header._name_of(key) if key in header else None


@dataclass(frozen=True)
class HeaderEdit:
    """A validated, file-independent edit request.

    Applied to each HDU in this order: ``ordered`` (a template's lines, one
    by one against the header as each leaves it, as CFITSIO applies a
    template), then ``deletes``, ``renames``, ``sets``, ``history``,
    ``comments``, then the checksum refresh/stamp.
    """

    sets: tuple[tuple[str, Any, str | None], ...] = ()
    deletes: tuple[str, ...] = ()
    renames: tuple[tuple[str, str], ...] = ()
    history: tuple[str, ...] = ()
    comments: tuple[str, ...] = ()
    stamp: bool = False
    # ("set", key, value, comment) | ("delete", key) | ("rename", old, new)
    # | ("history", text) | ("comment", text) | ("blank", text)
    ordered: tuple[tuple[Any, ...], ...] = ()

    def named_keys(self) -> set[str]:
        keys = {*self.deletes, *(k for k, _v, _c in self.sets)}
        for old, new in self.renames:
            keys.update((old, new))
        for op in self.ordered:
            if op[0] in ("set", "delete"):
                keys.add(op[1])
            elif op[0] == "rename":
                keys.update(op[1:3])
        return keys

    def all_ops(self) -> list[tuple[Any, ...]]:
        """Every requested op, in the order it applies."""
        return [
            *self.ordered,
            *(("delete", key) for key in self.deletes),
            *(("rename", old, new) for old, new in self.renames),
            *(("set", *card) for card in self.sets),
            *(("history", line) for line in self.history),
            *(("comment", line) for line in self.comments),
        ]


def prepare_edit(
    *,
    sets: Iterable[tuple[str, Any, str | None]] = (),
    deletes: Iterable[str] = (),
    renames: Iterable[tuple[str, str]] = (),
    history: Iterable[str] = (),
    comments: Iterable[str] = (),
    stamp: bool = False,
    stamp_option: str = "checksum='write'",
    ordered: Iterable[tuple[Any, ...]] = (),
) -> HeaderEdit:
    """Normalize and validate the file-independent parts of an edit.

    *stamp_option* names the caller's stamping switch in the error raised
    when a stamped edit also names CHECKSUM/DATASUM. *ordered* ops are
    validated one by one (see :func:`prepare_ordered_op`).
    """
    ordered_ops = tuple(prepare_ordered_op(op) for op in ordered)
    del_keys = tuple(
        text if (text := str(raw).strip().upper()) in _TEXTS else normalize_keyword(raw)
        for raw in deletes
    )
    rename_pairs: list[tuple[str, str]] = []
    for old_raw, new_raw in renames:
        old_key, new_key = normalize_keyword(old_raw), normalize_keyword(new_raw)
        if old_key == new_key:
            raise ValueError(f"rename {old_raw}={new_raw} names the same keyword")
        rename_pairs.append((old_key, new_key))
    set_cards: list[tuple[str, Any, str | None]] = []
    for raw, value, comment in sets:
        key = normalize_keyword(raw)
        if comment is not None:
            if not isinstance(comment, str):
                raise TypeError(f"{key}: a card comment must be a str")
            _check_text(key, comment)
        set_cards.append((key, check_value(key, value), comment or None))
    if stamp:
        named = {*del_keys, *(k for pair in rename_pairs for k in pair)}
        named |= HeaderEdit(ordered=ordered_ops).named_keys()
        if (named | {k for k, _v, _c in set_cards}) & CHECKSUM_KEYS:
            raise ValueError(
                f"{stamp_option} computes CHECKSUM/DATASUM; do not also edit them"
            )
    for key in (*del_keys, *(k for pair in rename_pairs for k in pair)):
        reject_structural(key)
        if key.upper() in CHECKSUM_KEYS:
            # CFITSIO refuses to delete them; a rename would leave a stale one.
            raise ValueError(
                f"{key} cannot be deleted or renamed: it is recomputed after "
                "the edit, or stamped on request"
            )
    for key, _value, _comment in set_cards:
        reject_structural(key)
    texts: dict[str, tuple[str, ...]] = {}
    for label, lines in (("HISTORY", history), ("COMMENT", comments)):
        if isinstance(lines, str):
            lines = (lines,)
        texts[label] = tuple(str(line) for line in lines)
        for line in texts[label]:
            _check_text(label, line)
    return HeaderEdit(
        sets=tuple(set_cards),
        deletes=del_keys,
        renames=tuple(rename_pairs),
        history=texts["HISTORY"],
        comments=texts["COMMENT"],
        stamp=bool(stamp),
        ordered=ordered_ops,
    )


def prepare_ordered_op(op: tuple[Any, ...]) -> tuple[Any, ...]:
    """One template op, normalized and validated as :func:`prepare_edit`
    validates its kind (raises ``ValueError`` / ``TypeError``)."""
    kind = op[0]
    if kind == "set":
        edit = prepare_edit(sets=[op[1:4]])
        return ("set", *edit.sets[0])
    if kind == "delete":
        return ("delete", prepare_edit(deletes=[op[1]]).deletes[0])
    if kind == "rename":
        return ("rename", *prepare_edit(renames=[(op[1], op[2])]).renames[0])
    if kind in ("history", "comment", "blank"):
        text = str(op[1])
        _check_text(kind.upper() if kind != "blank" else "blank card", text)
        return (kind, text)
    raise ValueError(f"unknown header edit {kind!r}")


@dataclass
class HduPlan:
    hdu: int
    ops: list[tuple[Any, ...]]
    refresh_sums: bool
    need: int  # upper bound of cards the edit adds to this header


def _missing(path: str, hdu: int, key: str, header: Any) -> Exception:
    from .._errors import KeywordNotFoundError

    shown = key[len("HIERARCH ") :].strip() if key.startswith("HIERARCH ") else key
    return KeywordNotFoundError.for_keys(
        [shown], header.keys(), path=path, hdu=hdu, hint=""
    )


def plan_edit(path: str, hdus: Sequence[int], edit: HeaderEdit) -> list[HduPlan]:
    """Validate *edit* against *path*'s headers and resolve the card ops.

    Read-only. Raises ``ValueError`` (structural / compression keyword,
    rename onto an existing keyword) or :class:`KeywordNotFoundError` (a
    deleted or renamed keyword the HDU lacks), naming the file and HDU.
    """
    from .hdu_api import autodetect_hdu, get_header

    plans: list[HduPlan] = []
    for hdu in hdus:
        # The edit is one of the cards that are in the file.
        original = get_header(path, hdu, autodetect_hdu=autodetect_hdu, stored=True)
        header = Header(original)
        where = f"{path}[{hdu}]"
        # An HDU that carried CHECKSUM/DATASUM gets them brought up to date after the
        # edit (as fthedit / astropy do); a stale CHECKSUM would make verify
        # fail. Edits that set those cards themselves are left as requested.
        refresh = edit.stamp or (
            any(k in header for k in CHECKSUM_KEYS)
            and not edit.named_keys() & CHECKSUM_KEYS
        )
        if _is_compressed_image(header):
            for key in edit.named_keys():
                reject_structural(key, compressed=True, where=where)
        ops: list[tuple[Any, ...]] = []
        wanted = edit.all_ops()
        # One op at a time against the header as the earlier ops leave it:
        # a template's "FOO = 3" then "-FOO" deletes FOO, and "OLD = 5" then
        # "-OLD NEW" renames the 5. Nothing else asks for what a card became.
        asks = any(op[0] in ("delete", "rename") for op in wanted)
        for op in wanted:
            kind = op[0]
            if kind == "delete":
                present = _header_key(header, op[1])
                if present is None:
                    raise _missing(path, hdu, op[1], header)
                ops.append(("delete", present))
                del header[present]
            elif kind == "rename":
                old_key, new_key = op[1], op[2]
                present = _header_key(header, old_key)
                if present is None:
                    raise _missing(path, hdu, old_key, header)
                if _header_key(header, new_key) is not None:
                    raise ValueError(
                        f"{where}: cannot rename {old_key} to {new_key}: "
                        f"{new_key} already exists"
                    )
                card = next(c for c in header.cards if c.key == present)
                ops.append(("set", new_key, card.value, card.comment or None))
                ops.append(("delete", present))
                header[new_key] = (
                    (card.value, card.comment) if card.comment else card.value
                )
                del header[present]
            elif kind == "set":
                ops.append(op)
                if asks:
                    # Keep the comment too: a later rename carries the card.
                    header[op[1]] = (op[2], op[3]) if op[3] else op[2]
            else:  # history, comment, blank
                ops.append(op)
        if edit.stamp:
            ops.append(("checksum",))
        updates: list[tuple[str, Any]] = [
            (op[1], op[2]) for op in ops if op[0] == "set"
        ]
        commentary = {"history": "HISTORY", "comment": "COMMENT", "blank": ""}
        for kind, card_key in commentary.items():
            lines = [op[1] for op in ops if op[0] == kind]
            if lines:
                updates.append((card_key, lines))
        need = cards_needed(original, updates)
        if refresh and ops:
            need += sum(key not in original for key in CHECKSUM_KEYS)
        plans.append(HduPlan(hdu, ops, refresh, need))
    return plans


def apply_plan(path: str, plans: Sequence[HduPlan], *, atomic: bool = False) -> bool:
    """Apply *plans* to *path*; ``True`` when edited in place.

    Edits that fit in each header's blank padding change only header bytes;
    one that needs another 2880-byte block would shift the rest
    of the file inside it, so it runs on a copy published atomically instead,
    as every *atomic* edit does.
    """

    def edit(target: str) -> None:
        for plan in plans:
            _write_ops(target, plan)
            _refresh_sums(target, plan)

    needs = {plan.hdu: plan.need for plan in plans}
    in_steps = None
    if len(plans) == 1:
        in_steps = (
            lambda target: _write_ops(target, plans[0], is_alone=True),
            lambda target: _complete(target, plans[0]),
        )
    # Whoever writes to the file empties the caches of what was read from it.
    return edit_header_safely(path, needs, edit, in_steps=in_steps, atomic=atomic)


def _write_ops(path: str, plan: HduPlan, *, is_alone: bool = False) -> None:
    """Make the changes of *plan*, to a file that ends with this header if it
    *is_alone*."""
    from .. import io as _io

    cards: list[tuple[str, Any, str]] = []
    for op in plan.ops:
        kind = op[0]
        if kind == "delete":
            _io._write_header_cards_if_supported(
                path, plan.hdu, cards, is_alone=is_alone
            )
            cards = []
            _io._delete_header_key_if_supported(
                path, plan.hdu, op[1], is_alone=is_alone
            )
        elif kind == "set":
            _, key, value, comment = op
            cards.append((key, value, comment or ""))
        elif kind == "history":
            cards.append(("HISTORY", op[1], ""))
        elif kind == "comment":
            cards.append(("COMMENT", op[1], ""))
        elif kind == "blank":
            cards.append(("", op[1], ""))
    # Consecutive card writes go through one open of the file.
    _io._write_header_cards_if_supported(path, plan.hdu, cards, is_alone=is_alone)


def _complete(path: str, plan: HduPlan) -> None:
    """Do what waited for the data behind a header that was alone."""
    if plan.refresh_sums:
        _refresh_sums(path, plan)
    else:
        _native.write_cards(path, plan.hdu, [])


def _refresh_sums(path: str, plan: HduPlan) -> None:
    from .. import io as _io

    if plan.refresh_sums and plan.ops:
        _native.write_checksums(path, plan.hdu, only_header=True)
        _io._invalidate_path_caches(path)


def require_editable_file(path: str, *, writable: bool = True) -> None:
    """Refuse what cannot be edited in place: remote, missing, whole-file
    compressed, or CFITSIO extended-syntax paths (and, with *writable*, a
    file this process cannot write). The file checked is the one that
    an edit opens (:func:`~.paths.edit_path`): ``"!x.fits"`` is a file of
    that name."""
    if not is_local_fits_path(path):
        raise ValueError(
            f"{path}: a header can only be edited in a local file; download it "
            "first (torchfits.stage) and edit the copy"
        )
    if path.endswith("]"):
        raise ValueError(
            f"{path}: pass a plain file path; select the HDU with hdu= instead "
            "of a [...] section"
        )
    name = edit_path(path)
    try:
        wrapper = sniff(name)
    except FileNotFoundError:
        raise FITSFileNotFoundError(f"FITS file not found: {path}") from None
    except IsADirectoryError:
        raise IsADirectoryError(f"{path} is a directory, not a FITS file") from None
    if wrapper is not None:
        raise ValueError(
            f"{path} is {wrapper}-compressed as a whole, so its header cannot be "
            "edited in place: decompress it, edit the .fits file, and "
            "recompress it"
        )
    if writable and not os.access(name, os.W_OK):
        raise FITSPermissionError(f"{path}: the file is not writable")


def _card_updates(
    updates: Mapping[str, Any] | None,
) -> list[tuple[str, Any, str | None]]:
    if updates is None:
        return []
    if not isinstance(updates, Mapping):
        raise TypeError(
            "updates must be a mapping of keyword -> value or (value, comment), "
            f"got {type(updates).__name__}"
        )
    sets: list[tuple[str, Any, str | None]] = []
    for key, value in updates.items():
        if isinstance(key, str) and written_key_name(key) in ("HISTORY", "COMMENT"):
            option = written_key_name(key).lower()
            raise ValueError(
                f"{key} cards are not set by keyword: pass {option}=[...] to "
                "append them"
            )
        if isinstance(value, tuple):
            if len(value) != 2:
                raise ValueError(
                    f"{key}: a tuple value must be (value, comment), got "
                    f"{len(value)} items"
                )
            sets.append((key, value[0], value[1]))
        else:
            sets.append((key, value, None))
    return sets


def _lines(name: str, value: str | Iterable[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, bytes):
        raise TypeError(f"{name}= takes str lines, not bytes")
    return tuple(value)


@one_change_at_a_time
def update_header(
    path: Any,
    updates: Mapping[str, Any] | None = None,
    *,
    hdu: int | str | tuple[str, int] = 0,
    delete: str | Iterable[str] = (),
    rename: Mapping[str, str] | None = None,
    history: str | Iterable[str] = (),
    comment: str | Iterable[str] = (),
    checksum: str = "keep",
    atomic: bool = False,
) -> None:
    """Implementation of :func:`torchfits.update_header`."""
    if checksum not in ("keep", "write"):
        raise ValueError(f"checksum must be 'keep' or 'write', got {checksum!r}")
    path = edit_path(path)
    if not isinstance(path, str) or not path:
        raise TypeError("path must be a non-empty str or os.PathLike")
    if rename is not None and not isinstance(rename, Mapping):
        raise TypeError("rename must be a mapping of OLD -> NEW keyword")
    edit = prepare_edit(
        sets=_card_updates(updates),
        deletes=_lines("delete", delete),
        renames=tuple((rename or {}).items()),
        history=_lines("history", history),
        comments=_lines("comment", comment),
        stamp=checksum == "write",
    )
    # A URL is refused for what it is (not editable here) before the path
    # guard, which on a build without libcurl would refuse it as unopenable.
    require_editable_file(path)
    guard_fits_path(path)
    index = _validate_hdu(hdu, path)
    plans = plan_edit(path, [index], edit)
    if not any(plan.ops for plan in plans):
        return
    apply_plan(path, plans, atomic=atomic)
