"""``torchfits cache`` — inspect and manage the remote-file cache."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import re
import sys
import time
from bisect import bisect_left
from pathlib import Path
from typing import Any

from .common import EXIT_OK, EXIT_VERIFY_FAIL, UsageError, expand_at_list_paths


def add_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "cache",
        help="inspect and manage the remote-file cache",
        description=(
            "Inspect and manage the disk cache that remote sources (HTTP(S), "
            "VOSpace, s3://, gs://, az://) and staged files land in, and the "
            "decoded entries derived from them (layouts 'fits' and 'blocks'). "
            "PATTERN is a glob matched against the source URI or the entry "
            "file name. "
            "Without --dir every managed tier is used: the node-local tier "
            "(TORCHFITS_LOCAL_CACHE or auto-detected) and the shared one "
            "(TORCHFITS_REMOTE_CACHE / TORCHFITS_CACHE_DIR)."
        ),
    )
    sub = parser.add_subparsers(dest="cache_command", required=True)

    def common(
        p: argparse.ArgumentParser, *, patterns: str = "*", layout: bool = True
    ) -> None:
        p.add_argument("patterns", nargs=patterns, metavar="PATTERN")
        if layout:
            p.add_argument(
                "--layout",
                choices=("raw", "fits", "blocks"),
                default=None,
                help="only entries of this layout: raw downloads or a decoded "
                "layout (default: all)",
            )
        p.add_argument(
            "--tier",
            choices=("all", "local", "shared"),
            default="all",
            help="restrict to one managed tier (default: all)",
        )
        p.add_argument(
            "--dir",
            default=None,
            help="operate on this cache directory (e.g. a `stage --to` target)",
        )

    ls = sub.add_parser("ls", help="list cached entries")
    common(ls)
    ls.add_argument("--json", action="store_true", help="JSON output")
    ls.set_defaults(func=run_ls)

    du = sub.add_parser("du", help="disk usage per tier")
    du.add_argument("--dir", default=None, help="report this cache directory")
    du.add_argument("--json", action="store_true", help="JSON output")
    du.set_defaults(func=run_du, patterns=[], tier="all")

    stage = sub.add_parser(
        "stage",
        help="fetch sources into the cache (or --to DIR)",
        description=(
            "Fetch remote URLs and copy filesystem paths into the cache, in "
            "parallel; prints one 'SOURCE<TAB>LOCAL-PATH' line per source. "
            "@FILE reads sources from a file, one per line."
        ),
    )
    stage.add_argument("sources", nargs="+", metavar="SOURCE")
    stage.add_argument("--to", default=None, help="stage into this directory")
    stage.add_argument(
        "-j", "--workers", type=int, default=32, help="parallel transfers (default 32)"
    )
    stage.add_argument(
        "--pin", action="store_true", help="pin the entries (never evicted)"
    )
    stage.add_argument(
        "--refresh",
        action="store_true",
        help="revalidate cached entries against the source version",
    )
    stage.add_argument(
        "--manifest", default=None, help="write a JSON manifest to this path"
    )
    stage.add_argument(
        "--decode",
        choices=("fits", "blocks"),
        default=None,
        help="also derive this decoded layout from each staged file",
    )
    stage.add_argument(
        "--progress",
        action="store_true",
        help="print '[k/N] fetched|cached|failed SIZE SOURCE' to stderr as each source "
        "finishes",
    )
    stage.set_defaults(func=run_stage)

    derive = sub.add_parser(
        "derive",
        help="derive a decoded layout from cached entries",
        description=(
            "Derive the decoded cache layout LAYOUT ('fits': an uncompressed "
            "FITS copy; 'blocks': native-endian page-aligned arrays) from each "
            "cached raw entry matching PATTERN (default: all); prints "
            "'SOURCE<TAB>DECODED-PATH' per entry. Current entries are reused."
        ),
    )
    derive.add_argument("derive_layout", choices=("fits", "blocks"), metavar="LAYOUT")
    common(derive, layout=False)
    derive.add_argument(
        "--pin", action="store_true", help="pin the decoded entries (never evicted)"
    )
    derive.set_defaults(func=run_derive)

    verify = sub.add_parser(
        "verify",
        help="check entries are complete FITS with valid DATASUM (decoded "
        "'blocks' entries: every block checksum)",
    )
    common(verify)
    verify.add_argument(
        "--remove", action="store_true", help="remove entries that fail"
    )
    verify.set_defaults(func=run_verify)

    prune = sub.add_parser(
        "prune",
        help="evict unpinned entries (budget, age, pattern)",
        description=(
            "Remove unpinned entries, least recently used first. --layout "
            "removes the entries of one layout (e.g. every decoded 'blocks' "
            "entry; with --max-bytes only those until the tier fits). With no "
            "criterion the configured budget (TORCHFITS_CACHE_MAX_BYTES) is "
            "applied; leftover partial transfers older than a day and orphan "
            "sidecars are always cleaned. Pinned entries are never removed."
        ),
    )
    common(prune)
    prune.add_argument(
        "--max-bytes", default=None, help="shrink each tier to this size (500G, 2T)"
    )
    prune.add_argument(
        "--older-than",
        default=None,
        help="remove entries not used for this long (30m, 12h, 7d, 2w)",
    )
    prune.add_argument("--all", action="store_true", help="remove every unpinned entry")
    prune.add_argument(
        "-n", "--dry-run", action="store_true", help="print what would go"
    )
    prune.set_defaults(func=run_prune)

    pin = sub.add_parser("pin", help="pin entries (never evicted)")
    common(pin, patterns="+")
    pin.set_defaults(func=run_pin, pinned=True)
    unpin = sub.add_parser("unpin", help="unpin entries")
    common(unpin, patterns="+")
    unpin.set_defaults(func=run_pin, pinned=False)


def _tiers(args: argparse.Namespace) -> list[Any]:
    from torchfits import _cache_store as store

    if getattr(args, "dir", None):
        return [store.Tier(Path(args.dir).expanduser(), "dir", None)]
    managed = store.tiers()
    if args.tier != "all":
        managed = [t for t in managed if t.kind == args.tier]
    return managed


def _layout(info: Any) -> str:
    from torchfits._decoded import layout_of_name

    return layout_of_name(info.path.name)


def _of_layout(entries: list[Any], layout: str | None) -> list[Any]:
    if layout is None:
        return entries
    return [e for e in entries if _layout(e) == layout]


def _entries(args: argparse.Namespace) -> list[Any]:
    from torchfits import _cache_store as store

    out: list[Any] = []
    for tier in _tiers(args):
        out.extend(store.list_entries(tier))
    matched = store.match_entries(out, list(args.patterns or []))
    return _of_layout(matched, getattr(args, "layout", None))


def _human(n: float) -> str:
    for unit in ("B", "K", "M", "G", "T"):
        if abs(n) < 1024 or unit == "T":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}T"


def _when(ts: float | None) -> str:
    if ts is None:
        return "-"
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def _entry_json(info: Any) -> dict[str, Any]:
    return {
        "tier": info.tier,
        "layout": _layout(info),
        "path": str(info.path),
        "uri": info.uri,
        "size": info.size,
        "last_used": info.last_used,
        "fetched": info.fetched,
        "pinned": info.pinned,
        "version": info.version.to_json() if info.version else None,
    }


def run_ls(args: argparse.Namespace) -> int:
    entries = sorted(_entries(args), key=lambda e: e.age_key, reverse=True)
    if args.json:
        print(json.dumps([_entry_json(e) for e in entries], indent=2))
        return EXIT_OK
    for info in entries:
        pin = "pin" if info.pinned else "-"
        print(
            f"{info.tier:<6} {_layout(info):<6} {_human(info.size):>7} "
            f"{_when(info.last_used)} {pin:<3} {info.uri or info.path.name}"
        )
    return EXIT_OK


def run_du(args: argparse.Namespace) -> int:
    from torchfits import _cache_store as store

    rows = []
    for tier in _tiers(args):
        entries = store.list_entries(tier)
        rows.append(
            {
                "tier": tier.kind,
                "root": str(tier.root),
                "entries": len(entries),
                "bytes": store.tier_usage(tier),
                "pinned_bytes": sum(e.size for e in entries if e.pinned),
                "decoded_bytes": sum(e.size for e in entries if _layout(e) != "raw"),
                "budget": tier.max_bytes,
            }
        )
    local, why = store.local_tier_root()
    if args.json:
        print(json.dumps({"tiers": rows, "local_tier": why}, indent=2))
        return EXIT_OK
    for row in rows:
        budget = "unlimited" if row["budget"] is None else _human(row["budget"])
        print(
            f"{row['tier']:<6} {_human(row['bytes']):>7} in {row['entries']} "
            f"entries (pinned {_human(row['pinned_bytes'])}, decoded "
            f"{_human(row['decoded_bytes'])}, budget {budget})  "
            f"{row['root']}"
        )
    if not args.dir and local is None:
        print(f"local  none ({why})")
    return EXIT_OK


def run_stage(args: argparse.Namespace) -> int:
    from torchfits.staging import stage

    sources = expand_at_list_paths(list(args.sources))
    if args.workers < 1:
        raise UsageError("--workers must be >= 1")

    def report(event: Any) -> None:
        if not args.progress:
            return
        state = (
            "failed"
            if event.error is not None
            else "fetched"
            if event.fetched
            else "cached"
        )
        print(
            f"[{event.done}/{event.total}] {state} {_human(event.bytes_done)} {event.source}",
            file=sys.stderr,
        )

    result = stage(
        sources,
        to=args.to,
        workers=args.workers,
        pin=args.pin,
        refresh=args.refresh,
        manifest=args.manifest,
        progress=report,
        decode=args.decode or False,
    )
    for source, path in result.mapping.items():
        print(f"{source}\t{result.decoded.get(source, path)}")
    return EXIT_OK


def run_derive(args: argparse.Namespace) -> int:
    from torchfits import _decoded

    raw = [e for e in _entries(args) if _layout(e) == "raw"]
    if args.patterns and not raw:
        raise UsageError("no cached entry matches " + " ".join(args.patterns))
    failed = 0
    for info in raw:
        label = info.uri or info.path.name
        try:
            path, _ = _decoded.ensure_derived(
                _decoded.origin_of(str(info.path)), args.derive_layout, pin=args.pin
            )
        except Exception as exc:
            failed += 1
            print(f"FAIL  {label}: {exc}", file=sys.stderr)
            continue
        print(f"{label}\t{path}")
    return EXIT_VERIFY_FAIL if failed else EXIT_OK


# A name a FITS file goes by (fpack's .fz too), maybe compressed whole.
_FITS_NAME = re.compile(r"\.(?:fits?|fts|fz)(?:\.(?:gz|bz2|z|zip))?\Z", re.IGNORECASE)


def _expects_fits(info: Any) -> bool:
    """Whether *info*'s entry must hold FITS: a decoded FITS copy, an HTTP
    download (refused unless it started like FITS), or the copy of a file
    named as FITS. An entry without a recorded source goes by its own name,
    which keeps the source's last suffix."""
    from torchfits._decoded import layout_of_name
    from torchfits._sources import open_source

    name = info.path.name
    if layout_of_name(name) == "fits":
        return True
    if info.uri is not None:
        try:
            if open_source(info.uri).require_fits_magic:
                return True
        except ValueError:
            pass
        name = info.uri.split("?", 1)[0]
    return _FITS_NAME.search(name) is not None


def _verify_one(info: Any) -> str | None:
    """``None`` when *info*'s entry is complete, else the reason."""
    from torchfits import _cache_store as store
    from torchfits import _decoded
    from torchfits._fits_structure import FitsStructureError

    path = info.path
    if _decoded.layout_of_name(path.name) == "blocks":
        try:
            _decoded.verify_blocks(path)
        except ValueError as exc:
            return f"incomplete: {exc}"
        except OSError as exc:
            return str(exc.strerror or exc)
        return None
    status = "not-fits"
    try:
        if store.looks_like_fits_payload(path):
            store.verify_fits_payload(path, framed=True)
            status = store.check_datasums(path)
    except FitsStructureError as exc:
        return f"incomplete: {exc}"
    except OSError as exc:
        return str(exc.strerror or exc)
    # A staged README or catalog is not FITS and need not be; the copy of a
    # FITS source that is not (zeroed by a crash) is broken.
    if status == "not-fits" and _expects_fits(info):
        return "not a FITS file (no 'SIMPLE  =' header)"
    return None


def run_verify(args: argparse.Namespace) -> int:
    from torchfits import _cache_store as store

    bad = 0
    for info in _entries(args):
        reason = _verify_one(info)
        label = info.uri or info.path.name
        if reason is None:
            print(f"OK    {label}")
            continue
        bad += 1
        print(f"FAIL  {label}: {reason}")
        if args.remove:
            store.remove_entry(info.path)
    return EXIT_VERIFY_FAIL if bad else EXIT_OK


_DURATION = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 7 * 86400}


def _parse_duration(text: str) -> float:
    raw = text.strip().lower()
    unit = raw[-1:] if raw[-1:] in _DURATION else "s"
    number = raw[:-1] if raw[-1:] in _DURATION else raw
    try:
        value = float(number)
    except ValueError:
        raise UsageError(f"--older-than: cannot parse {text!r} (e.g. 12h, 7d)")
    return value * _DURATION[unit]


def _clean_leftovers(root: Path, dry_run: bool) -> int:
    """What transfers that were cut short have left (after a day, if nobody has its
    lock), and sidecars and locks without an entry. Other files are not ours: the
    folder can be one of the user (``stage --to``)."""
    from torchfits import _cache_store as store

    removed = 0
    cutoff = time.time() - 86400
    try:
        items = list(os.scandir(root))
    except OSError:
        return 0
    names = {item.name for item in items}
    in_order = sorted(names)

    def is_part_of(entry: str) -> bool:
        at = bisect_left(in_order, entry)
        return at < len(in_order) and in_order[at].startswith(entry)

    def is_old(item: os.DirEntry[str]) -> bool:
        try:
            return item.stat(follow_symlinks=False).st_mtime < cutoff
        except OSError:  # another process has removed it
            return False

    for item in items:
        name = item.name
        hidden = name.startswith(".")
        if not store.begins_like_an_entry(name[hidden:]):
            continue
        # A transfer from VOSpace has a folder as well, ``.<entry>.partial.work``.
        work = hidden and name.endswith(".partial.work")
        partial = work or (not hidden and ".partial" in name)
        lock = hidden and name.endswith(".lock")
        sidecar = hidden and name.endswith(".json")
        # A sidecar write cut short (full disk, kill) leaves its temp file.
        sidecar_tmp = hidden and ".json." in name and name.endswith(".tmp")
        if partial:
            parts = name[hidden:].split(".")
            # <digest>.<suffix>[.<host>].partial; decoded entries carry a
            # two-part suffix (.decoded.fits, .phys.tfblocks).
            keep = 3 if parts[1] in ("decoded", "phys", "stored") else 2
            entry = root / ".".join(parts[:keep])
        elif sidecar_tmp:
            entry = root / name[1 : name.index(".json.")]
        elif lock or sidecar:
            entry = root / name[1:-5]
        else:
            continue
        if not (sidecar or is_old(item)):
            continue
        if (lock or sidecar) and entry.name in names:
            continue
        if lock and is_part_of(entry.name):
            continue  # it goes with the part of a transfer, when that is old
        lock_file = store.lock_path(entry)
        is_new = lock_file.name not in names and not os.path.lexists(lock_file)
        fd = store._try_entry_lock(entry)
        if fd is None:
            continue
        try:
            has_entry = os.path.lexists(entry)
            if (lock or sidecar) and has_entry:  # come in the meantime
                continue
            print(f"{'would remove' if dry_run else 'removed'} {item.path}")
            removed += 1
            if dry_run:
                continue
            if work:
                shutil.rmtree(item.path, ignore_errors=True)
            else:
                Path(item.path).unlink(missing_ok=True)
            if partial:
                Path(item.path + ".meta").unlink(missing_ok=True)
            if not has_entry and not lock:
                # Who waits for the lock notices that its file is gone, and makes another.
                lock_file.unlink(missing_ok=True)
        finally:
            if dry_run and is_new:
                lock_file.unlink(missing_ok=True)
            store._release(fd)
    return removed


def run_prune(args: argparse.Namespace) -> int:
    from torchfits import _cache_store as store

    try:
        max_bytes = store.parse_size(args.max_bytes) if args.max_bytes else None
    except ValueError:
        raise UsageError(
            f"--max-bytes: cannot parse {args.max_bytes!r} (e.g. 500G, 2T, 1048576)"
        ) from None
    older = _parse_duration(args.older_than) if args.older_than else None
    explicit = (
        bool(args.patterns)
        or args.all
        or older is not None
        or (args.layout is not None and max_bytes is None)
    )
    for tier in _tiers(args):
        _clean_leftovers(tier.root, args.dry_run)
        entries = _of_layout(
            store.match_entries(store.list_entries(tier), list(args.patterns)),
            args.layout,
        )
        victims: list[Any] = []
        if explicit:
            now = time.time()
            victims = [
                e
                for e in entries
                if not e.pinned and (older is None or now - e.last_used > older)
            ]
        budget = max_bytes if max_bytes is not None else tier.max_bytes
        if budget is not None:
            usage = store.tier_usage(tier) - sum(v.size for v in victims)
            chosen = {v.path for v in victims}
            for info in sorted(entries, key=lambda e: e.last_used):
                if usage <= budget:
                    break
                if info.pinned or info.path in chosen:
                    continue
                victims.append(info)
                usage -= info.size
        for info in victims:
            label = info.uri or info.path.name
            if args.dry_run:
                print(f"would remove {label} ({_human(info.size)})")
            elif store.remove_entry(info.path):
                print(f"removed {label} ({_human(info.size)})")
            else:
                print(f"busy, kept {label}")
    return EXIT_OK


def run_pin(args: argparse.Namespace) -> int:
    from torchfits import _cache_store as store

    entries = _entries(args)
    if not entries:
        raise UsageError("no cached entry matches " + " ".join(args.patterns))
    for info in entries:
        store.set_pinned(info.path, args.pinned)
        print(f"{'pinned' if args.pinned else 'unpinned'} {info.uri or info.path.name}")
    return EXIT_OK
