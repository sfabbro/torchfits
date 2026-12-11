#!/usr/bin/env python3
"""Check the full-tree audit ledger against the files git tracks.

Run from the repository root. The assignment file is the inventory. Each
slice file lists the note that records a read of that path. Exit 0 only
when the assignment matches the tree and every required slice is complete.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

ASSIGNMENT_FIELDS = ["slice", "path", "status", "sha256", "lines"]
RESULT_FIELDS = ["path", "evidence"]
FINDINGS_FIELDS = ["path", "line", "class", "evidence"]
SKIP_PREFIX = "docs/work/"
GENERATED = {
    "pixi.lock": "pixi.toml",
    "docs/changelog.md": "scripts/update_changelog.py",
    "src/torchfits/_C.pyi": "scripts/gen_native_stub.py",
    "src/torchfits/_core.pyi": "scripts/gen_native_stub.py",
}
BINARY_EXT = {
    ".fits",
    ".fit",
    ".fts",
    ".fz",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".pdf",
}
TEST_FAMILY = {
    "table": "tests-table",
    "cli": "tests-cli",
    "remote": "tests-remote",
    "write": "tests-write",
    "read": "tests-read",
    "native": "tests-native",
    "hdu": "tests-hdu",
    "header": "tests-header",
    "image": "tests-image",
    "transform": "tests-transforms",
    "transforms": "tests-transforms",
    "docs": "tests-docs",
    "fuzz": "tests-fuzz",
    "compress": "tests-compress",
    "compressed": "tests-compress",
    "cfitsio": "tests-cfitsio",
    "core": "tests-core",
    "release": "tests-release",
    "scale": "tests-scale",
    "where": "tests-where",
    "tile": "tests-tile",
    "vendor": "tests-vendor",
    "public": "tests-public",
    "http": "tests-http",
    "data": "tests-data",
    "cache": "tests-cache",
    "decoded": "tests-decoded",
    "ztable": "tests-ztable",
}
WAVE_SIZE = 8
PRIORITY = (
    "src-cpp-bindings",
    "src-cpp-file",
    "src-cpp-table",
    "src-cpp-core",
    "src-cpp-other",
    "src-io-engine",
    "src-table",
    "src-transforms",
    "src-data",
    "src-facade",
    "src-cli",
    "src-hdu",
    "src-sources",
    "src-table-engine",
    "tests-cpp",
    "tests-native",
    "tests-table",
    "tests-read",
    "tests-write",
    "tests-remote",
    "tests-cfitsio",
    "tests-compress",
    "tests-fuzz",
    "tests-scale",
    "tests-tile",
    "tests-where",
    "tests-transforms",
    "tests-image",
    "tests-core",
    "tests-hdu",
    "tests-header",
    "tests-decoded",
    "tests-cache",
    "tests-http",
    "tests-data",
    "tests-docs",
    "tests-release",
    "tests-public",
    "tests-vendor",
    "tests-cli",
    "tests-ztable",
    "tests-other",
    "extern-patches",
    "extern-meta",
    "docs",
    "examples",
    "scripts",
    "github",
    "root",
    "binary",
    "generated",
)
CPP_FILE = {
    "fits_file.cpp",
    "fits_file.h",
    "fits_rw.h",
    "fits_handle.h",
    "fits_detail.h",
}


def git_files(root: Path) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    text = out.stdout.decode("utf-8", errors="surrogateescape")
    return [
        path for path in text.split("\0") if path and not path.startswith(SKIP_PREFIX)
    ]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def decode_text(data: bytes) -> str:
    return data.decode("utf-8", errors="surrogateescape")


def edge_lines(text: str) -> tuple[str, str]:
    nonempty = [line for line in text.splitlines() if line.strip()]
    if not nonempty:
        return "", ""
    return nonempty[0], nonempty[-1]


def line_count(data: bytes, status: str) -> int:
    if status == "BINARY":
        return 0
    count = data.count(b"\n")
    if data and not data.endswith(b"\n"):
        count += 1
    return count


def classify(path: str, data: bytes) -> str:
    if path in GENERATED:
        return "GENERATED"
    ext = Path(path).suffix.lower()
    if ext in BINARY_EXT or b"\0" in data[:8192]:
        return "BINARY"
    return "READ"


def group_for(path: str) -> str:
    name = Path(path).name
    if path.startswith("src/torchfits/cpp_src/core/"):
        return "src-cpp-core"
    if path.startswith("src/torchfits/cpp_src/"):
        if "binding" in name:
            return "src-cpp-bindings"
        if name.startswith(("table_", "ztable")) or name == "table_types.h":
            return "src-cpp-table"
        if name in CPP_FILE:
            return "src-cpp-file"
        return "src-cpp-other"
    prefixes = (
        ("src/torchfits/_io_engine/", "src-io-engine"),
        ("src/torchfits/_table/", "src-table"),
        ("src/torchfits/_hdu/", "src-hdu"),
        ("src/torchfits/_sources/", "src-sources"),
        ("src/torchfits/_table_engine/", "src-table-engine"),
        ("src/torchfits/cli/", "src-cli"),
        ("src/torchfits/data/", "src-data"),
        ("src/torchfits/transforms/", "src-transforms"),
        ("src/torchfits/", "src-facade"),
        ("tests/cpp/", "tests-cpp"),
        ("tests/sanitizer/", "tests-cpp"),
        ("docs/", "docs"),
        ("examples/", "examples"),
        ("scripts/", "scripts"),
        ("extern/patches/", "extern-patches"),
        ("extern/", "extern-meta"),
        (".github/", "github"),
    )
    for prefix, group in prefixes:
        if path.startswith(prefix):
            return group
    if path.startswith("tests/"):
        stem = name[5:] if name.startswith("test_") else "other"
        token = stem.split("_", 1)[0]
        return TEST_FAMILY.get(token, "tests-other")
    return "root"


def cap_for(group: str) -> int:
    if group.startswith("src-"):
        return 2500
    if group.startswith("tests-"):
        return 3500
    return 4000


def pack(paths: list[tuple[str, int]], cap: int) -> list[list[str]]:
    bins: list[list[str]] = []
    current: list[str] = []
    total = 0
    for path, lines in paths:
        # A few short files should not become their own slice when the next
        # file is what pushed the bin over the cap.
        if current and total + lines > cap and total >= 500:
            bins.append(current)
            current = []
            total = 0
        current.append(path)
        total += lines
        if total > cap:
            bins.append(current)
            current = []
            total = 0
    if current:
        bins.append(current)
    return bins


def inventory(root: Path) -> list[dict[str, str]]:
    grouped: dict[str, list[tuple[str, int, str, str]]] = {}
    special: dict[str, list[tuple[str, int, str, str]]] = {
        "generated": [],
        "binary": [],
    }
    for path in git_files(root):
        data = (root / path).read_bytes()
        status = classify(path, data)
        item = (path, line_count(data, status), status, digest(data))
        if status == "READ":
            grouped.setdefault(group_for(path), []).append(item)
        elif status == "GENERATED":
            special["generated"].append(item)
        else:
            special["binary"].append(item)
    rows: list[dict[str, str]] = []
    for group in sorted(grouped):
        items = sorted(grouped[group], key=lambda item: item[0])
        bins = pack([(item[0], item[1]) for item in items], cap_for(group))
        order = {path: item for path, item in ((item[0], item) for item in items)}
        for index, bin_paths in enumerate(bins, start=1):
            slice_id = f"{group}-{index:02d}"
            for path in bin_paths:
                _, lines, status, sha = order[path]
                rows.append(row(slice_id, path, status, sha, lines))
    for kind in ("binary", "generated"):
        items = sorted(special[kind], key=lambda item: item[0])
        if not items:
            continue
        slice_id = f"{kind}-01"
        for path, lines, status, sha in items:
            rows.append(row(slice_id, path, status, sha, lines))
    return rows


def row(slice_id: str, path: str, status: str, sha: str, lines: int) -> dict[str, str]:
    return {
        "slice": slice_id,
        "path": path,
        "status": status,
        "sha256": sha,
        "lines": str(lines),
    }


def write_tsv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, lineterminator="\n", delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(rows)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            return []
        return list(reader)


def summary_lines(rows: list[dict[str, str]]) -> list[str]:
    counts = {"READ": 0, "BINARY": 0, "GENERATED": 0}
    slices: dict[str, list[int]] = {}
    for item in rows:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
        bucket = slices.setdefault(item["slice"], [0, 0])
        bucket[0] += 1
        bucket[1] += int(item["lines"])
    lines = [
        f"files {len(rows)}",
        f"read {counts.get('READ', 0)}",
        f"binary {counts.get('BINARY', 0)}",
        f"generated {counts.get('GENERATED', 0)}",
        f"slices {len(slices)}",
    ]
    for slice_id in sorted(slices):
        files, loc = slices[slice_id]
        lines.append(f"{slice_id} files {files} lines {loc}")
    return lines


def load_assignment(path: Path) -> list[dict[str, str]]:
    rows = read_tsv(path)
    if not rows:
        raise SystemExit(f"{path} is empty")
    missing = [field for field in ASSIGNMENT_FIELDS if field not in rows[0]]
    if missing:
        raise SystemExit(f"{path} is missing columns {', '.join(missing)}")
    return rows


def fresh_errors(root: Path, assigned: list[dict[str, str]]) -> list[str]:
    current = {(item["path"]): item for item in inventory(root)}
    recorded = {item["path"]: item for item in assigned}
    errors: list[str] = []
    for path in sorted(set(current) - set(recorded)):
        errors.append(f"assignment missing {path}")
    for path in sorted(set(recorded) - set(current)):
        errors.append(f"assignment has extra {path}")
    for path in sorted(set(current) & set(recorded)):
        now = current[path]
        old = recorded[path]
        for field in ("status", "sha256", "lines", "slice"):
            if now[field] != old[field]:
                errors.append(f"assignment stale {path} {field}")
                break
    return errors


def split_note(text: str) -> tuple[dict[str, str], list[str]]:
    lines = text.splitlines()
    if "" in lines:
        index = lines.index("")
        header, body = lines[:index], lines[index + 1 :]
    else:
        header, body = lines, []
    fields: dict[str, str] = {}
    for line in header:
        if ": " not in line:
            raise ValueError(f"bad note header {line!r}")
        key, value = line.split(": ", 1)
        if key in fields:
            raise ValueError(f"duplicate note field {key}")
        fields[key] = value
    return fields, body


def found_lines(body: list[str]) -> list[str]:
    return [line[len("found: ") :] for line in body if line.startswith("found: ")]


def file_output(path: Path) -> str:
    out = subprocess.run(
        ["file", "-b", "--", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip("\n")


def check_note(
    root: Path,
    item: dict[str, str],
    evidence: str,
    findings: list[dict[str, str]],
) -> list[str]:
    note_path = root / evidence
    if not note_path.is_file():
        return [f"missing note {item['path']} -> {evidence}"]
    try:
        fields, body = split_note(decode_text(note_path.read_bytes()))
    except ValueError as exc:
        return [f"{item['path']} {exc}"]
    claims = found_lines(body)
    errors: list[str] = []
    if not claims:
        errors.append(f"{item['path']} note has no found: line")
    claimed = any(claim != "none" for claim in claims)
    own = [finding for finding in findings if finding["path"] == item["path"]]
    if claimed and not own:
        errors.append(f"{item['path']} claims a finding but has no findings row")
    if not claimed and own:
        errors.append(f"{item['path']} says found: none but has findings rows")
    data = (root / item["path"]).read_bytes()
    status = item["status"]
    if status == "READ":
        text = decode_text(data)
        first, last = edge_lines(text)
        expect = {"sha256": digest(data), "first": first, "last": last}
        for key, value in expect.items():
            if fields.get(key) != value:
                errors.append(f"{item['path']} note {key} does not match the file")
    elif status == "BINARY":
        if fields.get("file") != file_output(root / item["path"]):
            errors.append(f"{item['path']} note file output does not match")
    else:
        generator = GENERATED[item["path"]]
        if fields.get("generator") != generator:
            errors.append(f"{item['path']} generator is not {generator}")
        if not (root / generator).is_file():
            errors.append(f"{item['path']} generator path is missing")
    return errors


def check_finding(
    root: Path, item: dict[str, str], finding: dict[str, str]
) -> list[str]:
    kind = finding.get("class", "")
    if kind not in {"PROVEN", "DESIGN", "OPEN"}:
        return [f"{item['path']} finding class {kind!r} is not allowed"]
    try:
        line_no = int(finding.get("line", ""))
    except ValueError:
        return [f"{item['path']} finding line is not an integer"]
    errors: list[str] = []
    if line_no < 1 or line_no > max(int(item["lines"]), 1):
        errors.append(f"{item['path']} finding line {line_no} is outside the file")
    evidence = finding.get("evidence", "")
    if kind == "PROVEN":
        proof = root / evidence
        if evidence == "-" or not proof.is_file() or proof.stat().st_size == 0:
            errors.append(f"{item['path']} PROVEN finding has no artifact")
    elif evidence == "":
        errors.append(f"{item['path']} finding evidence is empty")
    return errors


def slice_results(slices_dir: Path) -> dict[str, dict[str, str]]:
    found: dict[str, dict[str, str]] = {}
    if not slices_dir.is_dir():
        return found
    for path in sorted(slices_dir.glob("*.tsv")):
        if path.name.endswith(".findings.tsv"):
            continue
        slice_id = path.name[: -len(".tsv")]
        for record in read_tsv(path):
            file_path = record.get("path", "")
            if file_path in found:
                raise SystemExit(f"{file_path} appears in more than one slice file")
            if "evidence" not in record:
                raise SystemExit(f"{path} is missing an evidence column")
            found[file_path] = {"slice": slice_id, "evidence": record["evidence"]}
    return found


def slice_group(slice_id: str) -> str:
    stem, _dash, suffix = slice_id.rpartition("-")
    if len(suffix) == 2 and suffix.isdigit():
        return stem
    return slice_id


def prefix_rank(slice_id: str) -> tuple[int, str]:
    group = slice_group(slice_id)
    try:
        return PRIORITY.index(group), slice_id
    except ValueError:
        return len(PRIORITY), slice_id


def next_wave(root: Path, args: argparse.Namespace) -> list[str]:
    assignment = (
        root / args.assignment
        if not Path(args.assignment).is_absolute()
        else Path(args.assignment)
    )
    assigned = load_assignment(assignment)
    if fresh_errors(root, assigned):
        raise SystemExit("assignment is stale")
    by_slice: dict[str, set[str]] = {}
    for item in assigned:
        by_slice.setdefault(item["slice"], set()).add(item["path"])
    slices_dir = (
        root / args.slices if not Path(args.slices).is_absolute() else Path(args.slices)
    )
    results = slice_results(slices_dir)
    pending = []
    for slice_id, paths in by_slice.items():
        got = {path for path, info in results.items() if info["slice"] == slice_id}
        if got != paths:
            pending.append(slice_id)
    pending.sort(key=prefix_rank)
    return pending[:WAVE_SIZE]


def load_findings(slices_dir: Path, slice_id: str) -> list[dict[str, str]]:
    path = slices_dir / f"{slice_id}.findings.tsv"
    if not path.is_file():
        return []
    rows = read_tsv(path)
    if rows and any(field not in rows[0] for field in FINDINGS_FIELDS):
        raise SystemExit(f"{path} is missing a findings column")
    return rows


def check_judge(judge_dir: Path, slice_id: str, read_paths: list[str]) -> list[str]:
    path = judge_dir / f"{slice_id}.txt"
    if not path.is_file():
        return [f"missing judge {slice_id}"]
    verdict = ""
    sampled: list[str] = []
    errors: list[str] = []
    for line in decode_text(path.read_bytes()).splitlines():
        if line.startswith("verdict: "):
            if verdict:
                errors.append(f"{slice_id} judge repeats verdict")
            verdict = line[len("verdict: ") :]
        elif line.startswith("sampled: "):
            sampled.append(line[len("sampled: ") :])
        elif line:
            errors.append(f"{slice_id} judge has an unexpected line")
    if verdict != "AGREE":
        errors.append(f"{slice_id} judge verdict is not AGREE")
    need = min(2, len(read_paths))
    if len(sampled) < need:
        errors.append(f"{slice_id} judge sampled {len(sampled)} files, needs {need}")
    allowed = set(read_paths)
    for sample in sampled:
        if sample not in allowed:
            errors.append(f"{slice_id} judge sampled {sample} outside the slice")
    return errors


def evaluate(root: Path, args: argparse.Namespace) -> tuple[list[str], str]:
    assignment = (
        root / args.assignment
        if not Path(args.assignment).is_absolute()
        else Path(args.assignment)
    )
    if not assignment.is_file():
        return [f"missing assignment {assignment}"], ""
    assigned = load_assignment(assignment)
    errors = fresh_errors(root, assigned)
    if errors:
        return errors, "\n".join(summary_lines(assigned))
    by_slice: dict[str, list[dict[str, str]]] = {}
    for item in assigned:
        by_slice.setdefault(item["slice"], []).append(item)
    wave = [part for part in args.wave.split(",") if part]
    unknown = sorted(set(wave) - set(by_slice))
    if unknown:
        return [f"unknown slice {slice_id}" for slice_id in unknown], ""
    required = set(wave) if wave else set(by_slice)
    slices_dir = (
        root / args.slices if not Path(args.slices).is_absolute() else Path(args.slices)
    )
    judge_dir = (
        root / args.judge_dir
        if not Path(args.judge_dir).is_absolute()
        else Path(args.judge_dir)
    )
    try:
        results = slice_results(slices_dir)
    except SystemExit as exc:
        return [str(exc)], ""
    present = {info["slice"] for info in results.values()}
    for slice_id, items in sorted(by_slice.items()):
        if slice_id not in required and slice_id not in present:
            continue
        slice_paths = {item["path"] for item in items}
        got = {path for path, info in results.items() if info["slice"] == slice_id}
        for path in sorted(slice_paths - got):
            errors.append(f"missing row {slice_id} {path}")
        for path in sorted(got - slice_paths):
            errors.append(f"{path} is in {slice_id} but assigned elsewhere")
        try:
            findings = load_findings(slices_dir, slice_id)
        except SystemExit as exc:
            errors.append(str(exc))
            findings = []
        by_path = {item["path"]: item for item in items}
        for finding in findings:
            item = by_path.get(finding.get("path", ""))
            if item is None:
                errors.append(f"{slice_id} finding path is not in the slice")
                continue
            if finding["class"] == "OPEN" and not args.allow_open:
                errors.append(f"{item['path']} has an OPEN finding")
            errors.extend(check_finding(root, item, finding))
        for item in items:
            info = results.get(item["path"])
            if info is None or info["slice"] != slice_id:
                continue
            errors.extend(check_note(root, item, info["evidence"], findings))
        read_paths = [item["path"] for item in items if item["status"] == "READ"]
        if (
            read_paths
            and not args.no_judge
            and (slice_id in required or slice_id in present)
        ):
            errors.extend(check_judge(judge_dir, slice_id, read_paths))
    report = "\n".join(summary_lines(assigned))
    report += f"\nerrors {len(errors)}"
    return errors, report


def write_note(root: Path, path: str, out: Path) -> None:
    target = root / path
    data = target.read_bytes()
    status = classify(path, data)
    if out.is_file():
        _fields, body_lines = split_note(decode_text(out.read_bytes()))
        body = "\n".join(body_lines)
        if body:
            body += "\n"
    else:
        body = ""
    if status == "READ":
        first, last = edge_lines(decode_text(data))
        header = f"sha256: {digest(data)}\nfirst: {first}\nlast: {last}\n"
    elif status == "BINARY":
        header = f"file: {file_output(target)}\n"
    else:
        header = f"generator: {GENERATED[path]}\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((header + "\n" + body).encode("utf-8", errors="surrogateescape"))


def print_errors(errors: list[str]) -> None:
    shown = errors[:40]
    for error in shown:
        print(error)
    extra = len(errors) - len(shown)
    if extra:
        print(f"and {extra} more")


def self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "src").mkdir()
        (root / "src" / "a.py").write_text("alpha\nbeta\n", encoding="utf-8")
        (root / "src" / "b.py").write_text("gamma\n", encoding="utf-8")
        (root / "blob.fits").write_bytes(b"SIMPLE  \0")
        (root / "pixi.lock").write_text("lock\n", encoding="utf-8")
        (root / "pixi.toml").write_text("[project]\n", encoding="utf-8")
        (root / "docs" / "work").mkdir(parents=True)
        (root / "docs" / "work" / "skip.py").write_text("skip\n", encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        assignment = root / "assign.tsv"
        slices = root / "slices"
        judges = root / "judges"
        args = argparse.Namespace(
            assignment=str(assignment),
            slices=str(slices),
            judge_dir=str(judges),
            wave="",
            no_judge=False,
            allow_open=False,
        )
        write_tsv(assignment, ASSIGNMENT_FIELDS, inventory(root))
        assigned = load_assignment(assignment)
        paths = {item["path"] for item in assigned}
        if paths != {"src/a.py", "src/b.py", "blob.fits", "pixi.lock", "pixi.toml"}:
            print("self-test inventory", sorted(paths))
            return 1
        if "docs/work/skip.py" in paths:
            print("self-test tracked the audit directory")
            return 1
        wave = next_wave(root, args)
        if not wave or wave[0] != "root-01" or wave[-1] != "generated-01":
            print("self-test wave order", wave)
            return 1
        errors, _report = evaluate(root, args)
        if not any(error.startswith("missing row") for error in errors):
            print("self-test empty ledger did not fail")
            return 1
        (root / "src" / "a.py").write_text("alpha\nchanged\n", encoding="utf-8")
        errors, _report = evaluate(root, args)
        if not any("assignment stale" in error for error in errors):
            print("self-test stale tree did not fail")
            return 1
        try:
            next_wave(root, args)
        except SystemExit as exc:
            if "stale" not in str(exc):
                print("self-test next-wave stale", exc)
                return 1
        else:
            print("self-test next-wave ignored a stale tree")
            return 1
        (root / "src" / "a.py").write_text("alpha\nbeta\n", encoding="utf-8")
        write_tsv(assignment, ASSIGNMENT_FIELDS, inventory(root))
        notes = root / "notes"
        by_slice: dict[str, list[dict[str, str]]] = {}
        for item in load_assignment(assignment):
            by_slice.setdefault(item["slice"], []).append(item)
            note = notes / f"{item['path'].replace('/', '_')}.txt"
            write_note(root, item["path"], note)
            note.write_text(
                note.read_text(encoding="utf-8") + "found: none\n", encoding="utf-8"
            )
            item["evidence"] = str(note.relative_to(root))
        for slice_id, items in by_slice.items():
            write_tsv(
                slices / f"{slice_id}.tsv",
                RESULT_FIELDS,
                [
                    {"path": item["path"], "evidence": item["evidence"]}
                    for item in items
                ],
            )
            read_paths = [item["path"] for item in items if item["status"] == "READ"]
            if read_paths:
                sampled = "".join(f"sampled: {path}\n" for path in read_paths[:2])
                (judges / f"{slice_id}.txt").parent.mkdir(parents=True, exist_ok=True)
                (judges / f"{slice_id}.txt").write_text(
                    f"verdict: AGREE\n{sampled}",
                    encoding="utf-8",
                )
        errors, _report = evaluate(root, args)
        if errors:
            print("self-test complete ledger failed")
            print_errors(errors)
            return 1
        sample = by_slice[next(iter(by_slice))][0]
        note = root / sample["evidence"]
        note.write_text(
            note.read_text(encoding="utf-8").replace("found: none", "found: odd"),
            encoding="utf-8",
        )
        errors, _report = evaluate(root, args)
        if not any("no findings row" in error for error in errors):
            print("self-test claim without a finding did not fail")
            return 1
        write_tsv(
            slices / f"{sample['slice']}.findings.tsv",
            FINDINGS_FIELDS,
            [{"path": sample["path"], "line": "1", "class": "OPEN", "evidence": "-"}],
        )
        errors, _report = evaluate(root, args)
        if not any("OPEN finding" in error for error in errors):
            print("self-test OPEN finding did not fail")
            return 1
        judge = judges / f"{sample['slice']}.txt"
        judge.write_text(
            judge.read_text(encoding="utf-8").replace("AGREE", "DISPUTE"),
            encoding="utf-8",
        )
        errors, _report = evaluate(
            root, argparse.Namespace(**{**args.__dict__, "allow_open": True})
        )
        if not any("not AGREE" in error for error in errors):
            print("self-test DISPUTE did not fail")
            return 1
    print("self-test passed")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--assignment", default="docs/work/full-tree-audit-assignment.tsv"
    )
    parser.add_argument("--slices", default="docs/work/audit-slices")
    parser.add_argument("--judge-dir", default="docs/work/audit-judge")
    parser.add_argument("--write-assignment", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--next-wave", action="store_true")
    parser.add_argument("--note", action="store_true")
    parser.add_argument("--path", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--wave", default="")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--allow-open", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.self_test:
        return self_test()
    root = Path(args.root).resolve()
    if args.note:
        if not args.path or not args.out:
            print("note needs --path and --out", file=sys.stderr)
            return 2
        write_note(root, args.path, Path(args.out))
        return 0
    if args.next_wave:
        print(",".join(next_wave(root, args)))
        return 0
    if args.write_assignment or args.summary:
        rows = inventory(root)
        if args.write_assignment:
            destination = Path(args.assignment)
            if not destination.is_absolute():
                destination = root / destination
            write_tsv(destination, ASSIGNMENT_FIELDS, rows)
        print("\n".join(summary_lines(rows)))
        return 0
    errors, report = evaluate(root, args)
    if report:
        print(report)
    if errors:
        print_errors(errors)
        return 1
    print("coverage ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
