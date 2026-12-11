# Read every tracked file

Run this from the repository root. The checker is `docs/work/check_audit_coverage.py`. The inventory is `docs/work/full-tree-audit-assignment.tsv`. `docs/work/` is not part of the inventory.

## Finish only when the checker exits 0

```bash
pixi run python docs/work/check_audit_coverage.py
```

Exit 0 means every item below is true.

- The assignment matches `git ls-files`, except paths under `docs/work/`. Status, sha256, line count, and slice id match the bytes on disk.
- Every assigned path is in exactly one `docs/work/audit-slices/<slice>.tsv`.
- Each note matches the file. A READ note has the sha256 and the first and last non-empty lines. A BINARY note has the `file -b` output. A GENERATED note names the generator in the checker.
- The note has a `found:` line. `found: none` has no findings row. Any other `found:` line has at least one findings row.
- A findings row is PROVEN or DESIGN. PROVEN points at a non-empty artifact. DESIGN has a line number inside the file. OPEN fails this command.
- Each slice that contains a READ file has `docs/work/audit-judge/<slice>.txt`. The verdict is AGREE. The file samples two READ paths when the slice has two or more.

The same command exits 1 today. No slice has a row. That is the starting point.

`pixi` is not installed on the machine that added this file. The checker uses only the standard library. `python3 docs/work/check_audit_coverage.py --self-test` passed there, and the no-row run exited 1.

## Count the work before a wave

```bash
pixi run python docs/work/check_audit_coverage.py --summary
```

At the commit that added the assignment, that command prints 713 files, 667 READ, 42 BINARY, 4 GENERATED, and 99 slices. The READ files are 189476 lines.

You line-read the 667 READ files. You do not line-read the other 46.

GENERATED paths, and the file the note must name:

| Path | Generator |
| --- | --- |
| `pixi.lock` | `pixi.toml` |
| `docs/changelog.md` | `scripts/update_changelog.py` |
| `src/torchfits/_C.pyi` | `scripts/gen_native_stub.py` |
| `src/torchfits/_core.pyi` | `scripts/gen_native_stub.py` |

BINARY paths are images, fonts, and FITS fixtures. Record `file -b` and move on.

Src slices stop near 2500 lines. Test slices stop near 3500. Other slices stop near 4000. A slice may pass the cap by a few hundred lines when a short file would otherwise sit alone. A group can end on a short slice.

## Take the next eight slices

```bash
pixi run python docs/work/check_audit_coverage.py --next-wave
```

One wave is eight slices. The command skips a slice that already has every row. It exits with an error when the assignment does not match the tree.

The first wave is the C++ binding, file, and table slices:

```text
src-cpp-bindings-01,src-cpp-bindings-02,src-cpp-file-01,src-cpp-file-02,src-cpp-file-03,src-cpp-table-01,src-cpp-table-02,src-cpp-table-03
```

There are 99 slices, so the sweep is 13 waves. Judge a wave before you start the next one. One worker owns one slice and writes only that slice's files.

## Read one slice

1. Read every READ file in the slice through the last line. Follow a call into another file when the result depends on it, then come back. That other file still belongs to its own slice.
2. Write the mechanical header. This keeps a body you already wrote.

```bash
pixi run python docs/work/check_audit_coverage.py \
  --note --path PATH \
  --out docs/work/audit-notes/SLICE/NAME.txt
```

3. Add the claim under the blank line.

Write `found: none` when you have no claim.

Write `found:` and one sentence when you do. Then add a row to `docs/work/audit-slices/SLICE.findings.tsv` with columns `path`, `line`, `class`, and `evidence`.

4. Write `docs/work/audit-slices/SLICE.tsv` with columns `path` and `evidence`. `evidence` is the note path from the repo root.
5. Check the bytes before anyone judges the slice.

```bash
pixi run python docs/work/check_audit_coverage.py --wave SLICE --no-judge
```

Exit 0 means the notes match the files. It does not mean the reading was right.

## What may be a finding

A defect is a wrong result, a crash, a broken numeric convention, or a missing check on a path, a size, or a URL scheme. Name the input and the wrong output. Prove it with an existing test or a local fixture. Put the command and the output in the PROVEN artifact. Do not write an exploit, a payload, or an attack against a remote host.

Use DESIGN for a maintainability note. That covers a file past 1000 lines, a special-case branch in an unrelated flow, a wrapper that does not earn its place, and logic in the wrong layer. The line number is the location. A DESIGN note is not a defect.

On the C++ table slices, the image and table IO slices, and the transforms slices, look for BSCALE, BZERO, blank, signed integer width, endian, TDIM, and variable-length arrays.

Leave an unproved defect as OPEN only while the wave is in progress.

```bash
pixi run python docs/work/check_audit_coverage.py --wave SLICE --allow-open
```

The final command rejects OPEN. Prove the row or delete it.

## Judge the slice

Use a model from a different vendor than the reader. Read the two longest READ files in the slice and the notes for those files. Write `docs/work/audit-judge/SLICE.txt`.

```text
verdict: AGREE
sampled: path/one.py
sampled: path/two.py
```

AGREE means those notes match those files. DISPUTE fails the checker. Fix the note and judge it again. Do not flip the verdict to make the command pass.

```bash
pixi run python docs/work/check_audit_coverage.py --wave id1,id2
```

## Close the sweep

Run the checker with no `--wave` and without `--allow-open`. Exit 0 is the done check.

Then run `pixi run docs-contract` and `pixi run check-stub`. Record both exit codes in `docs/work/full-tree-audit-decisions.tsv`. A green coverage check with a red contract check is not done.

When a tracked file's bytes change, the checker reports a stale assignment. Run the writer below, review the diff, and append a decision-log row. Do not edit the assignment by hand.

```bash
pixi run python docs/work/check_audit_coverage.py --write-assignment
```

No slice has been read yet. The next command is `--next-wave`.
