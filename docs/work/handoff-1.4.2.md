# Handoff: torchfits 1.4.2

Written 2026-12-30. It is on its own branch, `handoff-1.4.2` of `sfabbro/torchfits`, because files in
`docs/work/` have to be gone before the release candidate. Do not merge this branch.

## Where things are

| What | Where |
|---|---|
| The release | branch `release-1.4.2` of `sfabbro/torchfits`, last commit `221f78706` |
| Its pull request | <https://github.com/astroai/torchfits/pull/306>, into `main` of `astroai/torchfits` |
| Version in the tree | `1.4.2rc1`, stamped in the four version files and in `docs/changelog.md` |
| CFITSIO | 4.8.0 with 46 local patches (`extern/patches/`, reasons in `UPSTREAM.md`) |
| The fixes, tried against 1.4.1 | `docs/work/fixes-against-1.4.1.md` on this branch |

1.4.2 is separate from 2.0, which is on `torchfits-2.0` of the same fork and has its own handoff.

## Done

- 113 fixes since 1.4.1, with tests and changelog. 109 of them were tried against 1.4.1 from PyPI: 104 are confirmed there.
- GitHub's checks of `c1058953`: 19 of 21 passed. The two with PyTorch 2.12 failed for one reason: it has no `where` and
  `gather` for unsigned integers. `1fc4bb8ea` repairs that.
- After `c1058953` came five commits: three small fixes (`75158b900`, `ca69070b9`, `9d216a7f0`), `1fc4bb8ea`, and the date of
  the release candidate (`221f78706`).
- The full test suite passes on Linux with PyTorch 2.12.1 at `1fc4bb8ea` (12,494 passed, 0 failed), and with PyTorch 2.14.1
  at `c1058953` (12,462 passed, 0 failed). `221f78706` changes only a date.
- `preflight-push` passes at `221f78706`.

## What remains, in this order

Nothing below is done. No release candidate is tagged, nothing is merged, and nothing is on PyPI. Take the exact commands
from `docs/release.md`.

1. Wait for GitHub's checks of `221f78706` on pull request 306 (about 65 minutes). All 21 have to pass. Repair only what
   fails there.
2. Merge pull request 306 with a **merge commit**, not a squash or a rebase.
3. Start `ci.yml` and `sanitizer.yml` by hand on `main` of `astroai/torchfits`. They do not start by themselves, and the
   stable build asks for their success.
4. Tag that merge commit `v1.4.2rc1` and push the tag to `astroai/torchfits`. This builds the wheels and a GitHub prerelease.
5. Install a wheel of the prerelease in a fresh environment and read a few real files.
6. Make the stable commit: `python scripts/release_lane.py --apply`, `pixi run changelog-release 1.4.2`, then move the notes
   of the `1.4.2rc1` section into it (`scripts/update_changelog.py --curate`). It may change only the five files that
   `docs/release.md` names. Check it with `scripts/check_release_rc.py --version 1.4.2`.
7. Bring it to `main` by a pull request, and tag it `v1.4.2`.
8. When the wheels are built, publish: `gh workflow run build_wheels.yml -R astroai/torchfits -f tag=v1.4.2 -f publish=true`.
   A version on PyPI cannot be replaced.
9. Go through section 8 of `docs/release.md` (installation from PyPI, both sets of docs).

## Rules that this work follows

- Test locally first and GitHub last. One push, then one look at the checks. No reruns to see whether it passes now.
- Run the suite with the oldest supported PyTorch, too, before a push. This would have saved the last one:
  `pip install --no-deps --target <folder> torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu`, then run pytest
  with that folder first in `PYTHONPATH`. The extension needs no new build.
- Run new tests without astropy, pandas, polars, fitsio and duckdb as well: most of GitHub's jobs do not have them.
- Tests must not touch the cache of the user: set `TORCHFITS_CACHE_DIR`, and on a computer that somebody uses also `HOME`.
- 1.4.2 is closed for new fixes. A new find counts only if a script shows it in a released version, and goes to a later
  version. The exception is wrong or lost data in ordinary use, and then the maintainer decides.
- Each `fix` and `docs` commit needs its line in `docs/changelog.md`, or the lint job fails (`changelog-check`).

## Not tested

- CUDA. No computer of this work has it.
- Real CFHT files: their tests are skipped everywhere.
- The full suite on macOS after `33d3ea4eb`. Later versions had only the affected tests there, all of which passed.
- A cache that two real computers share.

## Known faults that stay in 1.4.2

All of them end with an error, cost time, or are rare. Most are repaired on `torchfits-2.0`.

Cache and remote files:

- With a `TORCHFITS_CACHE_MAX_BYTES` smaller than the files in use, a table dataset can lose its file to another process
  between the fetch and the open: `FITSFileNotFoundError` or "Failed to open FITS file". Image datasets try again.
- What killed jobs leave behind counts for the size limit. `torchfits cache prune` removes it after a day.
- With a size limit and very many files, each new file costs time: 0.4 s with 10,000 entries.
- A full disk evicts and tries again only once.
- A user without write access to the shared cache gets `PermissionError` for a file that it lacks.
- `stage(refresh=True)` keeps the old copy of an object whose store gives neither an ETag nor a time.
- A URL that does not exist leaves a lock file in the cache.
- `rows=` with more than 256 far pieces of a remote table fetches everything between them. A server without an ETag sends the
  whole file for a header.

Forks:

- A fork waits at most a minute for reads in open files. If a read takes longer, a child that uses that same file waits for
  ever.
- With `TORCHFITS_READ_BLOCK=0`, or built with a CFITSIO of the environment, parent and children must not share an open file.

Tables, headers and commands:

- `read_astropy` and `--time` refuse times whose unit has a date (`BJD - 2457000, days`) or another name (`sec`, `day`).
- `TableHDU.append_rows()` takes no texts for a text column in memory. `table.write` refuses an array of Python objects.
- `update_header` can fail with "CFITSIO still reports the file as already open" while other threads read the file.
- `convert` drops the comments of column cards. `diff` ends with an error for columns of complex numbers.
- A section of a compressed float image has NaN for infinite pixels.
- `ShapeBucketBatchSampler` does not know ranks.
