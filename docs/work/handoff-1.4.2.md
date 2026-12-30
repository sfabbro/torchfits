# Handoff: torchfits 1.4.2 (released)

1.4.2 was released on 2026-12-30. This branch, `handoff-1.4.2` of `sfabbro/torchfits`, keeps the notes for whoever
continues. Do not merge it: files in `docs/work/` do not belong in a release.

## Where things are

| What | Where |
|---|---|
| Package | <https://pypi.org/project/torchfits/1.4.2/>: 6 wheels, for Linux x86_64 and aarch64 and for macOS arm64 |
| Final version | tag `v1.4.2`, commit `576c0f36`, pull request <https://github.com/astroai/torchfits/pull/308> |
| Release candidate | tag `v1.4.2rc1`, commit `aab8ac1a`, pull request <https://github.com/astroai/torchfits/pull/306> |
| CFITSIO | 4.8.0 with 46 local patches (`extern/patches/`, reasons in `UPSTREAM.md`) |
| The fixes, tried against 1.4.1 | `docs/work/fixes-against-1.4.1.md` on this branch |

2.0 is separate. It is on `torchfits-2.0` of the same fork and has its own handoff.

## How it was tested

- GitHub's checks passed for both pull requests, and so did the full checks, the sanitizers and the wheel builds of the
  candidate.
- The full suite passes on Linux with PyTorch 2.12.1 and 2.16.0 (12,494 passed, 0 failed, both times).
- The macOS wheel of the candidate reads CFHT MegaCam and WIRCam, HST and GALAH files like astropy.
- 109 of the 113 fixes were tried against 1.4.1 from PyPI: 104 are confirmed there.
- 1.4.2 from PyPI installs in a fresh environment on Linux and passes the release smoke test (42 passed).

## For the next pull request

The maintainer prefers few pull requests with substance over many small ones. Collect these with other work:

- Shorter checks. A round takes about 80 minutes, nearly all of it six macOS jobs of about 41 minutes, one of which waits for
  a free machine. With the oldest and newest Python and the oldest PyTorch only on macOS, it should be about 42. The full
  matrix can stay for `main` before a release. Tests in two processes per job may save more; nobody has tried it.
- `AGENTS.md` says "One logical change per PR". Make it one theme per pull request and one logical change per commit.
- `test_scaled_reads_apply_each_real_bzero_convention_exactly` assumes that no pixel is negative. The CFHT frame 1013351p has
  negative pixels, so the test fails with it. torchfits reads the frame correctly.
- `torch_tested` in `scripts/torch_support.json` is 2.15. PyTorch 2.16.0 is out, and the suite passes with it on Linux.

## Rules that this work follows

- Test locally first and GitHub last. One push, then one look at the checks. No reruns to see whether it passes now.
- Run the suite with the oldest supported PyTorch, too, before a push. This would have saved the last one:
  `pip install --no-deps --target <folder> torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu`, then run pytest
  with that folder first in `PYTHONPATH`. The extension needs no new build.
- Run new tests without astropy, pandas, polars, fitsio and duckdb as well: most of GitHub's jobs do not have them.
- Tests must not touch the cache of the user: set `TORCHFITS_CACHE_DIR`, and on a computer that somebody uses also `HOME`.
- A new find counts only if a script shows it in a released version.
- Each `fix` and `docs` commit needs its line in `docs/changelog.md`, or the lint job fails (`changelog-check`).

## Not tested

- CUDA. No computer of this work has it.
- Real CFHT files on GitHub: their tests are skipped there. They ran once on macOS (above).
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
