# Agent guidance (torchfits)

Pixi is the only supported way to run project code: `pixi run …` or
`pixi run python …`, never a bare `python` / `python3`. Run
`pixi run setup-hooks` once per clone so the local hooks are armed.

## Build and verify

The package is written in Python, and in Rust where it reads and writes the files
(`rust/`, compiled into `torchfits._native`). [`rust/README.md`](rust/README.md) has its
crates and its rules. What is not about FITS there belongs in bolide, a library in a
repository of its own: see `docs/contributing.md`. The inner loops are chosen by a judge
that compares every bit and races them, in [`lab/`](lab/README.md).

| When | Command |
|---|---|
| Once per environment | `pixi run dev` |
| During edits | `pixi run preflight-push`, and `pixi run lint-rust` after edits in `rust/` |
| Docs-only change | `pixi run docs-contract`, `pixi run docs-links`, `pixi run pytest tests/test_docs_code_snippets.py -q` |
| Before push, PR or tag | `pixi run current-source-gate` |

- `pixi run dev` compiles `rust/` and installs this checkout in editable mode.
  `pixi run test` does it for you. `pixi run test-rust` runs the tests of the crates,
  and `pixi run test-native` those in `tests/native/`, which compare the compiled module
  with astropy and CFITSIO. `pixi run test` leaves most of these out, because its
  environment has neither, and its last lines name them.
- `pixi run test` runs all of `tests/`; tests marked `performance` (the
  large-scale probes in `tests/test_scale_large.py`) skip unless pytest gets
  `--run-performance` (`pixi run test-scale`), and CI deselects the marker.
  Slow numbers on a loaded machine are not regressions; compare on the same
  quiet host.
- Where to test (seb, 2026-12-24): CANFAR or narval first, the maintainer's Mac
  if really needed, GitHub last. A push to `main` starts no GitHub test; the
  workflows run on a pull request, on a release tag, or by hand
  (`workflow_dispatch`), and the nightly ones only upstream.
- Tests marked `fuzz` (engine and knobs in `tests/_fuzz.py`) run in every
  suite at fixed seeds; `pixi run test-fuzz` runs ten times the cases, and
  `.github/workflows/fuzz-nightly.yml` runs them nightly from a date seed.
  A fixed crash's input goes to `tests/data/fuzz_regressions/`.
- `current-source-gate` installs the locked environment, then runs
  `preflight-push` and `ci-local` (full suite, `release-gate` with
  `docs-contract` and `docs-links`). `pixi run ci-local-fast` is the short
  loop (lint and `docs-contract`, no tests).

## Generated files

Never hand-edit these; regenerate them instead.

- `docs/published-examples/` — synced from `examples/` during the docs build.
- `docs/api-images.md` — made from docstrings by `scripts/make_images_reference.py`.
- `docs/changelog.md` — assembled from commit subjects by
  `pixi run changelog-update`; `--release` stamps a version.

## Docs

`docs/api*.md` documents the façade exported by `src/torchfits/__init__.py`.
The code is the source of truth: when a signature, flag, default, or exit code
changes, the page changes with it. Any environment variable the docs mention
must exist in `src/`.

- Prefer copy-pasteable Python and CLI recipes over prose.
- No internal vocabulary in user-facing pages.
- Quote Mermaid labels that contain special characters, e.g.
  `id["Label (info)"]`.
- `pixi run docs-contract` and `pixi run docs-links` are part of every docs
  change, not just the pre-push gate.

Public-API audit before a minor release's first rc:
`python scripts/inventory_public_api.py`, then reconcile `docs/api*.md`.

## Commits and PRs

- Commit subjects must be Conventional Commits (`fix(io): reject empty HDU`).
  `pixi run changelog-check` fails on any non-merge subject since the newest
  `v*` tag that is not one (`type(scope)!:` and `Revert "..."` count).
- One logical change per PR; the title names the bug or the benchmark case.
- Cite evidence: a test that fails before and passes after, a CFITSIO or
  public-API contract, or a measurement from torchfits-harness (same host,
  same `case_id`).
- Smallest correct diff. No new dependencies without a clear need, no SemVer
  bumps, no force-push. 1.4.x takes only bug fixes.
- Out of scope unless a human labels the issue: HTML / `repr_html` cosmetics,
  markdown wording, or "clean up" without a reproduction.

### Maintainer checkout

In the maintainer's clone, `origin` is the fork `sfabbro/torchfits` and
`upstream` is `astroai/torchfits`. Work is committed directly on the fork's
`main` — no feature branches; a branch is only a temporary landing vehicle and
is deleted once merged. Between rounds the fork carries exactly `main` and is
identical to `upstream/main`:

```bash
git fetch upstream && git merge --ff-only upstream/main
git push origin main
gh api repos/astroai/torchfits/compare/main...sfabbro:main --jq '.status'
```

Anyone who cloned `astroai/torchfits` should branch and open a PR instead.
Releases: [`docs/release.md`](docs/release.md).

## Evaluation

Benchmarks, upstream parity, migration notes, and CANFAR evaluation live in
[torchfits-harness](https://github.com/astroai/torchfits-harness). Do not import
harness code from `src/torchfits`. Astropy and fitsio are not dependencies of
the package, and only the pixi environment `test` has them, for `tests/native/` and
`lab/`; `to_astropy` stays a lazy optional converter.

## Plans and backlog

Temporary plans and task lists live in `docs/work/`, one Markdown file each,
and are deleted in the commit that finishes them, and always before a
release's final rc: after it only the version and changelog files may change
(`scripts/check_release_rc.py`). `docs/work/` is excluded from the published
docs site (`exclude_docs` in `zensical.toml`). Do not put
plans or agent state in dot-directories (`.gitignore` excludes `.cursor/`,
`.agents/`, `.codex/` and `.jules/`). Deferred product work and decisions are
GitHub issues on `astroai/torchfits`.

## Environment hygiene

- Never `pip install --user` or install into `~/.local` / `$HOME/.local`,
  especially on CANFAR `/arc/home`.
- Headless or batch runs: keep `PYTHONNOUSERSITE=1` and leave `PYTHONPATH`
  unset.
- On CANFAR, read the `canfar-lab-workflow` skill for mounts, quotas,
  resources, headless behavior, and port forwarding.
