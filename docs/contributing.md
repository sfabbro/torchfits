# Contributing

## Development setup

```bash
git clone https://github.com/astroai/torchfits.git
cd torchfits
pixi install --locked
pixi run setup-hooks          # once per clone
pixi run preflight-push       # quick check while editing
pixi run current-source-gate  # locked environment + complete local gate
```

The project uses [pixi](https://pixi.sh/) for environment management,
[ruff](https://github.com/astral-sh/ruff) for linting, and
[pytest](https://docs.pytest.org/) for testing. `pixi.lock` pins the package
artifacts. `current-source-gate` re-runs the locked install, then
`preflight-push` and `ci-local` (full suite, `release-gate`).

Which check to run when (during edits, docs-only, before a
PR) is the "Build and verify" table in
[`AGENTS.md`](https://github.com/astroai/torchfits/blob/main/AGENTS.md),
which also holds the coding guidelines.

## Dependency policy

**Every package must be installed through pixi.** Never run `pip install`,
`pip install -e .`, `python -m pip install`, `conda install`, `mamba install`,
`pipx install`, or any equivalent outside of an activated pixi environment.
The pixi lockfile is the reproducibility contract for this repository;
mixing it with bare-pip / bare-conda / system installs breaks the lockfile
and the CI gates. If you find yourself reaching for one of the commands
below, stop and add a `[dependencies]` entry in `pixi.toml` (or a feature's
`[feature.<name>.dependencies]`) instead, then `pixi install`.

**Do**

- `pixi install` — install the workspace as declared in `pixi.toml`.
- `pixi add <pkg>` — add a dependency to `pixi.toml` and re-lock.
- `pixi run <task>` — run scripts and tests; tasks are defined in `pixi.toml`
  and resolve dependencies from the lockfile.

**Don't**

- `pip install ...` / `python -m pip install ...` outside a pixi env.
- `conda install ...` / `mamba install ...` outside a pixi env.
- `pipx install ...` (creates a separate venv that drifts from the lockfile).
- `pip install -e .` typed directly into a shell, even "just to try it".

**Documented exceptions**

- `pip install -e .` invocations inside any `[tasks]` or
  `[feature.<name>.tasks]` block of `pixi.toml`
  run inside an activated pixi env and are
  intentional — they install this checkout beside the pixi-managed
  dependencies. They are not bare-pip installs.
- `pip install -r requirements.txt` style flows do not exist in this repo
  and must not be added; pixi is the single source of truth for the
  environment.

## Repository layout

```
src/torchfits/          Python package
rust/                   Everything that reads and writes the files, and the module of it
lab/                    How the fastest kernels are found: judges, benchmarks, experiments
tests/                  Unit and integration tests; tests/native/ has those of the compiled module
docs/                   Documentation (zensical)
overrides/              Docs theme templates (zensical custom_dir)
examples/               Runnable example scripts
scripts/                CI, docs, and release helpers
```

Benchmarks, parity checks, and migration notes live in
[torchfits-harness](https://github.com/astroai/torchfits-harness).

Local-only (gitignored): `site/`, `site_pages/` and
`docs/published-examples/`, which are docs build output.

Plans and task lists for work in progress go in `docs/work/`, one Markdown
file each, and are deleted in the commit that finishes them, and before a
release's final rc. The docs build excludes that directory.

## Rust

`rust/` holds the code that reads and writes the files, and `rust/README.md` says what
each crate is for. `pixi run dev` compiles it into `src/torchfits/`. Tests and checks:

```bash
pixi run test-rust
pixi run lint-rust
pixi run test-native
```

The last one compares the compiled module with astropy, and with CFITSIO as fitsio has
it. Those two are only in the environment `test`, which this task uses.

Files, threads, memory and compression are not about FITS. They are in
[bolide](https://github.com/astroai/bolide), a library of its own, which our readers of other
formats share. `rust/Cargo.toml` names the commit of it that torchfits uses, once for
each of its crates, and Cargo fetches that. To work on both at once, tell Cargo in a
file of your own, such as `../local.toml`, to take your copy:

```toml
[patch."https://github.com/astroai/bolide"]
bolide-base = { path = "../bolide/crates/bolide-base" }
bolide-map = { path = "../bolide/crates/bolide-map" }
bolide-pack = { path = "../bolide/crates/bolide-pack" }
```

```bash
cargo --config ../local.toml test --manifest-path rust/Cargo.toml --workspace
```

Make and test the change in bolide first. After it is there, put its commit into
`rust/Cargo.toml`. Do not commit the `rust/Cargo.lock` that your own copy has led to.

The repository of bolide is private. git on your computer needs an account that can read
it, and `CARGO_NET_GIT_FETCH_WITH_CLI=true` lets Cargo use that git. The CI needs a deploy
key, which can read this one repository and nothing else. The owner of both makes it once,
for each repository in which the workflows run:

```bash
ssh-keygen -t ed25519 -N "" -C "CI of torchfits" -f bolide-key
gh repo deploy-key add bolide-key.pub --repo astroai/bolide --title "CI of torchfits"
gh secret set BOLIDE_DEPLOY_KEY --repo OWNER/torchfits < bolide-key
rm bolide-key bolide-key.pub
```

The CI builds one wheel of torchfits for each platform, which all jobs install, and keeps
it in the cache for as long as nothing changes that is in it. It is encrypted there, because
everybody can read the cache of a public repository. The log is public too, and shows some
lines of bolide if its build fails.

GitHub gives no secrets to a pull request from a fork, so its CI cannot build torchfits.
Start the CI by hand in the fork instead, once the tests have passed elsewhere:
`gh workflow run ci.yml --repo OWNER/torchfits --ref BRANCH`.

## Testing

While editing, run the tests that cover the change, then the lint gate:

```bash
pixi run pytest tests/test_io.py tests/test_release_smoke.py tests/test_cli_startup.py -q
pixi run preflight-push
```

Before a PR, `pixi run current-source-gate` (it runs the full suite and
`release-gate`, the library-contract and docs subset). Upstream parity
against astropy and fitsio is `pixi run test` in torchfits-harness.

### Examples

`examples/test_examples.py` runs every `examples/*.py` script (not the
`_`-prefixed helpers) in a subprocess and fails on a non-zero exit;
`example_ml_galaxyzoo_legacy.py` and `example_archive_in_parts.py` are optional and may
decline with a line starting `SKIP:` or time out. `tests/test_examples_runner.py` runs it in the
full suite and in `release-gate` with `TORCHFITS_EXAMPLE_FAST=1`: no network,
cached samples only, an example whose sample is missing prints `SKIP:` and
exits 0, and the training examples run a few steps. The runner also sets it
under GitHub Actions and always for `example_megacam_cr_denoise.py`.
`TORCHFITS_EXAMPLE_FAST` is read only by `examples/`, never by `src/`. The
runner refuses to start under `PYTHONOPTIMIZE` / `-O` and strips it from the
children, because most examples check their results with `assert`. For the
full gallery with downloads:

```bash
pixi run python examples/test_examples.py
```

The programs in `examples/open_images/` have their tests in
`tests/native/test_examples.py`, and those on the pages about open images in
`tests/native/test_guides.py`. `docs/api-images.md` comes from docstrings:
`python scripts/make_images_reference.py` makes it again.

`pixi run docs-contract` copies `examples/` into `docs/published-examples/`,
builds the site and runs the docs tests; it does not run the examples.

`tests/test_docs_recipes.py` runs `docs/cookbook.md` and
`docs/performance.md` top to bottom in one process. The cookbook's astropy and
fitsio tabs run where those packages are installed (the torchfits-harness env)
and are only compiled elsewhere, so a comparator block must not define a name
a later block uses or change a file a later block asserts on.

### Real-observation tests

Two suites run against real CFHT data — three 1.6 GB MegaPipe mosaics
(21404x20347, single HDU) and ten Rice-compressed MegaCam MEFs (37–41 HDUs,
`1PB(nnnn)` tiles). That data is not in git, so both skip unless it is fetched.
CI does not fetch it either, so these suites only ever run locally:

```bash
bash scripts/fetch_cfht_megacam_sample.sh    # ~2.5 GB
bash scripts/fetch_cfht_megapipe_sample.sh  # ~5 GB
pixi run pytest tests/test_native_real_data.py tests/test_real_data_reads.py -q -rs
```

`tests/test_native_real_data.py` is about the **metadata** path: headers, shapes and
keywords of all 409 (frame, HDU) records, and a walk over the whole 9 GB corpus in a
fresh interpreter with `torch` and `numpy` both blocked.

Pixel-level agreement with `astropy.io.fits` on those same files is
`tests/test_reads_real_data.py` in
[torchfits-harness](https://github.com/astroai/torchfits-harness). That
comparison needs astropy, which this repository does not install.

Run them before a PR that touches FITS parsing, header handling, the HDU
resolution rules, or image or table reads. Synthetic
fixtures cannot reach the failure modes real data has: a 358-card header with
70-character `HISTORY` values, a `NAXIS=0` primary where `NAXIS1` is genuinely
absent, a compressed `IMAGE` whose HDU 1 still answers `read_table_info`, tile
lengths that vary from 35 bytes to the `1PB(n)` bound, and a file too large to
cache.

### Checking the torch boundary yourself

The boundary claims are enforced by tests, but the quickest way to find a leak
is to block the import and run something real:

```bash
pixi run python - examples/example_mef_header.py <<'PY'
import importlib.abc, runpy, sys
class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "numpy"}:
            raise ImportError(fullname + " is blocked")
        return None
sys.meta_path.insert(0, _Block())
script = sys.argv[1]
sys.argv = [script]
runpy.run_path(script, run_name="__main__")
PY
```

Fetch the example's sample first (`bash scripts/fetch_example_samples.sh`):
without it the example prints `SKIP:` and exits 0, which proves nothing. Run
this audit when adding a new metadata entry point.

## Benchmarks

Performance comparisons run in [torchfits-harness](https://github.com/astroai/torchfits-harness).

Include benchmark evidence in PRs that touch performance-sensitive paths.

## Documentation policy

- `README.md`: user-facing overview only.
- `docs/api.md`: public API reference. Update if a PR changes a public API.
- `docs/roadmap.md`: FITS I/O roadmap.
- `docs/evaluation.md`: pointer to benchmarks, parity, and migration notes in torchfits-harness.
- `docs/changelog.md`: release notes in
  [Keep a Changelog](https://keepachangelog.com/) format, generated from
  commit subjects by `pixi run changelog-update` (see
  [Commits and history](#commits-and-history)).
- Published site: **stable** = the newest final release tag (`vX.Y.Z`, not
  an rc) at [astroai.github.io/torchfits](https://astroai.github.io/torchfits/);
  **edge** = tip of `main` at
  [astroai.github.io/torchfits/edge](https://astroai.github.io/torchfits/edge/)
  (no SemVer release required). Both trees build into `site_pages/`:
  `pixi run docs-build-pages` takes the stable root from HEAD (a local smoke
  test), `bash scripts/build_docs_pages.sh` from the newest final tag
  reachable from HEAD, as the docs workflow does.

## Commits and history

- Commit subjects are [Conventional Commits](https://www.conventionalcommits.org/):
  `type(scope): summary`, for example `fix(io): reject empty HDU`, with one of
  the types `feat`, `fix`, `perf`, `security`, `revert`, `docs`, `deps`,
  `refactor`, `chore`, `ci`, `test`, `build` or `style`.
  `pixi run changelog-check` (part of `preflight-push` and of the CI Lint
  job) fails on any non-merge subject since the newest `v*` tag that is not
  one.
- `docs/changelog.md` is generated from those subjects, and
  `changelog-check` also fails while it is stale. After committing, run
  `pixi run changelog-update` and commit its change, amended into the commit
  or as a commit that touches only the changelog, such as
  `docs(changelog): update` (the generator lists no commit that touches only
  the changelog). `feat`, `fix`, `perf`, `security`, `revert`, `docs` and
  `deps` become entries; `chore`, `ci`, `test`, `build`, `style` and
  `refactor` are skipped; a `!` before the colon (`feat(io)!: ...`) marks a
  breaking change, which is always listed.
- Rebase a branch on `main` instead of merging `main` into it, so the
  branch's own history stays linear. A pull request lands on
  `astroai/torchfits` as one merge commit, which keeps the branch's commit
  hashes.

## PR guidelines

- Keep PRs focused on a single concern.
- Include tests for behavior changes.
- Run `pixi run preflight-push` while editing and `pixi run current-source-gate` before a PR.
- Do not commit local scratch files, benchmark artifacts, or `.env` files.
- Docs must match the public façade; do not document env vars absent from `src/`.

## Release process

See [release.md](release.md) for the maintainer checklist.
