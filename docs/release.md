# Release Checklist

Maintainer runbook for cutting a release.

**What each release may contain.** A minor release (`X.Y.0`) carries the new
features, public API and behaviour changes. Patch releases (`X.Y.1` and
later) carry only bug fixes, each with a regression test. No dependency floor is
raised unless a fix needs it.

1.4.0 is the last feature release of 1.x: 1.4.x releases are patch releases,
and new features wait for 2.0 (direct-to-GPU reads). There is no 1.5.

**bolide.** torchfits needs the wheels of bolide, so release bolide first when
torchfits needs something new from it. It is not on PyPI yet, and PyPI takes no wheel that
asks for a repository, so `check_wheel_contents.py --for-pypi` stops a release until then.
Once bolide is there:

- ask for versions of it, such as `>=0.1.0,<0.2`, in `pyproject.toml` (without
  `allow-direct-references`) and `pixi.toml`, as `packaging/conda/recipe.yaml` does, and
  renew `pixi.lock`;
- take `.github/actions/bolide` out of the workflows, and delete the key and the secret;
- take out what `docs/install.md` and `docs/contributing.md` say about the time before.

## 0. Supported PyTorch range

bolide links no libtorch (results reach PyTorch as DLPack capsules), so one
release serves every PyTorch from a floor up, with no upper bound. The range lives in
`scripts/torch_support.json` (single source of truth):

| Key | Meaning |
|---|---|
| `torchfits_version` | the release being prepared (plain `X.Y.Z`) |
| `torch_min` | the runtime floor: the oldest PyTorch minor CI tests (`TORCH_MIN_PIN`) |
| `torch_tested` | the newest PyTorch minor CI tests (`TORCH_TESTED_PIN`) |

`release_lane.py --print-pins` turns both into exact `==X.Y.*` pins, and CI
installs those, not whatever PyTorch released last: `ci.yml` runs the suite at
`torch_tested` on every Python and at `torch_min` on Python 3.13, and the
release workflow tests the built wheel at both. The nightly
`.github/workflows/torch-canary.yml` installs the newest PyTorch the uncapped
floor resolves to and runs the suite against it, and posts a notice when that
release is newer than `torch_tested`.

Raise `torch_min` only when a release needs a newer PyTorch API. Raise
`torch_tested` once the canary passes on a newer minor. Bumping it changes
what every CI lane installs.

## 1. Version sync

Render the version and the floor everywhere in one step:

```bash
pixi run python scripts/release_lane.py --apply
pixi run check-lane
```

`--apply` rewrites the version and the torch floor in:

- `pyproject.toml` (`version`, `torch>=<torch_min>`)
- `pixi.toml` (`version`, every `pytorch = ">=<torch_min>"`)
- `packaging/conda/recipe.yaml` (`version`, `torch_pin`)
- `src/torchfits/__init__.py` (`__version__`)

Release candidates (pre-tag validation runs) render the base version plus a
PEP 440 prerelease suffix:

```bash
pixi run python scripts/release_lane.py --apply --prerelease rc<N>
```

e.g. `--prerelease rc1` renders `1.4.1rc1`, and `--check` / `check-lane` accept
the rc state as that base version. A plain `--apply` (no `--prerelease`) always
finalizes back to `torchfits_version`.

**Release-candidate gate.** Every stable tag is preceded by an `rc` tag for
the same version, the last rc tag is an ancestor of the stable commit, and
the stable tree differs from the last rc only in `docs/changelog.md`,
`packaging/conda/recipe.yaml`, `pixi.toml`, `pyproject.toml` and
`src/torchfits/__init__.py`, and in the last four only in their version
strings (`scripts/check_release_rc.py`, which `build_wheels.yml` runs too).
So every other change, including deleting the temporary files in
`docs/work/`, lands before the final rc. The wheel build of the rc tag and a
Comprehensive CI run on `main` must pass for the rc commit before a stable build
can proceed. That CI run does not start on its own at a push to `main`:

```bash
gh workflow run ci.yml -R astroai/torchfits --ref main
```

`check-lane` fails unless all four files agree with
`scripts/torch_support.json`, and when a workflow hard-codes a torch pin
(workflows read them from `release_lane.py --print-pins`). Update the
compatibility / install docs (README.md, `docs/install.md`,
`docs/compatibility.md`) when the floor or the tested minor changes.

## 2. Changelog

`docs/changelog.md` follows [Keep a Changelog](https://keepachangelog.com/).
Work in flight lives under a versionless `## Unreleased` heading on top —
edge docs must never name an unreleased version.

- While developing, fold conventional commits into `## Unreleased`:
  ```bash
  pixi run changelog-update          # merge commits since the newest tag (deduped)
  pixi run changelog-check           # CI-style drift check
  ```
- When cutting a release, rc or final, stamp the real version and date (this
  also refreshes the `[Unreleased]` / compare link refs at the bottom of the
  file and opens a fresh empty `## Unreleased`):
  ```bash
  pixi run changelog-release <version>
  ```
  Run it before `git tag`, so the tag points at the finalized changelog.
- For a release with many commits, write concise notes on user-visible
  additions, fixes and upgrade requirements, then replace the stamped
  section with them (`--curate` takes the stamped version and a Markdown file
  whose headings are level 3 or deeper):

  ```bash
  pixi run python scripts/update_changelog.py --curate <version> --notes <file>
  ```

## 3. Tests and gates

```bash
pixi run current-source-gate
```

It installs the locked environment, then runs `preflight-push` (lint, format,
mypy, `check-lane`, `changelog-check`) and `ci-local` (the full suite,
then `release-gate`, which includes `docs-contract` and `docs-links`).
CI tests `torch_tested` (`TORCH_TESTED_PIN`) on every Python and the floor
(`TORCH_MIN_PIN`) on Python 3.13.

Before a minor release's first rc, list the public API
(`python scripts/inventory_public_api.py`) and fix drift between
`docs/api*.md` and the exported surface.

## 4. Benchmark evidence

Benchmark runs, published CSVs and the parity matrix live in
[torchfits-harness](https://github.com/astroai/torchfits-harness). Do not
make new performance claims unless the run is archived there.

## 5. Local artifact check (optional)

This builds the wheel and tests it in fresh environments with Python 3.11 and 3.13,
against the torch floor and the newest tested minor. It needs
[uv](https://docs.astral.sh/uv/):

```bash
bash scripts/verify_wheel_matrix.sh --jobs 4
```

Conda package (verify in a fresh env):

```bash
pixi run build
# verify: import + torchfits --help in a fresh pixi env
```

CANFAR CUDA tier (optional; it exits 0 on failures unless
`TORCHFITS_CUDA_VERIFY_STRICT=1`): `scripts/verify_wheel_cuda_canfar.sh`
installs the wheel against CUDA PyTorch at the floor and the newest tested
minor on CANFAR GPU sessions. It installs `torchfits==<version>` from PyPI
unless `TORCHFITS_WHEEL_URL` names an unpublished wheel.

## 6. Commit, merge and tag

Releases are cut on `astroai/torchfits` `main`. In the maintainer checkout
`origin` is the fork `sfabbro/torchfits` and `upstream` is
`astroai/torchfits`.

1. Stamp the version (section 1) and the changelog (section 2), then commit
   only those five files:

   ```bash
   git add docs/changelog.md packaging/conda/recipe.yaml pixi.toml pyproject.toml src/torchfits/__init__.py
   git commit -m "chore(release): torchfits X.Y.Z"
   git fetch upstream --tags
   pixi run python scripts/check_release_rc.py --version X.Y.Z   # stable: HEAD vs the last rc
   git push origin main
   ```

   The subject must be a Conventional Commit (`changelog-check`); `chore`
   keeps it out of the changelog.
2. Open a PR from `sfabbro:main` into `astroai/torchfits` `main` and merge it
   with a merge commit once CI is green. The fork's commits keep their
   hashes, so the rc tag stays an ancestor of the fork's `main` and the fork
   fast-forwards to `upstream/main` afterwards (a rebase or squash merge
   would rewrite them):

   ```bash
   gh pr create -R astroai/torchfits --head sfabbro:main --title "chore(release): torchfits X.Y.Z" --body "..."
   ```

3. Tag the merged commit and push the tag to `upstream`:

   ```bash
   git fetch upstream
   git tag vX.Y.Z upstream/main
   git push upstream vX.Y.Z
   ```

   Then bring the fork's `main` level with `upstream/main` (`AGENTS.md`,
   "Maintainer checkout").

## 7. Build and publish

The tag push runs `.github/workflows/build_wheels.yml`:

1. The release gate checks the tag (`scripts/check_release_tag.py`), that it
   matches `pyproject.toml`, and for a stable tag that the last rc's wheel
   build and its CI run on `main` succeeded and that the tree differs from it only in the five release files (section 1).
2. It runs the tests against the torch floor (pins from
   `release_lane.py --print-pins`).
3. It builds the wheel and the source archive, checks their contents and metadata,
   and writes a manifest.
4. It installs that wheel on every platform that bolide has wheels for (Linux
   x86_64 and aarch64, macOS arm64), on Python 3.11 and 3.13, with PyTorch pinned to
   the floor (`TORCH_MIN_PIN`) and to `torch_tested` (`TORCH_TESTED_PIN`), and runs
   `scripts/test_installed_wheel.sh` from outside the checkout (job `test_wheel`).

An **rc tag** push then creates a GitHub prerelease with the wheel, the
sdist and the manifest. A **stable tag** push only builds and validates.
To publish, run the workflow manually from `astroai/torchfits` with the
exact stable tag and `publish=true`:

```bash
gh workflow run build_wheels.yml -R astroai/torchfits -f tag=vX.Y.Z -f publish=true
```

That run uploads the wheel to [PyPI](https://pypi.org/project/torchfits/)
through OIDC trusted publishing (the `pypi` Environment; there is no API
token) and creates the GitHub release. The sdist goes to the GitHub release
only, not to PyPI. Fork runs cannot publish.

The release body is the version's section of `docs/changelog.md`, extracted
by `scripts/release_notes.py` (an unstamped rc falls back to `## Unreleased`);
GitHub appends its generated PR list. Curate the changelog section
(section 2), not the release page.

`Comprehensive CI` builds the wheel per PR (job `Wheel smoke`) and checks it before
any tag exists (`scripts/check_wheel_contents.py`): `torchfits/py.typed` and the
licence are present, nothing but Python files leaked in, the version is that of
`pyproject.toml`, and nothing caps PyTorch. It then installs that wheel into a clean
venv and runs the same tests as the release workflow.

```bash
pixi run wheel-smoke   # same build + contents check, locally
```

## 8. Post-release verification

These checks intentionally remain unchecked in a development checkout. Run
them only after the tagged release and its package/docs deployments exist.

- [ ] `pip install torchfits==X.Y.Z` works in a fresh environment.
- [ ] `import torchfits; print(torchfits.__version__)` shows correct version.
- [ ] `torchfits.read(...)` runs without import errors.
- [ ] [Stable docs](https://astroai.github.io/torchfits/) load. They are built
      from the newest final `v*` tag reachable from `main`. The release
      commit itself is published on that `docs.yml` run when the tag is not
      visible yet, so the new changelog is not left on the previous release.
- [ ] [Edge docs](https://astroai.github.io/torchfits/edge/) load (tip of `main`).
  Docs deploy only from `main` (not from the tag event) so Pages protection and
  concurrency do not cancel the post-release publish.
- [ ] Changelog and release notes links resolve.
