# Handoff: torchfits 2.0

State of the branch `torchfits-2.0` on 31 December 2026. For whoever goes on with it, a person or an agent.

## What this is

torchfits without CFITSIO and without NumPy. The part that reads and writes FITS is written in Rust, from the standard.
It takes files, threads, memory and codecs from [bolide](https://github.com/astroai/bolide), a core that knows no format,
at commit `0f38c1bb`. CFITSIO, Astropy and fitsio are only there for comparisons in tests.

Nothing is released. The version is `2.0.0a0`. The branch contains `main` up to the release of 1.4.2 (`576c0f36`), so it can be
merged there without conflicts. `main` is not touched, and there is no pull request.

## Read first

- [docs/migrate-2.0.md](docs/migrate-2.0.md) and the top of [docs/changelog.md](docs/changelog.md): what is different
  from 1.4
- [docs/architecture.md](docs/architecture.md): how the Python part works, with the caches and all settings
- [rust/README.md](rust/README.md) and `rust/docs/`: the crates `tiles`, `image`, `fits`, `text`, `compat` and `module`
- [lab/README.md](lab/README.md): benchmarks, and decoding on a GPU as an experiment

## Build and test

It needs Rust 1.89 and a C compiler.

    pip install maturin && maturin develop --release
    pip install numpy pandas polars duckdb astropy fitsio jax pytest pytest-xdist psutil mypy
    TORCHFITS_EXAMPLE_FAST=1 pytest -n 4 tests     # some 22,000 tests, 20 minutes on 4 cores
    cd rust && cargo clippy --all-targets -- -D warnings && cargo fmt --all --check

`rust/compat/tests` compares with CFITSIO, 3,041 tests, and needs its sources: `CFITSIO_TREE` is the tree of 4.7.0 that
`extern/vendor.sh` of torchfits 1.4.1 makes. Three of the tests make paths that are too long for CFITSIO unless pytest gets a
short `--basetemp`. On this commit, all tests pass on Linux with Python 3.13. An earlier one, of 29 December, has also run
on Python 3.11 to 3.15, on ARM in an emulator, on a shared network disk, and with an H100.

[torchfits-harness](https://github.com/astroai/torchfits-harness) compares with Astropy, fitsio and fitsverify. Its tests
run with a wheel of this branch as well as with 1.4: `pixi run subject torchfits-2.0.0a0-*.whl`, then `pixi run test-all`.

Without Astropy and the others, pytest leaves out whole files with an error at the start. `TMPDIR` has to be short: a system
takes no more than 108 letters for the name of a socket, and with a longer one, the workers of a `DataLoader` give nothing
back and PyTorch waits for ever. A few tests have limits of seconds, or compile something, and can fail beside other work.

## What came with 1.4.2

The tests of 1.4.2 and the notes of its reviews found faults that 2.0 had too. They are repaired: masked integers of NumPy
lost digits, `HCOMPRESS_1` refused some heights, images with 4 and 5 axes could not be written with `compress=`, a read did not
end while other threads changed its file all the time, and a few more. The changelog has them all. 2.0 keeps its own rule in
these places, and the tests from `main` say so:

- An HDU of an open list whose HDU was replaced raises `FileChangedError`. A scan stays with the file that it opened.
- `replace_column()` keeps the width of a text column, and clips with a warning.
- `cat.fits[T2]` with `hdu=1` means T2 if that is HDU 1, and is an error otherwise.
- An `HCOMPRESS_1` stream with a single row is refused, and IRAF images are not read.
- A file that ends inside the fill of its last record is complete for `torchfits verify`, unless with `--strict`.

## Open

1. **The next commit of bolide**, `8ca5861c`, is in its [pull request 2](https://github.com/astroai/bolide/pull/2). Two tests
   of `tests/native/test_threads_and_cores.py` fail on Linux with ARM until this branch names it: with `OMP_PROC_BIND` or `OMP_PLACES`,
   everything ran on one core there. Once it is in bolide's `main`, name it in `rust/Cargo.toml` and in both `Cargo.lock`.
   No code has to change. All tests have passed with it, on Linux with x86-64 and with ARM.
2. **CI.** The workflows run by hand, for tags and for pull requests. On 31 December, all tests passed on Linux with Python
   3.11 to 3.15 and PyTorch 2.12 and 2.15, and on a Mac with Python 3.11, 3.13 and 3.15. The exceptions are ARM, as above,
   and two tests that depend on the time, which are repaired since. (Two of the Macs and the last run on ARM had a shorter
   `ci.yml`, so the seven tests of that file could not pass there.) GitHub often has no free Mac. A job without one is
   cancelled after 15 minutes, with all that needs it, and `gh run rerun --failed` asks again.
3. **The names of the commits.** The release gate of CI asks for Conventional Commits since the last tag, and some 130 from the
   beginning of 2.0 are none. Nobody can change them without a new history, so whoever merges into `main` has to decide:
   one squashed commit, or a gate that begins later. Other repositories name commits of this branch by their hash, so it has
   to stay in any case.
4. **Windows.** `torchfits`, `torchfits-tiles` and `torchfits-compat` compile there without the feature `c`, which is what
   torchvisibility needs. The functions for C and the module for Python do not yet.
5. **float32 images to a GPU** arrive at 13 GB/s, where int16 has 24.5 and the bus 25.5. The reason is not measured.

## Known limits

- On Btrfs and other file systems that write changed bytes to a new place, a change in place can be cut short when the disk
  or a quota is full. The error says which bytes are damaged. `atomic=True` avoids it.
- Whole images, compressed tables, `rows=[…]`, and datasets with `lazy=True` or `cache_layout=` come as whole files from
  servers.
- `where=` computes with one number per row. It has none of CFITSIO's regions, time intervals and elements of vectors.
- Some choices can still be changed before a release: `read()` without `hdu` takes the first HDU with data, the header of
  a compressed image is that of the image, and `open_image(...).cutouts` takes (y, x) where `read_cutouts` takes (x, y).

## Advice

- The last three reviews found nothing wrong with reading and writing local files. Their findings were in the cache and in
  code that was a day old. So repair what users meet, before another search for rare faults.
- One push for a milestone is enough. Workflows cost time and patience.
- `src/torchfits` must import without NumPy, and the command line without PyTorch where it does not need it. Tests check
  that, and that no source imports Astropy or fitsio.
- A lock that outlives a call has to survive a `fork`. Use those of `bolide_base::lock` in Rust and of `torchfits._posix`
  in Python.
