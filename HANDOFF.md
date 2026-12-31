# Handoff: torchfits 2.0

State of the branch `torchfits-2.0` on 31 December 2026. For whoever goes on with it, a person or an agent.

## What this is

torchfits without CFITSIO and without NumPy. The part that reads and writes FITS is written in Rust, from the standard.
It takes files, threads, memory and codecs from [bolide](https://github.com/astroai/bolide), a core that knows no format,
at commit `952abc6b`. CFITSIO, Astropy and fitsio are only there for comparisons in tests.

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

## Real files

torchfits-harness reads some 2,100 real files from archives with `pixi run sweep`, and compares them with Astropy, fitsio and
fitsverify. All seven faults of 2.0 that the first 239 of them showed are repaired, each with a test: HDUs of an opened file are
copied by their bytes; a `TNULLn` with a scale of 1 leaves integers; sections and headers of files with keywords such as
`IPPS-B/P`; arrays of bits are written; random groups are rounded once; `verify --strict` finds what fitsverify finds in
headers; and servers whose machines name the same version differently (`tests/test_remote_farms.py`). Still to wish for:

- `table.write(out, table.read(path))` makes `1D` of integer columns with null values, as 1.x did. `table.writer()` and a
  copy of the HDU keep the type.
- Columns of zero width (`0D`) can be copied, but not written from arrays.
- `hdul[i].data[z1:z2, y1:y2, x1:x2]` for cubes.

## Open

1. **CI.** The workflows run by hand, for tags and for pull requests. On 31 December, all tests passed on Linux with Python
   3.11 to 3.15 and PyTorch 2.12 and 2.15, on ARM, and on a Mac with Python 3.11, 3.13 and 3.15. The exceptions were two tests
   that depend on the time, which are repaired since. (Two of the Macs and the last run on ARM had a shorter `ci.yml`, so the
   seven tests of that file could not pass there.) GitHub often has no free Mac. A job without one is cancelled after 15
   minutes, with all that needs it, and `gh run rerun --failed` asks again.
2. **The names of the commits.** The release gate of CI asks for Conventional Commits since the last tag, and some 130 from the
   beginning of 2.0 are none. Nobody can change them without a new history, so whoever merges into `main` has to decide:
   one squashed commit, or a gate that begins later. Other repositories name commits of this branch by their hash, so it has
   to stay in any case.
3. **Windows.** On GitHub's Windows, `maturin build --release` makes a wheel with clang-cl for the engines in C (cl has none
   of the vectors that they use), and it can be imported. Most tests have not passed there yet: four trials so far, by hand
   with a workflow that is only on the branch `claude/project-thread-2fek3g`. Until they do, the documentation says that
   Windows is unsupported, and the matrices of `ci.yml` and `build_wheels.yml` leave it out. Whether it becomes a platform for
   releases is the maintainer's decision.
4. **float32 images to a GPU** arrive at 13 GB/s, where int16 has 24.5 and the bus 25.5. The reason is not measured.

## Known limits

- On Btrfs and other file systems that write changed bytes to a new place, a change in place can be cut short when the disk
  or a quota is full. The error says which bytes are damaged. `atomic=True` avoids it.
- Whole images, compressed tables, `rows=[…]`, and datasets with `lazy=True` or `cache_layout=` come as whole files from
  servers.
- `where=` takes one value of a cell (`MAGS[2]`, counted from 0 as in Python, where CFITSIO counts from 1) or all of them
  (`any(MAGS < 20)`, `sum(FLUX) > 5`), but not of variable-length columns. It has none of CFITSIO's regions, time
  intervals and row numbers.
- A list of HDUs copies those of an opened file by their bytes (`_io_engine/_hdu_copies.py`). A table is still decoded
  if only a part of it is written, or with another `TNULLn` or `TDIMn`; that refuses columns of zero width.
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
