# Handoff: torchfits 2.0

State of the branch `torchfits-2.0` on 29 December 2026. For whoever goes on with it, a person or an agent.

## What this is

torchfits without CFITSIO and without NumPy. The part that reads and writes FITS is written in Rust, from the standard.
It takes files, threads, memory and codecs from [bolide](https://github.com/astroai/bolide), a core that knows no format,
at commit `8983c4bd`. CFITSIO, Astropy and fitsio are only there for comparisons in tests.

Nothing is released. The version is `2.0.0a0`. `main` is not touched, and there is no pull request.

## Read first

- [docs/migrate-2.0.md](docs/migrate-2.0.md) and the top of [docs/changelog.md](docs/changelog.md): what is different
  from 1.4
- [docs/architecture.md](docs/architecture.md): how the Python part works, with the caches and all settings
- [rust/README.md](rust/README.md) and `rust/docs/`: the crates `tiles`, `image`, `fits`, `text`, `compat` and `module`
- [lab/README.md](lab/README.md): benchmarks, and decoding on a GPU as an experiment

## Build and test

It needs Rust 1.89, a C compiler, and access to the private repository `astroai/bolide`
(`CARGO_NET_GIT_FETCH_WITH_CLI=true` uses the login of git).

    pip install maturin && maturin develop --release
    pytest -n 4 tests                 # some 21,000 tests, 15 minutes on 4 cores
    pytest tests/test_threads.py      # on its own: tests/native has a file with the same name
    cd rust && cargo clippy --all-targets -- -D warnings && cargo fmt --all --check

`rust/compat/tests` compares with CFITSIO, 3,031 tests, and needs its sources (`CFITSIO_TREE`). On this commit, all tests
pass on Linux with Python 3.13. The commit before the last 26 has also run on Python 3.11 to 3.15, on ARM in an emulator,
on a shared network disk, and with an H100.

## What the last 26 commits do

- Tables on servers come in parts, so that they can be larger than the disk. `table.scan`, `read_torch`, the converters and
  the datasets do that by themselves (`_io_engine/remote_partial.py`, `RemoteScan`).
- `FitsTableDataset` and `FitsTableIterableDataset` fetch only the rows that they want.
- The cache works on shared disks, small ones, full ones and under quotas (`_cache_store.py`, `range_cache.py`).
- Each rank of a job gets its part of a dataset however its workers start.
- An open list of HDUs survives changes of its file and goes to other processes.

## Open

1. **Tests on a Mac** of this state, and on ARM without an emulator. The Mac ran an earlier version on 25 December.
2. **CI.** The workflows run by hand, for tags and for pull requests. They need access to bolide.
3. **bolide is private.** As long as it is, only people with access to it can build this branch.
4. **float32 images to a GPU** arrive at 13 GB/s, where int16 has 24.5 and the bus 25.5. The reason is not measured.

## Known limits

- On Btrfs and other file systems that write changed bytes to a new place, a change in place can be cut short when the disk
  or a quota is full. The error says which bytes are damaged. `atomic=True` avoids it.
- Whole images, compressed tables, `rows=[…]`, and datasets with `lazy=True` or `cache_layout=` come as whole files from
  servers.
- `where=` has no bit masks, and compares columns with literals only.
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
