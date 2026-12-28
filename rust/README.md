# The Rust code of torchfits

Everything here reads, writes and changes FITS files. It is compiled into one module, `torchfits._native`, and the
Python code in `src/torchfits` calls that. People and agents work on it in the same way, and this page is for both.

| Crate | What it is for | Stands on |
| --- | --- | --- |
| [`torchfits-tiles`](tiles/src/lib.rs), in `tiles/` | pixels of images: which bytes to read, which cells to decode, and the encoders. It also has [functions for C](docs/from-c.md) | bolide |
| [`torchfits-compat`](compat/README.md), in `compat/` | what a header means, and how to write one. It follows CFITSIO to the bit | `torchfits-tiles` |
| [`torchfits`](fits/src/lib.rs), in `fits/` | FITS files as a whole: headers, images, tables, checksums, writing and changing. It is the crate for [other programs in Rust](docs/from-rust.md) | both above |
| [`torchfits-image`](image/src/lib.rs), in `image/` | statistics, clips, stretches and colours of images in memory | bolide |
| [`torchfits-text`](text/src/lib.rs), in `text/` | columns as CSV and as VOTables | bolide |
| [`torchfits-module`](module/src/lib.rs), in `module/` | the module `_native`, which has the functions of the last three | all above |
| [`torchfits-checks`](fuzz/README.md), in `fuzz/checks/` | what must hold whatever the bytes of a file are, as a test and for libFuzzer | all above |

**[bolide](https://github.com/astroai/bolide)** is the core below them, a repository of its own: arrays for PyTorch, JAX
and NumPy, open files, threads, memory, and compression. It knows nothing about FITS or about astronomy, and our readers
of HDF5 and of visibilities stand on it as well. So what another format would need too belongs there, and all that is
about FITS belongs here. Before you change how files are read or written, read [bolide's page about its
crates](https://github.com/astroai/bolide/blob/main/docs/crates.md): files, threads, memory, and what a `fork` does to
them. [`docs/contributing.md`](../docs/contributing.md#rust) says how to work on both at once.

## Set up

With `pixi run dev`, everything is there. Without pixi, you need Python 3.11 or later, Rust 1.89 or later, a C compiler,
and [maturin](https://www.maturin.rs). With these settings, a build takes some seconds and not three minutes. They are
for tests and not for measurements:

    export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_INCREMENTAL=true

| | Format | Check |
| --- | --- | --- |
| Rust | `cargo fmt --all` | `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test -p CRATE`, `cargo +1.89 check --workspace --all-targets` |
| C17 | `clang-format`, such as `uvx clang-format@23.1.8 -i FILE` | `-Wall -Wextra -Werror` |

Run them in this folder. Lines have at most 120 characters. `compat/include/fitsio.h` has the layout of CFITSIO's own
header, so `.clang-format-ignore` names it.

## Where the tests are

| | Code | Tests |
| --- | --- | --- |
| `torchfits.open_image`, `torchfits.image.info`, and tensors that come and go | `src/torchfits/_image/` | `tests/native/test_many_images.py`, `test_hdus.py`, `test_tensors.py` |
| the functions for C, on which `open_image` stands | `tiles/src/c_api.rs`, `tiles/include/torchfits.h` | `tests/native/test_c_interface.py` |
| which bytes to read, and how to decode them | `tiles/src/`, in the order that `tiles/src/lib.rs` gives | `tests/native/test_core.py`, `test_images.py` |
| headers, tables, writing | `fits/src`, and `fits/src/python` for the functions of `_native` | `tests/native/test_headers.py`, `test_tables.py`, `test_new_*.py`, `test_changed_*.py` |
| what a header means, and how to write one | `compat/` | `compat/tests` |

`head -n 1 tests/native/test_*.py` says what each of the others is about. Many compare with Astropy or with fitsio, and
a file of tests is left out where these are not installed. The tests of `compat/` need the source of CFITSIO.

After a change to how files are read or written,
`TORCHFITS_FILES=5000 pytest tests/native/test_random_files.py tests/native/test_random_writes.py` goes through many
more random files than a normal run, and `TORCHFITS_SEED=2` through others.
`TORCHFITS_STORIES=2000 pytest tests/native/test_stories.py` changes a file in random steps, next to a model in memory.
With `$CFITSIO_TREE`, the source of CFITSIO, its `fitsverify` has a look at the files, too.

## Rules

1. **Correct first, then simple, then fast.** An answer that differs in one bit is wrong. Between two correct solutions
   within 5% of each other, the shorter one wins.
2. **Files from archives are untrusted input.** Check every offset and length before use. A damaged file is an error,
   and never a panic, a wrong number, or memory that its size does not explain. `unsafe` lives only where memory from
   outside comes in, and each block says why it is sound.
3. **No CFITSIO**, and no other library in C or C++ for a format, except to compare with it in tests.
4. **Numbers never change silently.** A number that a column or an image cannot hold is an error that says where it is.
   Only digits behind the last one that fits go without a word, and the ends of texts that are too long for their
   column, as they do in CFITSIO.
5. **Say why in comments, not what.** No dead code, no options that nothing uses, no log of past attempts.
6. **Only the gate says that a kernel is good.** The inner loops in `tiles/engines` compete for their place, and
   [`lab/`](../lab/README.md) has the judge. Do not quote a speed that it has not measured.

Write the smallest test that fails, in the file about its subject, and then the code. A new function of `_native` gets
its line in `src/torchfits/_native.pyi`, one for C its comment in `tiles/include/torchfits.h`, and an error that users
of `open_image` will meet its place on [the page about errors](../docs/image-errors.md), with a case in
`tests/native/test_guides.py`.

## How a file is changed

A value can be wrong, a disk can be full, and a program can be stopped at any moment. So a new file gets its name when
it is complete, and a change inside of a file has an order ([`edit.rs`](fits/src/writing/edit.rs)):

1. Look for everything that can be wrong with the new values, and with the file.
2. Take room on the disk for the whole new file.
3. Write what comes behind the old bytes, and hear whether there was room for it. Then write what takes the place of
   others, and last the header, which says what all of it means.

So the file has its old bytes and its old length after an error. The exception is a disk that breaks after the first old
byte has changed. Then the error says that the file is damaged, and where.

A program that is stopped does no harm while it adds rows behind the last ones of a file. Where old bytes have to move,
such as those of the rows behind a new one, it leaves a damaged file. `atomic=True` makes the change in a copy, which
then takes the place of the file. It is also the way for file systems that never write to the same place twice, such as
Btrfs and ZFS, where a full disk can refuse new bytes in the place of old ones.

**HDUs that come behind others** need a file that ends where its last HDU does. In one that is cut off, the first new
header would become the missing pixels, and behind anything else nobody would find it. `Edit::behind` refuses both.
`splice::assemble` does not look, because its pieces can be any bytes.

## More

- [How requests read](docs/how-requests-read.md): what an open image keeps, and how it treats a disk and a network
- [The contract](docs/contract.md) of the kernels, and where torchfits differs from CFITSIO
- [The cell index, and its file](docs/index-format.md)
- [Cutouts from HCOMPRESS_1 tiles](docs/hcompress.md)
- [The engines](tiles/engines/README.md), and what the gate says about them
- `cargo doc --no-deps --workspace --open` shows all functions. The first page of each crate says where to begin.
