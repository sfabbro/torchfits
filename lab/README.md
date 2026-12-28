# The lab: how the fastest kernels are found

The inner loops of torchfits are *engines*, small programs in any language. An engine only gets into torchfits when the
*gate* accepts it: a program that compares every bit of its answers on thousands of real, synthetic and damaged images,
and then races it against the best one so far. This folder has the gate and all that goes with it. No user needs it, and
it is not in the wheels.

| Folder | Content |
| --- | --- |
| `gate/` | the gate, the problems that it poses, the real files behind them, and the limits of the machine |
| `docs/` | [how the gate judges](docs/gate.md), [its files and problems](docs/corpus.md), [the limits](docs/limits.md), and [its interfaces](docs/interfaces.md) |
| `tests/` | tests of the gate, and those that need its problems |
| `planted/` | engines with a known bug, which the gate must reject |
| `gpu/` | the cells of RICE_1 on a GPU |
| `benchmarks/times.py` | times torchfits and other readers in many situations, for the tables in the documents |
| `benchmarks/versions.py` | compares two versions of torchfits: images, cutouts, small files, tables, and writing |
| `ledger/` | the verdicts, once you have some. git ignores it |

The engines are in [`rust/tiles/engines`](../rust/tiles/engines/README.md), next to the code that chooses among them,
and that page sums up what the gate says about them. [The contract](../rust/docs/contract.md) says what each operation
must do. How torchfits compares with other libraries in all that users call is measured elsewhere, in
[torchfits-harness](https://github.com/astroai/torchfits-harness).

## What it needs

Linux, GCC, bubblewrap, and an environment with torchfits, NumPy, Astropy and fitsio, in which fitsio brings CFITSIO,
whose answers are the right ones. All commands run in this folder:

    python -m gate corpus fetch       # 470 MB of images, into $TORCHFITS_DATA or ~/.cache/torchfits/survey
    python -m gate machine            # once, in some seconds. Without it, a verdict does not say how far the limit is
    python -m gate judge --help

The gate judges the module that is installed, so compile it as for a release, and not with the settings for quick
builds.

**Timing needs a quiet machine.** Wrap every timed run in `flock /tmp/bolide-timing.lock`, so that two of them never
overlap, and keep other work light meanwhile. All of our libraries use this one lock.

## Write a faster engine

1. **Choose an operation.** `rice_cells` and `hcompress_boxes` decode, and `to_float32` converts what was decoded. They
   are kernels, each of them one C function. `image_cutouts` is a whole reader. `python -m gate scoreboard` shows where
   the most time is left, once your ledger has verdicts.
2. **Copy the engine that comes closest**, for example `rust/tiles/engines/to_float32/avx512`, and give the copy a
   `name` of its own in `engine.toml`.
3. **Make it fast.** A small program of your own that calls your library and the old one in turns answers in seconds.
   Try rows of 64 to 160 pixels as well as long ones, with data that fit into the cache, or you measure the memory.
4. **Race it** against the best engine as often as you like. This takes half a minute, and nothing is kept:

       python -m gate judge ../rust/tiles/engines/to_float32/mine --against ../rust/tiles/engines/to_float32/avx512

5. **Ask for the verdict** when it wins there. The ledger of a fresh copy is empty, and the first engine in it is always
   promoted. So let the gate judge the best old engine first, and then yours:

       python -m gate judge ../rust/tiles/engines/to_float32/avx512
       python -m gate judge ../rust/tiles/engines/to_float32/mine

An engine that is accepted but not promoted stays only if it teaches something, and its `about` says what. One that is
promoted gets into the library through the lists in `rust/tiles/build.rs` and `rust/tiles/src/kernels.rs`, if the
machines that build the library have its compiler.

**Any language will do** that can export a C function. C, Rust and Zig are there already. A compiler has to be on your
`PATH`. The gate finds it there, also in a home folder, and shows its folder to the build, which sees nothing else of
your files. For the `checked` build, C, C++ and Rust have `-fsanitize=address`. Zig has not, but it can write C, for
which GCC has it. `rust/tiles/engines/to_float32/zig` shows how.

## Rules

1. **Only the gate says that an engine is good.** Do not quote a speed of one that the gate did not measure.
2. **Never touch the gate, the probes or the ledger in the same change as an engine.** After a change to the gate or the
   probes, run `python -m gate ledger replay`, which judges every engine again and lists the verdicts that differ.
3. **A failure is a result.** When an idea does not help, record it with its number, and remove the code.

`pytest lab/tests` runs the tests from the folder of the repository. Those of the gate take some minutes, and need
bubblewrap.
