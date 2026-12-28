# The same cells on a GPU

A CPU core decodes about a gigapixel per second and then copies float32 pixels over the bus. A GPU could take the
compressed bytes and decode them itself. But then decoding and training share its compute. Does it pay?

**It does, for whoever reads more pixels than the cores deliver.** On 25 December 2026 a slice of an H100 decoded 78 to
95 Gpix/s, and every pixel was right. With four cores beside it, 64 x 64 cutouts arrived in its memory at 3.5 Gpix/s
and not at 0.65. A large network that trained at the same time lost 0.02 s for each gigapixel. The kernels ran as they
were: before that day they had only seen a CPU, on which they were tested from their source and from the PTX that the
compiler makes of it.

| File | What it does |
| --- | --- |
| `kernels.cu` | Both operations of `rust/tiles/include/kernels.h` in CUDA C++, and a small network that trains on their output |
| `tables.h` | The two tables that the host writes for the GPU: cells to decode, and runs of pixels to convert |
| `cells.c` | The host's side: the planner, and the CPU route that the GPU has to beat |
| `cells.py`, `cuda.py` | The routes in Python, and the NVIDIA driver through `ctypes` |
| `run.py` | The experiment |
| `pack.py`, `toolchain.py` | Compile everything, and put it into one folder with test data |
| `emulate.cpp` | A stand-in for the driver that runs the same kernels on the CPU, with a memory checker if you like |
| `translate.py` | Turns the compiled kernels, as PTX, into C++. So the stand-in can run them too |

```
pytest tests/native/test_gpu.py                               # everything but the speed, without a GPU
pip install nvidia-cuda-nvrtc-cu12==12.1.105           # the compiler, in this Python or in gpu/.venv
python gpu/pack.py                                     # makes gpu/build/torchfits-gpu, 37 MB
python run.py                                          # in that folder, on the machine with the GPU
```

The other machine needs Python 3.10, NumPy and the driver. The package holds machine code for Hopper (`sm_90`), and PTX
that the driver compiles for any GPU since Volta.

## Four routes

| Route | The CPU | What crosses the bus | The GPU |
| --- | --- | --- | --- |
| `cpu` | plans, decodes, converts | float32 pixels | |
| `gather` | plans, collects the bytes of the cells | these bytes and the tables | decodes, converts |
| `mapped` | plans | the tables, and bytes that the GPU reads from host memory by itself | decodes, converts |
| `resident` | plans | the tables. The compressed image is in GPU memory | decodes, converts |

## What came out

The slice was larger than the one we had expected: a `3g.47gb` of an H100 NVL with 60 multiprocessors, not 16, and with
half of the memory's rate, not an eighth. Beside it were four cores of a Xeon Gold 6342. `run.py` prints this table with
its medians. Cells have 128 pixels and cutouts 64 x 64 where nothing else is said.

| What | Expected | Measured |
| --- | --- | --- |
| clock, GHz | 1.7 (1.2 to 2.0) | 1.77 |
| memory of the slice, GB/s | 400 (300 to 480) | 1,490 |
| copies from pinned memory, GB/s | 25 (10 to 55) | 28 |
| decoding ps1, Gpix/s | 35 (15 to 80) | 78 |
| decoding cfht, Gpix/s | 60 (25 to 110) | 95 |
| decoding des, Gpix/s | 50 (20 to 100) | 89 |
| decoding ls10, Gpix/s | 50 (20 to 100) | 79 |
| decoding ls10, cells of 64 pixels, Gpix/s | 45 (18 to 90) | 91 |
| decoding ls10, cells side by side, Gpix/s | 55 (20 to 110) | 149 |
| decoding ls10, writing no pixels, Gpix/s | 80 (30 to 140) | 225 |
| GPU seconds per Gpix, alone: cpu | 0.16 (0.07 to 0.4) | 0.15 |
| GPU seconds per Gpix, alone: gather | 0.3 (0.15 to 0.8) | 0.26 |
| GPU seconds per Gpix, alone: mapped | 0.3 (0.15 to 1) | 0.40 |
| GPU seconds per Gpix, alone: resident | 0.16 (0.08 to 0.35) | 0.12 |
| GPU seconds per Gpix, taken from training: cpu | 0.01 (0 to 0.05) | 0.001 |
| GPU seconds per Gpix, taken from training: gather | 0.09 (0.04 to 0.2) | 0.007 |
| GPU seconds per Gpix, taken from training: mapped | 0.2 (0.05 to 0.6) | 0.29 |
| GPU seconds per Gpix, taken from training: resident | 0.08 (0.04 to 0.2) | 0.024 |
| core seconds per Gpix: cpu | 4.5 (3 to 8) | 6.0 |
| core seconds per Gpix: gather | 2 (0.8 to 4) | 1.8 |
| core seconds per Gpix: mapped | 1 (0.5 to 2) | 1.2 |
| core seconds per Gpix: resident | 1 (0.5 to 2) | 1.0 |
| the small network eats, Gpix/s | 0.7 (0.2 to 2) | 0.20 |
| the large network eats, Gpix/s | 0.02 (0.01 to 0.04) | 0.039 |

**It is right.** All pixels of four images were the same as on the CPU, with cells of 64, 128 and 256 pixels, on all
four routes. All 6,006 damaged streams were noticed.

**Writing is the limit.** Each multiprocessor decoded 1.3 to 1.6 Gpix/s, half of the 3.1 that we had predicted. But with
the 32 cells of a warp side by side it was twice as much, and three times as much when nothing was written. The rate of
the memory is not the reason, because decoding takes only a quarter of it. So the conversion should read its pixels in
the order of the warps, and the decoder should write them in this order.

**Small cells are quicker, not slower.** With cells of 64 pixels the four images decoded at 91 to 110 Gpix/s, 14 to 26%
faster than with 128, and a 64 x 64 cutout needs a third fewer pixels.

**Four cores deliver five times as much.** Gigapixels per second in the GPU's memory, medians of the four images:

| Cutouts | `cpu` | `gather` | `mapped` | `resident` |
| --- | --- | --- | --- | --- |
| 64 x 64 | 0.65 | 2.1 | 1.5 | 3.5 |
| 160 x 160 | 1.1 | 3.4 | 3.2 | 4.6 |

**Training loses less than that is worth.** We had guessed that a slice of 16 multiprocessors costs as much as 20 cores,
so this one costs 75. `gather` saves 4.2 core seconds for each gigapixel and `resident` saves 5, which are worth 0.06
and 0.07 s of the slice. The large network lost 0.007 and 0.024 s. The small network lost 0.19 and 0.10 s, but it eats
no more than 0.2 Gpix/s, which 1.2 cores deliver on the CPU route. Neither network fills the slice: they reached 4.2 and
0.5 of its 13 TFLOP/s, so a part of the decoding found room beside them. The kernels alone take 0.05 s for a gigapixel,
and a network that leaves no room would lose about that.

**`mapped` is out.** Threads that wait for the bus hold their places: the decoder ran for 0.2 to 0.45 ms with each batch
and not for 0.04, and the large network lost more than ten times as much as to the other routes.

So by the rules below the GPU route deserves an interface, with `gather` for images in the memory of the host and
`resident` for those that fit into the GPU's. It has none yet. The hand-off of the pixels to PyTorch is not tested
either: the PyTorch on that machine had no CUDA.

## What we had expected, and why

This was written before the measurement, and stands as it was. The slice is a `1g.12gb` of an H100: 16 of its
multiprocessors and an eighth of its memory. We take 1.7 GHz and 420 GB/s.

**Decoding needs about 22 instructions per pixel.** One thread decodes one cell. The machine code of the main loop has
79 instructions for four pixels, and block headers and the start of a cell add two per pixel. A multiprocessor issues
128 per clock, which makes 160 Gpix/s for the slice. The 32 threads of a warp stay together: counted on real cells, the
slowest has 1 to 4% more to do than the average.

**Waiting costs as much as computing.** The 32 threads of a warp read 32 places, so nearly every load waits for at least
one of them to come from the L2 cache or from memory. With 48 warps per multiprocessor this alone would allow about as
much as the instructions do. Two equal limits leave a good half of either, so 80 Gpix/s when no pixels are written.

**Memory comes next.** A pixel is 4 bytes out and 0.5 to 1.7 bytes in, which 420 GB/s carry 75 to 90 billion times per
second. Together with the other two limits we expect 50 Gpix/s, and less for PS1, which has twice the bits. Conversion
needs few float64 operations, but 8 bytes of traffic per pixel, so 50 Gpix/s too.

**A cutout needs more pixels than it has.** Where tiles are rows, cells of 128 pixels decode 3 pixels for each pixel of
a 64 x 64 cutout, and cells of 64 decode 2. So a gigapixel of cutouts takes 0.06 s for decoding, 0.02 s for conversion
and 0.02 s for launches, and alone 0.06 s more for copying the tables. A network that keeps the GPU busy should become
slower by about 0.08 s per gigapixel. With `mapped` it is more, because threads that wait for the bus hold a place.

**Small cutouts do not save the bus.** Whole tiles are 2 to 7 times smaller than float32 pixels. But a 64 x 64 cutout
takes 13 to 27 kB as cells of 128 pixels with their tables, and 16 kB as float32. At 160 x 160 it is 47 to 103 kB
against 102 kB.

**The cores save a factor of 2 to 5, not 10.** Planning and collecting remain, and at random positions they are cache
misses. On a busy Xeon with AVX-512, by hand and not by the gate, a gigapixel of 64 x 64 cutouts took 3.6 to 7.3 core
seconds on the CPU route, 0.8 to 3.6 with `gather` and 0.6 to 1.4 with `resident`.

## The answer that this predicted

Decoding on the GPU is nearly free, and mostly not needed. It trades about 3 core seconds for 0.08 seconds of the slice.
But a network of ordinary size eats 0.02 Gpix/s on this slice, and a tenth of a core feeds it by the CPU route. The GPU
route pays for whoever spends less than a few thousand operations on a pixel: linear models, statistics and detection
over whole surveys. They eat more than four cores deliver.

How to read the measurement:

- We guess that a slice costs as much as 20 cores, so 3 core seconds are worth 0.15 seconds of it. If training loses
  less, the GPU route deserves an interface, for the case above. If it loses more, only a machine that is short of cores
  wants it.
- If decoding is much faster when it writes no pixels, one kernel should write float32 at once. The model gives such a
  kernel 0.03 s per gigapixel, but no gain where instructions are the limit.
- If it is much faster with cells side by side, the limit is that a warp writes to 32 places at once. Then the
  conversion should read its pixels in that order.

**The bet:** each thread writes its pixels in a row, four at a time, and a cell has 64 pixels. Such cells cost 10% in
the pure rate and save a third of the pixels, on every route. In memory their states have 8 bytes each, which is 7 to
23% of the bytes of the file. A saved index packs them into a third of that, so it stays below the tenth that the
contract allows. The experiment uses cells of 128 pixels, and those of 64 for one image.

## What did not help

- Asking for the index of the next cutouts in advance: less than 3%.
- Planning several cutouts before decoding any of them: less than 5%.
- Asking for the compressed bytes after planning a cutout, and not during it: 6 to 20% slower.
