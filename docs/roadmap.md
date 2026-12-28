# Roadmap

torchfits reads and writes FITS as tensors and tables. The
[changelog](changelog.md) lists what each release changed.

## 2.0

2.0 reads and writes the files with code of its own in Rust, and without CFITSIO. What
is not about FITS in it, such as files, threads and compression, is in
[bolide](https://github.com/astroai/bolide), which readers of other formats share. The
read and write calls of 1.x stay as they are; [Upgrading to 2.0](migrate-2.0.md) lists
what does not.

Files are decoded on the CPU. `device="cuda"` copies the result to the GPU, and
[`make_loader(..., device="cuda")`](api-data.md#make_loader) copies a batch while the
model works on the one before.

## Later: decoding on the GPU

The plan is to send the compressed tiles of an image to the GPU and to decode them
there. Kernels for this are in `lab/gpu`. They have been tested on a CPU only and never
run on a GPU, and torchfits does not use them.

## 1.4.x

Later 1.4 releases carry only bug fixes, each with a regression test. There is no 1.5.

## Out of scope

World coordinates, units, catalog cross-matching, source finding,
spectroscopy and continuum transforms stay in other packages. torchfits works with
them: see [stamps around sky positions](cookbook.md#cut-out-sky-positions). Pixel
expressions are PyTorch code on the tensors torchfits returns.
