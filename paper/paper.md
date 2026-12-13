---
title: 'torchfits: FITS input and output for PyTorch tensors and Arrow tables'
tags:
  - Python
  - C++
  - astronomy
  - FITS
  - PyTorch
  - Apache Arrow
  - machine learning
authors:
  - name: Sébastien Fabbro
    orcid: 0000-0003-2239-7988
    affiliation: 1
    corresponding: true
affiliations:
  - name: Canadian Astronomy Data Centre, NRC Herzberg Astronomy and Astrophysics Research Centre, National Research Council of Canada, Victoria, BC, Canada
    index: 1
date: 13 December 2026
bibliography: paper.bib
---

# Summary

Astronomy stores its images and catalogues in the Flexible Image Transport
System (FITS) [@wells1981; @pence2010], the common currency of survey data.
Machine learning on those data, by contrast, is usually done with tensors
in PyTorch [@paszke2019] or columnar tables in Apache Arrow [@arrow],
neither of which reads FITS. `torchfits` closes that gap: it reads and
writes FITS directly as PyTorch tensors and Arrow tables, without an
intermediate NumPy conversion step written by each user. This paper
describes `torchfits` 1.4.1.

A single call returns a cutout without loading the rest of the file, a
table filtered by a `where=` expression, or a correctly scaled tensor
already placed on a CPU, CUDA, or Apple MPS device. Files on HTTP servers
and object stores are read by byte ranges, fetching only the bytes a call
needs. The package also provides datasets and data loaders,
astronomy-oriented transforms, a streaming writer for mosaics and cubes
too large for memory, and a command-line tool. A patched copy of CFITSIO
[@pence1999] is bundled in the prebuilt Linux and macOS wheels.

# Statement of need

Deep learning is now standard for analysing imaging surveys
[@huertas2023], and training sets are built from millions of FITS
cutouts and catalogue rows. The usual route reads each file with
`astropy.io.fits` [@astropy2013; @astropy2018; @astropy2022] or `fitsio`
[@fitsio] into a NumPy array [@harris2020], converts that array to a
tensor, and selects rows and columns in Python. That route works, but it
was designed around NumPy, and its costs land where machine-learning
workloads are most sensitive. Every pixel is copied at least once more
than necessary; Python overhead is paid per file inside data-loader
workers; whole files are read when a cutout or a few rows would do; and
remote data need separate download tooling. Each project also
re-implements the FITS conventions that turn stored integers into
physical values — `BSCALE`/`BZERO` scaling, `BLANK` and `TNULL` nulls,
and the unsigned-integer offsets — and getting one wrong silently
changes the training data rather than raising an error.

These costs matter beyond convenience. Training is typically limited by
how fast accelerators can be fed: a graphics processing unit (GPU) that
waits on host-side decoding is expensive hardware sitting idle, whether
billed by the hour or allocated from a shared facility. A native tensor
and Arrow path attacks that cost directly: selective reads avoid moving
bytes that will be discarded, native decoding avoids per-file Python
overhead, correct dtype and scaling are applied once in tested code, and
remote byte-range reads let a job start from a cutout instead of a
whole-file download. PyTorch is the primary tensor target because most survey deep-learning
pipelines already use it; DLPack keeps the door open to runtimes such as
JAX, while CuPy remains a NumPy-API GPU array library rather than a
training stack. `torchfits` is aimed at astronomers and engineers who
train models on survey data, and at pipeline developers who want
CFITSIO's data-type rules behind an interface returning the objects their
code already uses.

# State of the field

`astropy.io.fits` is the reference FITS implementation in Python, with
complete header and table semantics; it returns NumPy arrays, and much of
its header and table handling runs in Python. `fitsio` is a thin, fast
Python wrapper around CFITSIO that likewise returns NumPy arrays, and
CFITSIO itself, with tools such as `fpack`, `funpack`, and `fitsverify`,
is the reference C implementation. These NumPy-centred tools are mature
and capable, and `torchfits` treats them as the standard to match. What
none of them offers, alone or combined, is the set of capabilities
`torchfits` was built around: direct PyTorch
tensors via DLPack [@dlpack] and Apache Arrow tables from FITS; PyTorch
datasets, loaders, and astronomy-oriented transforms; partial byte-range
reads of remote FITS files over HTTP and from S3, Google Cloud Storage,
and Azure stores; native `where=` table filtering that never decodes rows
that fail the predicate; a streaming image writer for out-of-core mosaics
and cubes; and bundled, patched CFITSIO in the wheels, with header and
Arrow paths that never import PyTorch.

We built a new package rather than extend one of these tools because
those features need control of the native layer: who owns a decoded
buffer and how it crosses into PyTorch or Arrow, which threads decode
compressed tiles, and which bytes are fetched from a remote file. Those
choices sit below the NumPy-centred interfaces of `astropy` and `fitsio`.
`torchfits` does not re-implement FITS: CFITSIO stays the semantic
reference, every fast path must match it or fall back to it, and the
package interoperates with the existing tools, converting to `astropy`
objects on request.

# Software design

The Python interface dispatches to a nanobind [@nanobind] extension over
a vendored copy of CFITSIO. The extension targets the CPython stable
application binary interface and links no PyTorch library, so one wheel
serves many PyTorch versions. Memory management favours ownership and
reuse over defensive copies: decoded buffers reach PyTorch as DLPack
capsules; Arrow columns are zero-copy views of those buffers; and
header or Arrow-only calls never import PyTorch. An uncompressed image
needing at most a byte swap and an integer offset is read with `pread`
or a memory map straight into the output buffer; everything else goes
through CFITSIO. Tile-compressed images [@pence2009] are decoded in
bands of whole tiles by several threads, each band through its own
CFITSIO handle on the same file, so parallel work still matches a serial
CFITSIO read. Table columns are decoded natively, and `where=`
predicates run in a native scan so failing rows are never decoded.

Caching is part of that design. Remote reads keep fetched byte ranges in
a cache pinned to the object's version, so a rewrite on the server never
mixes with stale ranges. On batch systems the cache prefers node-local
storage when detected — `SLURM_TMPDIR`, a job's `TMPDIR`, or CANFAR
`/scratch` [@fabbro2024canfar] — ahead of shared storage. Entries can be
pinned against eviction under a least-recently-used disk budget.
Training helpers (`stage`, `FitsImageDataset`, `make_loader`) can fetch a
working set once per node under a file lock, optionally deriving a
decoded cache layout beside the raw download: an uncompressed FITS copy,
or native-endian page-aligned blocks that warm epochs map without
re-decoding. Transforms cover display stretches such as arcsinh
[@lupton2004] and storage transforms that apply or invert scaling cards.

Two pieces of engineering underpin the correctness claims. First, the
vendored CFITSIO 4.7.0 carries 43 patches, each with a reproducer in
`extern/patches/`, fixing defects found while building `torchfits`
(heap overflows, hangs on truncated tiles, silent data loss on failed
flushes, HTTP requests to the wrong host, reentrancy races). These are
drafted as upstream reports; they document adversarial testing of the
native layer, not a criticism of the library depended on. Second, about
6,700 tests in this repository, including a fixed-seed fuzz lane, pin
the fast paths to CFITSIO's answers, and `torchfits-harness` [@harness]
holds about 3,000 more: wide correctness tests, upstream parity against
`astropy`, `fitsio`, and CFITSIO, benchmarks, and release scorecards.
Running on GitHub runners, macOS, and CANFAR, the harness has been the
main development driver; its parity and performance results motivated
mosaic FITS support and the streaming image writer in particular.

The 1.4.x series is CFITSIO-based and decodes on the host before copying
to CUDA or MPS; release scorecards measure that host-side I/O, with
separate harness cases for disk-to-GPU placement. Version 2.0 is planned
to be more hardware-native: storage straight into GPU memory without a
host copy, and GPU tile decode. Those capabilities are planned, not
shipped; the 1.x interface will be retained. On the format side, `torchfits` covers the FITS 4.0 data structures and
I/O conventions needed for survey images and catalogues. Evaluating
world coordinates, units, and frames is left to companion tools such as
`astropy` and `torchsky` [@torchsky]: header cards are preserved, not
interpreted. CFITSIO row-filter and binspec expressions are unsupported
(`where=` is the filter); Windows needs WSL2; and `torchfits` is not a
full `astropy` replacement.

# Research impact statement

The 1.4.0 release was scored against the other libraries on five hosts:
GitHub Linux x86_64 and aarch64 runners, an Apple M2 laptop, and two
CANFAR sessions; the bug-fix-only 1.4.1 release inherits those
scorecards [@harness]. The comparisons are CPU/host decode timings; the
harness also times disk-to-GPU placement (host decode plus the device
copy 1.x still needs). On the 25 image and table cases compared with
`fitsio`, `torchfits` is faster in 23 to 25 cases, with the remainder
ties, and its geometric-mean time ratio is 0.25 to 0.29. Against
`astropy` it is faster in 25 or 26 of 26 cases, with a ratio of 0.11 to
0.13. Against CFITSIO called directly from C it is faster in 21 to 24 of
25 cases and slower in none. Its only losses are single command-line
invocations against the C tools, where Python start-up dominates. Every
second shaved from decoding, filtering, and fetching is a second a rented
or allocated GPU spends computing rather than waiting on input.

Adoption so far is concentrated in the AstroAI software stack.
`torchsky` [@torchsky], a differentiable sky, geometry, and mapmaking
stack, consumes `torchfits` tensors directly; `weightmask` and related
survey and machine-learning tooling in the same organisation use it for
weighted images and catalogues; and `torchfits-harness` depends on it
for parity testing, benchmarking, and scorecards across GitHub runners,
macOS, and CANFAR. The canonical project repository is
`astroai/torchfits`; the 1.4.1 release line is prepared on the author's
maintainer fork (`sfabbro/torchfits`) and published to that organisation
repository. Published external adoption is still emerging, stated
plainly: the near-term significance is that a maintained, benchmarked
FITS-to-tensor path now exists where each project previously wrote its
own, with scorecards that make its claims checkable on other hardware.

# AI usage disclosure

Development of the core library and its early design began without
generative AI. The harness's parity and performance programme was the
main motivation for mosaic FITS support and the streaming image writer;
that engineering direction was set before AI-assisted coding became
routine on the project. Later development used AI coding assistants
heavily: Anthropic's Claude models through Claude Code, Cursor, Google
Jules, and Codebuff. Of the 2,424 commits at writing, 1,461 (60%) were
made by an AI agent or carry an AI co-author trailer. The assistants
wrote code, tests, and documentation and carried out audits; Claude
Code also produced a first draft of this paper from the repository's
code, documentation, and benchmark records. The author reviewed, edited,
and validated the AI-assisted contributions, and made the design
decisions described here.

# Acknowledgements

Testing and benchmarking used the Canadian Advanced Network for
Astronomical Research (CANFAR) science platform [@fabbro2024canfar].
The author thanks the CFITSIO, Astropy, and fitsio projects, whose
implementations provided the semantic reference and parity targets.

# References
