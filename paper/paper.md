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

Survey images and catalogues still arrive as Flexible Image Transport
System (FITS) files [@wells1981; @pence2010]. The code that learns from
them works in another currency: PyTorch tensors [@paszke2019] for
pixels, Apache Arrow tables [@arrow] for rows. Neither reads FITS, so
each project usually builds its own bridge. `torchfits` is that bridge,
written once. It reads and writes FITS as tensors and Arrow tables,
without an intermediate NumPy step. This paper describes version 1.4.1.

One call can return a cutout while the rest of the file stays unread, a
table filtered by a `where=` expression, or a tensor already scaled and
placed on CPU, CUDA, or Apple MPS. Remote files are not downloaded
whole: HTTP and object-store reads fetch only the needed byte ranges.
The package also supplies PyTorch datasets and data loaders,
astronomy-oriented transforms, a streaming writer for mosaics and cubes
too large to hold in memory, and a command-line tool. Prebuilt Linux and
macOS wheels bundle a patched copy of CFITSIO [@pence1999].

# Statement of need

Deep learning is now routine for analysing imaging surveys
[@huertas2023]; training sets are assembled from millions of FITS
cutouts and catalogue rows. The familiar route opens each file with
`astropy.io.fits` [@astropy2013; @astropy2018; @astropy2022] or `fitsio`
[@fitsio], lands in a NumPy array [@harris2020], converts the array to
a tensor, then selects rows and columns in Python. That route works.
It was built around NumPy, though, and the friction shows up where a
training job can least afford it.

Pixels get copied at least once more than they need to be. Python
overhead is paid file by file inside data-loader workers. A whole file
is read to obtain a small cutout, and remote data wait for separate
download tooling. Each project also re-derives
the rules that turn stored integers into physical values — `BSCALE` and
`BZERO` scaling, `BLANK` and `TNULL` nulls, the unsigned-integer
offsets. Get one of those wrong and nothing raises. The training data
simply change.

An idle accelerator is the expensive end of that chain. A graphics
processing unit (GPU) billed by the hour, or drawn from a shared
facility, earns nothing while it waits for host-side decoding. Reading
only needed bytes, decoding natively, and applying dtype and scaling
once in tested code all bear on that wait. PyTorch is the
primary tensor target because most survey deep-learning pipelines
already use it; DLPack leaves the way open to runtimes such as JAX,
while CuPy remains a NumPy-API GPU array library rather than a training
framework. `torchfits` is for astronomers and engineers training models
on survey data, and for pipeline developers who want CFITSIO's
data-type rules behind objects their code already handles.

# State of the field

In Python, `astropy.io.fits` is the reference implementation, with
complete header and table semantics. It
returns NumPy arrays, and much of its header and table work runs in
Python. `fitsio` is a thin, fast wrapper over CFITSIO that also returns
NumPy arrays. Underneath both sits CFITSIO, with tools such as
`fpack`, `funpack`, and `fitsverify`, still the reference C
implementation. These tools are mature. `torchfits` treats them as the
standard to match, not as obstacles to route around.

What they do not provide is the combination this package was built for.
`torchfits` returns PyTorch tensors directly, through DLPack [@dlpack],
and Arrow tables from the same source. It reads remote files in parts —
byte ranges over HTTP, and from S3, Google Cloud Storage, and Azure
stores. Its `where=` filter runs natively, so a row that fails the
predicate is never decoded. Datasets, loaders, and astronomy-oriented
transforms sit on the reading path. A streaming
writer lays down mosaics and cubes that exceed memory. The wheels carry
the patched CFITSIO described below, and header and Arrow paths never
import PyTorch.

Extending one of the existing tools would not have reached the native
layer where these choices are made: who owns a decoded buffer and how
it crosses into PyTorch or Arrow, which threads decode compressed
tiles, which bytes leave a remote server. Those decisions sit below
the NumPy-centred interfaces of `astropy` and `fitsio`, so `torchfits`
is a separate package on the same foundation. It does not re-implement
FITS. CFITSIO remains the semantic reference, every fast path must
match it or fall back to it, and conversion to `astropy` objects is
offered on request.

# Software design

A Python call enters a nanobind [@nanobind] extension layered over a
vendored copy of CFITSIO. The extension targets the CPython stable
application binary interface and links no PyTorch library, so one wheel
serves many PyTorch versions. Memory management favours ownership and
reuse over defensive copies. Decoded buffers reach PyTorch as DLPack
capsules; Arrow columns are zero-copy views of the same buffers; a call
that only needs a header or an Arrow table never imports PyTorch.

The fast paths stay narrow. If an uncompressed image needs no more
than a byte swap and an integer offset, `pread` or a memory map fills
the output buffer directly; anything more involved goes through
CFITSIO. Tile-compressed images [@pence2009] are decoded in bands of
whole tiles, several threads at once, each band through its own
CFITSIO handle on the same file, still matching a serial read. Table
columns are decoded natively, and a
`where=` predicate runs as a native scan, so rejected rows are never
decoded.

Remote reads are cached by byte range, pinned to the object's version:
rewrite the file on the server and stale ranges cannot mix into a
later read. On batch systems the cache prefers node-local storage when
detected — `SLURM_TMPDIR`, a job's `TMPDIR`, or CANFAR `/scratch`
[@fabbro2024canfar] — ahead of shared storage, and entries can be
pinned against eviction under a least-recently-used disk budget.
`stage`, `FitsImageDataset`, and `make_loader` can fetch a working set
once per node under a file lock, and lay out a decoded cache beside the
raw download: an uncompressed FITS copy, or native-endian, page-aligned
blocks that later epochs map without decoding again. Transforms cover
display stretches such as arcsinh [@lupton2004] and storage transforms
that apply or invert scaling cards.

Two bodies of work hold this up. The vendored CFITSIO 4.7.0 carries 43
patches, each with a reproducer in `extern/patches/`, for defects found
while building `torchfits`: heap overflows, hangs on truncated tiles,
silent data loss when a flush failed, HTTP requests sent to the wrong
host, reentrancy races. Drafted as upstream reports, they record
adversarial testing, not an argument against the library being patched.
Roughly 6,700 tests in this
repository, a fixed-seed fuzz lane among them, hold the fast paths to
CFITSIO's answers. `torchfits-harness` [@harness] adds roughly 3,000
more: wide correctness tests, parity against `astropy`, `fitsio`, and
CFITSIO, benchmarks, and release scorecards, run across GitHub runners,
macOS, and CANFAR. The harness has been the main development driver. Its parity and
performance results are what pushed mosaic FITS support, and the
streaming image writer with it.

The 1.4.x series decodes on the host, then copies to CUDA or MPS, so
its scorecards measure host-side input and output; the harness keeps
separate cases for disk-to-GPU placement. Version 2.0 is planned to be
more hardware-native: reads from storage straight into GPU memory with
no host copy, and tile decoding on the GPU. None of that has shipped,
and the 1.x interface will be retained. `torchfits` covers the FITS 4.0
data structures and input/output conventions that survey images and
catalogues need. Evaluating world coordinates, units, and frames is left
to companion tools such as `astropy` and `torchsky` [@torchsky]: header
cards are preserved, not interpreted. CFITSIO's row-filter and binspec
expressions are not supported; `where=` is the filter. Windows requires
WSL2. And `torchfits` is not a full `astropy` replacement.

# Research impact statement

Version 1.4.0 was scored on five hosts: GitHub Linux x86_64 and
aarch64 runners, an Apple M2 laptop, and two CANFAR sessions. The
bug-fix-only 1.4.1 inherits those scorecards [@harness]. The figures
are CPU and host decode timings; disk-to-GPU placement, with the device
copy 1.x still requires, is timed separately in the harness.

Against `fitsio`, `torchfits` is faster in 23 to 25 of 25 cases, tied
in the rest, with a geometric-mean time ratio of 0.25 to 0.29. Against
`astropy` it is faster in 25 or 26 of 26 cases, ratio 0.11 to 0.13.
Against CFITSIO called from C it is faster in 21 to 24 of 25, and
slower in none. The only losses are command-line invocations against
the C tools, where Python start-up dominates.

Use so far is concentrated in the AstroAI stack. `torchsky`
[@torchsky], for differentiable sky, geometry, and mapmaking work,
takes `torchfits` tensors directly. `weightmask` and related survey
and machine-learning tools in the same organisation use it for
weighted images and catalogues, and `torchfits-harness` builds its
parity tests, benchmarks, and scorecards on it across GitHub runners,
macOS, and CANFAR. The canonical repository is `astroai/torchfits`;
the 1.4.1 release line is prepared on the author's maintainer fork,
`sfabbro/torchfits`, and published from there to the organisation
repository. Published use outside that circle is still emerging. What
has changed is narrower and more checkable: projects that
each maintained a private FITS-to-tensor conversion now have one
maintained path to use, with scorecards another machine can reproduce.

# AI usage disclosure

The core library and its early design were begun without generative
AI. The direction that later produced mosaic FITS support and the
streaming writer also came earlier, from the harness's parity and
performance programme, before AI-assisted coding became routine here.

Heavier use came later, through Anthropic's Claude models in Claude
Code, Cursor, Google Jules, and Codebuff. Of 2,424 commits at the
time of writing, 1,461, or
60%, were made by an AI agent or carry an AI co-author trailer. The
assistants wrote code, tests, and documentation, and carried out
audits; Claude Code also produced a first draft of this paper, drawn
from the repository's code, documentation, and benchmark records. The
author reviewed, edited, and validated the AI-assisted contributions,
and the design decisions are the author's.

# Acknowledgements

Testing and benchmarking used the Canadian Advanced Network for
Astronomical Research (CANFAR) science platform [@fabbro2024canfar].
The author thanks the CFITSIO, Astropy, and fitsio projects, whose
implementations provided the semantic reference and parity targets.

# References
