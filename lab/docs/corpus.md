# The real files and the probes

The gate accepts an engine that solves its problems, the probes. What the probes do not cover, nobody notices. This page
says where they come from, what they leave out, and how to add a file.

## Files

[`corpus.toml`](../gate/corpus.toml) lists public files with their address, size, SHA-256 and one line on what a
careless reader gets wrong there. None of them needs a login.

```
python -m gate corpus list              what there is, and what is on this machine
python -m gate corpus fetch             all of it, about 470 MB
python -m gate corpus fetch PS1 HMI     only these
python -m gate corpus check             compare every file with its SHA-256
```

The files go to `$TORCHFITS_DATA`, by default `~/.cache/torchfits/survey`. An interrupted download goes on where it
stopped, and a file gets its final name only when its SHA-256 is right. Only one download runs at a time, so an archive
never sees more than one connection from a machine.

## Probes

[`probes.py`](../gate/probes.py) makes the problems. Each generator goes through a list of cases, and a draw of
`probes.ENOUGH[name]` batches contains every case. Places, sizes and values are drawn anew each time.

| Generator | Problems from | Answers from |
|---|---|---|
| `rice_cells` | real tiles, tiles that CFITSIO wrote, streams from the encoder in `probes.py` | CFITSIO, or the pixels that were encoded |
| `to_float32` | scales of real tiles, scales at the limits of a float | the formula of the contract in float64, which the tests compare with CFITSIO |
| `image_cutouts` | real files, files that CFITSIO wrote, the same files in layouts that CFITSIO reads but never writes, images without compression | CFITSIO |
| `damaged_cells`, `damaged_files` | valid problems with one kind of damage each | none: an engine must only survive |

Images without compression come in every `BITPIX`, in the primary HDU and in an extension, with `BSCALE` and `BZERO`,
with `BLANK`, as unsigned integers, and with floats that a careless reader changes: NaN with unusual bits, infinite and
subnormal numbers, and minus zero. HCOMPRESS tiles come lossless and with `SCALE`, with and without `SMOOTH`.

CFITSIO is the reference, so the engine `cfitsio`, which calls it, is right by definition. No answer comes from any
other engine.

The encoder is needed because CFITSIO chooses a number of low bits that suits the pixels. Rare codes hardly ever occur
in its streams, and the longest runs of zero bits never do. `lab/tests/test_probes.py` checks the encoder against
CFITSIO, and it checks that typical mistakes in decoding and scaling are caught.

`python lab/tests/test_probes.py [seed]` prints what a draw covers and which part of the contract it misses. The test
suite fails when anything is missing.

The image of ZTF is in the corpus for `tests/native/test_core.py` and `lab/benchmarks/times.py` only. One tile holds all
of its 9.5 million pixels. Readers that decode whole tiles are not wrong, but they would need minutes for each problem.

## Not covered

- Rice streams longer than 256 MB, where a bit position needs all of its 32 bits. Only `damaged_cells` has such
  positions.
- Unsigned integer images with missing pixels, and HCOMPRESS images of floats with missing pixels.
- What CFITSIO or fitsio cannot read: 64-bit integers in compressed images, unsigned 64-bit integers, tiles without
  compression as astropy writes them, and the exceptions in rule 6 of the contract. `tests/native/test_codecs.py` has
  them.
- `PLIO_1` images of unsigned 16-bit integers. The standard does not say how to store them, and astropy and CFITSIO
  disagree.
- Files without `ZVAL1`, the block size. The standard says 32, but CFITSIO refuses such a file, so there is no
  reference.
- One `ZSCALE` and `ZZERO` for all tiles, as keywords. The standard allows it, but CFITSIO only looks for columns and
  takes the integers for the bits of floats. torchfits follows the standard.
- Real files with blocks of 16, with `Q` descriptors, with a gap before the heap, or of more than 4 GB. None was found.
  Synthetic files stand in for them.

## Adding a file

A file is worth adding when it breaks a careless reader in a way that no other file does. Give it an entry in
`corpus.toml`, whose first lines explain the fields, and take the SHA-256 from the archive if it publishes one. A file
of more than 100 MB should be cut with `size` and `whole`: the first `size` bytes are enough when they contain all tiles
that the HDU needs. The probes then use it, and a test tells when `probes.ENOUGH` has to grow.
