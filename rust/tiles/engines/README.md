# The engines, and what the gate says about them

These are verdicts of 25 December 2026, for the machine of the examples in [limits.md](../../../lab/docs/limits.md), a
Xeon with AVX-512. Gains are medians with their 95% range, against the best engine before. This code was in the
repository of bolide then, and the ledger of that time is still there, in the branch `ledger`. Its last line had the hash
`c1530dcfb6896bb9b0aea1aa3cc058cb6e132479c503ca71d38bf101a7b69164`.

## `rice_cells`: cells of RICE_1 to integers

| Engine | Language | Verdict |
| --- | --- | --- |
| `reference` | C | accepted. It follows the standard bit by bit, and is there to be read |
| `scalar-c` | C | accepted, 6.47 times as fast as `reference` (6.41 to 6.54) |
| `scalar-rust` | Rust | accepted, not promoted: 1.05 times as fast as `scalar-c` (1.03 to 1.07), in safe Rust |
| `lockstep-avx2` | C | accepted, 2.00 times as fast as `scalar-c` (1.97 to 2.02) |
| `lockstep-avx512` | C | accepted, 1.18 times as fast as `lockstep-avx2` (1.16 to 1.24) |
| `neon` | C | none yet. It needs a 64-bit ARM processor, and gives the right pixels in an emulator |

## `hcompress_boxes`: rectangles of HCOMPRESS_1 tiles to integers

| Engine | Language | Verdict |
| --- | --- | --- |
| `reference` | C | accepted. It does what CFITSIO does, and is there to be read |
| `planes/portable.toml` | C | accepted, 15.0 times as fast as `reference` (14.8 to 15.0) |
| `planes/avx2.toml` | C | accepted, 1.56 times as fast as the portable version (1.55 to 1.57) |
| `planes/engine.toml` | C | accepted, 1.13 times as fast as the version for AVX2 (1.12 to 1.15) |

## `to_float32`: integers to physical values

| Engine | Language | Verdict |
| --- | --- | --- |
| `reference` | C | accepted. It is the formula of the contract |
| `avx2` | C | accepted, 2.54 times as fast as `reference` (2.51 to 2.59) |
| `avx512` | C | accepted, 1.31 times as fast as `avx2` (1.30 to 1.33) |
| `zig` | Zig | accepted, not promoted: 1.06 times as fast as `avx512` (0.98 to 1.11), and the lower end has to be above 1.05 |
| `neon` | C | none yet, as above |

## `image_cutouts`: whole readers

They are timed for whole visits to a file, `open` included, for 10 and for 1,000 cutouts.

| Engine | Verdict |
| --- | --- |
| `cfitsio` | rejected. Its pixels are the answers, but some damaged files crash it |
| `torchfits` 1.4.1 | rejected: minus zero and the smallest numbers become 0 where floats are stored without loss |
| `astropy` 8.0.3 | rejected: it scales 16-bit integers in float32, so last digits differ |
| `rustfits` 0.2.0 | rejected: last digits differ where an image has a scale besides those of its tiles |
| `open-image` | accepted. No other reader was, so its races are below. The ledger calls it `bolide` |
| `torchfits-2`, torchfits 2.0 | accepted, 0.85 times as fast as `open-image`, which has a saved index |

Races are outside of the ledger. This command fills the first field of the table:

    python -m gate judge rust/tiles/engines/image_cutouts/open-image --against rust/tiles/engines/image_cutouts/cfitsio

| Engine | Against `cfitsio` | Against `torchfits` 1.4.1 |
| --- | --- | --- |
| `open-image` | 20.8 times as fast (19.7 to 21.2) | 6.0 times as fast (5.2 to 6.4) |
| `torchfits-2` | 15.3 times as fast (14.6 to 16.0) | not measured |

What stands here about torchfits 2.0 was measured hours earlier, with a ledger of its own. `torchfits` and
`torchfits-2` need different environments, because each has its own version of torchfits.

## Bugs that were planted

Six of these mistakes happened while the first prototype was written. The gate has to catch them all.

| Engine | Verdict |
| --- | --- |
| `assumes-two-byte-pixels` | rejected: wrong pixels |
| `writes-past-the-end` | rejected: it touched a closed page behind `out` |
| `fused-arithmetic` | rejected: 5.0e-13 instead of 0 |
| `blank-as-number` | rejected: a number instead of NaN |
| `forgets-the-neighbours` | rejected: wrong pixels at the edges of smoothed boxes |
| `decodes-at-open` | rejected: it takes more memory than the file and 64 MB |
| `remembers-positions` | accepted, not promoted. Its pixels are right, and it wins nothing, because no place is asked for twice |
