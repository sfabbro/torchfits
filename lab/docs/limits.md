# What the machine can do

torchfits does not promise a speedup. It wants a share of what the machine can do, so somebody has to know that number.
`gate/machine.py` measures the machine, and `gate/limits.py` turns the profile into the time that a perfect engine would
need.

## Two kinds of limits

- **A law** cannot be beaten. An engine that is faster did not do the work.
- **An estimate** rests on the best kernel so far, or on the good moments of a disk. An engine that is faster has to be
  looked at, and then either it or the estimate is wrong.

| Limit | Kind | How it is computed |
| --- | --- | --- |
| Kernel, floor | law | the slower of: load every compressed byte, store every pixel, at first-cache speed |
| Kernel, proven | estimate | the pixels divided by the best rate in the ledger |
| Cutouts in memory | estimate | the slower of: decoding plus conversion, all traffic with the main memory |
| Cutouts from storage | estimate | the slower of: first range + all computing, all ranges + computing the last |

What a machine can overlap is overlapped: loads with stores, computing with memory, computing with reads that are still
under way. What it cannot is added: a core decodes and converts one after the other, and nothing can be decoded before
the first range has arrived. `n` reads take `n` / (the best rate for that size, with any number in flight), but never
less than one round trip.

A reader is compared with the best kernels in the ledger, at the rates that they had for the same image. There is no
estimate for tiles in GZIP_1, GZIP_2 and PLIO_1, because no kernel decodes them.

**Decode rates must be measured with the output in the cache.** The spike, the first prototype of this code, once
included a copy to main memory in this rate. Its limit came out too slow, and an engine reached 1.2 times the limit.

## The machine of the examples

A virtual machine with 4 CPUs of an Intel Xeon with AVX-512 and an ext4 disk, shared with other work:

| | First cache | Second cache | Memory, one core | Memory, all cores |
| --- | --- | --- | --- | --- |
| Read, GB/s | 453 | 193 | 16 | 40 |
| Write, GB/s | 247 | 62 | 25 | 66 |
| Latency, ns | 1.3 | 5.9 | 205, or 152 with huge pages | |

| Random reads past the page cache | 1 in flight | 16 in flight | 128 in flight |
| --- | --- | --- | --- |
| 4 KB | 31 µs, 103 MB/s | 111 µs, 522 MB/s | 502 µs, 891 MB/s |
| 64 KB | 46 µs, 1.2 GB/s | 367 µs, 2.5 GB/s | 2.7 ms, 2.9 GB/s |
| 4 MB | 1.0 ms, 4.4 GB/s | 16 ms, 4.2 GB/s | 74 ms, 4.2 GB/s |

So one request costs as much as reading 135 KB when it is alone, and 18 KB when 64 are in flight. The planner asks for
up to 128 ranges at the same time, and reads through gaps below 8 KB.

**Checked against other programs.** fio and `machine.c` read the same file in turns, three times for one second. The
middle results agree within 17% for the median latency and 13% for the rate. STREAM copies 12 to 13 GB/s on one core and
12 to 15 GB/s on four. The profile says 13 and 30, because it asks for huge pages and writes around the caches. With
small pages and ordinary stores it also finds 14 on four cores. The first cache reaches 91% (loads) and 99% (stores) of
what its ports can do at 3.9 GHz, so a law is right to within 10%.

## Worked example: one cutout of 64 x 64 pixels

Files in memory, cells of 128 pixels, one thread. Decode rates are those of the spike's lockstep kernel, 1.1 to 1.2
billion pixels per second. Its conversion code reaches 3 billion with dithering and 6.5 to 9.5 billion without, in the
cache.

| | Decoded pixels | Decoding + conversion | Memory | **Limit** | Spike, batch from C | Share |
| --- | --- | --- | --- | --- | --- | --- |
| Pan-STARRS | 12,015 | 10.4 + 0.6 µs | 1.9 µs | **11.1 µs** | 17.7 µs | 63% |
| MegaCam | 12,042 | 11.2 + 0.4 µs | 1.1 µs | **11.6 µs** | 13.1 µs | 89% |
| Legacy Survey | 10,818 | 9.0 + 1.4 µs | 1.3 µs | **10.4 µs** | 13.5 µs | 77% |
| DES | 12,070 | 10.2 + 1.4 µs | 1.3 µs | **11.6 µs** | 19.4 µs | 60% |

The law is 0.07 µs for each of them. It is far away, so it finds hidden work but does not say how good an engine is.

Files on a cold disk, cells of 256 pixels, one cutout at a time. The spike was timed earlier on the same day, with two
plans: small ranges at once, and one long range.

| | Plan | **Limit** | Spike | Share |
| --- | --- | --- | --- | --- |
| Pan-STARRS | 64 ranges, 297 KB | **270 µs** | 350 µs | 77% |
| | 1 range, 666 KB | **246 µs** | 402 µs | 61% |
| MegaCam | 1 range, 77 KB | **67 µs** | 111 µs | 60% |
| Legacy Survey | 2 ranges, 20 KB | **43 µs** | 87 µs | 49% |
| | 1 range, 208 KB | **88 µs** | 252 µs | 35% |
| DES | 64 ranges, 280 KB | **263 µs** | 343 µs | 77% |
| | 1 range, 531 KB | **198 µs** | 461 µs | 43% |

The spike chose well for the way it reads. It goes through the page cache, where a long read takes twice as long: 0.53
instead of 0.23 ms for 768 KB in the profile. With `O_DIRECT` the long read would win for Pan-STARRS and DES.

## A CANFAR session

A session with 4 CPUs of an Intel Xeon Platinum 8568Y+, on 25 December 2026. `/arc` is storage that all sessions share
over the network, and `/scratch` a disk of the computer on which the session runs. The files had just been written, so
the servers of `/arc` could still have them in memory.

| Random reads past the page cache | 1 in flight | 16 in flight | 128 in flight |
| --- | --- | --- | --- |
| `/arc`, 4 KB | 31 ms, 0.1 MB/s | 18 ms, 3 MB/s | 3 ms, 38 MB/s |
| `/arc`, 256 KB | 41 ms, 8 MB/s | 42 ms, 121 MB/s | 40 ms, 1.0 GB/s |
| `/arc`, 4 MB | 69 ms, 59 MB/s | 70 ms, 904 MB/s | 159 ms, 1.7 GB/s |
| `/scratch`, 4 KB | 69 µs, 56 MB/s | 73 µs, 855 MB/s | 114 µs, 4.3 GB/s |
| `/scratch`, 256 KB | 411 µs, 657 MB/s | 821 µs, 5.0 GB/s | 5.4 ms, 7.0 GB/s |
| `/scratch`, 4 MB | 1.0 ms, 4.0 GB/s | 9.4 ms, 8.2 GB/s | 74 ms, 6.2 GB/s |

On `/arc` nearly all of the time is waiting. A read of 256 KB hardly takes longer than one of 4 KB, and 128 reads take
no longer than one. So the planner starts 64 of them at once there, and reads through gaps of up to 256 KB. With 16 or
128 reads, or gaps of 64 KB or 1 MB, the times below stayed the same within the noise of 30%.

They are for cutouts of 64 x 64 pixels from files that this computer had not read before, and medians of 6 copies:

| `open` and 65 cutouts in two calls, on `/arc`, ms | Pan-STARRS | MegaCam | Legacy Survey | DES |
| --- | --- | --- | --- | --- |
| `open_image` | 234 | 108 | 68 | 339 |
| `open_image`, saved index | 219 | 85 | 84 | 353 |
| torchfits 1.4.1 | 890 | 274 | 258 | 1,493 |

| One cutout from each of 256 files of the Legacy Survey, on `/arc`, files/s | 16 at once | 128 at once |
| --- | --- | --- |
| `open_image` | 122 | 289 |
| `open_image`, saved index | 84 | 351 |
| torchfits 1.4.1 | 118 | 110 |

Another run gave rates that differ by up to 25%. An index does not pay for a single cutout on such storage, because it
is one more file to open.

## What can make a limit wrong

- **A noisy neighbour.** On the machine of the examples, the same measurement differs by up to a factor of 2 between
  runs. Rates are medians of several turns in the profile, and a limit uses the best turn.
- **Data that are not cold.** Every profile says how cold its data were and how it knows. It cannot see into the memory
  of a storage server. A second read of the same ranges shows whether such a memory exists.
- **A better plan.** A limit belongs to a plan. Reading or decoding less is always allowed, and gives a new limit.
- **Smaller cells.** A verdict on a reader assumes the cells of torchfits, which have 64 pixels, so a cutout of 64 x 64
  pixels decodes 2 pixels for each wanted one. Cells of 32 pixels, the smallest that a block of RICE_1 allows, would
  need 1.5. They fit into a tenth of the file only where images have many bits per pixel. So a correct reader can be
  faster than this estimate, in theory by up to 1.3 times.
