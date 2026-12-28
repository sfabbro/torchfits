/* The two tables that the host writes and the GPU reads. Both sides include this file, and run.py mirrors it.
 *
 * On the GPU there is one buffer, `data`, that holds the compressed bytes of all cells, wherever they came from: a
 * batch that was just copied, a whole survey file that stays on the GPU, or host memory that the GPU reads by itself. A
 * cell says where its bits are in there.
 */
#ifndef TORCHFITS_GPU_TABLES_H
#define TORCHFITS_GPU_TABLES_H

#include "kernels.h"

#ifdef __cplusplus
#define GPU_ALIGNED(n) alignas(n)
#else
#define GPU_ALIGNED(n) _Alignas(n)
#endif

/* The kernel checks for the end of a cell once per block, not once per word, so it can read a little past it. This many
 * bytes after the last cell must be readable. They never change an answer. */
#define GPU_GUARD 128

/* One cell of a compressed tile. The host has checked that its bits lie inside `data`. */
typedef struct {
    GPU_ALIGNED(16) uint32_t word; /* its first bit is in this 32-bit word of `data` ... */
    uint32_t bit;                  /* ... after this many bits, 0 to 31 */
    uint32_t n_bits;               /* the bits it has, at most 2^32 - 64 */
    uint32_t n_px;                 /* the pixels it has */
    int32_t last;                  /* the pixel before it */
    int32_t end;                   /* its last pixel, as the index says */
    uint32_t out;                  /* where its first pixel goes, a multiple of 4 */
    uint32_t unused;
} gpu_cell;

/* Pixels that lie side by side among the decoded cells and also in the output: one row of a cutout, or a part of it. */
typedef struct {
    GPU_ALIGNED(16) double scale;
    double zero;
    uint32_t in, out; /* its first pixel among the decoded cells, and in the output */
    uint32_t n;       /* its pixels */
    uint32_t dither;  /* the dither value of its first pixel. The others follow */
    int32_t blank;
    int32_t flags; /* BL_HAS_BLANK, BL_EXACT_ZERO, GPU_DITHER */
    int32_t unused[2];
} gpu_run;

#define GPU_DITHER 4 /* subtract the dither values */

#endif
