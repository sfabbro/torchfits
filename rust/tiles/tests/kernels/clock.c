/* Times kernels on many cells or rows at once, so that the calls from Python do not count. */
#include <time.h>

#include "kernels.h"

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* Seconds for n cells, `batch` at a time, into the same output memory as a cutout would. */
double time_rice_cells(bl_rice_cells kernel, const bl_cell *cells, int64_t n, int64_t batch, int32_t bytepix,
                       int32_t block, int32_t n_px, int32_t *out, bl_state *to) {
    const double start = now();
    for (int64_t i = 0; i < n; i += batch)
        kernel(cells + i, n - i < batch ? n - i : batch, bytepix, block, n_px, out, to);
    return now() - start;
}

/* Seconds for n rows of n_px pixels, each with its own dither. */
double time_to_float32(bl_to_float32 kernel, const int32_t *in, int64_t n, int64_t n_px, const bl_scaling *how,
                       float *out) {
    const double start = now();
    for (int64_t i = 0; i < n; i++) {
        bl_scaling row = *how;
        if (row.dither)
            row.dither += i * n_px;
        kernel(in + i * n_px, n_px, &row, out + i * n_px);
    }
    return now() - start;
}
