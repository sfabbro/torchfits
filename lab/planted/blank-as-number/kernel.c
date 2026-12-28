/* Leaves the vectors to the compiler, which does well with loops as simple as these. But it never looks at `blank`, so
 * a missing pixel becomes a number that looks like many others. */
#include "kernels.h"

int32_t to_float32(const int32_t *restrict in, int64_t n, const bl_scaling *how, float *restrict out) {
    const double scale = how->scale, zero = how->zero;
    const float *restrict dither = how->dither;
    if (dither)
        for (int64_t i = 0; i < n; i++)
            out[i] = (float)((in[i] - (double)dither[i] + 0.5) * scale + zero);
    else
        for (int64_t i = 0; i < n; i++)
            out[i] = (float)(in[i] * scale + zero);
    if (how->flags & BL_EXACT_ZERO)
        for (int64_t i = 0; i < n; i++)
            out[i] = in[i] == BL_ZERO_CODE ? 0 : out[i];
    return 0;
}
