/* Converts 4 pixels at a time on ARM. No operation is fused: every intrinsic here rounds, and the build forbids the
 * compiler to join two. Compilers are quick to do that on ARM, where every processor can. */
#include <arm_neon.h>
#include <math.h>
#include <string.h>

#include "kernels.h"

#define INLINE static inline __attribute__((always_inline))

typedef struct {
    float64x2_t scale, zero;
    int32x4_t blank;
    uint32x4_t has_blank, has_exact_zero; /* all ones or all zeros */
} scaling;

INLINE float64x2_t scale_2(const int32_t *in, const float *dither, const scaling *how) {
    float64x2_t value = vcvtq_f64_s64(vmovl_s32(vld1_s32(in)));
    if (dither) {
        value = vsubq_f64(value, vcvt_f64_f32(vld1_f32(dither)));
        value = vaddq_f64(value, vdupq_n_f64(0.5));
    }
    value = vmulq_f64(value, how->scale);
    return vaddq_f64(value, how->zero);
}

INLINE void convert_4(const int32_t *in, const float *dither, const scaling *how, float *out) {
    const int32x4_t stored = vld1q_s32(in);
    const float64x2_t low = scale_2(in, dither, how), high = scale_2(in + 2, dither ? dither + 2 : NULL, how);
    float32x4_t value = vcvt_high_f32_f64(vcvt_f32_f64(low), high);
    const uint32x4_t zero = vandq_u32(vceqq_s32(stored, vdupq_n_s32(BL_ZERO_CODE)), how->has_exact_zero);
    const uint32x4_t missing = vandq_u32(vceqq_s32(stored, how->blank), how->has_blank);
    value = vbslq_f32(zero, vdupq_n_f32(0), value);
    value = vbslq_f32(missing, vdupq_n_f32(NAN), value);
    vst1q_f32(out, value);
}

INLINE void convert(const int32_t *in, const float *dither, int64_t n, const scaling *how, float *out) {
    int64_t i = 0;
    for (; i + 4 <= n; i += 4)
        convert_4(in + i, dither ? dither + i : NULL, how, out + i);
    if (i < n) {
        const size_t rest = 4 * (size_t)(n - i);
        int32_t stored[4] = {0};
        float numbers[4] = {0}, values[4];
        memcpy(stored, in + i, rest);
        if (dither)
            memcpy(numbers, dither + i, rest);
        convert_4(stored, dither ? numbers : NULL, how, values);
        memcpy(out + i, values, rest);
    }
}

int32_t to_float32(const int32_t *in, int64_t n, const bl_scaling *how, float *out) {
    const scaling s = {
        .scale = vdupq_n_f64(how->scale),
        .zero = vdupq_n_f64(how->zero),
        .blank = vdupq_n_s32(how->blank),
        .has_blank = vdupq_n_u32(how->flags & BL_HAS_BLANK ? ~0u : 0),
        .has_exact_zero = vdupq_n_u32(how->flags & BL_EXACT_ZERO ? ~0u : 0),
    };
    if (how->dither)
        convert(in, how->dither, n, &s, out);
    else
        convert(in, NULL, n, &s, out);
    return 0;
}
