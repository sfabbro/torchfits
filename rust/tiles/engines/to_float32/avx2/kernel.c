/* Converts 8 pixels at a time, for processors without AVX-512. No operation is fused: every intrinsic here rounds, and
 * the build forbids the compiler to join two. */
#include <immintrin.h>
#include <math.h>
#include <string.h>

#include "kernels.h"

#define INLINE static inline __attribute__((always_inline))

typedef struct {
    __m256d scale, zero;
    __m256i blank, has_blank, has_exact_zero; /* the last two are all ones or all zeros */
} scaling;

/* It loads for itself, because a conversion straight from memory is cheaper than one from half a register. */
INLINE __m128 scale_4(const int32_t *in, const float *dither, const scaling *how) {
    __m256d value = _mm256_cvtepi32_pd(_mm_loadu_si128((const __m128i *)in));
    if (dither) {
        value = _mm256_sub_pd(value, _mm256_cvtps_pd(_mm_loadu_ps(dither)));
        value = _mm256_add_pd(value, _mm256_set1_pd(0.5));
    }
    value = _mm256_mul_pd(value, how->scale);
    return _mm256_cvtpd_ps(_mm256_add_pd(value, how->zero));
}

INLINE void convert_8(const int32_t *in, const float *dither, const scaling *how, float *out) {
    const __m256i stored = _mm256_loadu_si256((const __m256i *)in);
    const __m128 low = scale_4(in, dither, how), high = scale_4(in + 4, dither ? dither + 4 : NULL, how);
    const __m256i zero =
        _mm256_and_si256(_mm256_cmpeq_epi32(stored, _mm256_set1_epi32(BL_ZERO_CODE)), how->has_exact_zero);
    const __m256i missing = _mm256_and_si256(_mm256_cmpeq_epi32(stored, how->blank), how->has_blank);
    __m256 value = _mm256_insertf128_ps(_mm256_castps128_ps256(low), high, 1);
    value = _mm256_andnot_ps(_mm256_castsi256_ps(zero), value);
    value = _mm256_blendv_ps(value, _mm256_set1_ps(NAN), _mm256_castsi256_ps(missing));
    _mm256_storeu_ps(out, value);
}

INLINE void convert(const int32_t *in, const float *dither, int64_t n, const scaling *how, float *out) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8)
        convert_8(in + i, dither ? dither + i : NULL, how, out + i);
    if (i < n) {
        const size_t rest = 4 * (size_t)(n - i);
        int32_t stored[8] = {0};
        float numbers[8] = {0}, values[8];
        memcpy(stored, in + i, rest);
        if (dither)
            memcpy(numbers, dither + i, rest);
        convert_8(stored, dither ? numbers : NULL, how, values);
        memcpy(out + i, values, rest);
    }
}

int32_t to_float32(const int32_t *in, int64_t n, const bl_scaling *how, float *out) {
    const scaling s = {
        .scale = _mm256_set1_pd(how->scale),
        .zero = _mm256_set1_pd(how->zero),
        .blank = _mm256_set1_epi32(how->blank),
        .has_blank = _mm256_set1_epi32(how->flags & BL_HAS_BLANK ? -1 : 0),
        .has_exact_zero = _mm256_set1_epi32(how->flags & BL_EXACT_ZERO ? -1 : 0),
    };
    if (how->dither)
        convert(in, how->dither, n, &s, out);
    else
        convert(in, NULL, n, &s, out);
    return 0;
}
