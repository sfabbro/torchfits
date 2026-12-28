/* Converts 16 pixels at a time. Rows are short, often 64 to 160 pixels, so the rest of a row goes through the same
 * code. No operation is fused: every intrinsic here rounds, and the build forbids the compiler to join two. */
#include <immintrin.h>
#include <math.h>

#include "kernels.h"

#define INLINE static inline __attribute__((always_inline))

typedef struct {
    __m512d scale, zero;
    __m512i blank;
    __mmask16 has_blank, has_exact_zero; /* all lanes or none */
} scaling;

/* It loads for itself, because a conversion straight from memory is cheaper than one from half a register. */
INLINE __m256 scale_8(const int32_t *in, const float *dither, const scaling *how) {
    __m512d value = _mm512_cvtepi32_pd(_mm256_loadu_si256((const __m256i *)in));
    if (dither) {
        value = _mm512_sub_pd(value, _mm512_cvtps_pd(_mm256_loadu_ps(dither)));
        value = _mm512_add_pd(value, _mm512_set1_pd(0.5));
    }
    value = _mm512_mul_pd(value, how->scale);
    return _mm512_cvtpd_ps(_mm512_add_pd(value, how->zero));
}

INLINE __m512 convert_16(const int32_t *in, const float *dither, const scaling *how) {
    const __m512i stored = _mm512_loadu_si512(in);
    const __m256 low = scale_8(in, dither, how), high = scale_8(in + 8, dither ? dither + 8 : NULL, how);
    const __m512d both = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_castps_pd(low)), _mm256_castps_pd(high), 1);
    const __mmask16 zero = _mm512_mask_cmpeq_epi32_mask(how->has_exact_zero, stored, _mm512_set1_epi32(BL_ZERO_CODE));
    const __mmask16 missing = _mm512_mask_cmpeq_epi32_mask(how->has_blank, stored, how->blank);
    const __m512 value = _mm512_mask_mov_ps(_mm512_castpd_ps(both), zero, _mm512_setzero_ps());
    return _mm512_mask_mov_ps(value, missing, _mm512_set1_ps(NAN));
}

INLINE void convert(const int32_t *in, const float *dither, int64_t n, const scaling *how, float *out) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16)
        _mm512_storeu_ps(out + i, convert_16(in + i, dither ? dither + i : NULL, how));
    if (i < n) {
        const __mmask16 rest = (__mmask16)((1u << (n - i)) - 1);
        int32_t stored[16];
        float numbers[16];
        _mm512_storeu_si512(stored, _mm512_maskz_loadu_epi32(rest, in + i));
        if (dither)
            _mm512_storeu_ps(numbers, _mm512_maskz_loadu_ps(rest, dither + i));
        _mm512_mask_storeu_ps(out + i, rest, convert_16(stored, dither ? numbers : NULL, how));
    }
}

int32_t to_float32(const int32_t *in, int64_t n, const bl_scaling *how, float *out) {
    const scaling s = {
        .scale = _mm512_set1_pd(how->scale),
        .zero = _mm512_set1_pd(how->zero),
        .blank = _mm512_set1_epi32(how->blank),
        .has_blank = how->flags & BL_HAS_BLANK ? 0xffff : 0,
        .has_exact_zero = how->flags & BL_EXACT_ZERO ? 0xffff : 0,
    };
    if (how->dither)
        convert(in, how->dither, n, &s, out);
    else
        convert(in, NULL, n, &s, out);
    return 0;
}
