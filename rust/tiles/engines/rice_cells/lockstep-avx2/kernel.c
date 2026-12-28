/* Decodes up to 32 cells in lockstep, 8 in each AVX2 register, for processors without AVX-512.
 *
 * Cells are independent, so the next code of every cell can be read at the same time. Each lane of 32 bits belongs to
 * one cell and holds its next bits. All lanes start a block at the same pixel. What differs between them, such as the
 * number of low bits or a block without codes, is a number in a register and never a branch.
 *
 * AVX2 has no instruction that counts leading zeros, but a conversion to float does it on the way, see next_codes().
 * It handles codes of up to 24 bits. Longer codes and blocks with wide fields are rare, and scalar code reads them.
 */
#include <immintrin.h>
#include <stdbool.h>
#include <string.h>

#include "kernels.h"

#define INLINE static inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 8")
#define EACH_VECTOR UNROLL for (int v = 0; v < vectors; v++)

enum {
    LANES = 8,
    MOST_VECTORS = 4,         /* more than one, because a fetch takes long and others can be decoded meanwhile */
    FETCHED = 57,             /* valid bits after a fetch: 64, less the 7 at most that belong to the code before */
    WIDEST_FIELD = 14,        /* lanes with wider ones are left to scalar code for the length of a block */
    LONGEST_STREAM = 1 << 28, /* bytes of a cell, and */
    LONGEST_CELL = 1 << 25,   /* pixels of a cell, up to which bit positions fit into 32 bits even on damaged streams */
};

typedef struct {
    int bytepix;
    uint32_t bits, field_bits, raw; /* width of a pixel, width of a field, and the field that announces plain numbers */
} layout;

INLINE layout layout_of(int bytepix) {
    return bytepix == 1 ? (layout){1, 8, 3, 7} : bytepix == 2 ? (layout){2, 16, 4, 15} : (layout){4, 32, 5, 26};
}

INLINE int32_t wrap(uint32_t value, int bytepix) {
    return bytepix == 1 ? (uint8_t)value : bytepix == 2 ? (int16_t)value : (int32_t)value;
}

/* ---- one code at a time, for long codes and for streams that end too early --------------------------------------- */

typedef struct {
    const uint8_t *src;
    uint64_t at, end; /* the next bit, and the end of the stream */
} reader;

/* The next bits, left aligned: at least 57 of them, with zeros after the end of the stream. */
static uint64_t peek(const reader *r) {
    if (r->at >= r->end)
        return 0;
    uint64_t word;
    memcpy(&word, r->src + r->at / 8, 8);
    word = __builtin_bswap64(word) << (r->at % 8);
    const uint64_t left = r->end - r->at;
    return left < 64 ? word & ~(~0ull >> left) : word;
}

static uint32_t next_number(reader *r, uint32_t bits) {
    const uint64_t number = peek(r) >> 1 >> (63 - bits);
    r->at += bits;
    return (uint32_t)number;
}

static uint32_t next_code(reader *r, uint32_t low_bits) {
    const uint64_t from = r->at;
    uint64_t word;
    while (!(word = peek(r)) && r->at < r->end)
        r->at += 57;
    if (word)
        r->at += (uint64_t)__builtin_clzll(word);
    else
        r->at = from < r->end ? r->end : from; /* the stream ends inside the zeros */
    const uint32_t zeros = (uint32_t)(r->at++ - from);
    return zeros << low_bits | next_number(r, low_bits);
}

static uint32_t next_folded(reader *r, layout is, uint32_t field) {
    return field == 0 ? 0 : field == is.raw ? next_number(r, is.bits) : next_code(r, field - 1);
}

/* Returns whether the stream was long enough. */
static bool decode_slowly(const bl_cell *cell, layout is, int32_t block, int32_t n_px, int32_t *out, bl_state *to) {
    reader r = {cell->src, cell->from.bit, 8 * (uint64_t)cell->len};
    uint32_t last = (uint32_t)cell->from.last, field = 0;
    for (int32_t i = 0; i < n_px; i++) {
        if (i % block == 0)
            field = next_number(&r, is.field_bits);
        const uint32_t folded = next_folded(&r, is, field);
        last += (folded >> 1) ^ (0 - (folded & 1));
        out[i] = wrap(last, is.bytepix);
    }
    *to = (bl_state){(uint32_t)r.at, wrap(last, is.bytepix)};
    return r.at <= r.end;
}

/* ---- eight lanes ------------------------------------------------------------------------------------------------- */

typedef struct {
    const uint8_t *src[LANES]; /* the first byte of each cell */
    __m256i limit;             /* bytes of the stream from there on */
    __m256i pos;               /* the next bit, counted from there */
    __m256i last;              /* the pixel before */
    /* of the current block, for next_codes() */
    uint32_t field[LANES]; /* 0 also for lanes that are left to scalar code */
    uint32_t wide;         /* these lanes, one bit each */
    __m256i drop, length, shift, flip, bias;
    /* the next FETCHED bits of cells 0, 1, 4, 5 and 2, 3, 6, 7, left aligned */
    __m256i a, b;
} lanes;

INLINE void skip(lanes *s, __m256i bits) {
    const __m256i zero = _mm256_setzero_si256();
    s->a = _mm256_sllv_epi64(s->a, _mm256_unpacklo_epi32(bits, zero));
    s->b = _mm256_sllv_epi64(s->b, _mm256_unpackhi_epi32(bits, zero));
}

/* The next 32 bits of every lane, in the order of the cells. */
INLINE __m256i window_of(const lanes *s) {
    return _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(s->a), _mm256_castsi256_ps(s->b), 0xDD));
}

/* Load eight bytes for every lane. No load starts after the end of a stream, so all of them stay inside the padding.
 * Gather instructions are not faster here, and much slower on AMD and on Intel with the fix for Downfall. */
INLINE void fetch(lanes *s) {
    const __m256i swap =
        _mm256_broadcastsi128_si256(_mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8));
    _Alignas(32) uint32_t byte[LANES];
    _mm256_store_si256((__m256i *)byte, _mm256_min_epu32(_mm256_srli_epi32(s->pos, 3), s->limit));
    __m128i pair[LANES / 2];
    UNROLL for (int i = 0; i < LANES; i += 2) {
        const __m128i one = _mm_loadl_epi64((const __m128i *)(s->src[i] + byte[i]));
        const __m64 *two = (const __m64 *)(s->src[i + 1] + byte[i + 1]);
        pair[i / 2] = _mm_castps_si128(_mm_loadh_pi(_mm_castsi128_ps(one), two));
    }
    s->a = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(pair[0]), pair[2], 1), swap);
    s->b = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(pair[1]), pair[3], 1), swap);
    skip(s, _mm256_and_si256(s->pos, _mm256_set1_epi32(7)));
}

/* Read the field that starts a block. Returns the fields that next_codes() will see. */
INLINE __m256i start_block(lanes *s, layout is) {
    const __m256i one = _mm256_set1_epi32(1), ones = _mm256_set1_epi32(-1);
    const __m256i width = _mm256_set1_epi32((int)is.field_bits);
    __m256i field = _mm256_srlv_epi32(window_of(s), _mm256_set1_epi32(32 - (int)is.field_bits));
    skip(s, width);
    s->pos = _mm256_add_epi32(s->pos, width);

    const int widest = is.raw - 1 < WIDEST_FIELD ? (int)is.raw - 1 : WIDEST_FIELD;
    const __m256i wide = _mm256_cmpgt_epi32(field, _mm256_set1_epi32(widest));
    s->wide = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(wide));
    field = _mm256_andnot_si256(wide, field);
    _mm256_storeu_si256((__m256i *)s->field, field);

    /* lanes without codes drop all bits and have zeros elsewhere, so that nothing is used and nothing is added */
    const __m256i none = _mm256_cmpeq_epi32(field, _mm256_setzero_si256()), low_bits = _mm256_sub_epi32(field, one);
    s->drop = _mm256_blendv_epi8(_mm256_set1_epi32(8), _mm256_set1_epi32(32), none);
    s->length = _mm256_andnot_si256(none, _mm256_add_epi32(field, _mm256_set1_epi32(150)));
    s->shift = _mm256_sub_epi32(_mm256_set1_epi32(23), low_bits);
    s->flip = _mm256_andnot_si256(none, _mm256_sllv_epi32(ones, low_bits));
    s->bias = _mm256_andnot_si256(none, _mm256_sllv_epi32(_mm256_set1_epi32(151), low_bits));
    return field;
}

/* Read the next code of every lane from its window. `used` says how long it was, and is above 100 for a code whose one
 * is not among the first 24 bits.
 *
 * Those 24 bits convert exactly to a float. Its exponent, 150 - zeros, is followed by the bits after the one, so a
 * shift to the right leaves (150 - zeros) : low bits. Turning over the upper part and adding 151 to it gives
 * zeros : low bits, which is the folded difference.
 */
INLINE __m256i next_codes(const lanes *s, __m256i *window, __m256i *used) {
    const __m256i number = _mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_srlv_epi32(*window, s->drop)));
    *used = _mm256_sub_epi32(s->length, _mm256_srli_epi32(number, 23));
    *window = _mm256_sllv_epi32(*window, *used);
    return _mm256_add_epi32(_mm256_xor_si256(_mm256_srlv_epi32(number, s->shift), s->flip), s->bias);
}

/* Read a group again in the lanes where it did not fit. */
static __attribute__((noinline, cold)) void read_again(const lanes *s, uint32_t lanes_left, int codes, __m256i *folded,
                                                       __m256i *pos) {
    uint32_t start[LANES], limit[LANES], end[LANES], value[8][LANES];
    memcpy(start, &s->pos, 32);
    memcpy(limit, &s->limit, 32);
    memcpy(end, pos, 32);
    memcpy(value, folded, 32 * (size_t)codes);
    for (; lanes_left; lanes_left &= lanes_left - 1) {
        const int lane = __builtin_ctz(lanes_left);
        reader r = {s->src[lane], start[lane], 8 * (uint64_t)limit[lane]};
        for (int i = 0; i < codes; i++)
            value[i][lane] = next_code(&r, s->field[lane] - 1);
        end[lane] = (uint32_t)r.at;
    }
    memcpy(folded, value, 32 * (size_t)codes);
    memcpy(pos, end, 32);
}

/* Read the n pixels of a block in the lanes with wide fields. So far they stand still behind the field. */
static __attribute__((noinline, cold)) void read_wide(lanes *s, layout is, int n, __m256i *pixels) {
    uint32_t pos[LANES], limit[LANES], last[LANES];
    memcpy(pos, &s->pos, 32);
    memcpy(limit, &s->limit, 32);
    memcpy(last, &s->last, 32);
    for (; s->wide; s->wide &= s->wide - 1) {
        const int lane = __builtin_ctz(s->wide);
        reader r = {s->src[lane], pos[lane] - is.field_bits, 8 * (uint64_t)limit[lane]};
        const uint32_t field = next_number(&r, is.field_bits);
        for (int i = 0; i < n; i++) {
            const uint32_t folded = next_folded(&r, is, field);
            last[lane] += (folded >> 1) ^ (0 - (folded & 1));
            memcpy((char *)&pixels[i] + 4 * lane, &last[lane], 4);
        }
        pos[lane] = (uint32_t)r.at;
    }
    memcpy(&s->pos, pos, 32);
    memcpy(&s->last, last, 32);
}

/* Read `windows * per_window` codes in every lane, undo the folding and add up the differences. All codes of one window
 * must fit into 32 bits, and all windows into `room`. */
INLINE void read_group(lanes *s, int vectors, int windows, int per_window, int room, __m256i (*pixels)[32], int at) {
    /* Low enough that the check also finds every single code of more than 24 bits. If the others in its window have no
     * low bits, neither has this one, and then its one is too far away as well. */
    const int most_used = per_window == 4 ? 30 : per_window == 2 ? 26 : 24;
    const int codes = windows * per_window;
    __m256i folded[MOST_VECTORS][8], total[MOST_VECTORS], most[MOST_VECTORS];
    UNROLL for (int w = 0; w < windows; w++) {
        __m256i window[MOST_VECTORS], used[MOST_VECTORS], n;
        EACH_VECTOR {
            window[v] = window_of(&s[v]);
            folded[v][w * per_window] = next_codes(&s[v], &window[v], &used[v]);
        }
        UNROLL for (int i = 1; i < per_window; i++) EACH_VECTOR {
            folded[v][w * per_window + i] = next_codes(&s[v], &window[v], &n);
            used[v] = _mm256_add_epi32(used[v], n);
        }
        EACH_VECTOR {
            total[v] = w ? _mm256_add_epi32(total[v], used[v]) : used[v];
            most[v] = w ? _mm256_max_epi32(most[v], used[v]) : used[v];
            if (w + 1 < windows)
                skip(&s[v], used[v]);
        }
    }
    EACH_VECTOR {
        __m256i pos = _mm256_add_epi32(s[v].pos, total[v]);
        const __m256i a = _mm256_cmpgt_epi32(most[v], _mm256_set1_epi32(most_used));
        const __m256i b = _mm256_cmpgt_epi32(total[v], _mm256_set1_epi32(room));
        const uint32_t too_long = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(a, b)));
        if (__builtin_expect(too_long, 0)) {
            /* copies, because arrays whose address is taken would leave the registers for good */
            const lanes before = s[v];
            __m256i again[8], end = pos;
            UNROLL for (int i = 0; i < codes; i++) again[i] = folded[v][i];
            read_again(&before, too_long, codes, again, &end);
            UNROLL for (int i = 0; i < codes; i++) folded[v][i] = again[i];
            pos = end;
        }
        s[v].pos = pos;
    }
    UNROLL for (int i = 0; i < codes; i++) EACH_VECTOR {
        const __m256i odd = _mm256_and_si256(folded[v][i], _mm256_set1_epi32(1));
        const __m256i sign = _mm256_sub_epi32(_mm256_setzero_si256(), odd);
        const __m256i difference = _mm256_xor_si256(_mm256_srli_epi32(folded[v][i], 1), sign);
        s[v].last = _mm256_add_epi32(s[v].last, difference);
        pixels[v][at + i] = s[v].last;
    }
}

/* Read as many groups of this shape as still fit into a block of n pixels, from pixel `at` on. */
INLINE int read_groups(lanes *s, int vectors, int windows, int per_window, layout is, __m256i (*pixels)[32], int at,
                       int n) {
    for (; at + windows * per_window <= n; at += windows * per_window) {
        if (at > 0) {
            EACH_VECTOR fetch(&s[v]);
            read_group(s, vectors, windows, per_window, FETCHED, pixels, at);
        } else { /* the field has used up some of the bits */
            read_group(s, vectors, windows, per_window, FETCHED - (int)is.field_bits, pixels, at);
        }
    }
    return at;
}

/* Where the pixels of 8 lanes go: the first `rows` lanes each have a row, in which n pixels are left. */
typedef struct {
    int32_t *out;
    int64_t stride;
    int rows, n;
} target;

INLINE void store_row(target t, int row, __m256i pixels) {
    int32_t *to = t.out + row * t.stride;
    if (t.rows >= LANES && t.n >= 8) {
        _mm256_storeu_si256((__m256i *)to, pixels);
    } else if (row < t.rows) {
        const __m256i column = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        _mm256_maskstore_epi32(to, _mm256_cmpgt_epi32(_mm256_set1_epi32(t.n), column), pixels);
    }
}

/* Turn 8 steps of 8 lanes into 8 rows of 8 pixels. */
INLINE void store_rows(const __m256i *step, int bytepix, target t) {
    __m256i a[8];
    UNROLL for (int i = 0; i < 8; i += 4) {
        __m256i p[4];
        UNROLL for (int j = 0; j < 4; j++) {
            p[j] = step[i + j];
            if (bytepix == 1)
                p[j] = _mm256_and_si256(p[j], _mm256_set1_epi32(0xff));
            if (bytepix == 2) /* the lower half times 1, with its sign, plus the upper half times 0 */
                p[j] = _mm256_madd_epi16(p[j], _mm256_set1_epi32(1));
        }
        const __m256i b0 = _mm256_unpacklo_epi32(p[0], p[1]), b1 = _mm256_unpacklo_epi32(p[2], p[3]);
        const __m256i b2 = _mm256_unpackhi_epi32(p[0], p[1]), b3 = _mm256_unpackhi_epi32(p[2], p[3]);
        a[i] = _mm256_unpacklo_epi64(b0, b1);
        a[i + 1] = _mm256_unpackhi_epi64(b0, b1);
        a[i + 2] = _mm256_unpacklo_epi64(b2, b3);
        a[i + 3] = _mm256_unpackhi_epi64(b2, b3);
    }
    UNROLL for (int i = 0; i < 4; i++) {
        store_row(t, i, _mm256_permute2x128_si256(a[i], a[i + 4], 0x20));
        store_row(t, i + 4, _mm256_permute2x128_si256(a[i], a[i + 4], 0x31));
    }
}

/* Decode n_cells <= 8 * vectors cells. Lanes without a cell repeat the last one. */
INLINE int32_t decode(const bl_cell *cells, int n_cells, int vectors, layout is, int32_t block, int32_t n_px,
                      int32_t *out, bl_state *to) {
    uint32_t start[MOST_VECTORS][LANES], pos[MOST_VECTORS][LANES], limit[MOST_VECTORS][LANES];
    int32_t last[MOST_VECTORS][LANES];
    lanes s[MOST_VECTORS];
    EACH_VECTOR {
        for (int lane = 0; lane < LANES; lane++) {
            const int i = v * LANES + lane;
            const bl_cell *cell = &cells[i < n_cells ? i : n_cells - 1];
            const uint32_t byte = cell->from.bit / 8 < cell->len ? cell->from.bit / 8 : cell->len;
            s[v].src[lane] = cell->src + byte;
            start[v][lane] = byte;
            pos[v][lane] = cell->from.bit % 8; /* cells that start after the end have a limit of 0 and are found out */
            limit[v][lane] = cell->len - byte < LONGEST_STREAM ? cell->len - byte : LONGEST_STREAM;
            last[v][lane] = cell->from.last;
        }
        s[v].limit = _mm256_loadu_si256((const __m256i *)limit[v]);
        s[v].pos = _mm256_loadu_si256((const __m256i *)pos[v]);
        s[v].last = _mm256_loadu_si256((const __m256i *)last[v]);
    }

    for (int32_t first = 0; first < n_px; first += block) {
        const int n = n_px - first < block ? n_px - first : block;
        __m256i pixels[MOST_VECTORS][32], fields = _mm256_setzero_si256();
        EACH_VECTOR {
            fetch(&s[v]);
            fields = _mm256_max_epu32(fields, start_block(&s[v], is));
        }
        const __m256i above_4 = _mm256_cmpgt_epi32(fields, _mm256_set1_epi32(4));
        const __m256i above_9 = _mm256_cmpgt_epi32(fields, _mm256_set1_epi32(9));
        int at = 0;
        if (_mm256_testz_si256(above_4, above_4))
            at = read_groups(s, vectors, 2, 4, is, pixels, at, n);
        if (_mm256_testz_si256(above_9, above_9))
            at = read_groups(s, vectors, 2, 2, is, pixels, at, n);
        at = read_groups(s, vectors, 3, 1, is, pixels, at, n);
        at = read_groups(s, vectors, 2, 1, is, pixels, at, n);
        read_groups(s, vectors, 1, 1, is, pixels, at, n);
        EACH_VECTOR {
            if (__builtin_expect(s[v].wide, 0)) {
                lanes copy = s[v];
                read_wide(&copy, is, n, pixels[v]);
                s[v] = copy;
            }
            int32_t *rows = out + (int64_t)v * LANES * n_px + first;
            for (int i = 0; i < n; i += 8)
                store_rows(&pixels[v][i], is.bytepix, (target){rows + i, n_px, n_cells - v * LANES, n - i});
        }
    }

    int32_t status = 0;
    EACH_VECTOR {
        _mm256_storeu_si256((__m256i *)pos[v], s[v].pos);
        _mm256_storeu_si256((__m256i *)last[v], s[v].last);
    }
    for (int i = 0; i < n_cells; i++) {
        const int v = i / LANES, lane = i % LANES;
        to[i] = (bl_state){8 * start[v][lane] + pos[v][lane], wrap((uint32_t)last[v][lane], is.bytepix)};
        /* the padding was read as data, so decode again without it */
        if (pos[v][lane] > 8 * limit[v][lane] &&
            !decode_slowly(&cells[i], is, block, n_px, out + (int64_t)i * n_px, &to[i]))
            status = -1;
    }
    return status;
}

int32_t rice_cells(const bl_cell *cells, int64_t n_cells, int32_t bytepix, int32_t block, int32_t n_px, int32_t *out,
                   bl_state *to) {
    const layout is = layout_of(bytepix);
    int32_t status = 0;
    for (int64_t i = 0; i < n_cells;) {
        const int64_t left = n_cells - i, vectors = (left + LANES - 1) / LANES;
        const bl_cell *c = &cells[i];
        int32_t *rows = out + i * n_px;
        int n = 1;
        if (n_px > LONGEST_CELL) {
            status |= decode_slowly(c, is, block, n_px, rows, &to[i]) ? 0 : -1;
        } else if (vectors > 2) {
            n = left < 4 * LANES ? (int)left : 4 * LANES;
            status |= decode(c, n, 4, is, block, n_px, rows, &to[i]);
        } else if (vectors == 2) {
            n = (int)left;
            status |= decode(c, n, 2, is, block, n_px, rows, &to[i]);
        } else {
            n = (int)left;
            status |= decode(c, n, 1, is, block, n_px, rows, &to[i]);
        }
        i += n;
    }
    return status;
}
