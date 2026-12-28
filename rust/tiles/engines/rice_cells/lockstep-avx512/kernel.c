/* Decodes up to 48 cells in lockstep, 16 in each AVX-512 register.
 *
 * Cells are independent, so the next code of every cell can be read at the same time. Each lane of 32 bits belongs to
 * one cell and holds its next bits. All lanes start a block at the same pixel. What differs between them, such as the
 * number of low bits or a block without codes, is a number in a register and never a branch.
 *
 * Every lane fetches 64 bits at once, which serve a group of codes. The widest field among the lanes decides how many
 * codes that is. A code that does not fit, which happens in about one group in a hundred, is read again on its own.
 */
#include <immintrin.h>
#include <stdbool.h>
#include <string.h>

#include "kernels.h"

#define INLINE static inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 8")
#define EACH_VECTOR UNROLL for (int v = 0; v < vectors; v++)

enum {
    LANES = 16,
    MOST_VECTORS = 3,         /* more than one, because a fetch takes long and others can be decoded meanwhile */
    FETCHED = 57,             /* valid bits after a fetch: 64, less the 7 at most that belong to the code before */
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

/* Returns whether the stream was long enough. */
static bool decode_slowly(const bl_cell *cell, layout is, int32_t block, int32_t n_px, int32_t *out, bl_state *to) {
    reader r = {cell->src, cell->from.bit, 8 * (uint64_t)cell->len};
    uint32_t last = (uint32_t)cell->from.last, field = 0;
    for (int32_t i = 0; i < n_px; i++) {
        if (i % block == 0)
            field = next_number(&r, is.field_bits);
        const uint32_t folded = field == 0 ? 0 : field == is.raw ? next_number(&r, is.bits) : next_code(&r, field - 1);
        last += (folded >> 1) ^ (0 - (folded & 1));
        out[i] = wrap(last, is.bytepix);
    }
    *to = (bl_state){(uint32_t)r.at, wrap(last, is.bytepix)};
    return r.at <= r.end;
}

/* ---- sixteen lanes ----------------------------------------------------------------------------------------------- */

typedef struct {
    __m512i even, odd; /* addresses of the first bytes of cells 0, 2, .. 14 and 1, 3, .. 15 */
    __m512i limit;     /* bytes of the stream from there on */
    __m512i pos;       /* the next bit, counted from there */
    __m512i last;      /* the pixel before */
    /* of the current block */
    __mmask16 coded;              /* lanes that hold codes, not plain numbers or nothing */
    __m512i field, low_bits, low; /* bits of a code besides its zeros, those after the one, and their mask */
    /* the next FETCHED bits, left aligned */
    __m512i hi, lo;
} lanes;

INLINE void skip(lanes *s, __m512i bits) {
    s->hi = _mm512_shldv_epi32(s->hi, s->lo, bits);
    s->lo = _mm512_sllv_epi32(s->lo, bits);
}

/* Load eight bytes for every lane. No load starts after the end of a stream, so all of them stay inside the padding. */
INLINE void fetch(lanes *s) {
    const __m512i swap_4 = _mm512_broadcast_i32x4(_mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12));
    const __m512i swap_8 = _mm512_broadcast_i32x4(_mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8));
    const __mmask16 odd = 0xAAAA;
    const __m512i byte = _mm512_min_epu32(_mm512_srli_epi32(s->pos, 3), s->limit);
    const __m512i from_even = _mm512_add_epi64(s->even, _mm512_maskz_mov_epi32((__mmask16)~odd, byte));
    const __m512i from_odd = _mm512_add_epi64(s->odd, _mm512_srli_epi64(byte, 32));
    /* the byte orders are chosen so that the first four bytes of every cell land in its own lane */
    const __m512i a = _mm512_shuffle_epi8(_mm512_i64gather_epi64(from_even, NULL, 1), swap_4);
    const __m512i b = _mm512_shuffle_epi8(_mm512_i64gather_epi64(from_odd, NULL, 1), swap_8);
    s->hi = _mm512_mask_blend_epi32(odd, a, b);
    s->lo = _mm512_shuffle_epi32(_mm512_mask_blend_epi32(odd, b, a), _MM_PERM_CDAB);
    skip(s, _mm512_and_si512(s->pos, _mm512_set1_epi32(7)));
}

/* Read the field that starts a block. Returns the most bits that a code has besides its zeros, for every lane. */
INLINE __m512i start_block(lanes *s, layout is) {
    const __m512i one = _mm512_set1_epi32(1), ones = _mm512_set1_epi32(-1);
    const __m512i width = _mm512_set1_epi32((int)is.field_bits);
    __m512i field = _mm512_srlv_epi32(s->hi, _mm512_set1_epi32(32 - (int)is.field_bits));
    skip(s, width);
    s->pos = _mm512_add_epi32(s->pos, width);

    const __mmask16 raw = _mm512_cmpeq_epi32_mask(field, _mm512_set1_epi32((int)is.raw));
    field = _mm512_mask_mov_epi32(field, raw, _mm512_set1_epi32((int)is.bits));
    s->coded = _mm512_mask_test_epi32_mask((__mmask16)~raw, field, field);
    s->field = field;
    s->low_bits = _mm512_mask_sub_epi32(field, s->coded, field, one);
    s->low = _mm512_andnot_si512(_mm512_sllv_epi32(ones, s->low_bits), ones);
    return field;
}

/* Read the next code of every lane from its window. `used` says how long it was. */
INLINE __m512i next_codes(const lanes *s, __m512i *window, __m512i *used) {
    const __m512i zeros = _mm512_maskz_lzcnt_epi32(s->coded, *window);
    *used = _mm512_add_epi32(zeros, s->field);
    *window = _mm512_rolv_epi32(*window, *used); /* the code is now at the lower end, and the next one at the top */
    return _mm512_ternarylogic_epi32(*window, s->low, _mm512_sllv_epi32(zeros, s->low_bits), 0xEA); /* (a & b) | c */
}

/* Read a group again in the lanes where it did not fit. */
static __attribute__((noinline, cold)) void read_again(const lanes *s, unsigned lanes_left, int codes, __m512i *folded,
                                                       __m512i *pos) {
    uint64_t address[2][LANES / 2];
    uint32_t start[LANES], limit[LANES], field[LANES], end[LANES], value[8][LANES];
    memcpy(address[0], &s->even, 64);
    memcpy(address[1], &s->odd, 64);
    memcpy(start, &s->pos, 64);
    memcpy(limit, &s->limit, 64);
    memcpy(field, &s->field, 64);
    memcpy(end, pos, 64);
    memcpy(value, folded, 64 * (size_t)codes);
    for (; lanes_left; lanes_left &= lanes_left - 1) {
        const int lane = __builtin_ctz(lanes_left);
        reader r = {(const uint8_t *)(uintptr_t)address[lane % 2][lane / 2], start[lane], 8 * (uint64_t)limit[lane]};
        for (int i = 0; i < codes; i++)
            value[i][lane] = s->coded >> lane & 1 ? next_code(&r, field[lane] - 1) : next_number(&r, field[lane]);
        end[lane] = (uint32_t)r.at;
    }
    memcpy(folded, value, 64 * (size_t)codes);
    memcpy(pos, end, 64);
}

/* Read `windows * per_window` codes in every lane, undo the folding and add up the differences. All codes of one window
 * must fit into 32 bits, and all windows into `room`. */
INLINE void read_group(lanes *s, int vectors, int windows, int per_window, int room, __m512i (*pixels)[32], int at) {
    const int codes = windows * per_window;
    __m512i folded[MOST_VECTORS][8], total[MOST_VECTORS], any[MOST_VECTORS];
    UNROLL for (int w = 0; w < windows; w++) {
        __m512i window[MOST_VECTORS], used[MOST_VECTORS], n;
        EACH_VECTOR {
            window[v] = s[v].hi;
            folded[v][w * per_window] = next_codes(&s[v], &window[v], &used[v]);
        }
        UNROLL for (int i = 1; i < per_window; i++) EACH_VECTOR {
            folded[v][w * per_window + i] = next_codes(&s[v], &window[v], &n);
            used[v] = _mm512_add_epi32(used[v], n);
        }
        EACH_VECTOR {
            total[v] = w ? _mm512_add_epi32(total[v], used[v]) : used[v];
            any[v] = w ? _mm512_or_si512(any[v], used[v]) : used[v];
            if (w + 1 < windows)
                skip(&s[v], used[v]);
        }
    }
    EACH_VECTOR {
        __m512i pos = _mm512_add_epi32(s[v].pos, total[v]);
        /* a single window may be used up to its last bit, but a shift by 32 would do nothing */
        const __mmask16 a = _mm512_cmpgt_epu32_mask(any[v], _mm512_set1_epi32(windows > 1 ? 31 : 32));
        const __mmask16 b = _mm512_cmpgt_epu32_mask(total[v], _mm512_set1_epi32(room));
        if (__builtin_expect(!_mm512_kortestz(a, b), 0)) {
            /* copies, because arrays whose address is taken would leave the registers for good */
            const lanes before = s[v];
            __m512i again[8], end = pos;
            UNROLL for (int i = 0; i < codes; i++) again[i] = folded[v][i];
            read_again(&before, a | b, codes, again, &end);
            UNROLL for (int i = 0; i < codes; i++) folded[v][i] = again[i];
            pos = end;
        }
        s[v].pos = pos;
    }
    UNROLL for (int i = 0; i < codes; i++) EACH_VECTOR {
        const __mmask16 negative = _mm512_test_epi32_mask(folded[v][i], _mm512_set1_epi32(1));
        const __m512i half = _mm512_srli_epi32(folded[v][i], 1);
        const __m512i difference = _mm512_mask_ternarylogic_epi32(half, negative, half, half, 0x55); /* ~half */
        s[v].last = _mm512_add_epi32(s[v].last, difference);
        pixels[v][at + i] = s[v].last;
    }
}

/* Read as many groups of this shape as still fit into a block of n pixels, from pixel `at` on. */
INLINE int read_groups(lanes *s, int vectors, int windows, int per_window, layout is, __m512i (*pixels)[32], int at,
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

/* Where the pixels of 16 lanes go: the first `rows` lanes each have a row, in which n pixels are left. */
typedef struct {
    int32_t *out;
    int64_t stride;
    int rows, n;
} target;

INLINE void store_row(target t, int row, __m512i pixels) {
    if (t.rows >= LANES && t.n >= 16)
        _mm512_storeu_si512(t.out + row * t.stride, pixels);
    else if (row < t.rows)
        _mm512_mask_storeu_epi32(t.out + row * t.stride, (__mmask16)(t.n >= 16 ? 0xffff : (1 << t.n) - 1), pixels);
}

/* Turn 16 steps of 16 lanes into 16 rows of 16 pixels. */
INLINE void store_rows(const __m512i *step, int bytepix, target t) {
    __m512i a[16];
    UNROLL for (int i = 0; i < 16; i += 4) {
        __m512i p[4];
        UNROLL for (int j = 0; j < 4; j++) {
            p[j] = step[i + j];
            if (bytepix == 1)
                p[j] = _mm512_and_si512(p[j], _mm512_set1_epi32(0xff));
            if (bytepix == 2) /* the lower half times 1, with its sign, plus the upper half times 0 */
                p[j] = _mm512_madd_epi16(p[j], _mm512_set1_epi32(1));
        }
        const __m512i b0 = _mm512_unpacklo_epi32(p[0], p[1]), b1 = _mm512_unpacklo_epi32(p[2], p[3]);
        const __m512i b2 = _mm512_unpackhi_epi32(p[0], p[1]), b3 = _mm512_unpackhi_epi32(p[2], p[3]);
        a[i] = _mm512_unpacklo_epi64(b0, b1);
        a[i + 1] = _mm512_unpackhi_epi64(b0, b1);
        a[i + 2] = _mm512_unpacklo_epi64(b2, b3);
        a[i + 3] = _mm512_unpackhi_epi64(b2, b3);
    }
    UNROLL for (int i = 0; i < 4; i++) {
        const __m512i b0 = _mm512_shuffle_i32x4(a[i], a[i + 4], 0x88);
        const __m512i b1 = _mm512_shuffle_i32x4(a[i + 8], a[i + 12], 0x88);
        const __m512i b2 = _mm512_shuffle_i32x4(a[i], a[i + 4], 0xDD);
        const __m512i b3 = _mm512_shuffle_i32x4(a[i + 8], a[i + 12], 0xDD);
        store_row(t, i, _mm512_shuffle_i32x4(b0, b1, 0x88));
        store_row(t, i + 4, _mm512_shuffle_i32x4(b2, b3, 0x88));
        store_row(t, i + 8, _mm512_shuffle_i32x4(b0, b1, 0xDD));
        store_row(t, i + 12, _mm512_shuffle_i32x4(b2, b3, 0xDD));
    }
}

/* Decode n_cells <= 16 * vectors cells. Lanes without a cell repeat the last one. */
INLINE int32_t decode(const bl_cell *cells, int n_cells, int vectors, layout is, int32_t block, int32_t n_px,
                      int32_t *out, bl_state *to) {
    uint32_t start[MOST_VECTORS][LANES], pos[MOST_VECTORS][LANES], limit[MOST_VECTORS][LANES];
    lanes s[MOST_VECTORS];
    EACH_VECTOR {
        uint64_t address[2][LANES / 2];
        int32_t last[LANES];
        for (int lane = 0; lane < LANES; lane++) {
            const int i = v * LANES + lane;
            const bl_cell *cell = &cells[i < n_cells ? i : n_cells - 1];
            const uint32_t byte = cell->from.bit / 8 < cell->len ? cell->from.bit / 8 : cell->len;
            address[lane % 2][lane / 2] = (uintptr_t)(cell->src + byte);
            start[v][lane] = byte;
            pos[v][lane] = cell->from.bit % 8; /* cells that start after the end have a limit of 0 and are found out */
            limit[v][lane] = cell->len - byte < LONGEST_STREAM ? cell->len - byte : LONGEST_STREAM;
            last[lane] = cell->from.last;
        }
        s[v].even = _mm512_loadu_si512(address[0]);
        s[v].odd = _mm512_loadu_si512(address[1]);
        s[v].limit = _mm512_loadu_si512(limit[v]);
        s[v].pos = _mm512_loadu_si512(pos[v]);
        s[v].last = _mm512_loadu_si512(last);
    }

    for (int32_t first = 0; first < n_px; first += block) {
        const int n = n_px - first < block ? n_px - first : block;
        __m512i pixels[MOST_VECTORS][32], widest = _mm512_setzero_si512();
        EACH_VECTOR {
            fetch(&s[v]);
            widest = _mm512_max_epu32(widest, start_block(&s[v], is));
        }
        const uint32_t most = _mm512_reduce_max_epu32(widest);
        int at = 0;
        if (most <= 4)
            at = read_groups(s, vectors, 2, 4, is, pixels, at, n);
        if (most <= 9)
            at = read_groups(s, vectors, 2, 2, is, pixels, at, n);
        if (most <= 16)
            at = read_groups(s, vectors, 3, 1, is, pixels, at, n);
        if (most <= 24)
            at = read_groups(s, vectors, 2, 1, is, pixels, at, n);
        read_groups(s, vectors, 1, 1, is, pixels, at, n);
        EACH_VECTOR {
            int32_t *rows = out + (int64_t)v * LANES * n_px + first;
            for (int i = 0; i < n; i += 16)
                store_rows(&pixels[v][i], is.bytepix, (target){rows + i, n_px, n_cells - v * LANES, n - i});
        }
    }

    int32_t status = 0, last[MOST_VECTORS][LANES];
    EACH_VECTOR {
        _mm512_storeu_si512(pos[v], s[v].pos);
        _mm512_storeu_si512(last[v], s[v].last);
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
        } else if (vectors == 3 || vectors > 4) { /* 4 is better cut into 2 and 2 */
            n = left < 3 * LANES ? (int)left : 3 * LANES;
            status |= decode(c, n, 3, is, block, n_px, rows, &to[i]);
        } else if (vectors > 1) {
            n = left < 2 * LANES ? (int)left : 2 * LANES;
            status |= decode(c, n, 2, is, block, n_px, rows, &to[i]);
        } else {
            n = (int)left;
            status |= decode(c, n, 1, is, block, n_px, rows, &to[i]);
        }
        i += n;
    }
    return status;
}
