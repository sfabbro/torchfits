/* Decodes one cell at a time, as fast as scalar code can.
 *
 * Where a code starts depends on the length of the code before it. That chain sets the speed: count zeros, shift, count
 * zeros, shift. So the inner loop holds the chain and little else, and the size of a group of codes that share one
 * fetch follows from the block's field, never from the bits themselves. Then no branch depends on the data.
 *
 * What does not fit this plan is rare and is read again, one code at a time: groups that need more bits than were
 * fetched, and cells that run past the end of a damaged stream.
 */
#include <stdbool.h>
#include <string.h>

#include "kernels.h"

#define INLINE static inline __attribute__((always_inline))

typedef struct {
    const uint8_t *src;
    uint64_t at, end; /* the next bit, and the end of the stream */
} reader;

typedef struct {
    int bytepix;
    uint32_t bits, field_bits, raw; /* width of a pixel, width of a field, and the field that announces plain numbers */
} layout;

INLINE layout layout_of(int bytepix) {
    return bytepix == 1 ? (layout){1, 8, 3, 7} : bytepix == 2 ? (layout){2, 16, 4, 15} : (layout){4, 32, 5, 26};
}

INLINE uint64_t load(const uint8_t *from) {
    uint64_t word;
    memcpy(&word, from, 8);
    return __builtin_bswap64(word);
}

INLINE uint64_t leading_zeros(uint64_t word) {
    return word ? (uint64_t)__builtin_clzll(word) : 64;
}

INLINE int32_t wrap(uint32_t value, int bytepix) {
    return bytepix == 1 ? (uint8_t)value : bytepix == 2 ? (int16_t)value : (int32_t)value;
}

/* ---- one code at a time ----------------------------------------------------------------------------------------- */

/* The next bits, left aligned: at least 57 of them, with zeros after the end of the stream. */
static uint64_t peek(const reader *r) {
    if (r->at >= r->end)
        return 0;
    const uint64_t word = load(r->src + r->at / 8) << (r->at % 8), left = r->end - r->at;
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
        r->at += leading_zeros(word);
    else
        r->at = from < r->end ? r->end : from; /* the stream ends inside the zeros */
    const uint32_t zeros = (uint32_t)(r->at++ - from);
    return zeros << low_bits | next_number(r, low_bits);
}

static void decode_slowly(const bl_cell *cell, layout is, int32_t block, int32_t n_px, int32_t *out, bl_state *to) {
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
}

/* ---- groups of codes -------------------------------------------------------------------------------------------- */

typedef struct {
    const uint8_t *src;
    uint64_t len, byte; /* the length of the stream, and the next byte to load */
    uint64_t bits;      /* the next bits, left aligned */
    int64_t valid;      /* how many of them are known */
} window;

/* Afterwards at least 56 bits are valid. A load never starts after the end, so it stays inside the padding. */
INLINE void refill(window *w) {
    w->bits |= load(w->src + (w->byte < w->len ? w->byte : w->len)) >> w->valid;
    w->byte += (uint64_t)(63 - w->valid) / 8;
    w->valid |= 56;
}

INLINE uint32_t take(window *w, uint32_t bits) {
    const uint32_t number = (uint32_t)(w->bits >> (64 - bits));
    w->bits <<= bits;
    w->valid -= bits;
    return number;
}

INLINE window start(const uint8_t *src, uint64_t len, uint64_t bit) {
    window w = {src, len, bit / 8, 0, 0};
    refill(&w);
    w.bits <<= bit % 8;
    w.valid -= (int64_t)(bit % 8);
    return w;
}

INLINE uint64_t position(const window *w) {
    return 8 * w->byte - (uint64_t)w->valid;
}

/* Read `size` codes. Each is written together with the one in front of its low bits, and unfold() takes that off. */
INLINE void read_group(window *w, int size, uint32_t field, uint32_t *folded) {
    refill(w);
    const uint64_t from = position(w);
    uint64_t bits = w->bits;
    int64_t valid = w->valid - (int64_t)size * field;
#pragma GCC unroll 8
    for (int i = 0; i < size; i++) {
        const uint64_t zeros = leading_zeros(bits);
        folded[i] = (uint32_t)(bits >> ((64 - field - zeros) & 63)) + (uint32_t)(zeros << (field - 1));
        bits = bits << field << (zeros & 63);
        valid -= (int64_t)zeros;
    }
    w->bits = bits;
    w->valid = valid;
    if (__builtin_expect(valid < 0, 0)) {
        reader r = {w->src, from, 8 * w->len};
        for (int i = 0; i < size; i++)
            folded[i] = next_code(&r, field - 1) + (1u << (field - 1));
        *w = start(w->src, w->len, r.at);
    }
}

INLINE void read_codes(window *w, int size, uint32_t field, int32_t n, uint32_t *folded) {
    int32_t i = 0;
    for (; i + size <= n; i += size)
        read_group(w, size, field, folded + i);
    for (; i < n; i++)
        read_group(w, 1, field, folded + i);
}

/* Turn folded differences into pixels, in place. Two loops, because the compiler can vectorize the first. */
INLINE int32_t unfold(int32_t last, uint32_t offset, int bytepix, int32_t n, int32_t *out) {
    for (int32_t i = 0; i < n; i++) {
        const uint32_t folded = (uint32_t)out[i] - offset;
        out[i] = (int32_t)((folded >> 1) ^ (0 - (folded & 1)));
    }
#pragma GCC unroll 8
    for (int32_t i = 0; i < n; i++)
        out[i] = last = wrap((uint32_t)last + (uint32_t)out[i], bytepix);
    return last;
}

/* Returns whether the stream was long enough. */
INLINE bool decode(const bl_cell *cell, int bytepix, int32_t block, int32_t n_px, int32_t *out, bl_state *to) {
    const layout is = layout_of(bytepix);
    window w = start(cell->src, cell->len, cell->from.bit);
    int32_t last = wrap((uint32_t)cell->from.last, bytepix);

    for (int32_t at = 0; at < n_px; at += block) {
        const int32_t n = n_px - at < block ? n_px - at : block;
        uint32_t *folded = (uint32_t *)out + at;
        refill(&w);
        const uint32_t field = take(&w, is.field_bits);
        if (field == 0) {
            for (int32_t i = 0; i < n; i++)
                out[at + i] = last;
            continue;
        }
        if (field == is.raw) {
            for (int32_t i = 0; i < n; i++) {
                refill(&w);
                folded[i] = take(&w, is.bits);
            }
        } else if (field <= 4) {
            read_codes(&w, 8, field, n, folded);
        } else if (field <= 9) {
            read_codes(&w, 4, field, n, folded);
        } else if (field <= 14) {
            read_codes(&w, 3, field, n, folded);
        } else {
            read_codes(&w, 1, field, n, folded);
        }
        last = unfold(last, field == is.raw ? 0 : 1u << (field - 1), bytepix, n, out + at);
    }
    *to = (bl_state){(uint32_t)position(&w), last};
    return position(&w) <= 8 * w.len;
}

int32_t rice_cells(const bl_cell *cells, int64_t n_cells, int32_t bytepix, int32_t block, int32_t n_px, int32_t *out,
                   bl_state *to) {
    int32_t status = 0;
    for (int64_t i = 0; i < n_cells; i++) {
        int32_t *row = out + i * n_px;
        const bool complete = bytepix == 1   ? decode(&cells[i], 1, block, n_px, row, &to[i])
                              : bytepix == 2 ? decode(&cells[i], 2, block, n_px, row, &to[i])
                                             : decode(&cells[i], 4, block, n_px, row, &to[i]);
        if (!complete) { /* the padding was read as data, so decode again without it */
            decode_slowly(&cells[i], layout_of(bytepix), block, n_px, row, &to[i]);
            status = -1;
        }
    }
    return status;
}
