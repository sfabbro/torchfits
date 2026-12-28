/* The reference for rice_cells: RICE_1 as section 10.4.1 of the FITS standard 4.0 defines it, one bit at a time.
 *
 * A stream is the first pixel as a plain number, and then blocks of pixels. Each block starts with a field that says
 * how its differences are stored:
 *
 *     field           each difference is
 *     0               absent: every pixel equals the one before
 *     1 .. raw - 1    a code: some zeros, a one that ends them, and field - 1 low bits
 *     raw             a plain number, as wide as a pixel
 *
 * The standard writes FS for field - 1. Differences are folded, so that small ones stay small whatever their sign:
 * 0, -1, 1, -2, 2 are stored as 0, 1, 2, 3, 4.
 */
#include <stdbool.h>

#include "kernels.h"

typedef struct {
    const uint8_t *src;
    uint64_t at, end; /* the next bit, and the end of the stream */
} reader;

static uint32_t next_bit(reader *r) {
    const uint32_t bit = r->at < r->end ? r->src[r->at / 8] >> (7 - r->at % 8) & 1 : 0;
    r->at++;
    return bit;
}

static uint32_t next_number(reader *r, uint32_t bits) {
    uint32_t number = 0;
    for (uint32_t i = 0; i < bits; i++)
        number = number << 1 | next_bit(r);
    return number;
}

static uint32_t next_code(reader *r, uint32_t low_bits) {
    uint32_t zeros = 0;
    while (next_bit(r) == 0 && r->at <= r->end) /* no one follows after the end */
        zeros++;
    const uint32_t high = zeros << low_bits;
    return high | next_number(r, low_bits);
}

/* The value that a pixel of this width holds after wrapping around. */
static int32_t wrap(uint32_t value, int32_t bytepix) {
    return bytepix == 1 ? (uint8_t)value : bytepix == 2 ? (int16_t)value : (int32_t)value;
}

/* Returns whether the stream was long enough. */
static bool decode(const bl_cell *cell, int32_t bytepix, int32_t block, int32_t n_px, int32_t *out, bl_state *to) {
    const uint32_t field_bits = bytepix == 1 ? 3 : bytepix == 2 ? 4 : 5;
    const uint32_t raw = bytepix == 1 ? 7 : bytepix == 2 ? 15 : 26;
    reader r = {cell->src, cell->from.bit, 8 * (uint64_t)cell->len};
    int32_t last = cell->from.last;
    uint32_t field = 0;

    for (int32_t i = 0; i < n_px; i++) {
        if (i % block == 0)
            field = next_number(&r, field_bits);
        const uint32_t folded = field == 0     ? 0
                                : field == raw ? next_number(&r, 8 * (uint32_t)bytepix)
                                               : next_code(&r, field - 1);
        const uint32_t difference = folded & 1 ? ~(folded >> 1) : folded >> 1;
        last = wrap((uint32_t)last + difference, bytepix);
        out[i] = last;
    }
    *to = (bl_state){(uint32_t)r.at, last};
    return r.at <= r.end;
}

int32_t rice_cells(const bl_cell *cells, int64_t n_cells, int32_t bytepix, int32_t block, int32_t n_px, int32_t *out,
                   bl_state *to) {
    int32_t status = 0;
    for (int64_t i = 0; i < n_cells; i++)
        if (!decode(&cells[i], bytepix, block, n_px, out + i * n_px, &to[i]))
            status = -1;
    return status;
}
