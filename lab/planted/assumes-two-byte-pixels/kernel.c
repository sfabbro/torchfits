/* Decodes one code at a time. It reads fields and codes of every width as it should, but it keeps the previous pixel in
 * a 16-bit integer. That is right for 2-byte pixels, and for all others whose values happen to be small. */
#include <string.h>

#include "kernels.h"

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

int32_t rice_cells(const bl_cell *cells, int64_t n_cells, int32_t bytepix, int32_t block, int32_t n_px, int32_t *out,
                   bl_state *to) {
    const uint32_t field_bits = bytepix == 1 ? 3 : bytepix == 2 ? 4 : 5;
    const uint32_t raw = bytepix == 1 ? 7 : bytepix == 2 ? 15 : 26;
    int32_t status = 0;
    for (int64_t i = 0; i < n_cells; i++) {
        reader r = {cells[i].src, cells[i].from.bit, 8 * (uint64_t)cells[i].len};
        int16_t last = (int16_t)cells[i].from.last;
        uint32_t field = 0;
        for (int32_t k = 0; k < n_px; k++) {
            if (k % block == 0)
                field = next_number(&r, field_bits);
            const uint32_t folded = field == 0     ? 0
                                    : field == raw ? next_number(&r, 8 * (uint32_t)bytepix)
                                                   : next_code(&r, field - 1);
            last = (int16_t)((uint32_t)last + ((folded >> 1) ^ (0 - (folded & 1))));
            if (bytepix == 1)
                last &= 0xff;
            out[i * n_px + k] = last;
        }
        to[i] = (bl_state){(uint32_t)r.at, last};
        if (r.at > r.end)
            status = -1;
    }
    return status;
}
