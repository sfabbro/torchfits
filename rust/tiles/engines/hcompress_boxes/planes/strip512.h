// The inverse transform of a strip for processors like Ice Lake. It can do 32-bit numbers without smoothing.

// How the bits of a number come out of the planes. A number takes 1, 2 or 4 bytes, and its highest bit is the sign. For
// each byte of 64 numbers, one shuffle brings the bits of 8 neighbours together, and one product of bit matrices turns
// them around. Bits that no plane provides copy the sign. `fill` is their sum, and the negation takes it away again.
typedef struct {
    int bytes; // 0: this file cannot do it
    __m512i fill;
    __m512i less;    // the numbers come out too large by so many bits
    __m512i from[4]; // for each byte, the lowest first, its shuffle
    size_t group[4]; // and the way from the first group to the one that has its bits
} recipe;

static void arrange(const layout *t, const quarter *q, int64_t scale, recipe *r) {
    const int p = q->planes, groups = q->used / 8 + 1;
    r->bytes = p < 8 ? 1 : p < 16 ? 2 : 4;
    // Several groups are a byte of the numbers each, if the numbers start right below the sign
    const int shift = groups > 1 ? 8 * r->bytes - 1 - p : 0;
    // `fetch` multiplies with 16 bits, and takes the sign from before. No product can be larger than 31 bits then
    const int is_small = scale < 1 << 15 && scale << p <= 1ll << 31;
    if (!is_small || (groups > 1 && q->plane_of[q->used] != p - q->used)) {
        r->bytes = 0;
        return;
    }
    uint32_t fill = 0x80u << (8 * r->bytes - 8);
    int slot[32]; // of each bit. The sign is in slot 0
    memset(slot, 0, sizeof slot);
    for (int i = 1; i <= q->used; i++)
        slot[q->plane_of[i] + shift] = i;
    // Columns 8c to 8c + 7 are byte 7 - c of a word. The order for two and four bytes suits the unpacking that follows
    const __m512i ones = _mm512_set1_epi64(0x0101010101010101);
    const __m512i order = _mm512_mullo_epi64(ones, r->bytes == 1 ? _mm512_set_epi64(0, 1, 2, 3, 4, 5, 6, 7)
                                                                 : _mm512_set_epi64(0, 4, 1, 5, 2, 6, 3, 7));
    for (int byte = 0; byte < r->bytes; byte++) {
        const int g = groups > 1 && r->bytes - 1 - byte < groups ? r->bytes - 1 - byte : 0;
        u64 from = 0;
        for (int i = 0; i < 8; i++) {
            const int bit = 8 * byte + i, empty = !slot[bit];
            from |= (u64)(8 * (empty && g ? 7 - i : slot[bit] % 8)) << (56 - 8 * i);
            fill |= empty && !g ? 1u << bit : 0;
        }
        r->group[byte] = (size_t)g * t->cells * 8;
        r->from[byte] = _mm512_add_epi8(_mm512_set1_epi64((long long)from), order);
    }
    r->fill = r->bytes == 1   ? _mm512_set1_epi8((char)fill)
              : r->bytes == 2 ? _mm512_set1_epi16((short)fill)
                              : _mm512_set1_epi32((int)fill);
    r->less = r->bytes == 2 ? _mm512_set1_epi16((short)shift) : _mm512_set1_epi32(shift);
}

// Times a scale, and then to the nearest multiple of a unit. Halves go away from zero: negative numbers lose 1 before.
typedef struct {
    int idle; // nothing to do
    __m512i both, scale, minus, half, unit;
} rounding;

ALWAYS rounding rounding_to(int unit, int32_t scale) {
    const int loss = unit > 1;
    return (rounding){unit == 1 && scale == 1,  _mm512_set1_epi32(scale | loss << 16), _mm512_set1_epi32(scale),
                      _mm512_set1_epi32(-loss), _mm512_set1_epi32(unit >> 1),          _mm512_set1_epi32(-unit)};
}

// One kind of difference in the rows of a strip.
typedef struct {
    const recipe *how;
    const u64 *line, *nz; // the cell in this row: its planes in the first group, and which numbers are not zero
    unsigned s;
    u64 mask;
    __m512i start, keep;
} feed;

ALWAYS feed feed_of(const source *d, const recipe *r) {
    return (feed){r,
                  d->q->bits + d->cell * 8,
                  d->q->nz + d->cell,
                  d->s,
                  d->mask,
                  _mm512_set1_epi64(d->s),
                  _mm512_set1_epi64((long long)d->mask)};
}
ALWAYS void step(feed *f, size_t stride) {
    f->line += stride * 8;
    f->nz += stride;
}
ALWAYS u64 nonzero(const feed *f) {
    return join(f->nz[0], f->nz[1], f->s) & f->mask;
}

// Byte i of the numbers of a row.
ALWAYS __m512i byte_of(const feed *f, int i) {
    return turn(f->line + f->how->group[i], f->start, f->keep, f->how->from[i]);
}

// The differences of 16 * vectors blocks.
ALWAYS void fetch(const feed *f, const rounding *r, int vectors, __m512i v[4]) {
    const recipe *const how = f->how;
    const int bytes = how->bytes;
    const __m512i b0 = byte_of(f, 0);
    if (bytes == 1) {
        const __m512i a = _mm512_mask_sub_epi8(b0, _mm512_movepi8_mask(b0), how->fill, b0);
        v[0] = _mm512_cvtepi8_epi32(_mm512_castsi512_si128(a));
        v[1] = _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(a, 1));
        v[2] = _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(a, 2));
        v[3] = _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(a, 3));
    } else if (bytes == 2) {
        const __m512i b1 = byte_of(f, 1);
        for (int i = 0; i < 2 && 2 * i < vectors; i++) {
            __m512i a = i ? _mm512_unpackhi_epi8(b0, b1) : _mm512_unpacklo_epi8(b0, b1);
            a = _mm512_srav_epi16(_mm512_mask_sub_epi16(a, _mm512_movepi16_mask(a), how->fill, a), how->less);
            v[2 * i] = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a));
            v[2 * i + 1] = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a, 1));
        }
    } else {
        const __m512i b1 = byte_of(f, 1), b2 = byte_of(f, 2), b3 = byte_of(f, 3);
        const __m512i first = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
        const __m512i second = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
        for (int i = 0; i < 2 && 2 * i < vectors; i++) {
            const __m512i low = i ? _mm512_unpackhi_epi8(b0, b1) : _mm512_unpacklo_epi8(b0, b1);
            const __m512i high = i ? _mm512_unpackhi_epi8(b2, b3) : _mm512_unpacklo_epi8(b2, b3);
            const __m512i p = _mm512_unpacklo_epi16(low, high), q = _mm512_unpackhi_epi16(low, high);
            v[2 * i] = _mm512_permutex2var_epi64(p, first, q);
            v[2 * i + 1] = _mm512_permutex2var_epi64(p, second, q);
        }
        for (int i = 0; i < vectors; i++)
            v[i] =
                _mm512_srav_epi32(_mm512_mask_sub_epi32(v[i], _mm512_movepi32_mask(v[i]), how->fill, v[i]), how->less);
    }
    if (r->idle)
        return;
    for (int i = 0; i < vectors && bytes < 4; i++) // the upper half of v is its sign
        v[i] = _mm512_madd_epi16(v[i], r->both);
    for (int i = 0; i < vectors && bytes == 4; i++)
        v[i] = _mm512_add_epi32(_mm512_mullo_epi32(v[i], r->scale),
                                _mm512_and_si512(_mm512_srai_epi32(v[i], 31), r->minus));
    for (int i = 0; i < vectors; i++)
        v[i] = _mm512_and_si512(_mm512_add_epi32(v[i], r->half), r->unit);
}

ALWAYS void store(int32_t *to, __mmask16 part, __m512i v) {
    if (part == 0xffff)
        _mm512_storeu_si512(to, v);
    else
        _mm512_mask_storeu_epi32(to, part, v);
}

ALWAYS void strip_of(const layout *t, const strip *s, const recipe *const how[3], int vectors) {
    feed fx = feed_of(&s->d[0], how[0]), fy = feed_of(&s->d[1], how[1]), fc = feed_of(&s->d[2], how[2]);
    const rounding rx = rounding_to(2 << s->k, (int32_t)s->scale), rc = rounding_to(1 << s->k, (int32_t)s->scale);
    const __m512i bit0 = _mm512_set1_epi32(1 << s->k), bit1 = _mm512_set1_epi32(2 << s->k),
                  zero = _mm512_setzero_si512();
    const __m512i shift = _mm512_set1_epi32(s->k ? 1 : 2);
    const __m512i zip_low = _mm512_set_epi32(23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
    const __m512i zip_high = _mm512_add_epi32(zip_low, _mm512_set1_epi32(8));
    const int from = max(s->left, 0), end = min(s->left + s->width, 2 * s->n);
    const unsigned __int128 wanted = ~(unsigned __int128)0 >> (128 - end) >> from << from;
    __mmask16 part[8]; // the pixels of each vector that are wanted
    memcpy(part, &wanted, 16);
    int32_t nowhere[128];
    const int32_t *h = s->sums;
    for (int row = 0; row < s->rows;
         row++, h += s->up, step(&fx, t->stride), step(&fy, t->stride), step(&fc, t->stride)) {
        if (row == s->whole) {
            fx.mask = fc.mask = 0;
            fx.keep = fc.keep = zero;
        }
        int32_t *out[2];
        for (int i = 0; i < 2; i++) {
            const int y = 2 * row + i - s->top;
            out[i] = y >= 0 && y < s->height ? (int32_t *)s->out + y * s->pitch - s->left : nowhere;
        }
        const u64 found = nonzero(&fx) | nonzero(&fy) | nonzero(&fc);
        __m512i vx[4], vy[4], vc[4], p[4];
        if (found) {
            fetch(&fx, &rx, vectors, vx);
            fetch(&fy, &rx, vectors, vy);
            fetch(&fc, &rc, vectors, vc);
        }
        for (int i = 0; i < vectors; i++) {
            const __m512i h0 = _mm512_loadu_si512(h + 16 * i);
            if (!found) {
                p[0] = p[1] = p[2] = p[3] = _mm512_srav_epi32(h0, shift);
            } else {
                // see split() in inverse.h
                __m512i hx = vx[i], hy = vy[i];
                const __m512i hc = vc[i];
                const __mmask16 low = _mm512_test_epi32_mask(hc, bit0);
                hx = _mm512_mask_sub_epi32(hx, low, hx,
                                           _mm512_mask_sub_epi32(bit0, _mm512_movepi32_mask(hx), zero, bit0));
                hy = _mm512_mask_sub_epi32(hy, low, hy,
                                           _mm512_mask_sub_epi32(bit0, _mm512_movepi32_mask(hy), zero, bit0));
                const __m512i low1 = _mm512_and_si512(_mm512_ternarylogic_epi32(hc, hx, hy, 0x96), bit1);
                __m512i v = _mm512_sub_epi32(h0, low1);
                v = _mm512_mask_add_epi32(v, low, v, bit0);
                v = _mm512_mask_add_epi32(v, _kandn_mask16(low, _mm512_movepi32_mask(h0)), h0, low1);
                const __m512i a = _mm512_sub_epi32(v, hx), b = _mm512_add_epi32(v, hx);
                const __m512i c = _mm512_sub_epi32(hy, hc), d = _mm512_add_epi32(hy, hc);
                p[0] = _mm512_srav_epi32(_mm512_sub_epi32(a, c), shift);
                p[1] = _mm512_srav_epi32(_mm512_add_epi32(a, c), shift);
                p[2] = _mm512_srav_epi32(_mm512_sub_epi32(b, d), shift);
                p[3] = _mm512_srav_epi32(_mm512_add_epi32(b, d), shift);
            }
            for (int j = 0; j < 2; j++) {
                int32_t *const to = out[j] + 32 * i;
                const __m512i left = p[2 * j], right = p[2 * j + 1];
                store(to, part[2 * i], _mm512_permutex2var_epi32(left, zip_low, right));
                store(to + 16, part[2 * i + 1], _mm512_permutex2var_epi32(left, zip_high, right));
            }
        }
    }
}

static NOINLINE void strip512(const layout *t, const strip *s, const recipe *x, const recipe *y, const recipe *c) {
    const recipe *const how[3] = {x, y, c};
    switch ((s->n + 15) / 16) { // four copies, because everything stays in registers when the number is known
    case 1:
        strip_of(t, s, how, 1);
        break;
    case 2:
        strip_of(t, s, how, 2);
        break;
    case 3:
        strip_of(t, s, how, 3);
        break;
    default:
        strip_of(t, s, how, 4);
    }
}
