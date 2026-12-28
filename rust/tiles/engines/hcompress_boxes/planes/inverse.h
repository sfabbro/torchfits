// The inverse transform for one width of numbers. kernel.c includes this file twice: `num` has 32 or 64 bits.
//
// Numbers may overflow, and wrap around then. So this file needs -fwrapv.

static inline num NAME(least)(num a, num b) {
    return a < b ? a : b;
}
static inline num NAME(most)(num a, num b) {
    return a > b ? a : b;
}
static inline num NAME(clamp)(num v, num low, num high) {
    return NAME(most)(NAME(least)(v, high), low);
}
// The nearest multiple of `unit`, a power of two. Halves go away from zero.
static inline num NAME(nearest)(num v, num unit) {
    return (v + (unit >> 1) - ((v < 0) & (unit > 1))) & -unit;
}
// v moved towards zero by `step`.
static inline num NAME(towards_zero)(num v, num step) {
    return v < 0 ? v + step : v - step;
}

// What the slots of a quarter are worth. All bits of a number side by side, the sign first, are cut into pieces where
// planes are missing between them. Most quarters have one piece.
typedef struct {
    int sign, spare; // the position of the sign, counted from the highest bit, and the empty slots at the end
    int pieces;
    unum mask[32], factor[32];
} NAME(worth);

static void NAME(weigh)(const quarter *q, num scale, NAME(worth) * w) {
    w->sign = 8 * (int)sizeof(num) - 8 - q->used / 8 * 8;
    w->spare = 7 - q->used % 8;
    w->pieces = 0;
    for (int end = q->used, start; end > 0; end = start) {
        for (start = end - 1; start > 0 && q->plane_of[start] == q->plane_of[start + 1] + 1;)
            start--;
        w->mask[w->pieces] = (((unum)1 << (end - start)) - 1) << (q->used - end);
        w->factor[w->pieces++] = (unum)scale << (q->plane_of[end] - (q->used - end));
    }
}

// The blocks in a row of a strip whose difference of one kind is not zero.
static inline u64 NAME(found)(const layout *t, const source *d, int row) {
    const u64 *nz = d->q->nz + d->cell + (size_t)row * t->stride;
    return join(nz[0], nz[1], d->s) & d->mask;
}

// The first n differences of one kind in a row of a strip.
static void NAME(numbers)(const layout *t, const source *d, const NAME(worth) * w, int row, int n, unum v[64]) {
    const u64 *group = d->q->bits + (d->cell + (size_t)row * t->stride) * 8;
    unum all[64];
    for (int g = 0; g <= d->q->used / 8; g++, group += t->cells * 8) {
        uint8_t byte[64];
        turn_around(group, d->s, d->mask, byte);
        for (int i = 0; i < n; i++)
            all[i] = (g ? all[i] << 8 : 0) | byte[i];
    }
    for (int p = 0; p < w->pieces; p++)
        for (int i = 0; i < n; i++) {
            const unum minus = (unum)((num)(all[i] << w->sign) >> (8 * sizeof(num) - 1));
            v[i] = (p ? v[i] : 0) + ((all[i] >> w->spare & w->mask[p]) * w->factor[p] ^ minus) - minus;
        }
}

// Moves a difference towards the slope that its surroundings suggest, by at most `limit`. `unit` times the difference
// has the scale of `slope`.
static inline num NAME(adjust)(num v, num slope, num low, num high, num unit, num limit) {
    const num step = NAME(clamp)(slope, low, high) - v * unit;
    return low < high ? v + NAME(clamp)(step / unit, -limit, limit) : v;
}

// Smoothing changes the differences of a row of blocks, so that they fit the sums of the neighbours. h points to the
// sums of the row, and the sums of the next row are `up` further. A block at an edge has no neighbour to compare with:
// only the blocks from `start` to `end` - 1 have one on both sides, and only an inner row has one above and below.
static NOINLINE void NAME(smooth)(const num *h, ptrdiff_t up, int inner, int start, int end, int n, num limit, num *x,
                                  num *y, num *c) {
    for (int i = 0; i < n && inner; i++) {
        const num above = h[i] - h[i - up], below = h[i + up] - h[i];
        x[i] = NAME(adjust)(x[i], h[i + up] - h[i - up], NAME(least)(NAME(most)(above, below), 0) * 4,
                            NAME(most)(NAME(least)(above, below), 0) * 4, 8, limit);
    }
    for (int i = start; i < end; i++) {
        const num left = h[i] - h[i - 1], right = h[i + 1] - h[i];
        y[i] = NAME(adjust)(y[i], h[i + 1] - h[i - 1], NAME(least)(NAME(most)(left, right), 0) * 4,
                            NAME(most)(NAME(least)(left, right), 0) * 4, 8, limit);
    }
    for (int i = start; i < end && inner; i++) {
        // rising towards larger y and x, falling towards larger y, falling towards larger x, falling towards both
        const num p = h[i + up + 1] - h[i], q = h[i] - h[i + up - 1], r = h[i] - h[i - up + 1],
                  s = h[i - up - 1] - h[i];
        const num u = x[i] * 2, v = y[i] * 2;
        const num high = NAME(least)(NAME(least)(NAME(most)(p, 0) - u - v, NAME(most)(q, 0) + u - v),
                                     NAME(least)(NAME(most)(r, 0) - u + v, NAME(most)(s, 0) + u + v));
        const num low = NAME(most)(NAME(most)(NAME(least)(p, 0) - u - v, NAME(least)(q, 0) + u - v),
                                   NAME(most)(NAME(least)(r, 0) - u + v, NAME(least)(s, 0) + u + v));
        const num slope = h[i + up + 1] + h[i - up - 1] - h[i - up + 1] - h[i + up - 1];
        c[i] = NAME(adjust)(c[i], slope, low * 16, high * 16, 64, limit);
    }
}

// Turns the sums and differences of a strip into pixels. It has many simple loops, because compilers turn those into
// vectors, and works on whole vectors.
static NOINLINE void NAME(split)(const layout *t, const strip *s) {
    const num bit0 = (num)1 << s->k, bit1 = (num)2 << s->k, limit = (num)s->limit;
    const int shift = s->k ? 1 : 2, n = (s->n + 15) / 16 * 16;
    const int left = max(s->left, 0), width = min(s->left + s->width, 2 * s->n) - left;
    const num *h = s->sums;
    static const num none[64];
    source d[3];
    NAME(worth) worth[3];
    memcpy(d, s->d, sizeof d);
    for (int i = 0; i < 3; i++)
        NAME(weigh)(d[i].q, (num)s->scale, &worth[i]);
    for (int row = 0; row < s->rows; row++, h += s->up) {
        num v[3][64], line[2][128];
        const num *from[3];
        u64 any = (u64)limit;
        if (row == s->whole)
            d[0].mask = d[2].mask = 0;
        for (int i = 0; i < 3; i++) {
            const u64 found = NAME(found)(t, &d[i], row);
            any |= found;
            from[i] = v[i];
            if (found)
                NAME(numbers)(t, &d[i], &worth[i], row, n, (unum *)v[i]);
            else if (limit)
                memset(v[i], 0, sizeof v[i]);
            else
                from[i] = none;
        }
        if (limit) {
            const int inner = s->y + row > 0 && s->y + row < s->ys - 1, end = min(s->n, s->xs - 1 - s->x);
            NAME(smooth)(h, s->up, inner, s->x == 0, end, s->n, limit, v[0], v[1], v[2]);
        }
        const num *const x = from[0], *const y = from[1], *const c = from[2];
        for (int i = 0; i < n && !any; i++) // the sums are all there is
            line[0][2 * i] = line[0][2 * i + 1] = line[1][2 * i] = line[1][2 * i + 1] = h[i] >> shift;
        for (int i = 0; i < n && any; i++) {
            // The compressor drops the lowest bits of h0, hx and hy, because they follow from the other bits
            const num hc = NAME(nearest)(c[i], bit0), low0 = hc & bit0;
            const num hx = NAME(towards_zero)(NAME(nearest)(x[i], bit1), low0);
            const num hy = NAME(towards_zero)(NAME(nearest)(y[i], bit1), low0);
            const num low1 = (hc ^ hx ^ hy) & bit1, h0 = h[i] + ((h[i] < 0 && !low0) ? low1 : low0 - low1);
            line[0][2 * i] = (h0 - hx - hy + hc) >> shift;
            line[0][2 * i + 1] = (h0 - hx + hy - hc) >> shift;
            line[1][2 * i] = (h0 + hx - hy - hc) >> shift;
            line[1][2 * i + 1] = (h0 + hx + hy + hc) >> shift;
        }
        for (int i = max(s->top - 2 * row, 0); i < min(s->top + s->height - 2 * row, 2); i++) {
            const ptrdiff_t to = (2 * row + i - s->top) * s->pitch + left - s->left;
            if (s->k || sizeof(num) == sizeof(int32_t))
                memcpy((num *)s->out + to, line[i] + left, (size_t)width * sizeof(num));
            else
                for (int j = 0; j < width; j++)
                    ((int32_t *)s->out)[to + j] = (int32_t)line[i][left + j];
        }
    }
}

// From the top of the pyramid down to the box. `sum` is the sum of all pixels, and `pictures` is memory.
static void NAME(inverse)(const layout *t, const bl_box *b, const area *blocks, int levels, int64_t sum, int64_t scale,
                          int64_t limit, num *pictures) {
    num *sums = pictures, *next = pictures + 64;
    ptrdiff_t up = 0;
    sums[0] = NAME(nearest)((num)((u64)sum * (u64)scale), (num)2 << levels);
#ifdef STRIP512
    recipe how[4];
    for (int i = 0; i < 4; i++)
        arrange(t, &t->q[i], scale, &how[i]);
#endif
    for (int k = levels - 1; k >= 0; k--) {
        const area a = blocks[k];
        const int ys = shrink(b->rows, k + 1), xs = shrink(b->cols, k + 1);         // all blocks,
        const int lower = shrink(b->rows, k) - ys, right = shrink(b->cols, k) - xs; // and those with both halves
        const int rows = a.y1 - a.y0 + 1, n = a.x1 - a.x0 + 1;
        const int qx = k ? 0 : 2, qy = k ? 0 : 1, qc = k ? 0 : 3, dy = k ? ys : 0, dx = k ? xs : 0;
        const ptrdiff_t pitch = k ? wide_row(n) : b->pitch;
        for (int x = a.x0; x <= a.x1; x += 64) {
            strip s;
            s.k = k;
            s.n = min(a.x1 - x + 1, 64);
            s.rows = rows;
            s.whole = lower - a.y0;
            s.x = x;
            s.y = a.y0;
            s.d[0] = source_at(t, qx, a.y0 + dy, x, s.n);
            s.d[1] = source_at(t, qy, a.y0, x + dx, min(s.n, right - x));
            s.d[2] = source_at(t, qc, a.y0 + dy, x + dx, min(s.n, right - x));
            s.xs = xs;
            s.ys = ys;
            s.sums = sums + x - a.x0;
            s.up = up;
            s.out = k ? (void *)next : (void *)b->out;
            s.pitch = pitch;
            s.top = k ? 0 : b->y - 2 * a.y0;
            s.left = (k ? 0 : b->x - 2 * a.x0) - 2 * (x - a.x0);
            s.height = k ? 2 * rows : b->height;
            s.width = k ? 2 * n : b->width;
            s.scale = scale;
            s.limit = limit;
#ifdef STRIP512
            if (!limit && how[qx].bytes && how[qy].bytes && how[qc].bytes) {
                strip512(t, &s, &how[qx], &how[qy], &how[qc]);
                continue;
            }
#endif
            NAME(split)(t, &s);
        }
        if (k) {
            sums = next + (blocks[k - 1].y0 - 2 * a.y0) * pitch + blocks[k - 1].x0 - 2 * a.x0;
            up = pitch;
            next += 2 * rows * pitch;
        }
    }
}
