// Everything that depends on the width of a coefficient. kernel.c includes this file once for 32 bits and once for 64.
//
// The numbers may overflow, in damaged tiles and in very bright and large ones. CFITSIO lets them wrap around, and so
// does this file. It has to be compiled with -fwrapv.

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
    return (v + (v >= 0 ? unit / 2 : unit > 1 ? unit / 2 - 1 : 0)) & -unit;
}

// v moved towards zero by `step`.
static inline num NAME(towards_zero)(num v, num step) {
    return v >= 0 ? v - step : v + step;
}

// Move a difference towards the slope that its surroundings suggest, by at most `limit`. `unit` times the difference
// has the scale of `slope`.
static inline num NAME(adjust)(num v, num slope, num low, num high, num unit, num limit) {
    if (low >= high)
        return v;
    const num step = NAME(clamp)(slope, low, high) - v * unit;
    return v + NAME(clamp)(step / unit, -limit, limit);
}

// Smoothing changes the differences of one block, so that it fits the sums of its eight neighbours. h points to the sum
// of the block, and the sums of the next row are w further. A block at an edge has no neighbour to compare with.
static void NAME(smooth)(const num *h, int w, int inner_y, int inner_x, num limit, num *hx, num *hy, num *hc) {
    if (inner_y) {
        const num up = h[0] - h[-w], down = h[w] - h[0];
        *hx = NAME(adjust)(*hx, h[w] - h[-w], NAME(least)(NAME(most)(up, down), 0) * 4,
                           NAME(most)(NAME(least)(up, down), 0) * 4, 8, limit);
    }
    if (inner_x) {
        const num left = h[0] - h[-1], right = h[1] - h[0];
        *hy = NAME(adjust)(*hy, h[1] - h[-1], NAME(least)(NAME(most)(left, right), 0) * 4,
                           NAME(most)(NAME(least)(left, right), 0) * 4, 8, limit);
    }
    if (inner_y && inner_x) {
        // rising towards larger y and x, falling towards larger y, falling towards larger x, falling towards both
        const num a = h[w + 1] - h[0], b = h[0] - h[w - 1], c = h[0] - h[-w + 1], d = h[-w - 1] - h[0];
        const num x = *hx * 2, y = *hy * 2;
        const num high = NAME(least)(NAME(least)(NAME(most)(a, 0) - x - y, NAME(most)(b, 0) + x - y),
                                     NAME(least)(NAME(most)(c, 0) - x + y, NAME(most)(d, 0) + x + y));
        const num low = NAME(most)(NAME(most)(NAME(least)(a, 0) - x - y, NAME(least)(b, 0) + x - y),
                                   NAME(most)(NAME(least)(c, 0) - x + y, NAME(least)(d, 0) + x + y));
        *hc = NAME(adjust)(*hc, h[w + 1] + h[-w - 1] - h[-w + 1] - h[w - 1], low * 16, high * 16, 64, limit);
    }
}

// Turn one sum and three differences of level k back into four pixels. The compressor dropped the lowest bits of h0, hx
// and hy, because they follow from the bits of hc and from each other.
static inline void NAME(split)(num h0, num hx, num hy, num hc, int k, num pixel[4]) {
    const num bit0 = (num)1 << k, bit1 = (num)2 << k;
    const int shift = k == 0 ? 2 : 1;
    hc = NAME(nearest)(hc, bit0);
    const num low0 = hc & bit0;
    hx = NAME(towards_zero)(NAME(nearest)(hx, bit1), low0);
    hy = NAME(towards_zero)(NAME(nearest)(hy, bit1), low0);
    const num low1 = (hc ^ hx ^ hy) & bit1;
    h0 = h0 < 0 && low0 == 0 ? h0 + low1 : h0 + low0 - low1;
    pixel[0] = (h0 - hx - hy + hc) >> shift;
    pixel[1] = (h0 - hx + hy - hc) >> shift;
    pixel[2] = (h0 + hx - hy - hc) >> shift;
    pixel[3] = (h0 + hx + hy + hc) >> shift;
}

// The pixels r of level k. Level 0 is the tile, and level k + 1 has half the rows and columns of level k.
static int NAME(level)(const num *a, int rows, int cols, int k, num limit, rect r, num *out) {
    const int h = shrink(rows, k), w = shrink(cols, k);
    if (h == 1 && w == 1) {
        out[0] = NAME(nearest)(a[0], (num)2 << k);
        return 0;
    }
    // one pixel of the level above for every 2 x 2 pixels, and its neighbours when smoothing looks at them
    const int up_h = shrink(rows, k + 1), up_w = shrink(cols, k + 1), margin = limit > 0;
    const int y0 = max(r.y / 2 - margin, 0), y1 = min((r.y + r.h - 1) / 2 + margin, up_h - 1);
    const int x0 = max(r.x / 2 - margin, 0), x1 = min((r.x + r.w - 1) / 2 + margin, up_w - 1), n = x1 - x0 + 1;
    num *up = malloc((size_t)(y1 - y0 + 1) * (size_t)n * sizeof(num));
    if (!up || NAME(level)(a, rows, cols, k + 1, limit, (rect){y0, x0, y1 - y0 + 1, n}, up)) {
        free(up);
        return -1;
    }
    for (int y = r.y / 2; y <= (r.y + r.h - 1) / 2; y++)
        for (int x = r.x / 2; x <= (r.x + r.w - 1) / 2; x++) {
            // where an axis is odd, the last blocks are cut in half and lack some differences
            const int has_x = y + up_h < h, has_y = x + up_w < w;
            const num *h0 = up + (int64_t)(y - y0) * n + x - x0, *at = a + (int64_t)y * cols + x;
            num hx = has_x ? at[(int64_t)up_h * cols] : 0, hy = has_y ? at[up_w] : 0;
            num hc = has_x && has_y ? at[(int64_t)up_h * cols + up_w] : 0, pixel[4];
            if (limit > 0)
                NAME(smooth)(h0, n, y > 0 && y < up_h - 1, x > 0 && x < up_w - 1, limit, &hx, &hy, &hc);
            NAME(split)(*h0, hx, hy, hc, k, pixel);
            for (int i = 0; i < 4; i++) {
                const int py = 2 * y + i / 2 - r.y, px = 2 * x + i % 2 - r.x;
                if (py >= 0 && py < r.h && px >= 0 && px < r.w)
                    out[(int64_t)py * r.w + px] = pixel[i];
            }
        }
    free(up);
    return 0;
}

// All coefficients of a tile. Returns -1 if the stream is damaged.
static int NAME(coefficients)(const bl_box *b, num *a, uint8_t *code, num *scale) {
    stream s = {b->src, 0, (uint64_t)b->len * 8};
    if (b->len < HEADER || take(&s, 16) != 0xdd99)
        return -1;
    const uint32_t rows = take(&s, 16) << 16 | take(&s, 16), cols = take(&s, 16) << 16 | take(&s, 16);
    *scale = (int32_t)(take(&s, 16) << 16 | take(&s, 16));
    uint64_t sum = 0;
    for (int i = 0; i < 4; i++)
        sum = sum << 16 | take(&s, 16);
    const int planes[3] = {(int)take(&s, 8), (int)take(&s, 8), (int)take(&s, 8)};
    if (rows != (uint32_t)b->rows || cols != (uint32_t)b->cols)
        return -1;

    for (int q = 0; q < 4; q++) {
        const int lower = q / 2, right = q % 2, n = planes[lower + right];
        const int h = shrink(b->rows - lower, 1), w = shrink(b->cols - right, 1);
        num *first = a + (int64_t)lower * shrink(b->rows, 1) * b->cols + right * shrink(b->cols, 1);
        if (n > MAX_PLANES)
            return -1;
        for (int p = n - 1; p >= 0; p--) {
            if (plane(&s, h, w, code))
                return -1;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    first[(int64_t)y * b->cols + x] |=
                        (num)(code[y / 2 * shrink(w, 1) + x / 2] >> (3 - y % 2 * 2 - x % 2) & 1) << p;
        }
    }
    if (take(&s, 4) != 0) // the planes end with a zero
        return -1;
    s.at = (s.at + 7) / 8 * 8;
    for (int64_t i = 0; i < (int64_t)b->rows * b->cols; i++)
        if (a[i] && take(&s, 1))
            a[i] = -a[i];
    a[0] = (num)sum;
    return s.at <= s.end ? 0 : -1;
}

static int NAME(box)(const bl_box *b, int smooth) {
    const int64_t pixels = (int64_t)b->rows * b->cols;
    if (b->rows < 2 || b->cols < 2 || b->rows > BL_TILE_ROWS || pixels > BL_TILE_PIXELS)
        return -1;
    num *a = calloc((size_t)pixels, sizeof(num)), *out = malloc((size_t)b->height * (size_t)b->width * sizeof(num));
    uint8_t *code = malloc((size_t)shrink(b->rows, 1) * (size_t)shrink(b->cols, 1));
    num scale;
    int status = a && out && code ? NAME(coefficients)(b, a, code, &scale) : -1;
    if (!status) {
        for (int64_t i = 0; i < pixels && scale > 1; i++)
            a[i] *= scale;
        const rect r = {b->y, b->x, b->height, b->width};
        status = NAME(level)(a, b->rows, b->cols, 0, smooth && scale > 1 ? scale / 2 : 0, r, out);
        for (int y = 0; y < b->height && !status; y++)
            for (int x = 0; x < b->width; x++)
                b->out[y * b->pitch + x] = (int32_t)out[(int64_t)y * b->width + x];
    }
    free(a);
    free(out);
    free(code);
    return status;
}
