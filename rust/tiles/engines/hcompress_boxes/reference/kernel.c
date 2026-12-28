// hcompress_boxes, the simplest version, against which others are measured. It does what CFITSIO's decoder does, step
// by step, and is written to be read.
//
// An image tile is stored as a pyramid. Four neighbouring pixels are replaced by their sum h0 and three differences:
// hx between the rows, hy between the columns, hc across the diagonals. The sums form a picture of half the size, which
// is treated in the same way, until one number is left. The coefficients of a tile fill an array of the tile's size:
//
//     h0 | hy        and the quarter h0 is divided again in the same way
//     ---+---
//     hx | hc
//
// The stream holds the four quarters one after the other. Each quarter is cut into bit planes, the highest one first,
// and each plane is a tree whose nodes have four children, or a plain bitmap where the tree would be longer. One sign
// for every coefficient that is not zero ends the stream.
#include "kernels.h"
#include <stdlib.h>

#define HEADER 25 // bytes: magic 2, rows 4, cols 4, scale 4, sum of all pixels 8, bit planes per quarter 3

typedef struct {
    const uint8_t *src;
    uint64_t at, end; // in bits
} stream;

typedef struct {
    int y, x, h, w;
} rect;

static inline int min(int a, int b) {
    return a < b ? a : b;
}
static inline int max(int a, int b) {
    return a > b ? a : b;
}

// The size of an axis after k halvings, each rounded up.
static inline int shrink(int n, int k) {
    return (int)((n + (1LL << k) - 1) >> k);
}

// How many halvings it takes to reach 1.
static int halvings(int n) {
    int k = 0;
    while (shrink(n, k) > 1)
        k++;
    return k;
}

// The next n <= 25 bits, without moving on. Bits after the end are zero.
static uint32_t peek(const stream *s, int n) {
    uint32_t v = 0;
    for (uint64_t i = s->at / 8; i < s->at / 8 + 4; i++)
        v = v << 8 | (i < s->end / 8 ? s->src[i] : 0);
    return v << s->at % 8 >> (32 - n);
}

// The next n <= 25 bits. The position moves past the end if it has to, and the callers check it.
static uint32_t take(stream *s, int n) {
    const uint32_t v = peek(s, n);
    s->at += (uint64_t)n;
    return v;
}

// The next code of a tree. Its four bits say which children of a node hold a one: 8 upper left, 4 upper right, 2 lower
// left, 1 lower right.
static uint8_t node(stream *s) {
    static const uint8_t bits[16] = {6, 3, 3, 4, 3, 4, 5, 5, 3, 5, 4, 5, 4, 5, 6, 4};
    static const uint8_t code[16] = {0x3e, 0, 1, 8, 2, 9, 0x1a, 0x1b, 3, 0x1c, 0xa, 0x1d, 0xb, 0x1e, 0x3f, 0xc};
    uint8_t v = 0;
    while (peek(s, bits[v]) != code[v])
        v++;
    s->at += bits[v];
    return v;
}

// One bit plane of h x w coefficients. code[] receives four bits for every 2 x 2 of them, in the order above. A one
// outside the quarter is damage.
static int plane(stream *s, int h, int w, uint8_t *code) {
    const int rows = shrink(h, 1), cols = shrink(w, 1);
    const uint32_t kind = take(s, 4);
    if (kind == 0) { // a bitmap
        for (int i = 0; i < rows * cols && s->at < s->end; i++)
            code[i] = (uint8_t)take(s, 4);
    } else if (kind == 15) {
        // A tree, level by level from the root. Each level runs from its last node to its first, and only nodes that
        // hold a one are in the stream. So a level can overwrite the one above it.
        code[0] = node(s);
        for (int k = max(halvings(rows), halvings(cols)) - 1; k >= 0; k--) {
            const int below = shrink(rows, k), nodes = shrink(cols, k), parents = shrink(cols, k + 1);
            for (int y = (below + 1) / 2 * 2 - 1; y >= 0; y--)
                for (int x = 2 * parents - 1; x >= 0; x--) {
                    const int one = code[y / 2 * parents + x / 2] >> (3 - y % 2 * 2 - x % 2) & 1;
                    if (y < below && x < nodes)
                        code[y * nodes + x] = one ? node(s) : 0;
                    else if (one)
                        return -1;
                }
        }
    } else {
        return -1;
    }
    for (int y = 0; y < rows && w % 2; y++)
        if (code[y * cols + cols - 1] & 5)
            return -1;
    for (int x = 0; x < cols && h % 2; x++)
        if (code[(rows - 1) * cols + x] & 3)
            return -1;
    return s->at <= s->end ? 0 : -1;
}

#define num int32_t
#define NAME(f) f##_32
#define MAX_PLANES 31
#include "box.h"
#undef num
#undef NAME
#undef MAX_PLANES

#define num int64_t
#define NAME(f) f##_64
#define MAX_PLANES 63
#include "box.h"

int32_t hcompress_boxes(const bl_box *boxes, int64_t n_boxes, int32_t flags, uint8_t *is_damaged) {
    int32_t status = 0;
    for (int64_t i = 0; i < n_boxes; i++) {
        const int smooth = flags & BL_SMOOTH;
        is_damaged[i] = (flags & BL_WIDE ? box_64(&boxes[i], smooth) : box_32(&boxes[i], smooth)) != 0;
        status |= -is_damaged[i];
    }
    return status;
}
