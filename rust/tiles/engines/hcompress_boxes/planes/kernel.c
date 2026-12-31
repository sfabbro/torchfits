// hcompress_boxes on whole bit planes. The options of the compiler choose between the versions for AVX-512, for AVX2
// and for any processor. rust/docs/hcompress.md explains the method.
//
// The numbers stay in bit planes as long as possible. A plane lies in memory as rows of 64-bit words, and most steps
// treat 64 coefficients at once:
//
//     read_tree   the Huffman codes of one plane become one byte per tree node. Only this runs code after code
//     place       these bytes become words of ones, level by level, for all planes that wait
//     bitmap      a plane that was stored without a tree
//     read_signs  one more plane
//     inverse     planes become numbers, and numbers become pixels, only where the box needs them
#include "kernels.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#ifdef __x86_64__
#include <immintrin.h>
#endif
#ifdef _WIN32
#undef min
#undef max
#define aligned_alloc(alignment, bytes) _aligned_malloc(bytes, alignment)
#define free _aligned_free
#endif

typedef uint64_t u64;

#define HEADER 25          // bytes: magic 2, rows 4, cols 4, scale 4, sum of all pixels 8, bit planes per quarter 3
#define DAMAGED UINT64_MAX // a position that no stream has
#define ALWAYS static inline __attribute__((always_inline))
#define NOINLINE __attribute__((noinline)) // compilers do better on hot loops that stand alone

// 12 bits of a stream give up to four codes. Bits 0 to 5: their length in the stream, bits 8 to 10: how many they are,
// bits 16 to 31: the codes, four bits each, the first one lowest.
static uint32_t code_table[4096];
static const uint8_t code_bits[16] = {6, 3, 3, 4, 3, 4, 5, 5, 3, 5, 4, 5, 4, 5, 6, 4};

__attribute__((constructor)) static void fill_code_table(void) {
    static const uint8_t code[16] = {0x3e, 0, 1, 8, 2, 9, 0x1a, 0x1b, 3, 0x1c, 0xa, 0x1d, 0xb, 0x1e, 0x3f, 0xc};
    for (uint32_t i = 0; i < 4096; i++) {
        uint32_t found = 0;
        int n = 0, used = 0;
        for (int v = 0; v < 16 && n < 4; v++) {
            const int after = used + code_bits[v];
            if (after <= 12 && (i >> (12 - after) & ((1u << code_bits[v]) - 1)) == code[v]) {
                found |= (uint32_t)v << (16 + 4 * n++);
                used = after;
                v = -1; // on to the next code
            }
        }
        code_table[i] = found | (uint32_t)n << 8 | (uint32_t)used;
    }
}

static inline int min(int a, int b) {
    return a < b ? a : b;
}
static inline int max(int a, int b) {
    return a > b ? a : b;
}
// The size of an axis after k halvings, each rounded up, and how many of them lead to 1.
static inline int shrink(int n, int k) {
    return (int)((n + (1LL << k) - 1) >> k);
}
static inline int halvings(int n) {
    return n < 2 ? 0 : 32 - __builtin_clz((unsigned)n - 1);
}
static inline u64 load64(const uint8_t *p) {
    u64 v;
    memcpy(&v, p, 8);
    return v;
}
static inline u64 be64(const uint8_t *p) {
    return __builtin_bswap64(load64(p));
}
static inline uint32_t be32(const uint8_t *p) {
    return (uint32_t)(be64(p) >> 32);
}
// 64 bits from bit s of x on, where y follows x.
static inline u64 join(u64 x, u64 y, unsigned s) {
    return x << s | y >> 1 >> (63 - s);
}

// The lowest bits of v, spread over the ones of mask.
static inline u64 deposit(u64 v, u64 mask) {
#ifdef __BMI2__
    return _pdep_u64(v, mask);
#else
    // Four bits at a time: 16 values for each of the 16 masks
    static const uint64_t spread[16] = {0,
                                        0x1010101010101010,
                                        0x2020202020202020,
                                        0x3210321032103210,
                                        0x4040404040404040,
                                        0x5410541054105410,
                                        0x6420642064206420,
                                        0x7654321076543210,
                                        0x8080808080808080,
                                        0x9810981098109810,
                                        0xa820a820a820a820,
                                        0xba983210ba983210,
                                        0xc840c840c840c840,
                                        0xdc985410dc985410,
                                        0xeca86420eca86420,
                                        0xfedcba9876543210};
    u64 r = 0;
    for (int i = 0; i < 64; i += 4) {
        const unsigned m = mask >> i & 15;
        r |= (spread[m] >> 4 * (v & 15) & 15) << i;
        v >>= 0x4332322132212110 >> 4 * m & 15;
    }
    return r;
#endif
}

// ---- where the coefficients are

// One level of a tree. Level 0 is the root, and the last level has the coefficients.
typedef struct {
    int rows, cols;
    u64 last; // the bits of a row's last word that exist
} grid;

// A cell is 64 coefficients side by side, the leftmost one in the highest bit of every word. The cells of a tile are
// numbered in the order in which the signs come: the rows of the upper two quarters, side by side, then the rows of the
// lower two. Two spare rows follow each quarter, because the last node of an odd axis has children outside.
//
// Only planes that are not empty are kept. Slot 0 holds the signs, and the planes get the next slots in the order in
// which they come. Eight slots form a group, and the eight words of a group lie side by side.
typedef struct {
    int h, w, levels;
    int words, room;   // cells in a row, and the space for them: one, or an even number, since children come in pairs
    size_t first, end; // the cell of the first coefficient, and the first cell of the row after the last one
    u64 *bits, *nz;    // [group][cell][8] and [cell], both from the first cell on. nz: which numbers are not zero
    int planes, used;  // the bit planes of the numbers, and those that are not empty
    uint8_t plane_of[64]; // the plane in each slot, from slot 1 on
    grid at[32];
} quarter;

typedef struct {
    int rows, cols;
    size_t stride, cells; // from one row to the next, and in total
    quarter q[4];
} layout;

static void lay_out(layout *t, int rows, int cols) {
    for (int i = 0; i < 4; i++) {
        quarter *q = &t->q[i];
        q->h = shrink(rows - i / 2, 1);
        q->w = shrink(cols - i % 2, 1);
        q->words = (q->w + 63) / 64;
        q->room = q->words + (q->words > 1 && q->words % 2);
        q->levels = max(max(halvings(q->h), halvings(q->w)), 1);
        for (int j = 0; j <= q->levels; j++) {
            const int w = shrink(q->w, q->levels - j);
            q->at[j] = (grid){shrink(q->h, q->levels - j), w, ~0ull << (63 & -w)};
        }
    }
    t->rows = rows;
    t->cols = cols;
    t->stride = (size_t)(t->q[0].room + t->q[1].room);
    for (int i = 0; i < 4; i++) {
        const size_t top = (size_t)(i / 2 * (t->q[0].h + 2));
        t->q[i].first = top * t->stride + (size_t)(i % 2 * t->q[0].room);
        t->q[i].end = (top + (size_t)t->q[i].h) * t->stride;
    }
    t->cells = t->q[2].end + 2 * t->stride;
}

// Gives plane p of a quarter the next slot. Returns this slot in the quarter's first cell.
static u64 *new_slot(const layout *t, quarter *q, int p) {
    const int slot = ++q->used;
    u64 *const group = q->bits + (size_t)(slot / 8) * t->cells * 8;
    if (slot % 8 == 0) // the first group is clear already
        for (size_t y = 0; y < (size_t)q->h + 2; y++)
            memset(group + y * t->stride * 8, 0, (size_t)q->room * 64);
    q->plane_of[slot] = (uint8_t)p;
    return group + slot % 8;
}

// ---- trees
//
// A tree is stored level by level, and each level from its last node to its first. A code says which of the four
// children of a node hold a one: 8 upper left, 4 upper right, 2 lower left, 1 lower right. Only nodes that hold a one
// have a code, so a level has as many codes as the codes of the level above have ones. This is all it takes to find the
// end of a plane. Where the nodes are can wait: the codes of many planes go to one string per level, and all planes are
// placed together later. Alone, each step of a plane would have to wait for the step before it.
#define BATCH 16384 // place the nodes when this many codes wait

// Nodes of one level, 64 neighbours in a word, the leftmost one highest. Only words that hold a one are listed. Each
// comes with its row, given by the address of the row's first descendant among the coefficients: 8 * cell in the lower
// half, and the offset of the plane's slot in the upper half. `column` is the number of the word in its row.
typedef struct {
    u64 *nodes, *row;
    uint32_t *column;
    int n;
} list;

typedef struct {
    uint8_t *plane;     // the codes of the plane that is being read
    uint8_t *codes[32]; // for each level, the codes of the planes that wait
    int n[32], total;
    list now, next, later;
} waiting;

// The number of ones in n bytes.
static int ones(const uint8_t *p, int n) {
    int sum = 0;
    for (; n >= 8; n -= 8, p += 8)
        sum += __builtin_popcountll(load64(p));
    return sum + __builtin_popcountll(load64(p) & ((1ull << 8 * n) - 1));
}

// The number of bits that n <= 16 codes had in the stream.
static int length(const uint8_t *codes, int n) {
#ifdef __SSSE3__
    const __m128i number = _mm_set_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    __m128i v = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)code_bits), _mm_loadu_si128((const __m128i *)codes));
    v = _mm_sad_epu8(_mm_and_si128(v, _mm_cmpgt_epi8(_mm_set1_epi8((char)n), number)), _mm_setzero_si128());
    return _mm_cvtsi128_si32(v) + _mm_extract_epi16(v, 4);
#else
    int sum = 0;
    for (int i = 0; i < n; i++)
        sum += code_bits[codes[i]];
    return sum;
#endif
}

// Reads the tree that starts at bit `at`. Returns the bit after it, or DAMAGED.
static u64 read_tree(const uint8_t *src, u64 len, u64 at, const quarter *q, waiting *s) {
    u64 buf = be64(src + at / 8) << at % 8, next = at / 8 + 7; // the bits to come, and the byte that follows them
    unsigned have = 56 - at % 8;
    uint8_t *w = s->plane, *r = w; // write and read. Up to 15 codes more than needed are read
    u64 early = 0;                 // the first codes once more, 4 bits each: the counts of small levels cannot wait for
    int known = 0;                 // memory
    for (int j = 0, n = 1;; j++) {
        if (n > q->at[j].rows * q->at[j].cols)
            return DAMAGED;
        while (w < r + n) {
            unsigned used = 0;
            for (int i = 0; i < 4; i++) {
                const uint32_t e = code_table[buf >> 52];
#ifdef __BMI2__
                const uint32_t bytes = _pdep_u32(e >> 16, 0x0f0f0f0f);
#else
                const uint32_t pairs = (e >> 16 & 0xff) | (e >> 8 & 0xff0000),
                               bytes = (pairs | pairs << 4) & 0x0f0f0f0f;
#endif
                memcpy(w, &bytes, 4);
                if (j == 0)
                    early |= (u64)(e >> 16) << 4 * (w - r);
                w += e >> 8 & 7;
                buf <<= e & 63;
                used += e & 63;
            }
            have -= used;
            buf |= be64(src + (next < len ? next : len)) >> have;
            next += (63 - have) >> 3;
            have |= 56;
            if (j == 0)
                known = (int)(w - r);
        }
        uint8_t *const string = s->codes[j] + s->n[j];
        for (int i = 0; i < n; i += 32)
            memcpy(string + i, r + i, 32);
        s->n[j] += n;
        s->total += n;
        r += n;
        if (j + 1 == q->levels)
            return next * 8 - have - (u64)length(r, (int)(w - r));
        const int below = n < known ? __builtin_popcountll(early & ((1ull << 4 * n) - 1)) : ones(r - n, n);
        early >>= 4 * n & 63;
        known -= n;
        n = below;
    }
}

// The children of up to 32 nodes, the leftmost one in the highest bit of m. There are `count` ones, and the code of the
// lowest one comes first.
ALWAYS void children(uint32_t m, int count, const uint8_t *codes, u64 *upper, u64 *lower) {
#ifdef __AVX512BITALG__
    // four nodes for each byte of the result
    const __m512i pairs = _mm512_set_epi64(3, 3, 2, 2, 1, 1, 0, 0);
    const __m512i from =
        _mm512_set4_epi64(0x3b3a33322b2a2322, 0x1b1a13120b0a0302, 0x3b3a33322b2a2322, 0x1b1a13120b0a0302);
    const __m512i v = _mm512_castsi256_si512(_mm256_maskz_expandloadu_epi8(m, codes));
    const __m512i nodes = _mm512_permutexvar_epi64(pairs, v);
    *upper = _mm512_bitshuffle_epi64_mask(nodes, from);
    *lower = _mm512_bitshuffle_epi64_mask(nodes, _mm512_sub_epi8(from, _mm512_set1_epi8(2)));
    (void)count;
#elif defined(__BMI2__)
    const u64 to = _pdep_u64(m, 0x5555555555555555) * 3;
    u64 up = 0, low = 0;
    for (int i = 0; i < count; i += 8) {
        up |= _pext_u64(load64(codes + i), 0x0c0c0c0c0c0c0c0c) << 2 * i;
        low |= _pext_u64(load64(codes + i), 0x0303030303030303) << 2 * i;
    }
    *upper = _pdep_u64(up, to);
    *lower = _pdep_u64(low, to);
#else
    *upper = *lower = 0;
    for (int i = 0; i < count; i++, m &= m - 1) {
        *upper |= (u64)(codes[i] >> 2) << 2 * __builtin_ctz(m);
        *lower |= (u64)(codes[i] & 3) << 2 * __builtin_ctz(m);
    }
#endif
}

ALWAYS void add(list *l, u64 nodes, u64 row, uint32_t column) {
    l->nodes[l->n] = nodes;
    l->row[l->n] = row;
    l->column[l->n] = column;
    l->n += nodes != 0;
}

// One level: from the nodes in s->now to their children. leaf: these are coefficients. wide: there are more than 32
// nodes in a row, so that the children of one word fill two. Returns nodes that lie outside the quarter.
ALWAYS u64 grow(const layout *t, const quarter *q, waiting *s, int j, int leaf, int wide) {
    const uint8_t *codes = s->codes[j];
    const list now = s->now;
    list next = s->next, later = s->later;
    const size_t stride = t->stride, end = q->end * 8;
    const u64 down = stride * 8 << (q->levels - j - 1); // from a row of children to the next one
    const u64 beyond = ~q->at[j + 1].last;
    const uint32_t last = (uint32_t)(q->at[j + 1].cols - 1) / 64;
    u64 *const bits = q->bits - q->first * 8, *const nz = q->nz - q->first;
    u64 outside = 0;
    next.n = later.n = 0;
    for (int i = 0; i < now.n; i++) {
        const u64 row = now.row[i], under = (uint32_t)row + down >= end ? ~0ull : 0; // no lower child may be there
        for (int half = wide; half >= 0; half--) {                                   // the right one first
            const uint32_t m = (uint32_t)(half ? now.nodes[i] : now.nodes[i] >> 32);
            const uint32_t column = wide ? 2 * now.column[i] + (uint32_t)half : 0;
            const int count = __builtin_popcount(m);
            u64 upper, lower;
            children(m, count, codes, &upper, &lower);
            codes += count;
            if (leaf) {
                const size_t cell = (uint32_t)row / 8 + column;
                u64 *const to = bits + (row >> 32) + cell * 8;
                to[0] = upper;
                to[down] = lower;
                nz[cell] |= upper;
                nz[cell + stride] |= lower;
            } else {
                outside |= (lower & under) | (!wide || column == last ? (upper | lower) & beyond : 0);
                add(&next, lower, row + down, column);
                add(wide ? &later : &next, upper, row, column); // after the lower children of the whole row
            }
        }
        if (wide && !leaf && (i + 1 == now.n || now.row[i + 1] != row)) {
            for (int k = 0; k < later.n; k++)
                add(&next, later.nodes[k], row, later.column[k]);
            later.n = 0;
        }
    }
    s->now = next;
    s->next = now;
    return outside;
}

// Places all codes that wait. Returns nodes that lie outside the quarter.
static u64 place(const layout *t, const quarter *q, waiting *s) {
    u64 outside = 0;
    for (int j = 0; j < q->levels; j++) {
        const int leaf = j + 1 == q->levels, wide = q->at[j].cols > 32;
        if (outside)
            return outside;
        outside = leaf ? (wide ? grow(t, q, s, j, 1, 1) : grow(t, q, s, j, 1, 0))
                       : (wide ? grow(t, q, s, j, 0, 1) : grow(t, q, s, j, 0, 0));
        s->n[j] = 0;
    }
    s->now.n = s->total = 0;
    return outside;
}

// ---- planes without a tree

// The upper two of every four bits.
static inline uint32_t pairs(u64 v) {
#ifdef __BMI2__
    return (uint32_t)_pext_u64(v, 0xcccccccccccccccc);
#else
    v = v >> 2 & 0x3333333333333333;
    v = (v | v >> 2) & 0x0f0f0f0f0f0f0f0f;
    v = (v | v >> 4) & 0x00ff00ff00ff00ff;
    v = (v | v >> 8) & 0x0000ffff0000ffff;
    return (uint32_t)(v | v >> 16);
#endif
}

// 32 codes from bit s of p on: 64 columns of two rows. Reads up to 32 bytes.
ALWAYS void two_rows(const uint8_t *p, unsigned s, u64 *upper, u64 *lower) {
#ifdef __AVX512BITALG__
    // Each byte of the result comes from four codes. They start in the first byte of a lane, which is its highest one
    const __m512i lanes =
        _mm512_set_epi64(0x0001020304050607, 0x0203040506070809, 0x0405060708090a0b, 0x060708090a0b0c0d,
                         0x08090a0b0c0d0e0f, 0x0a0b0c0d0e0f1011, 0x0c0d0e0f10111213, 0x0e0f101112131415);
    const __m512i v = _mm512_permutexvar_epi8(lanes, _mm512_castsi256_si512(_mm256_loadu_si256((const void *)p)));
    const __m512i from = _mm512_sub_epi8(_mm512_set1_epi64(0x3f3e3b3a37363332), _mm512_set1_epi8((char)s));
    *upper = _mm512_bitshuffle_epi64_mask(v, from);
    *lower = _mm512_bitshuffle_epi64_mask(v, _mm512_sub_epi8(from, _mm512_set1_epi8(2)));
#else
    const u64 a = join(be64(p), be64(p + 8), s), b = join(be64(p + 8), be64(p + 16), s);
    *upper = (u64)pairs(a) << 32 | pairs(b);
    *lower = (u64)pairs(a << 2) << 32 | pairs(b << 2);
#endif
}

// Reads the codes of all 2 x 2 coefficients, row by row. Returns the bit after them, or DAMAGED.
static u64 bitmap(const uint8_t *src, u64 len, u64 at, const layout *t, const quarter *q, u64 *slot, uint8_t *scratch) {
    const int rows = shrink(q->h, 1), cols = shrink(q->w, 1);
    const u64 step = 4 * (u64)cols, end = at + step * (u64)rows;
    if (end > len * 8)
        return DAMAGED;
    const u64 last = ~0ull << (63 & (-2 * cols));
    const size_t words = (size_t)q->words, stride = t->stride;
    u64 *nz = q->nz;
    for (; at < end; at += step, slot += 16 * stride, nz += 2 * stride) {
        const uint8_t *p = src + at / 8;
        if (at / 8 + 16 * words + 8 > len) // the last row would be read too far
            p = memcpy(scratch, p, min((int)(len - at / 8), (int)(16 * words + 1)));
        for (size_t w = 0; w < words; w++) {
            u64 upper, lower;
            two_rows(p + 16 * w, at % 8, &upper, &lower);
            if (w + 1 == words) {
                upper &= last;
                lower &= last;
            }
            slot[8 * w] = upper;
            slot[8 * (w + stride)] = lower;
            nz[w] |= upper;
            nz[w + stride] |= lower;
        }
    }
    return end;
}

// ---- all planes, and the signs

// Coefficients outside the quarter, right of its last column or below its last row, that are not zero.
static u64 outside(const layout *t, const quarter *q) {
    const u64 beyond = ~q->at[q->levels].last;
    u64 found = 0;
    for (size_t y = 0; y < (size_t)q->h && beyond; y++)
        found |= q->nz[y * t->stride + (size_t)q->words - 1] & beyond;
    for (size_t w = 0; w < (size_t)q->words; w++)
        found |= q->nz[(size_t)q->h * t->stride + w];
    return found;
}

// Reads the planes of all quarters. Returns the bit after them, or DAMAGED.
static u64 read_planes(const uint8_t *src, u64 len, layout *t, waiting *s) {
    u64 at = HEADER * 8;
    for (quarter *q = t->q; q < t->q + 4; q++) {
        for (int p = q->planes - 1; p >= 0; p--) {
            const u64 v = be64(src + at / 8) << at % 8;
            if (v >> 54 == 0x3fe) { // a tree without any one
                at += 10;
            } else if (v >> 60 == 0) {
                at = bitmap(src, len, at + 4, t, q, new_slot(t, q, p), s->plane);
            } else if (v >> 60 == 15) {
                const u64 slot = (u64)(new_slot(t, q, p) - q->bits);
                at = read_tree(src, len, at + 4, q, s);
                add(&s->now, 1ull << 63, slot << 32 | q->first * 8, 0);
                if (s->total > BATCH && at <= len * 8 && place(t, q, s))
                    return DAMAGED;
            } else {
                return DAMAGED;
            }
            if (at > len * 8)
                return DAMAGED;
        }
        if (place(t, q, s) || outside(t, q))
            return DAMAGED;
    }
    // four zeros end the planes
    return at + 4 <= len * 8 && be64(src + at / 8) << at % 8 >> 60 == 0 ? at + 4 : DAMAGED;
}

// Reads one bit for every number that is not zero, in the order of the cells. Returns the bit after the last one.
static u64 read_signs(const uint8_t *src, u64 len, u64 at, const layout *t, uint32_t *cells) {
    const u64 *const nz = t->q[0].nz;
    u64 *const signs = t->q[0].bits;
    int n = 0;
    for (size_t c = 0; c < t->cells; c++) {
        cells[n] = (uint32_t)c;
        n += nz[c] != 0;
    }
    for (int i = 0; i < n; i++) {
        const size_t c = cells[i];
        const int count = __builtin_popcountll(nz[c]);
        const uint8_t *const p = src + (at / 8 < len ? at / 8 : len - 1);
        signs[8 * c] = deposit((be64(p) << at % 8 | p[8] >> (8 - at % 8)) >> (64 - count), nz[c]);
        at += (u64)count;
    }
    return at;
}

// ---- numbers and pixels
//
// Level k of the pyramid is the tile after k halvings. Each pixel of level k + 1 is the sum h0 of a block of 2 x 2
// pixels of level k. Three differences complete it: hx between its rows, hy between its columns, and hc across its
// diagonals.

// The blocks of one level that the box needs, both ends included.
typedef struct {
    int y0, y1, x0, x1;
} area;

// One kind of difference in a strip of up to 64 blocks.
typedef struct {
    const quarter *q;
    size_t cell; // of the first block, counted from the quarter's first cell
    unsigned s;  // its bit in the cell, counted from the highest
    u64 mask;    // the blocks that have this difference. At odd edges some do not
} source;

// Up to 64 blocks side by side, over all rows of blocks that the box needs.
typedef struct {
    source d[3];           // hx, hy and hc
    int k, n, rows, whole; // the level, blocks in a row, rows, and rows with a lower half (hx and hc)
    int x, y, xs, ys;      // the position of the first block, and the number of blocks in the tile
    const void *sums;      // h0 of the first block. The next row is `up` numbers further
    void *out;             // the first pixel that is wanted: an int32_t on level 0. The next row is `pitch` further
    ptrdiff_t up, pitch;
    int left, top, width, height; // the pixels that are wanted, counted from the first one of the strip
    int64_t scale, limit;         // of the differences, and of the smoothing, where 0 means no smoothing
} strip;

static source source_at(const layout *t, int quarter, int y, int x, int blocks) {
    const u64 mask = blocks <= 0 ? 0 : ~0ull << (64 - blocks);
    return (source){&t->q[quarter], (size_t)y * t->stride + (size_t)x / 64, (unsigned)x % 64, mask};
}

// The room for a row of 2 * n pixels between two levels. Whole vectors may be read from it.
static ptrdiff_t wide_row(int n) {
    return (2 * n + 31) / 16 * 16;
}

// Two words, or 16 bytes. GCC and clang turn operations on them into those of the processor.
typedef u64 words __attribute__((vector_size(16)));
typedef uint8_t bytes __attribute__((vector_size(16)));

ALWAYS bytes zip_low(bytes a, bytes b) {
    return __builtin_shufflevector(a, b, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
}
ALWAYS bytes zip_high(bytes a, bytes b) {
    return __builtin_shufflevector(a, b, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
}
// Exchanges the bits of a in the places mask with those of b in the places mask << n.
ALWAYS void exchange(words *a, words *b, int n, u64 mask) {
    const words t = (*b >> n ^ *a) & mask;
    *a ^= t;
    *b ^= t << n;
}
// Turns the planes of a group around, for 64 numbers from bit s of the cell on. Each number gets a byte with its bits,
// that of the first slot highest.
#ifdef __AVX512BITALG__
// The planes of a group for 64 numbers, from bit `start` of the cell on, in bytes of 8 numbers. One shuffle brings the
// bits of 8 neighbours together, and one product of bit matrices turns them around.
ALWAYS __m512i turn(const u64 *group, __m512i start, __m512i keep, __m512i from) {
    const __m512i v = _mm512_shldv_epi64(_mm512_load_si512(group), _mm512_load_si512(group + 8), start);
    return _mm512_gf2p8affine_epi64_epi8(_mm512_set1_epi64(0x0102040810204080),
                                         _mm512_permutexvar_epi8(from, _mm512_and_si512(v, keep)), 0);
}
static inline void turn_around(const u64 *group, unsigned s, u64 mask, uint8_t out[64]) {
    const __m512i from = _mm512_add_epi8(
        _mm512_set1_epi64(0x3830282018100800),
        _mm512_mullo_epi64(_mm512_set1_epi64(0x0101010101010101), _mm512_set_epi64(0, 1, 2, 3, 4, 5, 6, 7)));
    _mm512_storeu_si512(out, turn(group, _mm512_set1_epi64(s), _mm512_set1_epi64((long long)mask), from));
}
#elif defined(__AVX2__)
ALWAYS void exchange4(__m256i *a, __m256i *b, int n, char mask) {
    const __m256i t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi64(*b, n), *a), _mm256_set1_epi8(mask));
    *a = _mm256_xor_si256(*a, t);
    *b = _mm256_xor_si256(*b, _mm256_slli_epi64(t, n));
}
static void turn_around(const u64 *group, unsigned s, u64 mask, uint8_t out[64]) {
    __m256i v[2];
    const __m128i left = _mm_cvtsi32_si128((int)s), right = _mm_cvtsi32_si128(64 - (int)s);
    const __m256i wanted = _mm256_set1_epi64x((long long)mask);
    for (int i = 0; i < 2; i++) {
        const __m256i a = _mm256_sll_epi64(_mm256_load_si256((const __m256i *)group + i), left);
        const __m256i b = _mm256_srl_epi64(_mm256_load_si256((const __m256i *)group + 2 + i), right);
        v[i] = _mm256_and_si256(_mm256_or_si256(a, b), wanted);
    }
    exchange4(&v[0], &v[1], 4, 0x0f);
    __m256i a = _mm256_permute2x128_si256(v[0], v[1], 0x20), b = _mm256_permute2x128_si256(v[0], v[1], 0x31);
    exchange4(&a, &b, 2, 0x33);
    __m256i c = _mm256_unpacklo_epi64(a, b), d = _mm256_unpackhi_epi64(a, b);
    exchange4(&c, &d, 1, 0x55);
    // c = words 0 2 | 4 6, d = 1 3 | 5 7
    const __m256i e = _mm256_unpacklo_epi8(c, d), f = _mm256_unpackhi_epi8(c, d);
    const __m256i order = _mm256_setr_epi32(3, 7, 2, 6, 1, 5, 0, 4);
    _mm256_storeu_si256((__m256i *)out + 1, _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi16(e, f), order));
    _mm256_storeu_si256((__m256i *)out, _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi16(e, f), order));
}
#else
static void turn_around(const u64 *group, unsigned s, u64 mask, uint8_t out[64]) {
    words v[4], w[4];
    bytes x[4], y[4];
    memcpy(v, group, 64);
    memcpy(w, group + 8, 64);
    for (int i = 0; i < 4; i++)
        v[i] = (v[i] << s | w[i] >> 1 >> (63 - s)) & mask;
    // Byte b of the eight words is a matrix of 8 x 8 bits. This turns all eight matrices around at once
    for (int i = 0; i < 2; i++)
        exchange(&v[i], &v[i + 2], 4, 0x0f0f0f0f0f0f0f0f);
    for (int i = 0; i < 4; i += 2) {
        exchange(&v[i], &v[i + 1], 2, 0x3333333333333333);
        w[i] = __builtin_shufflevector(v[i], v[i + 1], 0, 2);
        w[i + 1] = __builtin_shufflevector(v[i], v[i + 1], 1, 3);
        exchange(&w[i], &w[i + 1], 1, 0x5555555555555555);
    }
    // Byte 7 of the words 0 to 7 has the first 8 numbers now. w holds the words 0 2, 1 3, 4 6, 5 7
    for (int i = 0; i < 2; i++) {
        const bytes a = zip_low((bytes)w[i], (bytes)w[i + 2]), b = zip_high((bytes)w[i], (bytes)w[i + 2]);
        x[i] = zip_low(a, b);
        x[i + 2] = zip_high(a, b);
    }
    for (int i = 0; i < 4; i += 2) {
        y[3 - i] = zip_low(x[i], x[i + 1]);
        y[2 - i] = zip_high(x[i], x[i + 1]);
    }
    for (int i = 0; i < 4; i++)
        v[i] = __builtin_shufflevector((words)y[i], (words)y[i], 1, 0);
    memcpy(out, v, 64);
}
#endif

#ifdef __AVX512BITALG__
#include "strip512.h"
#endif

#define num int32_t
#define unum uint32_t
#define NAME(f) f##_32
#ifdef __AVX512BITALG__
#define STRIP512
#endif
#include "inverse.h"
#undef num
#undef unum
#undef NAME
#undef STRIP512
#define num int64_t
#define unum uint64_t
#define NAME(f) f##_64
#include "inverse.h"

// ---- one box

typedef struct {
    void *memory;
    size_t room;
} buffer;

// Memory for `bytes`, aligned to 64. What was in the buffer is lost. Returns NULL if there is not enough.
static void *need(buffer *b, size_t bytes) {
    if (bytes > b->room) {
        free(b->memory);
        b->room = (bytes + 63) / 64 * 64;
        b->memory = aligned_alloc(64, b->room);
        if (!b->memory)
            b->room = 0;
    }
    return b->memory;
}

// What the boxes of one call share. The layout and the lists stay as long as the tiles have the same shape.
typedef struct {
    layout t;
    waiting s;
    uint32_t *cells;
    buffer lists, planes, pictures;
} workshop;

static int set_up(workshop *w, int rows, int cols) {
    layout *t = &w->t;
    if (t->rows == rows && t->cols == cols)
        return 0;
    lay_out(t, rows, cols);
    // A plane has at most one code for each node, and the first quarter is the largest. Up to BATCH codes wait before
    // the last plane comes. Whole vectors are read and written, so there is some room after each array
    const quarter *q = t->q;
    size_t string[32], nodes = 64, bytes = 0;
    for (int j = 0; j < q->levels; j++) {
        string[j] = ((size_t)q->at[j].rows * (size_t)q->at[j].cols + BATCH + 127) / 64 * 64;
        nodes += (size_t)q->at[j].rows * (size_t)q->at[j].cols;
        bytes += string[j];
    }
    nodes = (nodes + 127) / 64 * 64;
    const size_t words = ((size_t)shrink(q->h, 1) * (size_t)q->words + BATCH + 31) / 16 * 16;
    uint8_t *at = need(&w->lists, bytes + nodes + 3 * 20 * words + 4 * t->cells);
    if (!at) {
        t->rows = 0;
        return -1;
    }
    list *lists[3] = {&w->s.now, &w->s.next, &w->s.later};
    for (int i = 0; i < 3; i++, at += 20 * words)
        *lists[i] = (list){(u64 *)at, (u64 *)at + words, (uint32_t *)((u64 *)at + 2 * words), 0};
    for (int j = 0; j < q->levels; at += string[j++])
        w->s.codes[j] = at;
    w->s.plane = at;
    w->cells = (uint32_t *)(at + nodes);
    return 0;
}

// The blocks of every level that a box needs, level 0 first. Smoothing looks one block further on each side.
static void plan(const bl_box *b, int levels, int margin, area *blocks) {
    area a = {b->y / 2, (b->y + b->height - 1) / 2, b->x / 2, (b->x + b->width - 1) / 2};
    for (int k = 0; k < levels; k++) {
        const int h = shrink(b->rows, k + 1), w = shrink(b->cols, k + 1);
        if (w <= 16)
            a.x0 = 0; // a row fits one vector, and shifting it would take longer
        blocks[k] = a;
        a = (area){max(a.y0 - margin, 0) / 2, min(a.y1 + margin, h - 1) / 2, max(a.x0 - margin, 0) / 2,
                   min(a.x1 + margin, w - 1) / 2};
    }
}

// Decodes one box. Returns -1 if its stream is damaged.
static int box(const bl_box *b, int32_t flags, workshop *w) {
    const uint8_t *src = b->src;
    const u64 len = b->len;
    if (b->rows < 2 || b->cols < 2 || b->rows > BL_TILE_ROWS || (int64_t)b->rows * b->cols > BL_TILE_PIXELS)
        return -1;
    if (len <= HEADER || src[0] != 0xdd || src[1] != 0x99)
        return -1;
    if (be32(src + 2) != (uint32_t)b->rows || be32(src + 6) != (uint32_t)b->cols)
        return -1;
    const int levels = halvings(max(b->rows, b->cols)), most = max(max(src[22], src[23]), src[24]);
    const int64_t scale = max((int32_t)be32(src + 10), 1), limit = flags & BL_SMOOTH ? scale / 2 : 0;
    const int64_t sum = (int64_t)be64(src + 14);
    int wide = (flags & BL_WIDE) != 0;
    if (most > (wide ? 63 : 31))
        return -1;
    // Most tiles do not need the 64 bits. Without smoothing no number gets larger than the largest sum, plus three of
    // the largest differences, plus some rounding
    const int64_t enough = 1 << 29, rounding = 8ll << levels, room = enough / scale - rounding;
    if (!limit && most < 29 && ((scale << most) + rounding) * 3 < enough && -room < sum && sum < room)
        wide = 0;

    if (most == 0) { // all pixels are equal, which is common in masks
        const int64_t top = wide ? nearest_64((int64_t)((u64)sum * (u64)scale), 2ll << levels)
                                 : nearest_32((int32_t)(sum * scale), 2 << levels);
        const int32_t value = (int32_t)(top >> (levels + 1));
        const int width = b->width;
        for (int y = 0; y < b->height; y++) {
            int32_t *const row = b->out + y * b->pitch;
            for (int x = 0; x < width; x++)
                row[x] = value;
        }
        return src[HEADER] >> 4 ? -1 : 0;
    }
    if (set_up(w, b->rows, b->cols))
        return -1;
    layout *t = &w->t;
    const size_t groups = (size_t)(most + 8) / 8;
    u64 *nz = need(&w->planes, (t->cells * (1 + 8 * groups) + 24) * 8);
    if (!nz)
        return -1;
    u64 *bits = nz + (t->cells + 15) / 8 * 8;
    memset(nz, 0, (size_t)(bits - nz + (ptrdiff_t)t->cells * 8) * 8);
    for (int i = 0; i < 4; i++) {
        t->q[i].planes = src[22 + i / 2 + i % 2];
        t->q[i].used = 0;
        t->q[i].nz = nz + t->q[i].first;
        t->q[i].bits = bits + t->q[i].first * 8;
    }
    memset(w->s.n, 0, sizeof w->s.n);
    w->s.total = w->s.now.n = 0;
    const u64 at = read_planes(src, len, t, &w->s);
    if (at > len * 8 || read_signs(src, len, (at + 7) / 8 * 8, t, w->cells) > len * 8)
        return -1;

    area blocks[32];
    plan(b, levels, limit > 0, blocks);
    size_t numbers = 64;
    for (int k = 1; k < levels; k++)
        numbers += (size_t)(2 * (blocks[k].y1 - blocks[k].y0 + 1)) * (size_t)wide_row(blocks[k].x1 - blocks[k].x0 + 1);
    void *pictures = need(&w->pictures, numbers * (wide ? sizeof(int64_t) : sizeof(int32_t)));
    if (!pictures)
        return -1;
    if (wide)
        inverse_64(t, b, blocks, levels, sum, scale, limit, pictures);
    else
        inverse_32(t, b, blocks, levels, sum, scale, limit, pictures);
    return 0;
}

int32_t hcompress_boxes(const bl_box *boxes, int64_t n_boxes, int32_t flags, uint8_t *is_damaged) {
    workshop w = {0};
    int32_t status = 0;
    for (int64_t i = 0; i < n_boxes; i++) {
        is_damaged[i] = box(&boxes[i], flags, &w) != 0;
        status |= -is_damaged[i];
    }
    free(w.lists.memory);
    free(w.planes.memory);
    free(w.pictures.memory);
    return status;
}
