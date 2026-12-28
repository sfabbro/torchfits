/* The host's side: the planner, which turns the positions of cutouts into the two tables of tables.h, and the CPU
 * route, which does the work of these tables on the CPU. The GPU has to beat the CPU route, so it must be a good one:
 * with AVX-512 it decodes 32 cells at the same time, and otherwise one cell, two pixels at a time.
 *
 * toolchain.py compiles this file for several processors, and run.py picks one. Threads are the business of the caller.
 */
#include "tables.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define INDEX_PX 64 /* the index has one state for so many pixels */
#define BLOCK 32    /* the block size of all four surveys */
#define N_DITHER 10000

/* One image, or a part of it that consists of whole tiles. */
typedef struct {
    const uint8_t *data;                   /* the streams, aligned to 4 bytes, with GPU_GUARD bytes after them */
    const uint64_t *offset;                /* per tile: where its stream starts */
    const uint32_t *length;                /* per tile: the bytes of its stream */
    const bl_state *states;                /* per tile: one state every INDEX_PX pixels, and the one at its end */
    const double *scale, *zero;            /* per tile */
    int64_t width, height, tile_w, tile_h; /* tiles fill the image exactly */
    int32_t bytepix, blank;
    int32_t flags;   /* BL_HAS_BLANK, BL_EXACT_ZERO, GPU_DITHER */
    int32_t dither0; /* the keyword ZDITHER0, for the first tile of this part */
    int32_t cell_px; /* a multiple of INDEX_PX */
} image;

/* The tables of a batch. With words == NULL the cells point into the image, otherwise their bytes are copied to it. */
typedef struct {
    gpu_cell *cells;
    gpu_run *runs;
    uint32_t *words;
    int64_t cells_room, runs_room, words_room;
    int64_t n_cells, n_runs, n_words;
    int64_t cpu_reads; /* the CPU is going to read the bytes of the cells */
} tables;

static float dither[N_DITHER];

/* The random numbers of the FITS standard, section 10.2.1. */
__attribute__((constructor)) static void fill_dither(void) {
    double seed = 1;
    for (int i = 0; i < N_DITHER; i++) {
        const double t = 16807 * seed;
        seed = t - 2147483647.0 * (int)(t / 2147483647.0);
        dither[i] = (float)(seed / 2147483647.0);
    }
}
const float *dither_values(void) {
    return dither;
}

static inline int64_t smaller(int64_t a, int64_t b) {
    return a < b ? a : b;
}
static inline int64_t larger(int64_t a, int64_t b) {
    return a > b ? a : b;
}
static inline int64_t tile_px(const image *g) {
    return g->tile_w * g->tile_h;
}
static inline int64_t states_per_tile(const image *g) {
    return (tile_px(g) + INDEX_PX - 1) / INDEX_PX + 1;
}

/* ---- one cell at a time ------------------------------------------------------------------------------------------ */

static inline uint64_t load(const uint8_t *p) {
    uint64_t x;
    memcpy(&x, p, 8);
    return __builtin_bswap64(x);
}
/* The next 57 bits or more, at the top. Zeros follow after the end of the stream. */
static inline uint64_t bits_at(const bl_cell *c, uint64_t bit) {
    const uint64_t end = 8 * (uint64_t)c->len;
    if (bit >= end)
        return 0;
    const uint64_t x = load(c->src + bit / 8) << bit % 8;
    return end - bit < 64 ? x & ~0ull << (64 - (end - bit)) : x;
}
static inline uint32_t unfolded(uint32_t x) {
    return x >> 1 ^ -(x & 1);
}
static inline int32_t wrapped(uint32_t x, int bytepix) {
    return bytepix == 4 ? (int32_t)x : bytepix == 2 ? (int16_t)x : (int32_t)(x & 0xff);
}
static inline int field_bits(int bytepix) {
    return bytepix == 4 ? 5 : bytepix == 2 ? 4 : 3;
}
static inline int raw_field(int bytepix) {
    return bytepix == 4 ? 25 : bytepix == 2 ? 14 : 6;
}

/* Any code of a block that has codes, however long it is. */
static uint32_t any_code(const bl_cell *c, uint64_t *bit, int low_bits, int bytepix) {
    if (low_bits == raw_field(bytepix)) {
        const uint32_t x = (uint32_t)(bits_at(c, *bit) >> (64 - 8 * bytepix));
        *bit += 8 * (uint32_t)bytepix;
        return x;
    }
    uint64_t x, zeros = 0;
    for (; !(x = bits_at(c, *bit + zeros)) && *bit + zeros < 8 * (uint64_t)c->len; zeros += 57)
        ;
    zeros += (uint64_t)(x ? __builtin_clzll(x) : 0);
    *bit += zeros + 1;
    const uint32_t low = (uint32_t)(bits_at(c, *bit) >> 1 >> (63 - low_bits));
    *bit += (uint32_t)low_bits;
    return (uint32_t)zeros << low_bits | low;
}

static inline __attribute__((always_inline)) void one_by_one(const bl_cell *cells, int64_t n_cells, int bytepix,
                                                             int32_t block, int32_t n_px, int32_t *out, bl_state *to) {
    for (const bl_cell *c = cells; c < cells + n_cells; c++, out += n_px, to++) {
        uint64_t bit = c->from.bit;
        uint32_t last = (uint32_t)c->from.last;
        for (int32_t k = 0; k < n_px;) {
            const int32_t stop = n_px - k < block ? n_px : k + block;
            const int low_bits = (int)(bits_at(c, bit) >> (64 - field_bits(bytepix))) - 1;
            bit += (uint32_t)field_bits(bytepix);
            for (; k < stop && low_bits < 0; k++)
                out[k] = wrapped(last, bytepix);
            while (k < stop) {
                while (k + 2 <= stop && low_bits != raw_field(bytepix) && bit < 8 * (uint64_t)c->len) {
                    uint64_t x = load(c->src + bit / 8) << bit % 8;
                    const int zeros_a = __builtin_clzll(x | 1);
                    x = x << zeros_a << 1;
                    const uint32_t a = (uint32_t)zeros_a << low_bits | (uint32_t)(x >> 1 >> (63 - low_bits));
                    x <<= low_bits;
                    const int zeros_b = __builtin_clzll(x | 1);
                    x = x << zeros_b << 1;
                    const uint32_t b = (uint32_t)zeros_b << low_bits | (uint32_t)(x >> 1 >> (63 - low_bits));
                    const uint64_t after = bit + (uint32_t)(zeros_a + zeros_b + 2 + 2 * low_bits);
                    if (after > bit + 57 || after > 8 * (uint64_t)c->len)
                        break;
                    bit = after;
                    out[k++] = wrapped(last += unfolded(a), bytepix);
                    out[k++] = wrapped(last += unfolded(b), bytepix);
                }
                if (k < stop)
                    out[k++] = wrapped(last += unfolded(any_code(c, &bit, low_bits, bytepix)), bytepix);
            }
        }
        *to = (bl_state){(uint32_t)bit, wrapped(last, bytepix)};
    }
}
static void scalar(const bl_cell *cells, int64_t n_cells, int32_t bytepix, int32_t block, int32_t n_px, int32_t *out,
                   bl_state *to) {
    if (bytepix == 4)
        one_by_one(cells, n_cells, 4, block, n_px, out, to);
    else if (bytepix == 2)
        one_by_one(cells, n_cells, 2, block, n_px, out, to);
    else
        one_by_one(cells, n_cells, 1, block, n_px, out, to);
}

/* ---- 32 cells at a time ------------------------------------------------------------------------------------------ */

#ifdef __AVX512BW__
#include <immintrin.h>

enum { VECTORS = 4, LANES = 8 * VECTORS };

/* Eight cells. The buffer holds the next `count` bits at the top, and `next` is the address of the bytes after them. */
typedef struct {
    __m512i buffer, count, next, end, last;
} lanes;

static inline __m512i load_lanes(__m512i address) {
    const __m512i order = _mm512_broadcast_i32x4(_mm_set_epi8(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7));
    return _mm512_shuffle_epi8(_mm512_i64gather_epi64(address, NULL, 1), order);
}
/* Afterwards count is 56 or more. */
static inline void refill(lanes *s) {
    const __m512i x = load_lanes(_mm512_min_epu64(s->next, s->end));
    s->buffer = _mm512_or_si512(s->buffer, _mm512_srlv_epi64(x, s->count));
    s->next = _mm512_add_epi64(s->next, _mm512_srli_epi64(_mm512_sub_epi64(_mm512_set1_epi64(63), s->count), 3));
    s->count = _mm512_or_si512(s->count, _mm512_set1_epi64(56));
}
/* The state of eight lanes as numbers, and back. */
static void get(const lanes *s, const bl_cell *c, uint64_t bit[8], uint64_t last[8]) {
    uint64_t next[8], count[8];
    _mm512_storeu_si512(next, s->next);
    _mm512_storeu_si512(count, s->count);
    _mm512_storeu_si512(last, s->last);
    for (int j = 0; j < 8; j++)
        bit[j] = 8 * (next[j] - (uint64_t)(uintptr_t)c[j].src) - count[j];
}
static void set(lanes *s, const bl_cell *c, const uint64_t bit[8], const uint64_t last[8]) {
    uint64_t start[8], end[8], used[8];
    for (int j = 0; j < 8; j++) {
        end[j] = (uint64_t)(uintptr_t)c[j].src + c[j].len;
        start[j] = (uint64_t)smaller((int64_t)((uint64_t)(uintptr_t)c[j].src + bit[j] / 8), (int64_t)end[j]);
        used[j] = bit[j] % 8;
    }
    const __m512i skip = _mm512_loadu_si512(used), at = _mm512_loadu_si512(start);
    s->buffer = _mm512_sllv_epi64(load_lanes(at), skip);
    s->count = _mm512_sub_epi64(_mm512_set1_epi64(56), skip);
    s->next = _mm512_add_epi64(at, _mm512_set1_epi64(7));
    s->end = _mm512_loadu_si512(end);
    s->last = _mm512_loadu_si512(last);
}

/* Eight pixels of eight lanes: rows of pixels become rows of lanes. */
static inline void turn(const __m256i r[8], int32_t *const out[8], int at) {
    __m256i a[8], b[8];
    for (int i = 0; i < 8; i += 2) {
        a[i] = _mm256_unpacklo_epi32(r[i], r[i + 1]);
        a[i + 1] = _mm256_unpackhi_epi32(r[i], r[i + 1]);
    }
    for (int i = 0; i < 8; i += 4)
        for (int j = 0; j < 2; j++) {
            b[i + 2 * j] = _mm256_unpacklo_epi64(a[i + j], a[i + j + 2]);
            b[i + 2 * j + 1] = _mm256_unpackhi_epi64(a[i + j], a[i + j + 2]);
        }
    for (int j = 0; j < 4; j++) {
        _mm256_storeu_si256((void *)(out[j] + at), _mm256_permute2x128_si256(b[j], b[j + 4], 0x20));
        _mm256_storeu_si256((void *)(out[j + 4] + at), _mm256_permute2x128_si256(b[j], b[j + 4], 0x31));
    }
}

/* All lanes do the same steps, because their block headers fall on the same pixel. A constant block counts as codes
 * without bits, and a raw block as codes that have only low bits. */
static void lockstep(const bl_cell c[LANES], int bytepix, int n_blocks, int32_t *const out[LANES], bl_state *to) {
    const __m512i one = _mm512_set1_epi64(1), none = _mm512_setzero_si512();
    const int field = field_bits(bytepix), raw = raw_field(bytepix);
    lanes s[VECTORS];
    __m256i pixels[VECTORS][BLOCK];
    uint64_t bit[8], last[8];
    for (int v = 0; v < VECTORS; v++) {
        for (int j = 0; j < 8; j++) {
            bit[j] = c[8 * v + j].from.bit;
            last[j] = (uint64_t)c[8 * v + j].from.last;
        }
        set(s + v, c + 8 * v, bit, last);
    }
    for (int b = 0; b < n_blocks; b++) {
        __mmask8 coded[VECTORS];
        __m512i stop_bit[VECTORS], low_bits[VECTORS], rest[VECTORS];
        int64_t most = 0;
        for (int v = 0; v < VECTORS; v++) {
            refill(s + v);
            const __m512i f = _mm512_srli_epi64(s[v].buffer, (unsigned)(64 - field));
            s[v].buffer = _mm512_slli_epi64(s[v].buffer, (unsigned)field);
            s[v].count = _mm512_sub_epi64(s[v].count, _mm512_set1_epi64(field));
            const __mmask8 same = _mm512_testn_epi64_mask(f, f);
            const __mmask8 is_raw = _mm512_cmpeq_epi64_mask(f, _mm512_set1_epi64(raw + 1));
            coded[v] = (__mmask8) ~(same | is_raw);
            stop_bit[v] = _mm512_maskz_mov_epi64(coded[v], one);
            low_bits[v] = _mm512_maskz_sub_epi64((__mmask8)~same, f, one);
            low_bits[v] = _mm512_mask_mov_epi64(low_bits[v], is_raw, _mm512_set1_epi64(8 * bytepix));
            rest[v] = _mm512_sub_epi64(_mm512_set1_epi64(64), low_bits[v]);
            most = larger(most, _mm512_reduce_max_epi64(low_bits[v]));
        }
        const int at_once = most <= 9 ? 4 : most <= 13 ? 3 : most <= 22 ? 2 : 1; /* codes that mostly fit in 56 bits */
        for (int i = 0; i < BLOCK; i += at_once)
            for (int v = 0; v < VECTORS; v++) {
                if (i)
                    refill(s + v);
                const int n = i + at_once <= BLOCK ? at_once : BLOCK - i;
                __m512i x = s[v].buffer, count = s[v].count, sum = s[v].last;
                for (int k = 0; k < n; k++) {
                    const __m512i zeros = _mm512_maskz_lzcnt_epi64(coded[v], x);
                    const __m512i skip = _mm512_add_epi64(zeros, stop_bit[v]);
                    x = _mm512_sllv_epi64(x, skip);
                    __m512i d = _mm512_or_si512(_mm512_sllv_epi64(zeros, low_bits[v]), _mm512_srlv_epi64(x, rest[v]));
                    x = _mm512_sllv_epi64(x, low_bits[v]);
                    count = _mm512_sub_epi64(count, _mm512_add_epi64(skip, low_bits[v]));
                    d = _mm512_xor_si512(_mm512_srli_epi64(d, 1), _mm512_sub_epi64(none, _mm512_and_si512(d, one)));
                    sum = _mm512_add_epi64(sum, d);
                    pixels[v][i + k] = _mm512_cvtepi64_epi32(sum);
                }
                if (!__builtin_expect(_mm512_movepi64_mask(count), 0)) {
                    s[v].buffer = x;
                    s[v].count = count;
                    s[v].last = sum;
                    continue;
                }
                /* A code did not fit into the buffer. These eight lanes read the same pixels again, one by one. */
                int32_t again[4][8];
                int64_t bits[8];
                _mm512_storeu_si512(bits, low_bits[v]);
                get(s + v, c + 8 * v, bit, last);
                for (int j = 0; j < 8; j++)
                    for (int k = 0; k < n; k++) {
                        if (coded[v] >> j & 1)
                            last[j] += unfolded(any_code(c + 8 * v + j, bit + j, (int)bits[j], bytepix));
                        else if (bits[j])
                            last[j] += unfolded(any_code(c + 8 * v + j, bit + j, raw, bytepix));
                        again[k][j] = (int32_t)last[j];
                    }
                for (int k = 0; k < n; k++)
                    pixels[v][i + k] = _mm256_loadu_si256((void *)again[k]);
                set(s + v, c + 8 * v, bit, last);
            }
        for (int v = 0; v < VECTORS; v++) {
            if (bytepix == 2)
                for (int i = 0; i < BLOCK; i++)
                    pixels[v][i] = _mm256_srai_epi32(_mm256_slli_epi32(pixels[v][i], 16), 16);
            for (int i = 0; i < BLOCK; i += 8)
                turn(pixels[v] + i, out + 8 * v, BLOCK * b + i);
        }
    }
    for (int v = 0; v < VECTORS; v++) {
        get(s + v, c + 8 * v, bit, last);
        for (int j = 0; j < 8; j++)
            to[8 * v + j] = (bl_state){(uint32_t)bit[j], wrapped((uint32_t)last[j], bytepix)};
    }
}

#endif

/* ---- the index --------------------------------------------------------------------------------------------------- */

/* Decodes all tiles, one after the other, and writes down the states on the way. Returns the number of damaged tiles.
 */
int64_t index_image(const image *g, bl_state *states, int32_t *pixels) {
    const int64_t n_tiles = g->width / g->tile_w * (g->height / g->tile_h);
    int64_t n_bad = 0;
    for (int64_t t = 0; t < n_tiles; t++) {
        bl_cell c = {g->data + g->offset[t], g->length[t], {8 * (uint32_t)g->bytepix, 0}};
        c.from.last = wrapped((uint32_t)(load(c.src) >> (64 - 8 * g->bytepix)), g->bytepix);
        *states++ = c.from;
        for (int64_t left = tile_px(g); left > 0; left -= INDEX_PX) {
            const int32_t n = (int32_t)smaller(left, INDEX_PX);
            scalar(&c, 1, g->bytepix, BLOCK, n, pixels, &c.from);
            *states++ = c.from;
            pixels += n;
        }
        n_bad += c.from.bit > 8 * (uint64_t)c.len;
    }
    return n_bad;
}

/* ---- the planner ------------------------------------------------------------------------------------------------- */

/* Adds one cell of a tile to the table. */
static void add_cell(const image *g, int64_t tile, int64_t cell, tables *t) {
    const int64_t step = g->cell_px / INDEX_PX, n_states = states_per_tile(g);
    const bl_state *s = g->states + tile * n_states;
    const bl_state from = s[cell * step], to = s[smaller((cell + 1) * step, n_states - 1)];
    const uint64_t bit = 8 * g->offset[tile] + from.bit;
    t->cells[t->n_cells] = (gpu_cell){
        .word = (uint32_t)(bit / 32),
        .bit = (uint32_t)(bit % 32),
        .n_bits = to.bit - from.bit,
        .n_px = (uint32_t)smaller(g->cell_px, tile_px(g) - cell * g->cell_px),
        .last = from.last,
        .end = to.last,
        .out = (uint32_t)(t->n_cells * g->cell_px),
    };
    /* The bytes are far apart, and the index knows where they are. So ask for all of them before anybody needs one. */
    for (uint64_t p = bit / 8, end = p + (to.bit - from.bit) / 8 + 1; t->cpu_reads && p < end + 64; p += 64)
        __builtin_prefetch(g->data + p);
    t->n_cells++;
}

/* Adds n pixels of a tile, from pixel `at` on, that go to `out`. The first of them is number `in` among the decoded
 * pixels. The dither sequence starts at a place that depends on the tile, and goes on elsewhere when it ends. */
static void add_run(const image *g, int64_t tile, int64_t at, int64_t n, int64_t in, int64_t out, tables *t) {
    gpu_run run = {.scale = g->scale[tile], .zero = g->zero[tile], .blank = g->blank, .flags = g->flags};
    int64_t seed = 0, next = 0, room = n;
    if (g->flags & GPU_DITHER) {
        seed = (tile + g->dither0 - 1) % N_DITHER;
        next = (int)(dither[seed] * 500) + at;
        for (; next >= N_DITHER; next += (int)(dither[seed] * 500) - N_DITHER)
            seed = (seed + 1) % N_DITHER;
        room = N_DITHER - next;
    }
    for (int64_t done = 0; done < n;) {
        run.in = (uint32_t)(in + done);
        run.out = (uint32_t)(out + done);
        run.n = (uint32_t)smaller(room, n - done);
        run.dither = (uint32_t)next;
        t->runs[t->n_runs++] = run;
        done += run.n;
        seed = (seed + 1) % N_DITHER;
        next = (int)(dither[seed] * 500);
        room = N_DITHER - next;
    }
}

/* Adds the cells and runs of one cutout, whose pixels go to `out` and after. Returns 0, or -1 when a table is full. */
static int add_cutout(const image *g, int64_t y, int64_t x, int64_t h, int64_t w, int64_t out, tables *t) {
    const int64_t across = g->width / g->tile_w, cell_px = g->cell_px;
    for (int64_t ty = y / g->tile_h; ty * g->tile_h < y + h; ty++)
        for (int64_t tx = x / g->tile_w; tx * g->tile_w < x + w; tx++) {
            const int64_t tile = ty * across + tx, top = ty * g->tile_h, left = tx * g->tile_w;
            const int64_t from = larger(x, left), n = smaller(x + w, left + g->tile_w) - from;
            int64_t listed = -1; /* the last cell of this tile that is in the table */
            for (int64_t row = larger(y, top); row < smaller(y + h, top + g->tile_h); row++) {
                const int64_t at = (row - top) * g->tile_w + from - left;
                const int64_t first = at / cell_px, last = (at + n - 1) / cell_px;
                if (t->n_cells + last - first + 1 > t->cells_room || t->n_runs + n / N_DITHER + 2 > t->runs_room)
                    return -1;
                for (int64_t c = larger(first, listed + 1); c <= last; c++)
                    add_cell(g, tile, c, t);
                listed = last;
                const int64_t in = (t->n_cells - 1 - (last - first)) * cell_px + at % cell_px;
                add_run(g, tile, at, n, in, out + (row - y) * w + from - x, t);
            }
        }
    return 0;
}

/* Plans n cutouts of h x w pixels, where yx has the lowest pixel of each. Returns 0, or -1 when there is no room. */
int32_t plan(const image *g, const int64_t *yx, int64_t n, int64_t h, int64_t w, tables *t) {
    t->n_cells = t->n_runs = t->n_words = 0;
    for (int64_t i = 0; i < n; i++) {
        const int64_t before = t->n_cells;
        if (add_cutout(g, yx[2 * i], yx[2 * i + 1], h, w, i * h * w, t))
            return -1;
        for (gpu_cell *c = t->cells + before; t->words && c < t->cells + t->n_cells; c++) {
            const int64_t size = (c->bit + (int64_t)c->n_bits + 31) / 32;
            if (t->n_words + size > t->words_room)
                return -1;
            memcpy(t->words + t->n_words, g->data + 4 * (uint64_t)c->word, 4 * (size_t)size);
            c->word = (uint32_t)t->n_words;
            t->n_words += size;
        }
    }
    return 0;
}

/* ---- the CPU route ----------------------------------------------------------------------------------------------- */

/* One cell of the table as the contract describes it. */
static bl_cell as_cell(const image *g, const gpu_cell *c) {
    return (bl_cell){g->data + 4 * (uint64_t)c->word, (c->bit + c->n_bits + 7) / 8, {c->bit, c->last}};
}
static int is_bad(const gpu_cell *c, bl_state end) {
    return end.bit != c->bit + c->n_bits || end.last != c->end;
}

static int64_t decode_each(const image *g, const gpu_cell *const *cells, int n, int32_t *pixels) {
    int64_t n_bad = 0;
    for (int i = 0; i < n; i++) {
        const bl_cell c = as_cell(g, cells[i]);
        bl_state end;
        scalar(&c, 1, g->bytepix, BLOCK, (int32_t)cells[i]->n_px, pixels + cells[i]->out, &end);
        n_bad += is_bad(cells[i], end);
    }
    return n_bad;
}

/* Up to 32 cells of cell_px pixels. */
static int64_t decode_full(const image *g, const gpu_cell *const *cells, int n, int32_t *pixels) {
#ifdef __AVX512BW__
    static _Thread_local int32_t nowhere[1024];
    if (n >= LANES / 4 && g->bytepix > 1) { /* fewer cells are faster one by one */
        bl_cell c[LANES];
        int32_t *out[LANES];
        bl_state end[LANES];
        int64_t n_bad = 0;
        for (int i = 0; i < LANES; i++) { /* lanes without a cell do the last one again */
            c[i] = i < n ? as_cell(g, cells[i]) : c[n - 1];
            out[i] = i < n ? pixels + cells[i]->out : nowhere;
        }
        lockstep(c, g->bytepix, g->cell_px / BLOCK, out, end);
        for (int i = 0; i < n; i++)
            n_bad += is_bad(cells[i], end[i]);
        return n_bad;
    }
#endif
    return decode_each(g, cells, n, pixels);
}

/* What the kernel rice_cells does. The cells must point into the image. Returns the number of cells that do not end as
 * the index says. */
int64_t decode(const image *g, const gpu_cell *cells, int64_t n_cells, int32_t *pixels) {
    const gpu_cell *full[32];
    int64_t n_bad = 0;
    int n = 0;
    for (const gpu_cell *c = cells; c < cells + n_cells; c++) {
        if (c->n_px == (uint32_t)g->cell_px)
            full[n++] = c;
        else /* at the end of a tile */
            n_bad += decode_each(g, &c, 1, pixels);
        if (n == 32) {
            n_bad += decode_full(g, full, n, pixels);
            n = 0;
        }
    }
    return n_bad + decode_full(g, full, n, pixels);
}

/* What the kernel to_float32 does. The compiler makes a better job of three simple loops than of one with everything.
 */
static void convert(const int32_t *restrict in, const gpu_run *run, const float *restrict random, float *restrict out) {
    const double scale = run->scale, zero = run->zero;
    const int32_t blank = run->blank, n = (int32_t)run->n;
    if (run->flags & GPU_DITHER)
        for (int32_t i = 0; i < n; i++)
            out[i] = (float)(((double)in[i] - (double)random[i] + 0.5) * scale + zero);
    else
        for (int32_t i = 0; i < n; i++)
            out[i] = (float)((double)in[i] * scale + zero);
    if (run->flags & BL_EXACT_ZERO)
        for (int32_t i = 0; i < n; i++)
            out[i] = in[i] == BL_ZERO_CODE ? 0 : out[i];
    if (run->flags & BL_HAS_BLANK)
        for (int32_t i = 0; i < n; i++)
            out[i] = in[i] == blank ? NAN : out[i];
}

/* Fills out with n cutouts. Returns the number of cells that did not end as the index says, or -1 without memory. */
int64_t cutouts(const image *g, const int64_t *yx, int64_t n, int64_t h, int64_t w, float *out) {
    static _Thread_local tables t = {.cpu_reads = 1};
    static _Thread_local int32_t *pixels;
    static _Thread_local int64_t room;
    const int64_t most = h * (w / g->cell_px + 2 * (w / g->tile_w + 2));
    if (most > t.cells_room || most * g->cell_px > room) {
        free(t.cells);
        free(t.runs);
        free(pixels);
        t.cells_room = t.runs_room = most;
        room = most * g->cell_px;
        t.cells = aligned_alloc(64, ((size_t)most * sizeof *t.cells + 63) & ~(size_t)63);
        t.runs = aligned_alloc(64, ((size_t)most * sizeof *t.runs + 63) & ~(size_t)63);
        pixels = aligned_alloc(64, ((size_t)room * sizeof *pixels + 63) & ~(size_t)63);
        if (!t.cells || !t.runs || !pixels) {
            t.cells_room = room = 0;
            return -1;
        }
    }
    int64_t n_bad = 0;
    for (int64_t i = 0; i < n; i++) {
        if (plan(g, yx + 2 * i, 1, h, w, &t))
            return -1;
        n_bad += decode(g, t.cells, t.n_cells, pixels);
        for (int64_t k = 0; k < t.n_runs; k++)
            convert(pixels + t.runs[k].in, t.runs + k, dither + t.runs[k].dither, out + i * h * w + t.runs[k].out);
    }
    return n_bad;
}
