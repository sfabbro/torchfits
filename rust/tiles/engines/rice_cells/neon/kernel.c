/* Decodes up to 16 cells in lockstep, 4 in each NEON register, for ARM processors.
 *
 * Cells are independent, so the next code of every cell can be read at the same time. Each lane of 32 bits belongs to
 * one cell and holds its next bits. All lanes start a block at the same pixel. What differs between them, such as the
 * number of low bits or a block without codes, is a number in a register and never a branch.
 *
 * Every lane fetches 64 bits at once, which serve a group of codes. The widest field among the lanes decides how many
 * codes that is. A code that does not fit, which happens in about one group in a hundred, is read again on its own.
 */
#include <arm_neon.h>
#include <stdbool.h>
#include <string.h>

#include "kernels.h"

#define INLINE static inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 8")
#define EACH_VECTOR UNROLL for (int v = 0; v < vectors; v++)

enum {
    LANES = 4,
    MOST_VECTORS = 4,         /* more than one, because a fetch takes long and others can be decoded meanwhile */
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

/* ---- four lanes -------------------------------------------------------------------------------------------------- */

typedef struct {
    const uint8_t *src[LANES]; /* the first byte of each cell */
    uint32x4_t limit;          /* bytes of the stream from there on */
    uint32x4_t pos;            /* the next bit, counted from there */
    uint32x4_t last;           /* the pixel before */
    /* of the current block */
    uint32x4_t coded;     /* all ones in lanes that hold codes, not plain numbers or nothing */
    uint32x4_t field;     /* bits of a code besides its zeros */
    int32x4_t to_the_end; /* field - 32 */
    uint32x4_t one;       /* what the one of a code is worth, in front of its low bits. 0 for lanes without codes */
    /* the next FETCHED bits of cells 0, 1 and 2, 3, left aligned */
    uint64x2_t a, b;
} lanes;

INLINE void skip(lanes *s, uint32x4_t bits) {
    s->a = vshlq_u64(s->a, vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(bits))));
    s->b = vshlq_u64(s->b, vreinterpretq_s64_u64(vmovl_high_u32(bits)));
}

/* The next 32 bits of every lane. */
INLINE uint32x4_t window_of(const lanes *s) {
    return vuzp2q_u32(vreinterpretq_u32_u64(s->a), vreinterpretq_u32_u64(s->b));
}

/* Load eight bytes for every lane. No load starts after the end of a stream, so all of them stay inside the padding. */
INLINE void fetch(lanes *s) {
    uint32_t byte[LANES];
    vst1q_u32(byte, vminq_u32(vshrq_n_u32(s->pos, 3), s->limit));
    uint8x16_t a = vcombine_u8(vld1_u8(s->src[0] + byte[0]), vld1_u8(s->src[1] + byte[1]));
    uint8x16_t b = vcombine_u8(vld1_u8(s->src[2] + byte[2]), vld1_u8(s->src[3] + byte[3]));
    s->a = vreinterpretq_u64_u8(vrev64q_u8(a));
    s->b = vreinterpretq_u64_u8(vrev64q_u8(b));
    skip(s, vandq_u32(s->pos, vdupq_n_u32(7)));
}

/* Read the field that starts a block. Returns the most bits that a code has besides its zeros, for every lane. */
INLINE uint32x4_t start_block(lanes *s, layout is) {
    const uint32x4_t width = vdupq_n_u32(is.field_bits);
    uint32x4_t field = vshlq_u32(window_of(s), vdupq_n_s32((int)is.field_bits - 32));
    skip(s, width);
    s->pos = vaddq_u32(s->pos, width);

    const uint32x4_t raw = vceqq_u32(field, vdupq_n_u32(is.raw));
    s->coded = vbicq_u32(vtstq_u32(field, field), raw);
    s->field = field = vbslq_u32(raw, vdupq_n_u32(is.bits), field);
    s->to_the_end = vsubq_s32(vreinterpretq_s32_u32(field), vdupq_n_s32(32));
    s->one = vandq_u32(s->coded, vshlq_u32(vdupq_n_u32(1), vreinterpretq_s32_u32(vsubq_u32(field, vdupq_n_u32(1)))));
    return field;
}

/* Read the next code of every lane from its window. `used` says how long it was.
 *
 * Moved to the lower end of the lane, a code is the one and the low bits, because its zeros vanish. Each zero is worth
 * as much as the one, and the one itself is worth nothing.
 */
INLINE uint32x4_t next_codes(const lanes *s, uint32x4_t *window, uint32x4_t *used) {
    const uint32x4_t zeros = vandq_u32(vclzq_u32(*window), s->coded);
    const uint32x4_t code = vshlq_u32(*window, vaddq_s32(vreinterpretq_s32_u32(zeros), s->to_the_end));
    *used = vaddq_u32(zeros, s->field);
    *window = vshlq_u32(*window, vreinterpretq_s32_u32(*used));
    return vsubq_u32(vmlaq_u32(code, zeros, s->one), s->one);
}

/* Read a group again in the lanes where it did not fit. */
static __attribute__((noinline, cold)) void read_again(const lanes *s, uint32x4_t which, int codes, uint32x4_t *folded,
                                                       uint32x4_t *pos) {
    uint32_t again[LANES], start[LANES], limit[LANES], field[LANES], coded[LANES], end[LANES], value[8][LANES];
    vst1q_u32(again, which);
    vst1q_u32(start, s->pos);
    vst1q_u32(limit, s->limit);
    vst1q_u32(field, s->field);
    vst1q_u32(coded, s->coded);
    vst1q_u32(end, *pos);
    memcpy(value, folded, 16 * (size_t)codes);
    for (int lane = 0; lane < LANES; lane++) {
        if (!again[lane])
            continue;
        reader r = {s->src[lane], start[lane], 8 * (uint64_t)limit[lane]};
        for (int i = 0; i < codes; i++)
            value[i][lane] = coded[lane] ? next_code(&r, field[lane] - 1) : next_number(&r, field[lane]);
        end[lane] = (uint32_t)r.at;
    }
    memcpy(folded, value, 16 * (size_t)codes);
    *pos = vld1q_u32(end);
}

/* Read `windows * per_window` codes in every lane, undo the folding and add up the differences. All codes of one window
 * must fit into 32 bits, and all windows into `room`. */
INLINE void read_group(lanes *s, int vectors, int windows, int per_window, int room, uint32x4_t (*pixels)[32], int at) {
    const int codes = windows * per_window;
    uint32x4_t folded[MOST_VECTORS][8], total[MOST_VECTORS], most[MOST_VECTORS], too_long[MOST_VECTORS];
    UNROLL for (int w = 0; w < windows; w++) {
        uint32x4_t window[MOST_VECTORS], used[MOST_VECTORS], n;
        EACH_VECTOR {
            window[v] = window_of(&s[v]);
            folded[v][w * per_window] = next_codes(&s[v], &window[v], &used[v]);
        }
        UNROLL for (int i = 1; i < per_window; i++) EACH_VECTOR {
            folded[v][w * per_window + i] = next_codes(&s[v], &window[v], &n);
            used[v] = vaddq_u32(used[v], n);
        }
        EACH_VECTOR {
            total[v] = w ? vaddq_u32(total[v], used[v]) : used[v];
            most[v] = w ? vmaxq_u32(most[v], used[v]) : used[v];
            if (w + 1 < windows)
                skip(&s[v], used[v]);
        }
    }
    uint32x4_t any = vdupq_n_u32(0);
    EACH_VECTOR {
        too_long[v] = vcgtq_u32(total[v], vdupq_n_u32((uint32_t)room));
        too_long[v] = vorrq_u32(too_long[v], vcgtq_u32(most[v], vdupq_n_u32(32)));
        any = vorrq_u32(any, too_long[v]);
        total[v] = vaddq_u32(s[v].pos, total[v]);
    }
    if (__builtin_expect(vmaxvq_u32(any) != 0, 0))
        EACH_VECTOR {
            /* copies, because arrays whose address is taken would leave the registers for good */
            const lanes before = s[v];
            uint32x4_t again[8], end = total[v];
            UNROLL for (int i = 0; i < codes; i++) again[i] = folded[v][i];
            read_again(&before, too_long[v], codes, again, &end);
            UNROLL for (int i = 0; i < codes; i++) folded[v][i] = again[i];
            total[v] = end;
        }
    EACH_VECTOR s[v].pos = total[v];
    UNROLL for (int i = 0; i < codes; i++) EACH_VECTOR {
        const uint32x4_t negative = vtstq_u32(folded[v][i], vdupq_n_u32(1));
        s[v].last = vaddq_u32(s[v].last, veorq_u32(vshrq_n_u32(folded[v][i], 1), negative));
        pixels[v][at + i] = s[v].last;
    }
}

/* Read as many groups of this shape as still fit into a block of n pixels, from pixel `at` on. */
INLINE int read_groups(lanes *s, int vectors, int windows, int per_window, layout is, uint32x4_t (*pixels)[32], int at,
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

/* Where the pixels of 4 lanes go: the first `rows` lanes each have a row, in which n pixels are left. */
typedef struct {
    int32_t *out;
    int64_t stride;
    int rows, n;
} target;

INLINE void store_row(target t, int row, int32x4_t pixels) {
    if (row < t.rows && t.n >= 4) {
        vst1q_s32(t.out + row * t.stride, pixels);
    } else if (row < t.rows) {
        int32_t values[4];
        vst1q_s32(values, pixels);
        memcpy(t.out + row * t.stride, values, 4 * (size_t)t.n);
    }
}

/* Turn 4 steps of 4 lanes into 4 rows of 4 pixels. */
INLINE void store_rows(const uint32x4_t *step, int bytepix, target t) {
    int32x4_t p[4];
    UNROLL for (int i = 0; i < 4; i++) {
        p[i] = vreinterpretq_s32_u32(step[i]);
        if (bytepix == 1)
            p[i] = vandq_s32(p[i], vdupq_n_s32(0xff));
        if (bytepix == 2)
            p[i] = vshrq_n_s32(vshlq_n_s32(p[i], 16), 16);
    }
    const int64x2_t a = vreinterpretq_s64_s32(vzip1q_s32(p[0], p[1])),
                    b = vreinterpretq_s64_s32(vzip1q_s32(p[2], p[3]));
    const int64x2_t c = vreinterpretq_s64_s32(vzip2q_s32(p[0], p[1])),
                    d = vreinterpretq_s64_s32(vzip2q_s32(p[2], p[3]));
    store_row(t, 0, vreinterpretq_s32_s64(vzip1q_s64(a, b)));
    store_row(t, 1, vreinterpretq_s32_s64(vzip2q_s64(a, b)));
    store_row(t, 2, vreinterpretq_s32_s64(vzip1q_s64(c, d)));
    store_row(t, 3, vreinterpretq_s32_s64(vzip2q_s64(c, d)));
}

/* Decode n_cells <= 4 * vectors cells. Lanes without a cell repeat the last one. */
INLINE int32_t decode(const bl_cell *cells, int n_cells, int vectors, layout is, int32_t block, int32_t n_px,
                      int32_t *out, bl_state *to) {
    uint32_t start[MOST_VECTORS][LANES], pos[MOST_VECTORS][LANES], limit[MOST_VECTORS][LANES],
        last[MOST_VECTORS][LANES];
    lanes s[MOST_VECTORS];
    EACH_VECTOR {
        for (int lane = 0; lane < LANES; lane++) {
            const int i = v * LANES + lane;
            const bl_cell *cell = &cells[i < n_cells ? i : n_cells - 1];
            const uint32_t byte = cell->from.bit / 8 < cell->len ? cell->from.bit / 8 : cell->len;
            s[v].src[lane] = cell->src + byte;
            start[v][lane] = byte;
            pos[v][lane] = cell->from.bit % 8; /* cells that start after the end have a limit of 0 and are found out */
            limit[v][lane] = cell->len - byte < LONGEST_STREAM ? cell->len - byte : LONGEST_STREAM;
            last[v][lane] = (uint32_t)cell->from.last;
        }
        s[v].limit = vld1q_u32(limit[v]);
        s[v].pos = vld1q_u32(pos[v]);
        s[v].last = vld1q_u32(last[v]);
    }

    for (int32_t first = 0; first < n_px; first += block) {
        const int n = n_px - first < block ? n_px - first : block;
        uint32x4_t pixels[MOST_VECTORS][32], fields = vdupq_n_u32(0);
        EACH_VECTOR {
            fetch(&s[v]);
            fields = vmaxq_u32(fields, start_block(&s[v], is));
        }
        const uint32_t widest = vmaxvq_u32(fields);
        int at = 0;
        if (widest <= 4)
            at = read_groups(s, vectors, 2, 4, is, pixels, at, n);
        if (widest <= 9)
            at = read_groups(s, vectors, 2, 2, is, pixels, at, n);
        if (widest <= 16)
            at = read_groups(s, vectors, 3, 1, is, pixels, at, n);
        if (widest <= 24)
            at = read_groups(s, vectors, 2, 1, is, pixels, at, n);
        read_groups(s, vectors, 1, 1, is, pixels, at, n);
        EACH_VECTOR {
            int32_t *rows = out + (int64_t)v * LANES * n_px + first;
            for (int i = 0; i < n; i += 4)
                store_rows(&pixels[v][i], is.bytepix, (target){rows + i, n_px, n_cells - v * LANES, n - i});
        }
    }

    int32_t status = 0;
    EACH_VECTOR {
        vst1q_u32(pos[v], s[v].pos);
        vst1q_u32(last[v], s[v].last);
    }
    for (int i = 0; i < n_cells; i++) {
        const int v = i / LANES, lane = i % LANES;
        to[i] = (bl_state){8 * start[v][lane] + pos[v][lane], wrap(last[v][lane], is.bytepix)};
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
        } else if (vectors > 2) {
            n = left < 4 * LANES ? (int)left : 4 * LANES;
            status |= decode(c, n, 4, is, block, n_px, rows, &to[i]);
        } else if (vectors == 2) {
            n = (int)left;
            status |= decode(c, n, 2, is, block, n_px, rows, &to[i]);
        } else {
            n = (int)left;
            status |= decode(c, n, 1, is, block, n_px, rows, &to[i]);
        }
        i += n;
    }
    return status;
}
