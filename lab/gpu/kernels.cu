// The GPU kernels: the two operations of rust/tiles/include/kernels.h, a small network that trains on their output, and a kernel
// that measures the clock. The file compiles as CUDA C++, and as plain C++ in emulate.cpp, which runs the same code on
// a CPU. No kernel uses shared memory or barriers, so a CPU can run one thread after the other.
//
// How cells are decoded: one cell per thread. The 32 threads of a warp do the same thing at the same time, because
// block headers fall on the same pixel in all of them, and a pixel costs the same whatever its value is. Three rare
// cases would make a warp wait for one of its threads:
//   - A block of equal pixels has no codes. It is decoded as 32 codes of one bit, from a buffer full of ones.
//   - A code can have any length, but the 64-bit buffer holds only 33 fresh bits after a refill. On four surveys, two
//     codes do not fit once in ten thousand times. Four pixels are therefore decoded as if all codes fit, and a single
//     test finds out whether they did. If not, `careful` reads the four again.
//   - A block of raw pixels always fails that test, so `careful` reads it too.
#include "tables.h"

#define INLINE __device__ __forceinline__

// ---- instructions that C++ has no operator for -------------------------------------------------------------------

#ifdef __CUDA_ARCH__
// PTX shifts are defined for every distance, and longer ones give zero.
INLINE uint32_t shift_right(uint32_t x, uint32_t by) {
    uint32_t r;
    asm("shr.u32 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(by));
    return r;
}
// The 32 bits that follow the first `skip` bits of hi:lo. Zeros come after the end.
INLINE uint32_t window(uint32_t hi, uint32_t lo, uint32_t skip) {
    uint64_t r;
    asm("shl.b64 %0, %1, %2;" : "=l"(r) : "l"((uint64_t)hi << 32 | lo), "r"(skip));
    return (uint32_t)(r >> 32);
}
// The position of the highest bit that is set, or -1.
INLINE int32_t highest_bit(uint32_t x) {
    int32_t r;
    asm("bfind.u32 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}
// -1 when x is odd, 0 when it is even.
INLINE uint32_t odd_mask(uint32_t x) {
    uint32_t r;
    asm("bfe.s32 %0, %1, 0, 1;" : "=r"(r) : "r"(x));
    return r;
}
// Hides where a value came from. Otherwise the compiler computes shifted constants and addresses again in every turn of
// a loop, which saves registers that nobody needs.
INLINE uint32_t opaque(uint32_t x) {
    uint32_t r;
    asm("mov.b32 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}
INLINE const uint32_t *opaque(const uint32_t *x) {
    const uint32_t *r;
    asm("mov.b64 %0, %1;" : "=l"(r) : "l"(x));
    return r;
}
// Reads global memory. Behind an opaque pointer the compiler would have to ask at run time what kind of memory it is.
INLINE uint32_t load(const uint32_t *p) {
    uint32_t r;
    asm("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}
INLINE uint64_t nanoseconds() {
    uint64_t r;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r));
    return r;
}
#else
INLINE uint32_t shift_right(uint32_t x, uint32_t by) {
    return by < 32 ? x >> by : 0;
}
INLINE uint32_t window(uint32_t hi, uint32_t lo, uint32_t skip) {
    return skip < 64 ? (uint32_t)(((uint64_t)hi << 32 | lo) << skip >> 32) : 0;
}
INLINE int32_t highest_bit(uint32_t x) {
    return x ? 31 - __builtin_clz(x) : -1;
}
INLINE uint32_t odd_mask(uint32_t x) {
    return 0u - (x & 1);
}
INLINE uint32_t opaque(uint32_t x) {
    return x;
}
INLINE const uint32_t *opaque(const uint32_t *x) {
    return x;
}
INLINE uint32_t load(const uint32_t *p) {
    return *p;
}
#endif

INLINE uint32_t big_endian(uint32_t x) {
    return __byte_perm(x, 0, 0x0123);
}
INLINE uint32_t smaller(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

// ---- operation rice_cells ----------------------------------------------------------------------------------------

template <int BYTEPIX> struct Rice {
    enum { FIELD = BYTEPIX == 4 ? 5 : BYTEPIX == 2 ? 4 : 3 }; // bits of the field in front of every block
    enum { RAW = BYTEPIX == 4 ? 25 : BYTEPIX == 2 ? 14 : 6 }; // the number of low bits that means raw pixels

    static INLINE int32_t wrapped(uint32_t x) {
        return BYTEPIX == 4 ? (int32_t)x : BYTEPIX == 2 ? (int32_t)(int16_t)x : (int32_t)(x & 0xff);
    }
};

struct Reader {
    const uint32_t *words; // the first word of the cell
    uint32_t next;         // the word to load next, counted from there
    uint32_t hi, lo;       // the two words before it
    uint32_t used;         // how many of their 64 bits have been read

    INLINE uint32_t word(uint32_t i) const { return big_endian(load(words + i)); }

    // Bits from the first word to the next bit.
    INLINE uint32_t position() const { return next * 32 - 64 + used; }

    INLINE void go_to(uint32_t position) {
        next = position / 32 + 2;
        used = position % 32;
        hi = word(next - 2);
        lo = word(next - 1);
    }
    // Afterwards 33 bits or more are left. `used` must be below 64.
    INLINE void refill() {
        if (used >= 32) {
            hi = lo;
            lo = word(next++);
        }
        used %= 32;
    }
    // The same, but only zeros follow after the word `end`.
    INLINE void refill(uint32_t end) {
        if (used >= 32) {
            hi = lo;
            lo = next < end ? word(next) : 0;
            next++;
            used -= 32;
        }
    }
};

struct BlockRule {
    uint32_t low_bits;
    uint32_t minus_one; // -1 << low_bits
    uint32_t half_bias; // 15 << low_bits
};

// Reads one code of at most 32 bits. The result is the number of bits after the code in a 32-bit window, which is
// negative, and so has high bits set, when the code is longer.
//
// A code is n zeros, a one and the low bits. With the position p of the one, 31 - n, and with everything from the one
// on moved down to t, the difference is (n << low_bits) + t - (1 << low_bits) = t - (p << low_bits) + (30 << low_bits).
// The last term is even, so it can wait until the sign bit is off. This takes ten instructions per pixel.
INLINE uint32_t quick(Reader &r, uint32_t &last, BlockRule rule) {
    const uint32_t ahead = window(r.hi, r.lo, r.used);
    const uint32_t one = highest_bit(ahead), after = one - rule.low_bits;
    const uint32_t difference = shift_right(ahead, after) + one * rule.minus_one;
    r.used += 32 - after;
    last += ((uint32_t)((int32_t)difference >> 1) + rule.half_bias) ^ odd_mask(difference);
    return after;
}

// Reads one pixel of any kind. It loads nothing from the word `end` on.
template <int BYTEPIX> INLINE void careful(Reader &r, uint32_t &last, uint32_t low_bits, uint32_t end) {
    uint32_t difference;
    r.refill(end);
    if (low_bits == Rice<BYTEPIX>::RAW) {
        difference = window(r.hi, r.lo, r.used) >> (32 - 8 * BYTEPIX);
        r.used += 8 * BYTEPIX;
    } else {
        uint32_t zeros = 0, ahead;
        while (!(ahead = window(r.hi, r.lo, r.used)) && r.next <= end + 2) {
            zeros += 32;
            r.used += 32;
            r.refill(end);
        }
        zeros += 31 - highest_bit(ahead);
        r.used += 32 - highest_bit(ahead);
        r.refill(end);
        difference = zeros << low_bits | shift_right(window(r.hi, r.lo, r.used), 32 - low_bits);
        r.used += low_bits;
    }
    last += (difference >> 1) ^ odd_mask(difference);
}

enum Layout {
    ROWS,    // pixel k of a cell is at out + k. This is the layout of the contract
    WARPS,   // pixel k is at out + 32 * k, so that the 32 threads of a warp write side by side
    NOWHERE, // only the end state is written. Two of the three layouts exist to find out what writing costs
};

template <int BYTEPIX, int BLOCK, Layout LAYOUT>
INLINE void decode(const uint32_t *__restrict__ data, const gpu_cell *__restrict__ cells, uint32_t n_cells,
                   int32_t *__restrict__ out, bl_state *__restrict__ to, uint32_t *__restrict__ n_bad) {
    typedef Rice<BYTEPIX> R;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_cells)
        return;
    const gpu_cell c = cells[i];
    const uint32_t end = (c.bit + c.n_bits + 31) / 32; // words in the cell
    Reader r;
    r.words = opaque(data + c.word);
    r.go_to(c.bit);
    uint32_t last = c.last, k = 0;
    int32_t *put = out + c.out;

    while (k < c.n_px) {
        // The reader is at most two words ahead of the bits it has read, so a sound cell never stops here. From here on
        // a block loads 16 words or fewer without looking, which GPU_GUARD covers.
        if (r.next > end + 2)
            break;
        r.refill(end);
        uint32_t low_bits = (window(r.hi, r.lo, r.used) >> (32 - R::FIELD)) - 1;
        r.used += R::FIELD;

        const uint32_t after_field = r.position();
        const bool all_equal = low_bits == 0xffffffff;
        if (all_equal) {
            low_bits = 0;
            r.hi = r.lo = 0xffffffff;
            r.used = 0;
        }
        BlockRule rule;
        rule.low_bits = opaque(low_bits == R::RAW ? 64 : low_bits); // with 64, no code ever fits
        rule.minus_one = opaque(0xffffffffu << low_bits);
        rule.half_bias = opaque(15u << low_bits);

        const uint32_t stop = smaller(k + BLOCK, c.n_px);
#pragma unroll 1
        for (; k + 4 <= stop; k += 4) {
            const uint32_t next = r.next, used = r.used;
            uint32_t v[4], x = last, misfit;
            r.refill();
            misfit = quick(r, x, rule);
            v[0] = x;
            misfit |= quick(r, x, rule);
            v[1] = x;
            misfit |= r.used;
            r.refill();
            misfit |= quick(r, x, rule);
            v[2] = x;
            misfit |= quick(r, x, rule);
            v[3] = x;
            misfit |= r.used;
            // All six numbers are in 0..63 if and only if every code fitted into its window and into the buffer.
            if (misfit & ~63u) {
                r.go_to(next * 32 - 64 + used);
                x = last;
#pragma unroll 1
                for (int j = 0; j < 4; j++) {
                    careful<BYTEPIX>(r, x, low_bits, end);
                    v[0] = v[1];
                    v[1] = v[2];
                    v[2] = v[3];
                    v[3] = x;
                }
                if (r.next > end + 2)
                    break;
            }
            last = x;
            if (LAYOUT == ROWS) {
                *(int4 *)put = make_int4(R::wrapped(v[0]), R::wrapped(v[1]), R::wrapped(v[2]), R::wrapped(v[3]));
                put += 4;
            } else if (LAYOUT == WARPS) {
                for (int j = 0; j < 4; j++)
                    put[32 * j] = R::wrapped(v[j]);
                put += 128;
            }
        }
#pragma unroll 1
        for (; k < stop; k++) { // at the end of a cell whose size is not a multiple of 4, or of a damaged one
            careful<BYTEPIX>(r, last, low_bits, end);
            if (LAYOUT != NOWHERE)
                *put = R::wrapped(last);
            put += LAYOUT == WARPS ? 32 : 1;
        }
        if (all_equal)
            r.go_to(after_field);
    }
    const uint32_t n_bits = r.position() - c.bit;
    to[i].bit = n_bits;
    to[i].last = R::wrapped(last);
    if (n_bits != c.n_bits || R::wrapped(last) != c.end)
        atomicAdd(n_bad, 1u);
}

// Decodes n_cells cells, one per thread, in blocks of up to 128. to[i] receives the state after cell i, where `bit`
// counts from the start of the cell, and n_bad grows by the number of cells that did not end as predicted. The launch
// bounds leave 40 registers per thread. Without them the compiler recomputes constants in the loop and saves none that
// count.
#define RICE_CELLS(name, bytepix, block, layout)                                                                       \
    extern "C" __global__ __launch_bounds__(128, 12) void name(                                                        \
        const uint32_t *data, const gpu_cell *cells, uint32_t n_cells, int32_t *out, bl_state *to, uint32_t *n_bad) {  \
        decode<bytepix, block, layout>(data, cells, n_cells, out, to, n_bad);                                          \
    }
RICE_CELLS(rice_cells_1_16, 1, 16, ROWS)
RICE_CELLS(rice_cells_1_32, 1, 32, ROWS)
RICE_CELLS(rice_cells_2_16, 2, 16, ROWS)
RICE_CELLS(rice_cells_2_32, 2, 32, ROWS)
RICE_CELLS(rice_cells_4_16, 4, 16, ROWS)
RICE_CELLS(rice_cells_4_32, 4, 32, ROWS)
RICE_CELLS(rice_warps_2_32, 2, 32, WARPS)
RICE_CELLS(rice_warps_4_32, 4, 32, WARPS)
RICE_CELLS(rice_nowhere_2_32, 2, 32, NOWHERE)
RICE_CELLS(rice_nowhere_4_32, 4, 32, NOWHERE)

// ---- operation to_float32 ----------------------------------------------------------------------------------------

// Converts runs of pixels and puts each run in its place. Blocks have two dimensions: y picks the run, and the threads
// along x take turns with its pixels, so neighbours read and write side by side. Every operation is rounded by itself,
// which the compiler option --fmad=false guarantees.
extern "C" __global__ void to_float32(const int32_t *__restrict__ in, const gpu_run *__restrict__ runs, uint32_t n_runs,
                                      const float *__restrict__ dither, float *__restrict__ out) {
    const uint32_t i = blockIdx.x * blockDim.y + threadIdx.y;
    if (i >= n_runs)
        return;
    const gpu_run run = runs[i];
    in += run.in;
    dither += run.dither;
    out += run.out;
#pragma unroll 1
    for (uint32_t k = threadIdx.x; k < run.n; k += blockDim.x) {
        const int32_t stored = in[k];
        double value = stored;
        if (run.flags & GPU_DITHER)
            value = value - (double)dither[k] + 0.5;
        float result = (float)(value * run.scale + run.zero);
        if ((run.flags & BL_EXACT_ZERO) && stored == BL_ZERO_CODE)
            result = 0;
        if ((run.flags & BL_HAS_BLANK) && stored == run.blank)
            result = nanf("");
        out[k] = result;
    }
}

// ---- a model that trains -----------------------------------------------------------------------------------------
//
// An autoencoder for patches of 8 x 8 pixels: fully connected layers, a squared error, and plain gradient descent.
// Nearly all of its time goes into matrix products, as in any network, so it is a fair neighbour for the decoder.

// Cuts images into rows of 64 numbers of moderate size. One thread per number.
extern "C" __global__ void patches(const float *__restrict__ images, uint32_t height, uint32_t width,
                                   uint32_t n_patches, float *__restrict__ x) {
    const uint32_t patch = blockIdx.x * blockDim.y + threadIdx.y, at = threadIdx.x;
    if (patch >= n_patches)
        return;
    const uint32_t across = width / 8, image = patch / (across * (height / 8)),
                   inside = patch % (across * (height / 8));
    const uint32_t row = inside / across * 8 + at / 8, column = inside % across * 8 + at % 8;
    const float value = images[(image * height + row) * width + column];
    x[patch * 64 + at] = value == value ? 0.1f * asinhf(value) : 0.0f;
}

// c[n][m] = a[n][inner] b[inner][m]. A turned matrix is stored with rows and columns exchanged. All sizes are multiples
// of 4, and one thread computes 4 x 4 numbers.
template <bool TURNED_A, bool TURNED_B>
INLINE void multiply(const float *__restrict__ a, const float *__restrict__ b, uint32_t n, uint32_t m, uint32_t inner,
                     float *__restrict__ c) {
    const uint32_t i = 4 * (blockIdx.y * blockDim.y + threadIdx.y), j = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n || j >= m)
        return;
    float sum[4][4] = {};
#pragma unroll 1
    for (uint32_t k = 0; k < inner; k += 4) {
        float x[4][4], y[4][4]; // x[row of a][k], y[k][column of b]
#pragma unroll
        for (uint32_t q = 0; q < 4; q++) {
            const float4 s = *(const float4 *)(TURNED_A ? a + (k + q) * n + i : a + (i + q) * inner + k);
            const float4 t = *(const float4 *)(TURNED_B ? b + (j + q) * inner + k : b + (k + q) * m + j);
            const float u[4] = {s.x, s.y, s.z, s.w}, v[4] = {t.x, t.y, t.z, t.w};
#pragma unroll
            for (int p = 0; p < 4; p++) {
                (TURNED_A ? x[p][q] : x[q][p]) = u[p];
                (TURNED_B ? y[p][q] : y[q][p]) = v[p];
            }
        }
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int row = 0; row < 4; row++)
#pragma unroll
                for (int column = 0; column < 4; column++)
                    sum[row][column] = fmaf(x[row][q], y[q][column], sum[row][column]);
    }
#pragma unroll
    for (uint32_t row = 0; row < 4; row++)
        *(float4 *)(c + (i + row) * m + j) = make_float4(sum[row][0], sum[row][1], sum[row][2], sum[row][3]);
}
#define PRODUCT(name, turned_a, turned_b)                                                                              \
    extern "C" __global__ void name(const float *a, const float *b, uint32_t n, uint32_t m, uint32_t inner,            \
                                    float *c) {                                                                        \
        multiply<turned_a, turned_b>(a, b, n, m, inner, c);                                                            \
    }
PRODUCT(product, false, false)
PRODUCT(product_turned_b, false, true)
PRODUCT(product_turned_a, true, false)

// x = 0 wherever `by` is not positive. With by = x this is the activation function, otherwise its gradient.
extern "C" __global__ void gate(float *x, const float *by, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !(by[i] > 0))
        x[i] = 0;
}

// y = (y - x) * scale, and *loss grows by the sum of (y - x)^2.
extern "C" __global__ void error(float *__restrict__ y, const float *__restrict__ x, uint32_t n, float scale,
                                 float *__restrict__ loss) {
    const uint32_t EACH = 256, first = blockIdx.x * blockDim.x + threadIdx.x, n_threads = gridDim.x * blockDim.x;
    float sum = 0;
#pragma unroll 1
    for (uint32_t k = 0, i = first; k < EACH && i < n; k++, i += n_threads) {
        const float difference = y[i] - x[i];
        sum += difference * difference;
        y[i] = difference * scale;
    }
    atomicAdd(loss, sum);
}

// w = w - rate * gradient
extern "C" __global__ void update(float *__restrict__ w, const float *__restrict__ gradient, uint32_t n, float rate) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        w[i] = fmaf(-rate, gradient[i], w[i]);
}

// ---- the speed of the machine ------------------------------------------------------------------------------------

// Every thread does 64 * rounds operations that depend on each other, in four independent chains, so that a full GPU
// runs at its peak. out[block] receives the clock cycles and the nanoseconds that this took: their ratio is the clock.
struct Elapsed {
    uint64_t cycles, nanoseconds;
};
extern "C" __global__ void peak_float(uint32_t rounds, float seed, Elapsed *out, float *sink) {
    float x[4] = {seed, seed + 1, seed + 2, seed + 3};
    const uint64_t c = clock64(), t = nanoseconds();
#pragma unroll 1
    for (uint32_t round = 0; round < rounds; round++)
#pragma unroll
        for (int k = 0; k < 64; k++)
            x[k % 4] = fmaf(x[k % 4], 0.999f, seed);
    if (threadIdx.x == 0) {
        out[blockIdx.x].cycles = clock64() - c;
        out[blockIdx.x].nanoseconds = nanoseconds() - t;
    }
    const float sum = x[0] + x[1] + x[2] + x[3];
    if (sum == -1.5f) // never true, but the compiler cannot know, so it keeps the loop
        *sink = sum;
}
// The same with the additions, shifts and logic that the decoder is made of.
extern "C" __global__ void peak_int(uint32_t rounds, uint32_t seed, Elapsed *out, uint32_t *sink) {
    uint32_t x[4] = {seed, seed + 1, seed + 2, seed + 3};
    const uint64_t c = clock64(), t = nanoseconds();
#pragma unroll 1
    for (uint32_t round = 0; round < rounds; round++)
#pragma unroll
        for (int k = 0; k < 64; k += 8) {
            x[0] += seed ^ x[1];
            x[1] = shift_right(x[1], seed & 31) ^ x[2];
            x[2] += seed ^ x[3];
            x[3] = shift_right(x[3], seed & 31) ^ x[0];
        }
    if (threadIdx.x == 0) {
        out[blockIdx.x].cycles = clock64() - c;
        out[blockIdx.x].nanoseconds = nanoseconds() - t;
    }
    if ((x[0] ^ x[1] ^ x[2] ^ x[3]) == 0x12345678)
        *sink = x[0];
}
