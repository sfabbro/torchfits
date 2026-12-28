/* torchfits: the contract between the planner and the kernels, version 1.
 *
 * A kernel is one C function in a shared library. Any language that can export a C function can compete. The rules that
 * go with these types are in rust/docs/contract.md, and the gate checks every one of them.
 */
#ifndef TORCHFITS_H
#define TORCHFITS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BL_CONTRACT 1
#define BL_PADDING 8 /* bytes after every stream that a kernel may read, but that must not change its answer */

/* ---- operation rice_cells: compressed bytes to stored integers -------------------------------------------------- */

/* A point between two pixels of one compressed tile, from which decoding can start. */
typedef struct {
    uint32_t bit; /* position in the tile's stream, in bits from its start */
    int32_t last; /* the pixel before this point */
} bl_state;

/* A cell is a run of pixels that can be decoded on its own. It starts where a Rice block starts. */
typedef struct {
    const uint8_t *src; /* the tile's stream, from its first byte */
    uint32_t len;       /* the length of the stream in bytes */
    bl_state from;      /* where this cell starts */
} bl_cell;

/* Decode n_cells cells of n_px pixels each. Pixel k of cell i goes to out[i * n_px + k], and to[i] receives the state
 * after the last pixel of cell i. bytepix is 1, 2 or 4, block is 16 or 32, and n_px is at least 1. Returns 0, or -1 if
 * the kernel noticed damage.
 */
typedef int32_t (*bl_rice_cells)(const bl_cell *cells, int64_t n_cells, int32_t bytepix, int32_t block, int32_t n_px,
                                 int32_t *out, bl_state *to);

/* ---- operation hcompress_boxes: tiles compressed with HCOMPRESS_1 to stored integers ----------------------------- */

#define BL_SMOOTH 1 /* the file asks for smoothing: its parameter SMOOTH is not 0 */
#define BL_WIDE 2   /* the numbers on the way to the pixels have 64 bits, as for every ZBITPIX except 8 and 16 */

/* Tiles with more rows or more pixels count as damaged, so that a wrong header cannot ask for all memory. */
#define BL_TILE_ROWS (1 << 22)
#define BL_TILE_PIXELS (1 << 28)

/* A box is a rectangle of one compressed tile. */
typedef struct {
    const uint8_t *src;    /* the tile's stream, from its first byte */
    uint32_t len;          /* the length of the stream in bytes */
    int32_t rows, cols;    /* the size of the tile */
    int32_t y, x;          /* the first pixel of the box, counted from the first pixel of the tile */
    int32_t height, width; /* the size of the box, which is not empty and lies inside the tile */
    int32_t *out;          /* where the first pixel goes */
    int64_t pitch;         /* pixels from one row to the next in out, at least width */
} bl_box;

/* Decode n_boxes boxes. Pixel (r, c) of a box goes to out[r * pitch + c]. is_damaged[i] becomes 1 when the stream of
 * box i is damaged, and 0 when it is not. flags is a sum of BL_SMOOTH and BL_WIDE. Returns 0, or -1 if any stream is
 * damaged.
 */
typedef int32_t (*bl_hcompress_boxes)(const bl_box *boxes, int64_t n_boxes, int32_t flags, uint8_t *is_damaged);

/* ---- operation to_float32: stored integers to physical values --------------------------------------------------- */

#define BL_HAS_BLANK 1  /* pixels equal to `blank` are missing, and become NaN */
#define BL_EXACT_ZERO 2 /* pixels equal to BL_ZERO_CODE are exactly 0, as SUBTRACTIVE_DITHER_2 defines */
#define BL_ZERO_CODE (-2147483646)

typedef struct {
    double scale, zero;  /* value = stored * scale + zero */
    const float *dither; /* NULL, or one number per pixel: value = (stored - dither + 0.5) * scale + zero */
    int32_t blank;
    int32_t flags;
} bl_scaling;

/* Convert n stored integers. All arithmetic is in float64, one operation at a time, and each value is rounded to
 * float32 once, at the end. Multiplication and addition are never fused. Returns 0.
 */
typedef int32_t (*bl_to_float32)(const int32_t *in, int64_t n, const bl_scaling *how, float *out);

#ifdef __cplusplus
}
#endif
#endif
