/* torchfits as a C library: open a FITS image, compressed or not, read all or parts of it, and choose the kernels.
 * rust/compat/include/fitsio.h is for everything else, such as headers, tables, and writing.
 *
 * In the folder rust/, `cargo build --release -p torchfits-tiles` makes the library, target/release/libtorchfits_tiles.so,
 * or .dylib on macOS:
 *
 *     cc -Itiles/include program.c -Ltarget/release -ltorchfits_tiles -Wl,-rpath,$PWD/target/release
 *
 * Every function that returns an int32_t returns one of the codes below, and bl_error() describes the last failure in
 * the calling thread. Any number of threads may use an image at the same time, until one of them closes it.
 *
 * No pointer may be NULL where the text does not say what NULL means. Where one is, such as an image that could not be
 * opened, that is an error (BL_ARGUMENT) and nothing happens. An array without any elements can be NULL everywhere.
 */
#ifndef TORCHFITS_CORE_H
#define TORCHFITS_CORE_H

#include <stddef.h>

#include "kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BL_OK 0
#define BL_ARGUMENT 1 /* the request makes no sense */
#define BL_FILE 2     /* a file cannot be read or written, is damaged, or needs something that is not supported */
#define BL_INTERNAL 3 /* a bug in torchfits */

typedef struct bl_image bl_image;

/* The text of the last failure in this thread. It is valid until the next failure. */
const char *bl_error(void);

/* How to open an image. NULL stands for the values in brackets, and BL_OPTIONS_DEFAULT has them:
 *
 *     bl_options options = BL_OPTIONS_DEFAULT;
 *     options.readers = 4;
 *
 * Do not begin with zeros. They ask for the first HDU, which is empty in most files with a compressed image.
 *
 * hdu       counted from 0, or -1 for the one that the index is about, or for the first one that holds pixels of an
 *           image (-1)
 * header    the first byte of the header of this HDU, if the caller knows it, or -1. Then no other header is read (-1)
 * index     an index that bl_save_index wrote, or NULL. Then a tile is decoded from its start when it is needed, and
 *           after the second time the index knows it (NULL)
 * cell_px   pixels per cell, a multiple of the block size, or 0 for an automatic choice. A saved index has its own (0)
 * keep      0 to read from the file always. Otherwise the compressed image is read once and kept in memory, as soon as
 *           the requests have cost about as much as that. When the page cache has the file, it is mapped instead, and
 *           with 2 nothing but that happens, so that an image that stays open takes little memory. In both cases, what
 *           was wanted often stays unpacked (see bl_keep_unpacked) (1)
 * readers   the number of reads at the same time, or 0 to let the last reads decide: one for every thread when the page
 *           cache has the file, up to 8 on a disk, and 64 on shared storage (0)
 * gap       ranges of the file that are closer than this many bytes are read as one, or -1 for 2 KB, and for 256 KB
 *           from shared storage (-1)
 * name      the EXTNAME or HDUNAME of the image, in letters of any size, instead of `hdu` and `header`. The first image
 *           with this name counts, and tables that have it do not. NULL for none (NULL)
 * version   EXTVER of the image with this name, or 0 for any. A header without EXTVER has 1. For the one with
 *           EXTVER = 0 this is BL_VERSION_0 (0)
 */
typedef struct {
    int64_t hdu;
    int64_t header;
    const char *index;
    int64_t cell_px;
    int32_t keep;
    int32_t readers;
    int64_t gap;
    const char *name;
    int64_t version;
} bl_options;

#define BL_VERSION_0 INT64_MIN

#define BL_OPTIONS_DEFAULT {-1, -1, NULL, 0, 1, 0, -1, NULL, 0}

/* Open an image. This reads the header and the table, and everything else is read when it is first needed.
 *
 * Other programs may write to the file meanwhile. Each request gives one version of it as a whole, and later ones give
 * the new version, as long as everything that `bl_describe` says is true for it. If it is not, or if the file never
 * rests for 2 seconds, they are errors. They see changes in the times of the file. Two ways of writing do not always
 * show there, and would give wrong pixels: to memory to which the file is mapped, and with O_DIRECT.
 *
 * The file is given by its name, by a descriptor, or by all of its bytes. The image has a descriptor of its own
 * afterwards, and never moves the position in the file. The bytes stay with the caller, who must not change or free
 * them before the image is closed. After a failure, *image is NULL.
 *
 * If gzip or bzip2 has packed the whole file, all of it is unpacked into memory, on as many threads as there are cores,
 * and stays there until the image is closed. What becomes of the file does not matter then.
 *
 * On Windows, names are in UTF-8, and a descriptor is one of the C library that all programs share (ucrtbase.dll).
 */
int32_t bl_open(const char *path, const bl_options *options, bl_image **image);
int32_t bl_open_file(int file, const bl_options *options, bl_image **image);
int32_t bl_open_memory(const void *bytes, int64_t n, const bl_options *options, bl_image **image);
/* NULL is no image, and this does nothing then. */
void bl_close(bl_image *image);

/* What a user should know about an image although it can be read, or NULL if there is nothing: the end of a packed file
 * is missing, or cards do not count (`unread` in bl_about). The text is valid until the image is closed. */
const char *bl_warning(const bl_image *image);

/* The header of the image as it is in the file now, for readers of headers such as wcslib: cards of 80 characters with
 * nothing between them, and END as the last one. Characters that are not ASCII are `?`. For a compressed image, it is
 * the header that the image had before, and not that of the table which holds its tiles. The text is valid until this
 * thread asks for a header again. */
int32_t bl_header(const bl_image *image, const char **text);

/* The descriptor through which the image is read, to ask the system about the file. It is -1 for bytes in memory, for a
 * file that was unpacked, and for NULL. On Windows, it is always -1. */
int bl_descriptor(const bl_image *image);
/* About how many bytes of memory the image takes: its index, buffers, and a copy of the compressed image, or
 * all of a file that was unpacked. NULL takes none. */
int64_t bl_memory(const bl_image *image);
/* Keep no more bytes than this of unpacked pixels, for whoever wants others from the same place: whole tiles of codecs
 * like GZIP, and rows of any compressed image from which somebody has read as many pixels in small parts as they have.
 * All images of a process share them, and what was not used for the longest time goes first. Until somebody says
 * otherwise, it is 256 MB.
 */
void bl_keep_unpacked(int64_t bytes);

/* Complete the index at once, on so many threads, as in bl_read. bl_save_index does this too, before it writes. If the
 * caller did not choose cell_px, the file gets larger cells where that is needed to stay below a tenth of the image. It
 * may replace another index. Any other file at this path is an error, and stays as it is.
 */
int32_t bl_build_index(const bl_image *image, int32_t threads);
int32_t bl_save_index(const bl_image *image, const char *path);

/* The type of a number in memory. */
typedef enum { BL_U8 = 1, BL_I8, BL_U16, BL_I16, BL_U32, BL_I32, BL_U64, BL_I64, BL_F32, BL_F64 } bl_type;

#define BL_MOST_AXES 9

/* What the header says. An HDU with nothing but a header (NAXIS = 0) is no image, so bl_open has an error for it. */
typedef struct {
    int64_t hdu;
    int32_t bitpix; /* BITPIX, or ZBITPIX of a compressed image */
    int32_t stored; /* the type of the numbers in the file */
    int32_t values; /* the type that holds their values: an integer when BZERO only changes the sign of the type,
                       and a float when anything else scales them, or when BLANK or ZBLANK marks missing pixels */
    int32_t is_compressed;
    int32_t bytepix, block; /* of RICE_1 */
    int64_t cell_px;
    int64_t tiles;
    int64_t axes;
    int64_t shape[BL_MOST_AXES]; /* the fastest axis comes last */
    int64_t tile[BL_MOST_AXES];  /* tiles at the far edges can be smaller */
    int32_t is_whole; /* whether the values are whole numbers, also where BLANK makes `values` a float. BL_F32 has 24
                         bits for them, and changes larger ones */
    int32_t unread;   /* cards without a number that anybody can read. They do not count, although the pixels depend on
                         them: 1 for BSCALE, 2 for BZERO and 4 for BLANK or ZBLANK, added together */
    const char *compression; /* "RICE_1", "GZIP_1", "GZIP_2", "BZIP2_1", "PLIO_1", "HCOMPRESS_1", or "NOCOMPRESS" for
                                tiles as they are, and NULL without tiles. It stays valid for ever */
} bl_about;

int32_t bl_describe(const bl_image *image, bl_about *about);

/* Read n boxes of the same shape into out[n][shape...]. starts[n][axes] holds the lowest pixel of each one, counted
 * from 0, with the axes in the order of bl_about. Every box must lie inside the image, which itself is one box, and a
 * cutout of a cube is a box with all planes. After a failure, `out` can hold anything.
 *
 * type      BL_F32, BL_F64, or `values` of the image. Missing pixels are NaN
 * raw       1 for the numbers before BSCALE and BZERO are applied. Then the type is `stored`
 * threads   how many may work on it, and the calling one is among them. Small requests take fewer, and none takes more
 *           than there are cores. 0 stands for the default, which is 1
 *
 * A caller with threads of its own can read parts of an image with one thread each, all at the same time. The parts
 * should end between two rows of tiles, because most codecs decode a tile that belongs to two of them twice.
 */
int32_t bl_read(const bl_image *image, int32_t type, int32_t raw, const int64_t *starts, int64_t n,
                const int64_t *shape, int32_t threads, void *out);

/* The same for boxes that may reach over the edges of the image, be larger than it, or lie beside it. `fill` points to
 * one number of the same type, which all pixels get that the image does not have. */
int32_t bl_read_filled(const bl_image *image, int32_t type, int32_t raw, const int64_t *starts, int64_t n,
                       const int64_t *shape, int32_t threads, const void *fill, void *out);

/* The same for boxes from many images: box i is from images[which[i]]. The boxes of an image are read together, in
 * whatever order they are, and the threads share the images. All of these images have as many axes, and those that no
 * box needs can be NULL. Without a number for the pixels outside, `fill` is NULL, and every box must lie inside its
 * image. An error says which image it is about. */
int32_t bl_read_many(const bl_image *const *images, int64_t n_images, const int64_t *which, int32_t type, int32_t raw,
                     const int64_t *starts, int64_t n, const int64_t *shape, int32_t threads, const void *fill,
                     void *out);

typedef struct {
    int64_t bytes;    /* compressed bytes that are read */
    int64_t requests; /* ranges of the file in which they are */
    int64_t cells;    /* a tile without cells counts as one */
    int64_t pixels;   /* pixels in these cells, wanted or not */
} bl_cost;

/* What such a request takes when the index is complete and the image is not in memory. To find out, tiles that the
 * index does not know yet are added to it. */
int32_t bl_explain(const bl_image *image, const int64_t *starts, int64_t n, const int64_t *shape, bl_cost *cost);

/* What the built-in kernels for this processor are made for: "avx512", "avx2", "neon" or "scalar". */
const char *bl_built_in_kernels(void);

/* Use other kernels, or the built-in ones again with NULL. They must stay loaded as long as the image is open. While
 * there are others, every request decodes what it needs, and no rows stay unpacked for the next one.
 */
int32_t bl_use_rice_cells(bl_image *image, bl_rice_cells kernel);
int32_t bl_use_to_float32(bl_image *image, bl_to_float32 kernel);
int32_t bl_use_hcompress_boxes(bl_image *image, bl_hcompress_boxes kernel);

/* The built-in kernels that run on every processor. With NULL they return -1, and bl_error() does not know about it. */
int32_t bl_rice_cells_scalar(const bl_cell *cells, int64_t n_cells, int32_t bytepix, int32_t block, int32_t n_px,
                             int32_t *out, bl_state *to);
int32_t bl_to_float32_scalar(const int32_t *in, int64_t n, const bl_scaling *how, float *out);

/* One compressed tile. Cell i starts in states[i] and ends in states[i + 1]. A tile that the index does not know yet is
 * added to it. Once somebody has asked for a tile, every request is an error after another program has written to the
 * file, because this would not be true any more. */
typedef struct {
    int64_t pixels;
    int64_t bytes;
    int64_t cells;          /* 0 for a tile that is not compressed with RICE_1 */
    const bl_state *states; /* cells + 1 of them, valid until the image is closed, or NULL for a tile without cells */
} bl_tile;

int32_t bl_describe_tile(const bl_image *image, int64_t tile, bl_tile *description);
int32_t bl_read_tile(const bl_image *image, int64_t tile, uint8_t *stream);

/* The codecs of compressed tables, for one block of bytes at a time. The bytes are those of the file, so the numbers in
 * them are big-endian, and RICE_1 has blocks of 32 numbers of 1, 2 or 4 bytes.
 *
 * Unpacking fills `out`, and it is an error (BL_FILE) when fewer bytes come out, or more in the case of gzip. For
 * bl_gunzip, several gzip streams in a row count as one, other bytes behind the last of them do not count, and a zlib
 * stream is fine as well. For no numbers, bl_rice_encode makes no bytes. Packing needs room, of which BL_PACKED_ROOM is
 * always enough, and says how much of it is in use then.
 */
#define BL_PACKED_ROOM(n) ((n) + (n) / 7 + 64)

int32_t bl_gunzip(const uint8_t *packed, int64_t n, uint8_t *out, int64_t n_out);
int32_t bl_gzip(const uint8_t *bytes, int64_t n, uint8_t *packed, int64_t room, int64_t *n_packed);
int32_t bl_rice_decode(const uint8_t *stream, int64_t n, int32_t bytepix, uint8_t *out, int64_t n_out);
int32_t bl_rice_encode(const uint8_t *bytes, int64_t n, int32_t bytepix, uint8_t *stream, int64_t room,
                       int64_t *n_stream);

#ifdef __cplusplus
}
#endif
#endif
