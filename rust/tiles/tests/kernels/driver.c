/* Runs one kernel on calls from standard input and writes its answers to standard output.
 *
 *     driver <library> <symbol> <layout>
 *
 * Everything a kernel may touch lies next to a page that nobody may touch. In layout 0 the page follows, and in layout
 * 1 it comes before. A forbidden access therefore ends this process, and the answers that are missing say which call it
 * was. Whatever is left between the memory and its page is filled, and checked or poisoned.
 */
#include <dlfcn.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "kernels.h"

#ifdef __SANITIZE_ADDRESS__
#include <sanitizer/asan_interface.h>
#else
#define ASAN_POISON_MEMORY_REGION(at, size) ((void)(at), (void)(size))
#define ASAN_UNPOISON_MEMORY_REGION(at, size) ((void)(at), (void)(size))
#endif

enum { FILL = 0xA5 };

static void need(bool ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "driver: %s\n", what);
        exit(2);
    }
}

/* Memory of `size` bytes, inside whole pages with a forbidden page on both sides. */
typedef struct {
    uint8_t *pages, *at;
    size_t length, size, page;
} guarded;

static guarded place(size_t size, size_t align, int layout) {
    guarded g = {.size = size, .page = (size_t)sysconf(_SC_PAGESIZE)};
    g.length = (size / g.page + 1) * g.page;
    uint8_t *all = mmap(NULL, g.length + 2 * g.page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    need(all != MAP_FAILED, "no memory");
    g.pages = all + g.page;
    need(mprotect(g.pages, g.length, PROT_READ | PROT_WRITE) == 0, "no memory");
    memset(g.pages, FILL, g.length);
    g.at = layout ? g.pages : g.pages + (g.length - size) / align * align;
    return g;
}

/* From here on a checked kernel fails at once when it touches the rest of the pages. */
static void close_rest(const guarded *g, bool read_only) {
    ASAN_POISON_MEMORY_REGION(g->pages, (size_t)(g->at - g->pages));
    ASAN_POISON_MEMORY_REGION(g->at + g->size, g->length - (size_t)(g->at - g->pages) - g->size);
    if (read_only)
        need(mprotect(g->pages, g->length, PROT_READ) == 0, "mprotect");
}

/* Whether nothing was written into the rest. */
static bool intact(const guarded *g) {
    ASAN_UNPOISON_MEMORY_REGION(g->pages, g->length);
    for (const uint8_t *p = g->pages; p < g->pages + g->length; p++)
        if ((p < g->at || p >= g->at + g->size) && *p != FILL)
            return false;
    return true;
}

static void release(guarded *g) {
    ASAN_UNPOISON_MEMORY_REGION(g->pages, g->length);
    munmap(g->pages - g->page, g->length + 2 * g->page);
}

/* Returns false at the end of the input. */
static bool read_all(void *to, size_t size) {
    const size_t got = fread(to, 1, size, stdin);
    need(got == size || got == 0, "the input is cut off");
    return got == size;
}

static void answer(int32_t status, bool untouched, const guarded *a, const guarded *b) {
    const int32_t head[2] = {status, untouched};
    fwrite(head, sizeof head, 1, stdout);
    if (a)
        fwrite(a->at, 1, a->size, stdout);
    fwrite(b->at, 1, b->size, stdout);
    need(fflush(stdout) == 0, "cannot write");
}

static void run_rice_cells(bl_rice_cells kernel, int layout) {
    struct {
        int32_t bytepix, block, n_px, n_streams;
        int64_t n_cells;
    } call;
    while (read_all(&call, sizeof call)) {
        const size_t n_streams = (size_t)call.n_streams, n_cells = (size_t)call.n_cells;
        guarded *streams = calloc(n_streams, sizeof *streams);
        uint32_t *lengths = calloc(n_streams, sizeof *lengths);
        need(streams && lengths && read_all(lengths, n_streams * sizeof *lengths), "streams");
        for (size_t i = 0; i < n_streams; i++) {
            streams[i] = place(lengths[i] + BL_PADDING, 1, layout);
            need(lengths[i] == 0 || read_all(streams[i].at, lengths[i]), "stream");
            /* padding that differs between the layouts and the streams, and is sometimes all zeros or all ones */
            const uint8_t kind = (uint8_t)((i + (size_t)layout) % 3);
            for (size_t k = 0; k < BL_PADDING; k++)
                streams[i].at[lengths[i] + k] = kind == 0 ? 0 : kind == 1 ? 0xff : (uint8_t)(37 * (i + k) + 11);
            close_rest(&streams[i], true);
        }

        guarded cells = place(n_cells * sizeof(bl_cell), _Alignof(bl_cell), layout);
        for (size_t i = 0; i < n_cells; i++) {
            struct {
                int32_t stream;
                bl_state from;
            } cell;
            need(read_all(&cell, sizeof cell) && cell.stream < call.n_streams, "cell");
            ((bl_cell *)cells.at)[i] = (bl_cell){streams[cell.stream].at, lengths[cell.stream], cell.from};
        }
        close_rest(&cells, true);
        guarded out = place(n_cells * (size_t)call.n_px * sizeof(int32_t), 64, layout);
        guarded to = place(n_cells * sizeof(bl_state), _Alignof(bl_state), layout);
        close_rest(&out, false);
        close_rest(&to, false);

        const int32_t status = kernel((const bl_cell *)cells.at, call.n_cells, call.bytepix, call.block, call.n_px,
                                      (int32_t *)out.at, (bl_state *)to.at);
        const bool out_intact = intact(&out), to_intact = intact(&to);
        answer(status, out_intact && to_intact, &to, &out);
        for (size_t i = 0; i < n_streams; i++)
            release(&streams[i]);
        release(&cells);
        release(&out);
        release(&to);
        free(streams);
        free(lengths);
    }
}

static void run_to_float32(bl_to_float32 kernel, int layout) {
    struct {
        double scale, zero;
        int64_t n;
        int32_t blank, flags, dithered, unused;
    } call;
    while (read_all(&call, sizeof call)) {
        const size_t size = (size_t)call.n * sizeof(int32_t);
        guarded in = place(size, sizeof(int32_t), layout), dither = place(size, sizeof(float), layout);
        need(size == 0 || read_all(in.at, size), "pixels");
        need(size == 0 || !call.dithered || read_all(dither.at, size), "dither");
        close_rest(&in, true);
        close_rest(&dither, true);
        guarded out = place(size, sizeof(float), layout);
        close_rest(&out, false);
        const bl_scaling how = {call.scale, call.zero, call.dithered ? (const float *)dither.at : NULL, call.blank,
                                call.flags};
        const int32_t status = kernel((const int32_t *)in.at, call.n, &how, (float *)out.at);
        answer(status, intact(&out), NULL, &out);
        release(&in);
        release(&dither);
        release(&out);
    }
}

int main(int argc, char **argv) {
    need(argc == 4, "usage: driver <library> <symbol> <layout>");
    void *library = dlopen(argv[1], RTLD_NOW);
    need(library != NULL, library ? "" : dlerror());
    void *symbol = dlsym(library, argv[2]);
    need(symbol != NULL, "no such symbol");
    const int layout = atoi(argv[3]);
    if (strcmp(argv[2], "rice_cells") == 0)
        run_rice_cells((bl_rice_cells)symbol, layout);
    else
        run_to_float32((bl_to_float32)symbol, layout);
    return 0;
}
