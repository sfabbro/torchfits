/* The part of machine.py that has to be quick: loads and stores in memory, and many reads of a file at once.
 *
 *     machine hello                                   which source this was built from, and is io_uring allowed here
 *     machine bandwidth OP BYTES THREADS SECONDS      bytes per second, one line for every round
 *     machine latency BYTES HUGE SECONDS OWNER USER   nanoseconds per load, one line for every round
 *     machine read HOW THREADS GROUP SECONDS          requests on stdin, their times on stdout
 *
 * It is a program and not a library, so that a statically linked copy runs where no compiler is, and so that machine.py
 * can stop it when a file system hangs. machine.x86_64 is that copy. It must be built again after every change here:
 *
 *     musl-gcc -std=c17 -O3 -static -s -pthread -DSOURCE="\"$(sha256sum machine.c | cut -c1-16)\"" \
 *         -o machine.x86_64 machine.c
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#ifdef __x86_64__
#include <emmintrin.h>
#endif

#ifndef SOURCE
#define SOURCE "unknown"
#endif
#define PAGE 4096

static int64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

static _Noreturn void fail(const char *what) {
    fprintf(stderr, "%s: %s\n", what, strerror(errno));
    exit(1);
}

static void *memory(size_t bytes, int advice) {
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED)
        fail("memory");
    madvise(p, bytes, advice);
    memset(p, 1, bytes);
    return p;
}

static pthread_t start(void *(*work)(void *), void *argument) {
    pthread_attr_t small_stack;
    pthread_t id;
    pthread_attr_init(&small_stack);
    pthread_attr_setstacksize(&small_stack, 1 << 17);
    if ((errno = pthread_create(&id, &small_stack, work, argument)))
        fail("thread");
    return id;
}

/* ---- bandwidth -------------------------------------------------------------------------------------------------- */

typedef void (*kernel)(char *to, const char *from, size_t bytes);

#ifdef __x86_64__
#define IN_REGISTER "x"
#else
#define IN_REGISTER "w" /* aarch64 */
#endif
#define LOAD(I) __asm__ volatile("" : : IN_REGISTER(p[I])); /* loaded, and then forgotten */

/* The same loops for every vector width. The widest one that this processor has is used. */
#define KERNELS(ISA, WIDTH, TARGET)                                                                                    \
    typedef uint64_t v##ISA __attribute__((vector_size(WIDTH), may_alias));                                            \
    TARGET static void read_##ISA(char *to, const char *from, size_t bytes) {                                          \
        (void)to;                                                                                                      \
        for (const v##ISA *p = (const v##ISA *)from, *end = p + bytes / WIDTH; p < end; p += 8) {                      \
            LOAD(0) LOAD(1) LOAD(2) LOAD(3) LOAD(4) LOAD(5) LOAD(6) LOAD(7)                                            \
        }                                                                                                              \
    }                                                                                                                  \
    TARGET static void write_##ISA(char *to, const char *from, size_t bytes) {                                         \
        const v##ISA v = (v##ISA){0} + (uint64_t)from;                                                                 \
        for (v##ISA *p = (v##ISA *)to, *end = p + bytes / WIDTH; p < end; p += 4) {                                    \
            p[0] = v, p[1] = v, p[2] = v, p[3] = v;                                                                    \
            __asm__ volatile("" : : : "memory"); /* or the compiler would write only once */                           \
        }                                                                                                              \
    }                                                                                                                  \
    TARGET static void copy_##ISA(char *to, const char *from, size_t bytes) {                                          \
        const v##ISA *q = (const v##ISA *)from;                                                                        \
        for (v##ISA *p = (v##ISA *)to, *end = p + bytes / WIDTH; p < end; p += 4, q += 4) {                            \
            p[0] = q[0], p[1] = q[1], p[2] = q[2], p[3] = q[3];                                                        \
            __asm__ volatile("" : : : "memory"); /* or the compiler would call memcpy */                               \
        }                                                                                                              \
    }

KERNELS(plain, 16, )
#ifdef __x86_64__
KERNELS(avx2, 32, __attribute__((target("avx2"))))
KERNELS(avx512, 64, __attribute__((target("avx512f"))))

/* Stores that go around the caches, which spares the memory from reading each line before it is overwritten. */
static void write_stream(char *to, const char *from, size_t bytes) {
    const __m128i v = _mm_set1_epi64x((int64_t)from);
    for (size_t i = 0; i < bytes; i += 16)
        _mm_stream_si128((__m128i *)(to + i), v);
    _mm_sfence();
}
static void copy_stream(char *to, const char *from, size_t bytes) {
    for (size_t i = 0; i < bytes; i += 16)
        _mm_stream_si128((__m128i *)(to + i), _mm_load_si128((const __m128i *)(from + i)));
    _mm_sfence();
}
#else
#define write_stream write_plain
#define copy_stream copy_plain
#endif

static kernel find_kernel(const char *op) {
    int width = 0;
#ifdef __x86_64__
    width = __builtin_cpu_supports("avx512f") ? 2 : __builtin_cpu_supports("avx2") ? 1 : 0;
#define PICK(NAME) ((kernel[]){NAME##_plain, NAME##_avx2, NAME##_avx512}[width])
#else
#define PICK(NAME) ((kernel[]){NAME##_plain}[width])
#endif
    if (!strcmp(op, "read"))
        return PICK(read);
    if (!strcmp(op, "write"))
        return PICK(write);
    if (!strcmp(op, "copy"))
        return PICK(copy);
    if (!strcmp(op, "write_stream"))
        return write_stream;
    if (!strcmp(op, "copy_stream"))
        return copy_stream;
    errno = EINVAL;
    fail(op);
}

static struct {
    kernel run;
    int reads, writes;
    size_t bytes;
    int64_t repeats;
    atomic_int over;
    pthread_barrier_t gate;
} stream;

typedef struct {
    int64_t from, to;
} span;

static void *stream_worker(void *argument) {
    span *mine = argument;
    /* each thread touches its memory first, so that it lies on the thread's own NUMA node */
    char *from = stream.reads ? memory(stream.bytes, MADV_HUGEPAGE) : "";
    char *to = stream.writes ? memory(stream.bytes, MADV_HUGEPAGE) : NULL;
    for (;;) {
        pthread_barrier_wait(&stream.gate);
        if (atomic_load(&stream.over))
            return NULL;
        mine->from = now();
        for (int64_t i = 0; i < stream.repeats; i++)
            stream.run(to, from, stream.bytes);
        mine->to = now();
        pthread_barrier_wait(&stream.gate);
    }
}

static void bandwidth(const char *op, size_t bytes, int threads, double seconds) {
    span *spans = calloc((size_t)threads, sizeof(span));
    pthread_t *ids = calloc((size_t)threads, sizeof(pthread_t));
    if (!spans || !ids || bytes < 512)
        fail("bandwidth");
    stream.run = find_kernel(op);
    stream.reads = op[0] != 'w';
    stream.writes = op[0] != 'r';
    stream.bytes = bytes / 512 * 512; /* the loops go in steps of 8 vectors */
    stream.repeats = (int64_t)((8 << 20) / stream.bytes) + 1;
    pthread_barrier_init(&stream.gate, NULL, (unsigned)threads + 1);
    for (int i = 0; i < threads; i++)
        ids[i] = start(stream_worker, spans + i);
    int64_t deadline = 0;
    for (int round = 0; round < 3 || now() < deadline; round++) {
        pthread_barrier_wait(&stream.gate);
        pthread_barrier_wait(&stream.gate);
        span all = spans[0];
        for (int i = 1; i < threads; i++) {
            all.from = spans[i].from < all.from ? spans[i].from : all.from;
            all.to = spans[i].to > all.to ? spans[i].to : all.to;
        }
        if (round == 0) /* the first round warms up, and the clock starts after the memory was touched */
            deadline = now() + (int64_t)(seconds * 1e9);
        else
            printf("%.6g\n",
                   1e9 * (double)stream.bytes * (double)stream.repeats * threads / (double)(all.to - all.from));
    }
    atomic_store(&stream.over, 1);
    pthread_barrier_wait(&stream.gate);
    for (int i = 0; i < threads; i++)
        pthread_join(ids[i], NULL);
}

/* ---- latency ---------------------------------------------------------------------------------------------------- */

static void run_on(int cpu) {
    cpu_set_t set;
    if (cpu < 0)
        return;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set))
        fail("affinity");
}

/* Follow a chain of pointers through `bytes` of memory, a power of two. The chain is a linear congruential sequence
 * with full period: it visits every cache line once, in an order that no prefetcher guesses, and it is quick to write
 * down.
 */
static void latency(size_t bytes, int huge, double seconds, int owner, int user) {
    const size_t lines = bytes / 64;
    run_on(owner); /* memory belongs to the NUMA node of the processor that touches it first */
    char *base = memory(bytes, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    for (size_t i = 0; i < lines; i++)
        *(void **)(base + 64 * i) = base + 64 * ((i * 1664525 + 1013904223) & (lines - 1));
    run_on(user);
    void *p = base;
    const size_t steps = 200000;
    int64_t deadline = now() + (int64_t)(seconds * 1e9);
    for (int round = 0; round < 3 || now() < deadline; round++) {
        int64_t from = now();
        for (size_t i = 0; i < steps; i++)
            p = *(void *volatile *)p;
        printf("%.4g\n", (double)(now() - from) / (double)steps);
    }
}

/* ---- reads ------------------------------------------------------------------------------------------------------ */

typedef struct {
    int64_t file, offset, length;
} request;
typedef struct {
    int64_t start, end, got; /* got is the number of bytes, or an errno below zero */
} result;
typedef struct {
    int fd;
    char *map;
    int64_t size;
    int may_ask; /* the kernel only tells the owner of a file what is in memory */
} file;

static struct {
    char how; /* d: O_DIRECT, r: without read-ahead, s: with read-ahead, m: mmap, a: announce all, then read */
    request *requests;
    result *results;
    file *files;
    int64_t from, to; /* the requests of the current group */
    int64_t deadline; /* only when there is one group, because a group is never cut short */
    size_t longest;
    atomic_llong next;
    atomic_int over;
    pthread_barrier_t gate;
} job;

static int64_t fetch(const request *r, char *buffer) {
    const file *f = job.files + r->file;
    if (job.how == 'm') {
        memcpy(buffer, f->map + r->offset, (size_t)r->length);
        return r->length;
    }
    int64_t done = 0;
    while (done < r->length) {
        const ssize_t n = pread(f->fd, buffer + done, (size_t)(r->length - done), r->offset + done);
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0)
            return -errno;
        if (n == 0)
            break;
        done += n;
    }
    return done;
}

static void *reader(void *argument) {
    (void)argument;
    char *buffer = memory(job.longest, MADV_HUGEPAGE);
    for (;;) {
        pthread_barrier_wait(&job.gate);
        if (atomic_load(&job.over))
            return NULL;
        const int64_t begin = now();
        if (job.how == 'a')
            for (int64_t i = job.from; i < job.to; i++) {
                const request *r = job.requests + i;
                posix_fadvise(job.files[r->file].fd, r->offset, r->length, POSIX_FADV_WILLNEED);
            }
        for (int64_t i; (i = atomic_fetch_add(&job.next, 1)) < job.to;) {
            const int64_t at = now();
            if (job.deadline && at > job.deadline)
                break;
            job.results[i].got = fetch(job.requests + i, buffer);
            job.results[i].start = i == job.from ? begin : at;
            job.results[i].end = now();
        }
        pthread_barrier_wait(&job.gate);
    }
}

static int64_t bytes_from_storage(void) {
    long long bytes = -1;
    char text[128];
    FILE *f = fopen("/proc/self/io", "r");
    while (f && fgets(text, sizeof(text), f))
        if (sscanf(text, "read_bytes: %lld", &bytes) == 1)
            break;
    if (f)
        fclose(f);
    return bytes;
}

static void take(void *to, size_t bytes) {
    if (fread(to, 1, bytes, stdin) != bytes) {
        errno = EPROTO;
        fail("requests");
    }
}

static void open_file(file *f, const char *path) {
    const int flags = O_RDONLY | O_CLOEXEC | (job.how == 'd' ? O_DIRECT : 0);
    struct stat about;
    f->fd = open(path, flags | O_NOATIME); /* reading must not change the file, but only its owner may ask for that */
    if (f->fd < 0 && errno == EPERM)
        f->fd = open(path, flags);
    if (f->fd < 0 && errno == EINVAL && job.how == 'd')
        exit(3); /* no O_DIRECT on this file system */
    if (f->fd < 0 || fstat(f->fd, &about))
        fail(path);
    f->size = about.st_size;
    f->may_ask = about.st_uid == geteuid() || geteuid() == 0;
    f->map = mmap(NULL, (size_t)about.st_size, PROT_READ, MAP_SHARED, f->fd, 0);
    if (f->map == MAP_FAILED && job.how == 'm')
        fail(path);
    if (job.how == 'r' || job.how == 'a')
        posix_fadvise(f->fd, 0, 0, POSIX_FADV_RANDOM);
}

static void read_files(int threads, int64_t group, double seconds, int warm) {
    int64_t n_files, n;
    take(&n_files, 8);
    take(&n, 8);
    if (n_files < 1 || n_files > 1 << 20 || n < 1 || n > 1 << 24 || threads < 1 || group < 0) {
        errno = EINVAL;
        fail("requests");
    }
    job.files = calloc((size_t)n_files, sizeof(file));
    job.requests = calloc((size_t)n, sizeof(request));
    job.results = calloc((size_t)n, sizeof(result));
    pthread_t *ids = calloc((size_t)threads, sizeof(pthread_t));
    char *path = malloc(PAGE + 1);
    if (!job.files || !job.requests || !job.results || !ids || !path)
        fail("memory");
    take(job.requests, (size_t)n * sizeof(request));
    for (int64_t i = 0; i < n_files; i++) {
        int64_t length;
        take(&length, 8);
        if (length < 1 || length > PAGE) {
            errno = ENAMETOOLONG;
            fail("requests");
        }
        take(path, (size_t)length);
        path[length] = 0;
        open_file(job.files + i, path);
    }
    int64_t resident = 0, asked = 0;
    unsigned char *pages = NULL;
    for (int64_t i = 0; i < n; i++) {
        const request *r = job.requests + i;
        if (r->file < 0 || r->file >= n_files || r->offset < 0 || r->length < 1 || r->offset % PAGE ||
            r->offset > job.files[r->file].size - r->length) {
            errno = ERANGE;
            fail("requests");
        }
        if ((size_t)r->length > job.longest) {
            job.longest = (size_t)r->length;
            pages = realloc(pages, job.longest / PAGE + 1);
            if (!pages)
                fail("memory");
        }
        if (!warm)
            posix_fadvise(job.files[r->file].fd, r->offset, r->length, POSIX_FADV_DONTNEED);
    }
    for (int64_t i = 0; i < n; i++) { /* is anything of it still in memory? */
        const request *r = job.requests + i;
        const file *f = job.files + r->file;
        if (!f->may_ask || f->map == MAP_FAILED || mincore(f->map + r->offset, (size_t)r->length, pages))
            continue;
        for (int64_t k = 0; k < (r->length + PAGE - 1) / PAGE; k++, asked++)
            resident += pages[k] & 1;
    }
    char *buffer = memory(job.longest, MADV_HUGEPAGE);
    for (int64_t i = 0; warm && i < n; i++)
        fetch(job.requests + i, buffer);

    pthread_barrier_init(&job.gate, NULL, (unsigned)threads + 1);
    for (int i = 0; i < threads; i++)
        ids[i] = start(reader, NULL);
    const int64_t before = bytes_from_storage(), deadline = now() + (int64_t)(seconds * 1e9);
    if (!group)
        job.deadline = deadline;
    for (job.from = 0; job.from < n && now() < deadline; job.from = job.to) {
        job.to = group && job.from + group < n ? job.from + group : n;
        atomic_store(&job.next, job.from);
        pthread_barrier_wait(&job.gate);
        pthread_barrier_wait(&job.gate);
    }
    const int64_t after = bytes_from_storage();
    atomic_store(&job.over, 1);
    pthread_barrier_wait(&job.gate);
    for (int i = 0; i < threads; i++)
        pthread_join(ids[i], NULL);
    const int64_t head[3] = {resident, asked, before < 0 ? -1 : after - before};
    if (fwrite(head, 8, 3, stdout) != 3 || fwrite(job.results, sizeof(result), (size_t)n, stdout) != (size_t)n)
        fail("results");
}

/* ----------------------------------------------------------------------------------------------------------------- */

static void hello(void) {
    char parameters[256] = {0}; /* struct io_uring_params, which old headers do not have */
    const long fd = syscall(SYS_io_uring_setup, 4, parameters);
    printf("{\"source\": \"%s\", \"io_uring\": \"%s\"}\n", SOURCE, fd >= 0 ? "allowed" : strerror(errno));
}

int main(int n, char **v) {
    prctl(PR_SET_PDEATHSIG, SIGKILL); /* never outlive machine.py */
    if (n == 2 && !strcmp(v[1], "hello"))
        hello();
    else if (n == 6 && !strcmp(v[1], "bandwidth"))
        bandwidth(v[2], strtoull(v[3], NULL, 10), atoi(v[4]), atof(v[5]));
    else if (n == 7 && !strcmp(v[1], "latency"))
        latency(strtoull(v[2], NULL, 10), atoi(v[3]), atof(v[4]), atoi(v[5]), atoi(v[6]));
    else if (n == 6 && !strcmp(v[1], "read")) {
        job.how = v[2][0];
        read_files(atoi(v[3]), atoll(v[4]), atof(v[5]), v[2][1] == 'w');
    } else {
        fprintf(stderr, "the first comment of machine.c says how to call this\n");
        return 2;
    }
    return fflush(stdout) ? 1 : 0;
}
