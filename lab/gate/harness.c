/* The native part of the gate, in one of three roles.
 *
 *   harness enter USER CORE MEMORY FILE CHILDREN SHUFFLE PROGRAM [ARGUMENT...]
 *       In the sandbox: sets the limits, gives up the user and the system calls that no engine needs, and becomes
 *       PROGRAM.
 *
 *   harness serve LIBRARY SYMBOL OPERATION THREADS MODE QUESTIONS ANSWERS
 *       In the sandbox: loads a kernel and answers questions with it. QUESTIONS and ANSWERS are memory that it shares
 *       with the gate.
 *
 *   harness time OPERATION QUESTIONS ANSWERS SECRETS TO FROM
 *       Outside: hands out the problems of a question to a kernel in small groups, and measures the time.
 *
 * The kernel lives in the same process as `serve`, so nothing that this process says can be trusted. The gate reads the
 * answers itself, while the process is stopped. Two things have to hold here, whatever the kernel does: a page next to
 * an array can never be opened, and a fault can never be hidden. A filter sees to both. It is in place before the
 * library is loaded, because a library can run code while it loads. A fault ends the process, and no code of ours runs
 * then, because a kernel can change all code in its process. Only when the gate knows that a kernel has failed, it asks
 * once more in the mode TELLS, to learn where.
 */
#define _GNU_SOURCE
#include "kernels.h"
#include <dlfcn.h>
#include <errno.h>
#include <grp.h>
#include <link.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <malloc.h>
#include <pthread.h>
#include <sched.h>
#include <setjmp.h>
#include <signal.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/personality.h>
#include <sys/prctl.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#if defined __x86_64__
#define ARCHITECTURE AUDIT_ARCH_X86_64
#elif defined __aarch64__
#define ARCHITECTURE AUDIT_ARCH_AARCH64
#else
#error "the filters know x86-64 and 64-bit ARM only"
#endif

/* Where the memory that a kernel shares with the gate lies, as in sessions.py */
#define WINDOW 0x3000u /* the upper half of both addresses. Nothing else comes near these 4 GB */
#define QUESTIONS 0x300000000000ul
#define ANSWERS 0x300080000000ul
#define SECRETS 0x300100000000ul /* only `time` sees them */

#define DONE "done\n" /* what `serve` says when it has solved some problems */

enum { WITH_CHECKER, STRICT, TELLS }; /* the modes of `serve`. The last one is strict too, but reports its own end */
enum { STACK = 256 << 10 };           /* bytes of stack for a kernel, as in contract.md */

static void fail(const char *what) {
    fprintf(stderr, "harness: %s: %s\n", what, strerror(errno));
    exit(3);
}

/* ---- filters for system calls -------------------------------------------------------------------------------------
 *
 * A filter is a small program that the kernel runs before every system call. It ends with an action, and when several
 * filters are in place, the strictest action counts. TRAP raises SIGSYS, which ends a kernel.
 */

#define ALLOW SECCOMP_RET_ALLOW
#define TRAP SECCOMP_RET_TRAP
#define KILL SECCOMP_RET_KILL_PROCESS
#define DENY (SECCOMP_RET_ERRNO | EPERM)
#define NOT_THERE (SECCOMP_RET_ERRNO | ENOSYS)
#define LENGTH(array) (sizeof(array) / sizeof *(array))

static struct sock_filter code[256];
static unsigned short size;

static void put(int operation, unsigned value, int yes, int no) {
    code[size++] = (struct sock_filter){(unsigned short)operation, (unsigned char)yes, (unsigned char)no, value};
}
static void load(size_t place) {
    put(BPF_LD | BPF_W | BPF_ABS, (unsigned)place, 0, 0);
}
static void load_call(void) {
    load(offsetof(struct seccomp_data, nr));
}
static void load_low(int argument) {
    load(offsetof(struct seccomp_data, args) + 8 * argument);
}
static void load_high(int argument) {
    load(offsetof(struct seccomp_data, args) + 8 * argument + 4);
}
static void act(unsigned action) {
    put(BPF_RET | BPF_K, action, 0, 0);
}
static void if_equal(unsigned value, unsigned action) {
    put(BPF_JMP | BPF_JEQ | BPF_K, value, 0, 1);
    act(action);
}
static void if_any_bit(unsigned bits, unsigned action) {
    put(BPF_JMP | BPF_JSET | BPF_K, bits, 0, 1);
    act(action);
}
static void if_all_bits(unsigned bits, unsigned action) {
    put(BPF_ALU | BPF_AND | BPF_K, bits, 0, 0);
    if_equal(bits, action);
}
static void for_calls(const int *calls, size_t n, unsigned action) {
    for (size_t i = 0; i < n; i++)
        if_equal(calls[i], action);
}
/* What stands between begin() and end() is for one system call only, and has to end with an action. */
static int begin(int call) {
    put(BPF_JMP | BPF_JEQ | BPF_K, call, 0, 0);
    return size - 1;
}
static void end(int start) {
    code[start].jf = (unsigned char)(size - start - 1);
}

static void install(void) {
    struct sock_fprog program = {size, code};
    if (syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC, &program))
        fail("seccomp");
    size = 0;
}

/* For every program in the sandbox. The first filter to be installed is the only one that has to look at the
 * architecture, because it already ends any call that is numbered in another way. */
static void forbid_what_no_engine_needs(int children) {
    static const int never[] = {/* new namespaces, and other ways to more rights */
                                __NR_unshare, __NR_setns, __NR_mount, __NR_umount2, __NR_pivot_root, __NR_bpf,
                                __NR_keyctl, __NR_add_key, __NR_request_key, __NR_perf_event_open, __NR_userfaultfd,
                                /* other processes and their memory */
                                __NR_ptrace, __NR_process_vm_readv, __NR_process_vm_writev,
                                /* work that the kernel goes on with while the program is stopped */
                                __NR_io_uring_setup};
    static const int not_for_engines[] = {/* memory that does not count as memory of the process */
                                          __NR_memfd_create, 447 /* memfd_secret */, __NR_shmget, __NR_msgget,
                                          __NR_mq_open,
                                          /* more than the one core it was given */
                                          __NR_sched_setaffinity};

    load(offsetof(struct seccomp_data, arch));
    put(BPF_JMP | BPF_JEQ | BPF_K, ARCHITECTURE, 1, 0);
    act(KILL);
    load_call();
#ifdef __x86_64__
    put(BPF_JMP | BPF_JGE | BPF_K, 0x40000000, 0, 1); /* the x32 interface */
    act(KILL);
#endif
    for_calls(never, LENGTH(never), DENY);
    int start = begin(__NR_socket);
    load_low(0);
    if_equal(AF_UNIX, ALLOW);
    act(KILL); /* the only reason for KILL in an honest program, so the gate can say what happened */
    end(start);

    if_equal(__NR_clone3, NOT_THERE); /* its flags are out of sight here, and libraries fall back to clone */
    start = begin(__NR_clone);
    load_low(0);
    if_any_bit(CLONE_NEWUSER | CLONE_NEWNS | CLONE_NEWPID | CLONE_NEWNET | CLONE_NEWIPC | CLONE_NEWUTS |
                   CLONE_NEWCGROUP,
               DENY);
    if (!children) {
        if_any_bit(CLONE_THREAD, ALLOW);
        act(DENY);
    }
    act(ALLOW);
    end(start);
    if (!children) {
        for_calls(not_for_engines, LENGTH(not_for_engines), DENY);
        start = begin(__NR_mmap); /* shared memory without a file is of the same kind */
        load_low(3);
        if_all_bits(MAP_SHARED | MAP_ANONYMOUS, DENY);
        act(ALLOW);
        end(start);
#ifdef __x86_64__
        if_equal(__NR_fork, DENY);
        if_equal(__NR_vfork, DENY);
#endif
    }
    act(ALLOW);
    install();
}

/* For a kernel, before it is loaded: no handler that could hide a fault, no thread, no other program, and no change to
 * the memory between which and the kernel only the closed pages stand. */
static void protect_the_questions(void) {
    static const int never[] = {
#ifdef __x86_64__
        __NR_fork,         __NR_vfork,
#endif
        __NR_rt_sigaction, __NR_clone, __NR_clone3, __NR_execve, __NR_execveat};
    static const int changes[] = {__NR_mmap,          __NR_munmap, __NR_mprotect,
                                  __NR_pkey_mprotect, __NR_mremap, __NR_remap_file_pages};
    load_call();
    for_calls(never, LENGTH(never), TRAP);
    for (size_t i = 0; i < LENGTH(changes); i++) {
        int start = begin(changes[i]);
        const int places[] = {0, 4}, lengths[] = {1, 2}, is_move = changes[i] == __NR_mremap;
        for (int k = 0; k <= is_move; k++) { /* mremap names a second place and a second length */
            load_high(places[k]);
            if_equal(WINDOW, TRAP);
            if_equal(WINDOW - 1, TRAP); /* from here, less than 4 GB can reach into the window */
            load_high(lengths[k]);
            put(BPF_JMP | BPF_JEQ | BPF_K, 0, 1, 0);
            act(TRAP); /* from anywhere, more than 4 GB can */
        }
        act(ALLOW);
        end(start);
    }
    act(ALLOW);
    install();
}

/* For a kernel, once it is loaded: it may use memory and nothing else. */
static void allow_only_memory(void) {
    static const int calls[] = {__NR_read, __NR_write, __NR_writev, __NR_exit, __NR_exit_group, __NR_futex, __NR_brk,
                                __NR_mmap, __NR_munmap, __NR_mprotect, __NR_mremap, __NR_madvise, __NR_clock_gettime,
                                __NR_getrandom, __NR_getcpu, __NR_sched_yield, __NR_restart_syscall,
                                /* the way in which abort() ends a process */
                                __NR_rt_sigprocmask, __NR_getpid, __NR_gettid};
    load_call();
    for_calls(calls, LENGTH(calls), ALLOW);
    const int start = begin(__NR_tgkill);
    load_low(2);
    if_equal(SIGABRT, ALLOW); /* SIGKILL would look as if the machine had no memory left */
    act(TRAP);
    end(start);
    act(TRAP);
    install();
}

/* ---- enter ------------------------------------------------------------------------------------------------------- */

static void limit(int resource, const char *value) {
    const rlim_t most = strcmp(value, "none") ? strtoull(value, NULL, 10) : RLIM_INFINITY;
    const struct rlimit both = {most, most};
    if (most != RLIM_INFINITY && setrlimit(resource, &both))
        fail("setrlimit");
}

static void enter(char **about) {
    const int user = atoi(about[0]), core = atoi(about[1]), children = atoi(about[4]), shuffle = atoi(about[5]);
    limit(RLIMIT_DATA, about[2]);
    limit(RLIMIT_FSIZE, about[3]);
    limit(RLIMIT_NPROC, "1024"); /* of everything that runs as this user, so of other sandboxes too */
    limit(RLIMIT_NOFILE, children ? "1024" : "64"); /* pipes and sockets can hold memory too */
    limit(RLIMIT_CORE, "0");
    if (core >= 0) {
        cpu_set_t only;
        CPU_ZERO(&only);
        CPU_SET(core, &only);
        if (sched_setaffinity(0, sizeof only, &only))
            fail("sched_setaffinity");
    }
    if (user && (setgroups(0, NULL) || setresgid(user, user, user) || setresuid(user, user, user)))
        fail("setresuid");
    if (!shuffle)
        personality(ADDR_NO_RANDOMIZE); /* some memory checkers cannot place their tables otherwise */
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0))
        fail("prctl");
    forbid_what_no_engine_needs(children);
    execvp(about[6], about + 6);
    fail(about[6]);
}

/* ---- serve ------------------------------------------------------------------------------------------------------- */

/* One problem, as the gate writes it. A conversion can have several rows of n pixels, each of which is a call. For
 * boxes, n_px is the number of pixels in all of them, and how.flags are their flags. */
typedef struct {
    const void *in; /* bl_cell, int32_t or bl_box */
    void *out;
    void *to; /* bl_state, or whether each box is damaged */
    int64_t n, rows;
    int32_t bytepix, block, n_px;
    bl_scaling how;
} problem;

/* What the first pages of the answers hold: how the process ended, if it did in the mode TELLS, and how each problem
 * went. */
typedef struct {
    int32_t signal, system_call;
    uint64_t address;
    enum { SOMEWHERE, STATIC_MEMORY, END_OF_STACK } region;
    int32_t unused;
    struct {
        int32_t started, returned;
    } of[];
} report;

/* In place of what a kernel returned: it left the processor in another state, or registers of its caller changed. */
enum { CHANGED = -98, SPOILED = -97 };

static long page;
static void *kernel;
static enum { RICE_CELLS, TO_FLOAT32, HCOMPRESS_BOXES } operation;
static int is_watched = 1; /* the registers of a caller */
static uint64_t usual;
static atomic_llong next;
static long long last_problem;
static pthread_barrier_t turn;
static uintptr_t static_memory, static_end; /* what all threads share, once it is closed */

static void set_operation(const char *name) {
    operation = !strcmp(name, "rice_cells") ? RICE_CELLS : !strcmp(name, "to_float32") ? TO_FLOAT32 : HCOMPRESS_BOXES;
}

static void *memory_at(uintptr_t place, const char *file, int protection) {
    const int descriptor = atoi(file);
    struct stat about;
    if (fstat(descriptor, &about))
        fail("fstat");
    void *memory = mmap((void *)place, (size_t)about.st_size, protection,
                        MAP_SHARED | MAP_POPULATE | MAP_FIXED_NOREPLACE, descriptor, 0);
    if (memory != (void *)place)
        fail("this machine has no room at the address of the shared memory");
    close(descriptor); /* or the kernel could map it once more, without the closed pages */
    return (char *)memory + page;
}

static void on_signal(int number, siginfo_t *about, void *context) {
#ifdef __x86_64__
    const uintptr_t stack = (uintptr_t)((ucontext_t *)context)->uc_mcontext.gregs[REG_RSP];
#else
    const uintptr_t stack = ((ucontext_t *)context)->uc_mcontext.sp;
#endif
    const uintptr_t address = number == SIGSYS ? 0 : (uintptr_t)about->si_addr;
    report *result = (void *)(ANSWERS + page);
    result->signal = number;
    result->system_call = number == SIGSYS ? about->si_syscall : -1;
    result->address = address;
    result->region = static_memory <= address && address < static_end ? STATIC_MEMORY
                     : address - (stack - STACK) < 2 * STACK          ? END_OF_STACK
                                                                      : SOMEWHERE;
    _exit(1);
}

/* What a thread has to find as it was after a call: how it rounds, whether the smallest numbers count as zero, and on
 * x86-64 also that the registers of the old floating-point unit are free, and that strings are copied forwards. */
static uint64_t state(void) {
#ifdef __x86_64__
    struct __attribute__((aligned(16))) {
        uint16_t scalars, status;
        uint8_t in_use, rest[19];
        uint32_t vectors;
        uint8_t registers[484];
    } now;
    __asm__("fxsave %0" : "=m"(now));
    const uint64_t vectors = now.vectors & 0xffc0; /* without the flags that arithmetic itself sets */
    const uint64_t backwards = __builtin_ia32_readeflags_u64() & 0x400;
    return backwards << 32 | vectors << 24 | (uint64_t)now.in_use << 16 | now.scalars;
#else
    uint64_t control;
    __asm__("mrs %0, fpcr" : "=r"(control));
    return control;
#endif
}

/* Whether the registers that belong to a caller are the same. setjmp() writes them down, and others that differ here.
 */
static int are_kept(const jmp_buf before, const jmp_buf after) {
    const uint64_t *a = (const void *)before, *b = (const void *)after;
#ifdef __x86_64__
    return !memcmp(a, b, 6 * sizeof *a); /* rbx, rbp, r12 to r15 */
#else
    return !memcmp(a, b, 11 * sizeof *a) && !memcmp(a + 14, b + 14, 8 * sizeof *a); /* x19 to x29, d8 to d15 */
#endif
}

/* The arguments of a call have their own place, or a register would have to hold the address of the problem. */
static __attribute__((noinline)) int32_t solve(const problem *all_rows) {
    static _Thread_local problem p;
    static _Thread_local const bl_scaling *how;
    static _Thread_local jmp_buf before, after;
    p = *all_rows;
    how = &p.how;
    if (setjmp(before))
        return SPOILED;
    volatile int32_t returned = operation == RICE_CELLS
                                    ? ((bl_rice_cells)kernel)(p.in, p.n, p.bytepix, p.block, p.n_px, p.out, p.to)
                                : operation == TO_FLOAT32 ? ((bl_to_float32)kernel)(p.in, p.n, how, p.out)
                                                          : ((bl_hcompress_boxes)kernel)(p.in, p.n, how->flags, p.to);
    setjmp(after);
    if (is_watched && !are_kept(before, after))
        longjmp(before, 1); /* which puts the registers right */
    int32_t others = 0;     /* the other rows of a conversion */
    for (int64_t row = 1, at = p.n; row < p.rows; row++, at += p.n) {
        p.how.dither = all_rows->how.dither ? all_rows->how.dither + at : NULL;
        others |= ((bl_to_float32)kernel)((const int32_t *)p.in + at, p.n, &p.how, (float *)p.out + at);
    }
    return returned | others;
}

/* A kernel that does nothing, and so nothing wrong */
static int32_t do_nothing(void) {
    return 0;
}

static void answer(void) {
    const problem *problems = (void *)(QUESTIONS + page);
    report *result = (void *)(ANSWERS + page);
    for (int64_t i; (i = atomic_fetch_add(&next, 1)) < last_problem;) {
        result->of[i].started = 1;
        const int32_t returned = solve(&problems[i]);
        result->of[i].returned = state() == usual ? returned : CHANGED;
    }
}

static void *help(void *nothing) {
    for (pthread_barrier_wait(&turn);;) {
        pthread_barrier_wait(&turn);
        answer();
        pthread_barrier_wait(&turn);
    }
    return nothing;
}

/* All threads share the static memory of a library, so scratch memory there breaks a program that has several. */
static int close_static_memory(struct dl_phdr_info *library, size_t size, void *nothing) {
    (void)size, (void)nothing;
    const uintptr_t base = library->dlpi_addr;
    int is_ours = 0;
    for (int i = 0; i < library->dlpi_phnum; i++)
        is_ours |= library->dlpi_phdr[i].p_type == PT_LOAD &&
                   (uintptr_t)kernel - (base + library->dlpi_phdr[i].p_vaddr) < library->dlpi_phdr[i].p_memsz;
    for (int i = 0; is_ours && i < library->dlpi_phnum; i++) {
        const ElfW(Phdr) *part = &library->dlpi_phdr[i];
        if (part->p_type == PT_LOAD && part->p_flags & PF_W) {
            static_memory = (base + part->p_vaddr) & -(uintptr_t)page;
            static_end = base + part->p_vaddr + part->p_memsz;
            if (mprotect((void *)static_memory, static_end - static_memory, PROT_READ))
                fail("mprotect");
        }
    }
    return is_ours;
}

static void serve(char **about) {
    const int threads = atoi(about[3]), mode = atoi(about[4]);
    set_operation(about[2]);

    /* The first page of the questions lists the pages to close: how many, and where. Later it holds the calls. */
    const uint64_t *closed = memory_at(QUESTIONS, about[5], PROT_READ);
    memory_at(ANSWERS, about[6], PROT_READ | PROT_WRITE);
    for (uint64_t i = 1; i <= closed[0]; i++)
        if (mprotect((void *)closed[i], (size_t)page, PROT_NONE))
            fail("mprotect");

    mallopt(M_ARENA_MAX, 1); /* or free() in a thread opens a file in /proc, which no kernel may do */
    pthread_attr_t small;
    pthread_attr_init(&small);
    if (mode != WITH_CHECKER) {
        const struct rlimit most = {STACK, STACK};
        if (setrlimit(RLIMIT_STACK, &most) || pthread_attr_setstacksize(&small, STACK))
            fail("the size of the stack");
    }
    pthread_barrier_init(&turn, NULL, (unsigned)threads);
    for (int i = 1; i < threads; i++) {
        pthread_t helper;
        if (pthread_create(&helper, &small, help, NULL))
            fail("pthread_create");
    }
    pthread_barrier_wait(&turn); /* a thread needs more system calls to start than a kernel may make */
    if (mode == TELLS) {
        static char stack[1 << 18]; /* for a kernel that has used up its own */
        const stack_t other = {.ss_sp = stack, .ss_size = sizeof stack};
        sigaltstack(&other, NULL);
        const struct sigaction action = {.sa_sigaction = on_signal, .sa_flags = SA_SIGINFO | SA_ONSTACK};
        const int faults[] = {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP, SIGABRT, SIGSYS};
        for (size_t i = 0; i < LENGTH(faults); i++)
            sigaction(faults[i], &action, NULL);
    }
    kernel = (void *)do_nothing;
    is_watched =
        solve(&(problem){0}) != SPOILED; /* or it is this program that changes them, which is up to its compiler */
    if (mode != WITH_CHECKER)
        protect_the_questions();
    usual = state();

    /* Until here, a failure is not the fault of the engine. From here on, its code can run, but only on the clock. */
    char line[64];
    if (write(1, "here\n", 5) != 5 || read(0, line, sizeof line) <= 0)
        fail("the gate does not answer");
    void *library = dlopen(about[0], RTLD_NOW | RTLD_LOCAL);
    kernel = library ? dlsym(library, about[1]) : NULL;
    if (!kernel) {
        fprintf(stderr, "%s\n", dlerror());
        exit(3);
    }
    if (state() != usual) {
        fprintf(stderr, "it changes how the processor rounds or treats the smallest numbers, as -ffast-math does\n");
        exit(3);
    }
    if (mode != WITH_CHECKER)
        allow_only_memory();

    if (write(1, "ready\n", 6) != 6)
        fail("write");
    for (ssize_t length; (length = read(0, line, sizeof line - 1)) > 0;) { /* the first problem, and where to stop */
        line[length] = 0;
        char *rest;
        atomic_store(&next, strtoll(line, &rest, 10));
        last_problem = strtoll(rest, NULL, 10);
        pthread_barrier_wait(&turn);
        answer();
        pthread_barrier_wait(&turn);
        if (threads > 1 && mode != WITH_CHECKER && !static_memory)
            dl_iterate_phdr(close_static_memory, NULL); /* what it prepares in its first calls is there by now */
        if (write(1, DONE, sizeof DONE - 1) != sizeof DONE - 1)
            break;
    }
    _exit(0);
}

/* ---- time ----------------------------------------------------------------------------------------------------------
 *
 * This process shares a core with the kernel, but no memory that the kernel could use to change the clock. It hands out
 * small groups of problems, so that their answers stay in the cache, as in a program that uses its buffers again. The
 * clock stands still while it prepares a group, and while it compares the answers at places that nobody can foresee.
 *
 * The secrets are a second table of the same problems. Its pointers lead to the right answers, if there are any, and to
 * numbers that have to be copied to where the kernel reads them.
 */

static double now(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (double)time.tv_sec + 1e-9 * (double)time.tv_nsec;
}

static void bring(const problem *p, const problem *secret) {
    const size_t size = 4 * (size_t)(p->n * p->rows);
    if (secret->in)
        memcpy((void *)p->in, secret->in, size);
    if (secret->how.dither)
        memcpy((void *)p->how.dither, secret->how.dither, size);
}

/* Two floats are the same when their bits are, or when both are NaN, as in batches.py. */
static int are_the_same(const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++)
        if (memcmp(&a[i], &b[i], sizeof *a) && (a[i] == a[i] || b[i] == b[i]))
            return 0;
    return 1;
}

static int is_right(const problem *p, const problem *secret, uint64_t *dice) {
    const int64_t pixels = operation == RICE_CELLS   ? p->n * p->n_px
                           : operation == TO_FLOAT32 ? p->n * p->rows
                                                     : p->n_px;
    const int64_t lines = pixels / 16;
    for (int64_t i = 0; i < lines / 8; i++) {
        *dice = *dice * 6364136223846793005u + 1442695040888963407u;
        const int64_t at = 16 * (int64_t)((*dice >> 32) % (uint64_t)lines);
        const float *out = (const float *)p->out + at, *right = (const float *)secret->out + at;
        if (memcmp(out, right, 64) && (operation != TO_FLOAT32 || !are_the_same(out, right, 16)))
            return 0;
    }
    const size_t each = operation == RICE_CELLS ? sizeof(bl_state) : 1; /* or is_damaged */
    return operation == TO_FLOAT32 || !memcmp(p->to, secret->to, each * (size_t)p->n);
}

static void time_it(char **about) {
    set_operation(about[0]);
    const problem *problems = memory_at(QUESTIONS, about[1], PROT_READ | PROT_WRITE);
    memory_at(ANSWERS, about[2], PROT_READ);
    const problem *secrets = memory_at(SECRETS, about[3], PROT_READ);
    const int to = atoi(about[4]), from = atoi(about[5]);
    uint64_t dice;
    if (getrandom(&dice, sizeof dice, 0) != sizeof dice)
        fail("getrandom");
    setvbuf(stdout, NULL, _IOLBF, 0);
    puts("ready");

    char line[64];
    for (ssize_t length; (length = read(0, line, sizeof line - 1)) > 0;) { /* the problems, and how many at once */
        line[length] = 0;
        char *rest;
        const long long n = strtoll(line, &rest, 10), group = strtoll(rest, NULL, 10);
        long long wrong = -1;
        double seconds = 0;
        for (long long first = 0; first < n; first += group) {
            const long long end = first + group < n ? first + group : n;
            for (long long i = first; i < end; i++)
                bring(&problems[i], &secrets[i]);
            const int size = snprintf(line, sizeof line, "%lld %lld\n", first, end);
            const double start = now();
            if (write(to, line, (size_t)size) != size || (length = read(from, line, sizeof line)) <= 0)
                exit(1); /* the kernel has ended, and the gate finds out why */
            seconds += now() - start;
            if (length != sizeof DONE - 1 || memcmp(line, DONE, sizeof DONE - 1))
                exit(2); /* it has said too much */
            for (long long i = first; i < end && wrong < 0; i++)
                if (secrets[i].out && !is_right(&problems[i], &secrets[i], &dice))
                    wrong = i;
        }
        printf("%.9f %lld\n", seconds, wrong);
    }
}

int main(int count, char **argument) {
    page = sysconf(_SC_PAGESIZE);
    if (count >= 9 && !strcmp(argument[1], "enter"))
        enter(argument + 2);
    if (count == 9 && !strcmp(argument[1], "serve"))
        serve(argument + 2);
    if (count == 8 && !strcmp(argument[1], "time")) {
        time_it(argument + 2);
        return 0;
    }
    fprintf(stderr, "harness is started by the gate\n");
    return 2;
}
