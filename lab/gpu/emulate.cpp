// A stand-in for libcuda.so.1, the NVIDIA driver. It runs the kernels of kernels.cu on the CPU, one thread after the
// other, so that everything except speed can be tested without a GPU.
//
// It offers the functions that cuda.py calls, and is strict where the real driver is strict: a thread needs a context,
// a block has a largest size, and copies must stay inside one allocation. All work is done when a call returns. Built
// with a memory checker, it also finds every access of a kernel outside its buffers.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <tuple>

// ---- CUDA C++ in terms of C++ ------------------------------------------------------------------------------------

#define __device__
#define __global__
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(threads, blocks)

struct uint3 {
    uint32_t x, y, z;
};
struct alignas(16) int4 {
    int32_t x, y, z, w;
};
struct alignas(16) float4 {
    float x, y, z, w;
};
static thread_local uint3 threadIdx, blockIdx, blockDim, gridDim;

static inline int4 make_int4(int32_t x, int32_t y, int32_t z, int32_t w) {
    return {x, y, z, w};
}
static inline float4 make_float4(float x, float y, float z, float w) {
    return {x, y, z, w};
}
static inline uint32_t __byte_perm(uint32_t x, uint32_t y, uint32_t pick) {
    uint32_t r = 0;
    for (int i = 0; i < 4; i++)
        r |= (uint32_t)(((uint64_t)y << 32 | x) >> 8 * (pick >> 4 * i & 7) & 0xff) << 8 * i;
    return r;
}
// The threads of a launch run one after the other, and no two launches count into the same place at the same time.
template <typename T> static inline void atomicAdd(T *p, T x) {
    *p += x;
}
static inline uint64_t nanoseconds() {
    return (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
}
// As if the clock ran at 1 GHz.
static inline uint64_t clock64() {
    return nanoseconds();
}

// The file with the kernels can also be what translate.py makes of the compiled ones.
#ifndef KERNELS
#define KERNELS "kernels.cu"
#endif
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas" // #pragma unroll
#include KERNELS
#pragma GCC diagnostic pop

// ---- launching a kernel by its name ------------------------------------------------------------------------------

struct Kernel {
    uint32_t most_threads;  // per block
    std::string parameters; // as PTX declares them
    std::function<void(void **)> run;
};

template <typename T> static std::string declared() {
    return std::string(".param ") + (sizeof(T) == 8 ? ".u64 " : std::is_same_v<T, float> ? ".f32 " : ".u32 ");
}
template <typename... A> static Kernel kernel(uint32_t most_threads, void (*f)(A...)) {
    return {most_threads, (declared<A>() + ...), [f](void **value) {
                std::tuple<A...> arguments;
                std::apply([&](A &...a) { ((a = *static_cast<A *>(*value++)), ...); }, arguments);
                for (blockIdx.y = 0; blockIdx.y < gridDim.y; blockIdx.y++)
                    for (blockIdx.x = 0; blockIdx.x < gridDim.x; blockIdx.x++)
                        for (threadIdx.y = 0; threadIdx.y < blockDim.y; threadIdx.y++)
                            for (threadIdx.x = 0; threadIdx.x < blockDim.x; threadIdx.x++)
                                std::apply(f, arguments);
            }};
}
#define KERNEL(most_threads, name) {#name, kernel(most_threads, name)}
static std::map<std::string, Kernel> kernels = {
    KERNEL(128, rice_cells_1_16),
    KERNEL(128, rice_cells_1_32),
    KERNEL(128, rice_cells_2_16),
    KERNEL(128, rice_cells_2_32),
    KERNEL(128, rice_cells_4_16),
    KERNEL(128, rice_cells_4_32),
    KERNEL(128, rice_warps_2_32),
    KERNEL(128, rice_warps_4_32),
    KERNEL(128, rice_nowhere_2_32),
    KERNEL(128, rice_nowhere_4_32),
    KERNEL(1024, to_float32),
    KERNEL(1024, patches),
    KERNEL(1024, product),
    KERNEL(1024, product_turned_a),
    KERNEL(1024, product_turned_b),
    KERNEL(1024, gate),
    KERNEL(1024, error),
    KERNEL(1024, update),
    KERNEL(1024, peak_float),
    KERNEL(1024, peak_int),
};

// ---- the driver --------------------------------------------------------------------------------------------------

// The declarations of all kernels, which are all that cuda.py reads in a PTX file.
extern "C" __attribute__((visibility("default"))) const char *emulated_ptx() {
    static const std::string text = [] {
        std::string s = ".version 0\n";
        for (const auto &[name, k] : kernels)
            s += ".entry " + name + "(" + k.parameters + ")\n";
        return s;
    }();
    return text.c_str();
}

enum { OK = 0, INVALID_VALUE = 1, INVALID_IMAGE = 200, INVALID_CONTEXT = 201, NO_BINARY = 209, NOT_FOUND = 500 };
typedef uint64_t Pointer; // to memory of the device

static std::map<Pointer, size_t> allocated;
static std::mutex mutex; // guards `allocated`
static thread_local bool has_context;
static int something; // what contexts, modules and streams point to

static bool inside(Pointer p, size_t n) {
    std::lock_guard<std::mutex> lock(mutex);
    auto next = allocated.upper_bound(p);
    return next != allocated.begin() && p + n <= std::prev(next)->first + std::prev(next)->second;
}
static void *new_memory(size_t n, size_t alignment) {
    void *p = nullptr;
    if (!n || posix_memalign(&p, alignment, n))
        return nullptr;
    memset(p, 0xa5, n); // whoever relies on fresh memory gets a wrong answer
    std::lock_guard<std::mutex> lock(mutex);
    allocated[(Pointer)p] = n;
    return p;
}
static int delete_memory(Pointer p) {
    std::lock_guard<std::mutex> lock(mutex);
    if (!allocated.erase(p))
        return INVALID_VALUE;
    free((void *)p);
    return OK;
}

#define API extern "C" __attribute__((visibility("default"))) int
#define NEEDS_CONTEXT                                                                                                  \
    if (!has_context)                                                                                                  \
    return INVALID_CONTEXT

API cuInit(unsigned) {
    return OK;
}
API cuDriverGetVersion(int *version) {
    return *version = 0, OK;
}
API cuDeviceGetCount(int *n) {
    return *n = 1, OK;
}
API cuDeviceGet(int *device, int) {
    return *device = 0, OK;
}
API cuDeviceGetName(char *name, int n, int) {
    return strncpy(name, "emulated on the CPU", (size_t)n), OK;
}
API cuDeviceGetAttribute(int *value, int, int) {
    return *value = 1, OK;
}
API cuDevicePrimaryCtxSetFlags_v2(int, unsigned) {
    return OK;
}
API cuDevicePrimaryCtxRetain(void **context, int) {
    return *context = &something, OK;
}
API cuCtxSetCurrent(void *context) {
    return has_context = context != nullptr, OK;
}
API cuCtxSynchronize() {
    NEEDS_CONTEXT;
    return OK;
}
API cuMemGetInfo_v2(size_t *left, size_t *total) {
    NEEDS_CONTEXT;
    return *left = *total = (size_t)1 << 30, OK;
}
// $EMULATE_OTHER_GPU makes it a GPU that has no use for the machine code in the package, only for the PTX.
API cuModuleLoadDataEx(void **module, const char *image, unsigned, int *, void **) {
    NEEDS_CONTEXT;
    const bool machine_code = !memcmp(image, "\177ELF", 4);
    if (machine_code && getenv("EMULATE_OTHER_GPU"))
        return NO_BINARY;
    if (!machine_code && !strstr(image, ".version"))
        return INVALID_IMAGE;
    return *module = &something, OK;
}
API cuModuleGetFunction(void **function, void *, const char *name) {
    NEEDS_CONTEXT;
    auto found = kernels.find(name);
    if (found == kernels.end())
        return NOT_FOUND;
    return *function = &found->second, OK;
}
API cuLaunchKernel(void *function, unsigned grid_x, unsigned grid_y, unsigned grid_z, unsigned block_x,
                   unsigned block_y, unsigned block_z, unsigned shared, void *, void **values, void **extra) {
    NEEDS_CONTEXT;
    const Kernel &k = *(const Kernel *)function;
    if (!grid_x || !grid_y || grid_z != 1 || !block_x || !block_y || block_z != 1 || shared || extra ||
        grid_y > 65535 || block_x * block_y > k.most_threads)
        return INVALID_VALUE;
    gridDim = {grid_x, grid_y, 1};
    blockDim = {block_x, block_y, 1};
    k.run(values);
    return OK;
}

API cuMemAlloc_v2(Pointer *p, size_t n) {
    NEEDS_CONTEXT;
    *p = (Pointer)new_memory(n, 256);
    return *p ? OK : INVALID_VALUE;
}
API cuMemFree_v2(Pointer p) {
    NEEDS_CONTEXT;
    return delete_memory(p);
}
API cuMemHostAlloc(void **p, size_t n, unsigned) {
    NEEDS_CONTEXT;
    *p = new_memory(n, 4096);
    return *p ? OK : INVALID_VALUE;
}
API cuMemFreeHost(void *p) {
    NEEDS_CONTEXT;
    return delete_memory((Pointer)p);
}
API cuMemHostGetDevicePointer_v2(Pointer *device, void *host, unsigned) {
    NEEDS_CONTEXT;
    return *device = (Pointer)host, inside(*device, 1) ? OK : INVALID_VALUE;
}
API cuMemcpyHtoDAsync_v2(Pointer to, const void *from, size_t n, void *) {
    NEEDS_CONTEXT;
    return inside(to, n) ? memcpy((void *)to, from, n), OK : INVALID_VALUE;
}
API cuMemcpyDtoHAsync_v2(void *to, Pointer from, size_t n, void *) {
    NEEDS_CONTEXT;
    return inside(from, n) ? memcpy(to, (void *)from, n), OK : INVALID_VALUE;
}

API cuStreamCreate(void **stream, unsigned) {
    NEEDS_CONTEXT;
    return *stream = &something, OK;
}
API cuStreamWaitEvent(void *, void *, unsigned) {
    NEEDS_CONTEXT;
    return OK;
}
API cuEventCreate(uint64_t **event, unsigned) {
    NEEDS_CONTEXT;
    return *event = new uint64_t(0), OK;
}
API cuEventDestroy_v2(uint64_t *event) {
    return delete event, OK;
}
API cuEventRecord(uint64_t *event, void *) {
    NEEDS_CONTEXT;
    return *event = nanoseconds(), OK;
}
API cuEventSynchronize(uint64_t *) {
    return OK;
}
API cuEventElapsedTime(float *milliseconds, uint64_t *from, uint64_t *to) {
    return *milliseconds = (float)((double)(*to - *from) * 1e-6), OK;
}
API cuGetErrorName(int code, const char **name) {
    const std::map<int, const char *> names = {
        {INVALID_VALUE, "CUDA_ERROR_INVALID_VALUE"},
        {INVALID_IMAGE, "CUDA_ERROR_INVALID_IMAGE"},
        {INVALID_CONTEXT, "CUDA_ERROR_INVALID_CONTEXT"},
        {NO_BINARY, "CUDA_ERROR_NO_BINARY_FOR_GPU"},
        {NOT_FOUND, "CUDA_ERROR_NOT_FOUND"},
    };
    return *name = names.count(code) ? names.at(code) : "an error", OK;
}
