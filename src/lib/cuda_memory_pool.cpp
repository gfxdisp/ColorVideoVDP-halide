// A memory pool under Halide's CUDA runtime.
//
// Why: every frame, the frame pipeline allocates and frees each of its stored
// stages on the GPU (dozens of buffers). Halide's own pool
// (halide_reuse_device_allocations) keeps at most 32 freed blocks; the rest
// really go back to the driver (cuMemFree), and are allocated again
// (cuMemAlloc) on the next frame. cuMemFree also makes the CPU wait for the
// GPU to finish. The limit is a fixed number in Halide's runtime, with no way
// to change it.
//
// How: Halide's runtime doesn't link to the CUDA driver. When CUDA is first
// used it loads the driver's library (nvcuda.dll, libcuda.so) and looks up
// each function it needs by name, through halide_get_library_symbol, which a
// program may replace (halide_set_custom_get_library_symbol). Ours hands
// Halide the real functions, except for three:
//   cuMemAlloc_v2:   pooled_alloc: if a freed block of exactly the size asked
//                    for (in the current context) is in the pool, it's handed
//                    back; otherwise the real cuMemAlloc.
//   cuMemFree_v2:    pooled_free: the block goes into the pool for its size,
//                    nothing is freed (and nothing waits).
//   cuCtxDestroy_v2: pooled_context_destroy: destroying a context frees all
//                    its memory, so its blocks are forgotten first (Halide
//                    releases its context when interactive mode switches to
//                    another GPU).
// Every frame asks for the same sizes, so after the first frame every
// allocation comes from the pool. If the real cuMemAlloc runs out of memory,
// the pool's free blocks in that context really are freed, and it's tried
// again. release_cuda_pool() really frees all the free blocks (the library
// calls it when the last session on the GPU closes). The rest is freed by
// the driver when the program exits.
//
// Reusing a block without waiting is safe here because Halide runs all its
// CUDA work on one stream: the kernels that use a reused block are queued
// after the kernels that used it before (Halide's own pool relies on this
// too).
//
// The CUDA types and constants are defined here (they're plain integers and
// pointers), so this needs no CUDA toolkit, like the rest of the build.

#include "cuda_memory_pool.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "HalideRuntime.h"

namespace cvvdp {

namespace {

// From the CUDA driver API (cuda.h).
using CUresult = int;
using CUdeviceptr = unsigned long long;
using CUcontext = void *;
constexpr CUresult kCudaSuccess = 0;
constexpr CUresult kCudaErrorOutOfMemory = 2;
#if defined(_WIN32) && !defined(_WIN64)
#define CVVDP_CUDAAPI __stdcall
#else
#define CVVDP_CUDAAPI
#endif
using MemAllocFn = CUresult(CVVDP_CUDAAPI *)(CUdeviceptr *, size_t);
using MemFreeFn = CUresult(CVVDP_CUDAAPI *)(CUdeviceptr);
using CtxDestroyFn = CUresult(CVVDP_CUDAAPI *)(CUcontext);
using CtxGetCurrentFn = CUresult(CVVDP_CUDAAPI *)(CUcontext *);
using CtxPushCurrentFn = CUresult(CVVDP_CUDAAPI *)(CUcontext);
using CtxPopCurrentFn = CUresult(CVVDP_CUDAAPI *)(CUcontext *);
using CUdevice = int;
constexpr int kAttributeCapabilityMajor = 75;  // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
constexpr int kAttributeCapabilityMinor = 76;  // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
using DeviceGetFn = CUresult(CVVDP_CUDAAPI *)(CUdevice *, int);
using DeviceGetAttributeFn = CUresult(CVVDP_CUDAAPI *)(int *, int, CUdevice);
using DeviceGetNameFn = CUresult(CVVDP_CUDAAPI *)(char *, int, CUdevice);

// The pool's state. One CUDA context at a time in practice, but blocks are
// kept per context to be safe.
struct Pool {
    // The driver's real functions, found when Halide first asks for them.
    MemAllocFn real_alloc = nullptr;
    MemFreeFn real_free = nullptr;
    CtxDestroyFn real_context_destroy = nullptr;
    CtxGetCurrentFn real_context_get_current = nullptr;
    // To make a block's context current while freeing it outside Halide.
    CtxPushCurrentFn real_context_push = nullptr;
    CtxPopCurrentFn real_context_pop = nullptr;
    // The driver library Halide loaded (seen when it looks up cuInit), for
    // cuda_gpu_info.
    void *driver = nullptr;

    std::mutex mutex;
    // Every block the pool has allocated (in use or free): its context and size.
    struct Block {
        CUcontext context;
        size_t size;
    };
    std::unordered_map<CUdeviceptr, Block> blocks;
    // The free blocks, by context and size.
    std::map<std::pair<CUcontext, size_t>, std::vector<CUdeviceptr>> free_blocks;
};

// Never destroyed: on Linux, Halide's runtime frees its buffers and destroys
// its context when the program exits, through our functions, after static
// objects like a `static Pool` would already have been destroyed.
Pool &pool() {
    static Pool *p = new Pool;
    return *p;
}

// The context Halide is using right now (it makes its context current around
// every driver call); nullptr if that can't be found.
CUcontext current_context() {
    CUcontext context = nullptr;
    if (pool().real_context_get_current != nullptr) {
        pool().real_context_get_current(&context);
    }
    return context;
}

// Really frees the pool's free blocks in `context` (when the GPU is out of
// memory).
void release_free_blocks(CUcontext context) {
    Pool &p = pool();
    std::vector<CUdeviceptr> to_free;
    {
        const std::lock_guard<std::mutex> lock(p.mutex);
        for (auto it = p.free_blocks.begin(); it != p.free_blocks.end();) {
            if (it->first.first == context) {
                for (const CUdeviceptr block : it->second) {
                    to_free.push_back(block);
                    p.blocks.erase(block);
                }
                it = p.free_blocks.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (const CUdeviceptr block : to_free) {
        p.real_free(block);
    }
}

CUresult CVVDP_CUDAAPI pooled_alloc(CUdeviceptr *block, size_t size) {
    Pool &p = pool();
    const CUcontext context = current_context();
    {
        const std::lock_guard<std::mutex> lock(p.mutex);
        auto it = p.free_blocks.find({context, size});
        if (it != p.free_blocks.end() && !it->second.empty()) {
            *block = it->second.back();
            it->second.pop_back();
            return kCudaSuccess;
        }
    }
    CUresult result = p.real_alloc(block, size);
    if (result == kCudaErrorOutOfMemory) {
        release_free_blocks(context);
        result = p.real_alloc(block, size);
    }
    if (result == kCudaSuccess) {
        const std::lock_guard<std::mutex> lock(p.mutex);
        p.blocks[*block] = {context, size};
    }
    return result;
}

CUresult CVVDP_CUDAAPI pooled_free(CUdeviceptr block) {
    Pool &p = pool();
    {
        const std::lock_guard<std::mutex> lock(p.mutex);
        auto it = p.blocks.find(block);
        if (it != p.blocks.end()) {
            p.free_blocks[{it->second.context, it->second.size}].push_back(block);
            return kCudaSuccess;
        }
    }
    // Not one of the pool's blocks: free it for real.
    return p.real_free(block);
}

CUresult CVVDP_CUDAAPI pooled_context_destroy(CUcontext context) {
    Pool &p = pool();
    {
        const std::lock_guard<std::mutex> lock(p.mutex);
        for (auto it = p.blocks.begin(); it != p.blocks.end();) {
            it = (it->second.context == context) ? p.blocks.erase(it) : std::next(it);
        }
        for (auto it = p.free_blocks.begin(); it != p.free_blocks.end();) {
            it = (it->first.first == context) ? p.free_blocks.erase(it) : std::next(it);
        }
    }
    return p.real_context_destroy(context);
}

// Halide's lookup of the driver's functions, by name. A null result (no
// driver) is passed on as it is, so Halide reports it as usual.
void *pooled_get_library_symbol(void *lib, const char *name) {
    void *real = halide_default_get_library_symbol(lib, name);
    if (real == nullptr) {
        return nullptr;
    }
    Pool &p = pool();
    if (std::strcmp(name, "cuInit") == 0) {
        p.driver = lib;
    }
    const bool is_alloc = std::strcmp(name, "cuMemAlloc_v2") == 0;
    const bool is_free = std::strcmp(name, "cuMemFree_v2") == 0;
    const bool is_destroy = std::strcmp(name, "cuCtxDestroy_v2") == 0;
    if ((is_alloc || is_free || is_destroy) && p.real_context_get_current == nullptr) {
        // Halide doesn't use it, so it's looked up here, from the same library.
        p.real_context_get_current = reinterpret_cast<CtxGetCurrentFn>(
            halide_default_get_library_symbol(lib, "cuCtxGetCurrent"));
        p.real_context_push = reinterpret_cast<CtxPushCurrentFn>(
            halide_default_get_library_symbol(lib, "cuCtxPushCurrent_v2"));
        p.real_context_pop = reinterpret_cast<CtxPopCurrentFn>(
            halide_default_get_library_symbol(lib, "cuCtxPopCurrent_v2"));
    }
    if (is_alloc) {
        p.real_alloc = reinterpret_cast<MemAllocFn>(real);
        return reinterpret_cast<void *>(&pooled_alloc);
    }
    if (is_free) {
        p.real_free = reinterpret_cast<MemFreeFn>(real);
        return reinterpret_cast<void *>(&pooled_free);
    }
    if (is_destroy) {
        p.real_context_destroy = reinterpret_cast<CtxDestroyFn>(real);
        return reinterpret_cast<void *>(&pooled_context_destroy);
    }
    return real;
}

}  // namespace

void install_cuda_memory_pool() {
    halide_set_custom_get_library_symbol(pooled_get_library_symbol);
}

bool cuda_gpu_info(int index, std::string &name, int &capability) {
    void *driver = pool().driver;
    if (driver == nullptr) {
        return false;  // Halide hasn't used CUDA
    }
    const DeviceGetFn device_get =
        reinterpret_cast<DeviceGetFn>(halide_default_get_library_symbol(driver, "cuDeviceGet"));
    const DeviceGetAttributeFn get_attribute = reinterpret_cast<DeviceGetAttributeFn>(
        halide_default_get_library_symbol(driver, "cuDeviceGetAttribute"));
    const DeviceGetNameFn get_name = reinterpret_cast<DeviceGetNameFn>(
        halide_default_get_library_symbol(driver, "cuDeviceGetName"));
    CUdevice device = 0;
    int major = 0;
    int minor = 0;
    char text[256] = {};
    if (device_get == nullptr || get_attribute == nullptr || get_name == nullptr ||
        device_get(&device, index) != kCudaSuccess ||
        get_attribute(&major, kAttributeCapabilityMajor, device) != kCudaSuccess ||
        get_attribute(&minor, kAttributeCapabilityMinor, device) != kCudaSuccess ||
        get_name(text, static_cast<int>(sizeof(text)) - 1, device) != kCudaSuccess) {
        return false;
    }
    name = text;
    capability = major * 10 + minor;
    return true;
}

void release_cuda_pool() {
    Pool &p = pool();
    if (p.real_free == nullptr || p.real_context_push == nullptr ||
        p.real_context_pop == nullptr) {
        return;  // CUDA hasn't been used
    }
    // The free blocks' contexts (one in practice), each freed with its
    // context current, as the driver needs.
    std::vector<CUcontext> contexts;
    {
        const std::lock_guard<std::mutex> lock(p.mutex);
        for (const std::pair<const std::pair<CUcontext, size_t>, std::vector<CUdeviceptr>> &entry :
             p.free_blocks) {
            if (std::find(contexts.begin(), contexts.end(), entry.first.first) == contexts.end()) {
                contexts.push_back(entry.first.first);
            }
        }
    }
    for (const CUcontext context : contexts) {
        if (p.real_context_push(context) != kCudaSuccess) {
            continue;
        }
        release_free_blocks(context);
        CUcontext popped = nullptr;
        p.real_context_pop(&popped);
    }
}

}  // namespace cvvdp
