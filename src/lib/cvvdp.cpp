// The cvvdp library: the C interface in include/cvvdp.h.
//
// How a session scores a video (the same steps the program used to do itself):
//   1. cvvdp_session_open looks up the version and display, chooses the
//      spatial bands, prepares the model's inputs (CSF curves, masking values,
//      temporal filters) and allocates the ring buffers: fl colour-transformed
//      frames each of test and reference, fl = 2*ceil(0.125*fps) + 1, on the
//      session's device.
//   2. cvvdp_push_frame: the first fl frames are copied and kept, because the
//      padding before frame 0 needs them (symmetric padding uses frames
//      1..fl-1). Once fl have arrived, the fl-1 padding frames go into the
//      rings, then those fl frames are scored. After that each pushed frame
//      is scored at once, straight from the caller's memory: the colour
//      pipeline writes it into the next ring slot, and the frame pipeline
//      (stages 4-10) gives its Q (and heatmap frame, and band Q).
//   3. cvvdp_session_finish scores whatever is still kept (a video shorter
//      than fl), or, if only one frame was pushed, scores it as an image (as
//      the official does), on the CPU; then pools the frames' Q into the JOD.
// Errors never print: fail() keeps the message for cvvdp_last_error().

#include "cvvdp.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "HalideBuffer.h"
#include "HalideRuntime.h"
#include "bands.h"
#include "config_files.h"
#include "csf.h"
#include "cvvdp_params.h"
#include "display_model.h"
#include "masking.h"
#include "parameters.h"
#include "temporal.h"
#include "ycbcr.h"
// The pipelines. Colour (stages 1-3, input -> A, RG, YV), one video per call,
// for 8- and 16-bit samples, and RGB also for float16 and float32:
#include "cvvdp_colour_rgb_cpu_f16.h"
#include "cvvdp_colour_rgb_cpu_f32.h"
#include "cvvdp_colour_rgb_cpu_u16.h"
#include "cvvdp_colour_rgb_cpu_u8.h"
#include "cvvdp_colour_yuv_cpu_u16.h"
#include "cvvdp_colour_yuv_cpu_u8.h"
// Metric (stages 4-10, A, RG, YV -> Q and the heatmap):
#include "cvvdp_frame_cpu.h"
#include "cvvdp_image_cpu.h"
#ifdef CVVDP_HEATMAP  // the heatmap pipelines (CMake option CVVDP_HEATMAP)
#include "cvvdp_frame_heatmap_cpu.h"
#include "cvvdp_image_heatmap_cpu.h"
#endif
#ifdef CVVDP_CUDA
#include "HalideRuntimeCuda.h"
#include "cuda_memory_pool.h"
#include "cvvdp_colour_rgb_cuda_f16.h"
#include "cvvdp_colour_rgb_cuda_f32.h"
#include "cvvdp_colour_rgb_cuda_u16.h"
#include "cvvdp_colour_rgb_cuda_u8.h"
#include "cvvdp_colour_yuv_cuda_u16.h"
#include "cvvdp_colour_yuv_cuda_u8.h"
#include "cvvdp_frame_cuda.h"
#ifdef CVVDP_HEATMAP
#include "cvvdp_frame_heatmap_cuda.h"
#endif
#endif
#ifdef CVVDP_METAL
#include "HalideRuntimeMetal.h"
#include "cvvdp_colour_rgb_metal_f16.h"
#include "cvvdp_colour_rgb_metal_f32.h"
#include "cvvdp_colour_rgb_metal_u16.h"
#include "cvvdp_colour_rgb_metal_u8.h"
#include "cvvdp_colour_yuv_metal_u16.h"
#include "cvvdp_colour_yuv_metal_u8.h"
#include "cvvdp_frame_metal.h"
#ifdef CVVDP_HEATMAP
#include "cvvdp_frame_heatmap_metal.h"
#endif
#endif
#ifdef CVVDP_VULKAN
#include "HalideRuntimeVulkan.h"
#include "cvvdp_colour_rgb_vulkan_f16.h"
#include "cvvdp_colour_rgb_vulkan_f32.h"
#include "cvvdp_colour_rgb_vulkan_u16.h"
#include "cvvdp_colour_rgb_vulkan_u8.h"
#include "cvvdp_colour_yuv_vulkan_u16.h"
#include "cvvdp_colour_yuv_vulkan_u8.h"
#include "cvvdp_frame_vulkan.h"
#ifdef CVVDP_HEATMAP
#include "cvvdp_frame_heatmap_vulkan.h"
#endif
#endif
#ifdef CVVDP_OPENCL
#include "HalideRuntimeOpenCL.h"
#include "cvvdp_colour_rgb_opencl_f16.h"
#include "cvvdp_colour_rgb_opencl_f32.h"
#include "cvvdp_colour_rgb_opencl_u16.h"
#include "cvvdp_colour_rgb_opencl_u8.h"
#include "cvvdp_colour_yuv_opencl_u16.h"
#include "cvvdp_colour_yuv_opencl_u8.h"
#include "cvvdp_frame_opencl.h"
#ifdef CVVDP_HEATMAP
#include "cvvdp_frame_heatmap_opencl.h"
#endif
#endif

namespace {

// ---- Errors ---------------------------------------------------------------------

// The last error in this thread (cvvdp_last_error, cvvdp_last_status). Each
// API call clears them first.
thread_local std::string g_error;
thread_local cvvdp_status g_status = CVVDP_OK;
// The last message from Halide's runtime in this thread (e.g. the CUDA
// driver's error), added to the next pipeline error's message.
thread_local std::string g_halide_message;
// True while checking for a GPU: a failure then is an expected answer, so
// Halide's message is dropped.
thread_local bool g_probing = false;

void clear_error() {
    g_error.clear();
    g_status = CVVDP_OK;
    g_halide_message.clear();
}

// Records an error (printf-style message) and returns its status.
cvvdp_status fail(cvvdp_status status, const char *format, ...) {
    char text[1024];
    va_list args;
    va_start(args, format);
    std::vsnprintf(text, sizeof(text), format, args);
    va_end(args);
    g_error = text;
    g_status = status;
    return status;
}

// A failed pipeline call (Halide error code err): out of memory, or another
// failure; the message includes Halide's own, if it gave one.
cvvdp_status pipeline_failed(const char *what, int err) {
    const cvvdp_status status =
        (err == halide_error_code_out_of_memory || err == halide_error_code_device_malloc_failed)
            ? CVVDP_ERROR_MEMORY
            : CVVDP_ERROR_PIPELINE;
    std::string halide = g_halide_message;
    while (!halide.empty() && (halide.back() == '\n' || halide.back() == '\r')) {
        halide.pop_back();
    }
#ifdef CVVDP_CUDA
    // The driver couldn't load the CUDA code. The GPU's compute capability is
    // checked when the session starts (cuda_too_old), so it's most likely
    // the driver: too old for the code Halide generates.
    if (halide.find("CUDA_ERROR_INVALID_PTX") != std::string::npos ||
        halide.find("CUDA_ERROR_UNSUPPORTED_PTX_VERSION") != std::string::npos ||
        halide.find("CUDA_ERROR_NO_BINARY_FOR_GPU") != std::string::npos) {
        halide += ". The NVIDIA driver couldn't load this build's CUDA code (built for compute "
                  "capability " + std::to_string(CVVDP_CUDA_CAPABILITY / 10) + "." +
                  std::to_string(CVVDP_CUDA_CAPABILITY % 10) +
                  "): the driver may be too old for it; update it, or use another device "
                  "(e.g. cpu)";
    }
#endif
    return fail(status, "%s failed (Halide error %d)%s%s", what, err, halide.empty() ? "" : ": ",
                halide.c_str());
}

// Halide's runtime reports errors through this (instead of printing them).
void keep_halide_message(void *, const char *message) {
    if (!g_probing) {
        g_halide_message = message;
    }
}

// Once, before anything uses Halide's runtime: errors are kept, not printed,
// (CUDA) the memory pool goes under Halide's CUDA runtime (see
// cuda_memory_pool.cpp), and (OpenCL) only GPUs are used, so opencl:N
// counts GPUs, not an OpenCL driver for the CPU.
void set_up_runtime() {
    static std::once_flag once;
    std::call_once(once, [] {
        halide_set_error_handler(keep_halide_message);
#ifdef CVVDP_CUDA
        cvvdp::install_cuda_memory_pool();
#endif
#ifdef CVVDP_OPENCL
        halide_opencl_set_device_type("gpu");
#endif
    });
}

// ---- Versions and displays ----------------------------------------------------------

// The default version (cvvdp_config.version), the first of
// cvvdp::kVersionNames. Each version's parameters are read from its
// cvvdp_parameters.json when a session opens (parameters.h).
constexpr const char *kDefaultVersion = "0.5.8";

// ---- Devices -------------------------------------------------------------------------

// True if Halide can use the GPU behind `gpu` (a GPU and driver are
// present): it tries to allocate a tiny buffer there.
bool gpu_available(const halide_device_interface_t *gpu) {
    g_probing = true;
    Halide::Runtime::Buffer<float, 1> probe(1);
    const int err = probe.device_malloc(gpu);
    g_probing = false;
    return err == 0;  // probe frees the allocation when it goes out of scope
}

// A GPU API this build has pipelines for.
struct GpuApi {
    const char *name;                      // as the device names take it
    const char *title;                     // as messages show it, e.g. "CUDA"
    const halide_device_interface_t *gpu;  // Halide's device interface for it
    const char *missing;                   // why it can't be used, if it can't
    bool numbered;                         // chooses a GPU by number (cuda:N, opencl:N)
};

// The GPU APIs this build has, in the order "auto" tries them: CUDA first
// (the tested and, on NVIDIA, faster one), then Metal (native on a Mac, where
// Vulkan only runs on top of it, through MoltenVK), then Vulkan, then OpenCL
// (the least tested).
std::vector<GpuApi> built_gpu_apis() {
    std::vector<GpuApi> apis;
#ifdef CVVDP_CUDA
    apis.push_back({"cuda", "CUDA", halide_cuda_device_interface(),
                    "no CUDA GPU (or NVIDIA driver) was found", true});
#endif
#ifdef CVVDP_METAL
    apis.push_back({"metal", "Metal", halide_metal_device_interface(), "no Metal GPU was found",
                    false});
#endif
#ifdef CVVDP_VULKAN
    apis.push_back({"vulkan", "Vulkan", halide_vulkan_device_interface(),
                    "no GPU with a Vulkan 1.3 driver was found", false});
#endif
#ifdef CVVDP_OPENCL
    apis.push_back({"opencl", "OpenCL", halide_opencl_device_interface(),
                    "no OpenCL GPU (or driver) was found", true});
#endif
    return apis;
}

// How many open sessions use each GPU API (the index in built_gpu_apis()),
// so the GPU memory is given back when the last one closes; and, for the
// APIs that choose a GPU by number (CUDA, OpenCL), the GPU Halide's single
// context for that API is for (-1: none). It stays set up after the last
// session closes, until a session asks for another GPU of that API.
// g_device_mutex guards these (and the device set-up), since sessions can be
// opened and closed in different threads.
std::vector<int> g_sessions_per_api;
std::vector<int> g_gpu_index;
std::mutex g_device_mutex;

// Sizes the per-API state above for `count` APIs (the first call).
void size_device_state(size_t count) {
    g_sessions_per_api.resize(count, 0);
    g_gpu_index.resize(count, -1);
}

#ifdef CVVDP_CUDA
bool is_cuda(const GpuApi &api) {
    return std::strcmp(api.name, "cuda") == 0;
}

// Why CUDA GPU number `index` can't run this build's CUDA pipelines: its
// compute capability is older than the one they're built for (6.1,
// CVVDP_CUDA_CAPABILITY from CMakeLists.txt), whose code the driver can't
// load on it. Empty if
// it can, or the driver can't tell. Only once Halide has used CUDA.
std::string cuda_too_old(int index) {
    std::string name;
    int capability = 0;
    if (!cvvdp::cuda_gpu_info(index, name, capability) || capability >= CVVDP_CUDA_CAPABILITY) {
        return std::string();
    }
    char text[512];
    std::snprintf(text, sizeof(text), "'%s' has compute capability %d.%d, but this build's CUDA "
                  "pipelines need %d.%d or newer: use another device (e.g. cpu)", name.c_str(),
                  capability / 10, capability % 10, CVVDP_CUDA_CAPABILITY / 10,
                  CVVDP_CUDA_CAPABILITY % 10);
    return text;
}
#endif

// Why GPU `index` of API `api` can't run this build's pipelines although
// Halide can use it (api_available): for CUDA, a too old GPU. Empty if it can.
std::string cant_run(const GpuApi &api, int index) {
#ifdef CVVDP_CUDA
    if (is_cuda(api)) {
        return cuda_too_old(index);
    }
#endif
    (void)api;
    (void)index;
    return std::string();
}

// Makes API number `api`'s pipelines run on its GPU number `index` (CUDA:
// from 0, as nvidia-smi numbers them; OpenCL: the GPUs of the first OpenCL
// platform, from 0; without this, Halide uses the last GPU). Halide's CUDA
// and OpenCL runtimes each keep one context, for the GPU it was first used
// on, so a different GPU needs that context released first (only done when
// no session uses it). Both take the GPU number from one shared setting
// (halide_set_gpu_device), so it's set again before every use.
void select_gpu(const GpuApi &gpu, int api, int index) {
    halide_set_gpu_device(index);
    if (index == g_gpu_index[api]) {
        return;
    }
    if (g_gpu_index[api] != -1) {
        halide_device_release(nullptr, gpu.gpu);
    }
    g_gpu_index[api] = index;
}

// Checks whether API number `api` can be used: for CUDA and OpenCL, its GPU
// number `index`.
bool api_available(const std::vector<GpuApi> &apis, int api, int index) {
    if (apis[api].numbered) {
        select_gpu(apis[api], api, index);
    }
    return gpu_available(apis[api].gpu);
}

// The name a GPU is shown by: cuda:N or opencl:N, or metal or vulkan (which
// can't choose a GPU).
std::string gpu_label(const GpuApi &api, int index) {
    return api.numbered ? std::string(api.name) + ":" + std::to_string(index) : api.name;
}

// True if an open session uses API number `api` now.
bool api_in_use(int api) {
    return api < static_cast<int>(g_sessions_per_api.size()) && g_sessions_per_api[api] > 0;
}

// Releases Vulkan (API number `api`; does nothing for the other APIs) unless
// an open session uses it. Vulkan must never stay set up without a session:
// on Linux, Halide's runtime would release it when the program exits, after
// the Vulkan drivers' libraries have shut down, and crash. Call it with
// g_device_mutex locked.
void release_idle_vulkan(const GpuApi &gpu, int api) {
#ifdef CVVDP_VULKAN
    if (gpu.gpu == halide_vulkan_device_interface() && !api_in_use(api)) {
        halide_device_release(nullptr, gpu.gpu);
    }
#else
    (void)gpu;
    (void)api;
#endif
}

// The device a session runs on.
struct Device {
    const halide_device_interface_t *gpu = nullptr;  // Halide's interface; nullptr: the CPU
    int api = -1;                                    // its index in built_gpu_apis(); -1: CPU
    std::string label = "cpu";                       // e.g. "cuda:0"
};

// True if `text` is a GPU number: 1 to 3 digits.
bool is_gpu_number(const std::string &text) {
    return !text.empty() && text.size() <= 3 &&
           std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; });
}

// Finds the device `device` names (as cvvdp_config.device takes it; NULL:
// "auto") and sets it up if it isn't already, counting one more session on
// it (release_device undoes that). An image (`image`, fps 0) always runs on
// the CPU: the name is only checked, and no GPU is touched.
cvvdp_status acquire_device(const char *device, bool image, Device &out) {
    set_up_runtime();
    const std::string name = device == nullptr ? "auto" : device;

    // The API asked for and, for CUDA and OpenCL, the GPU.
    std::string api_name = name;
    int gpu_index = 0;
    const size_t colon = name.find(':');
    if (colon != std::string::npos) {
        api_name = name.substr(0, colon);
        const std::string number = name.substr(colon + 1);
        if (api_name == "vulkan") {
            return fail(CVVDP_ERROR_ARGUMENT, "Vulkan can't choose a GPU by number (it uses the "
                        "first one); use vulkan");
        }
        if (api_name != "cuda" && api_name != "opencl") {
            return fail(CVVDP_ERROR_ARGUMENT, "unknown device '%s' (auto, cpu, cuda, cuda:N, "
                        "metal, vulkan, opencl or opencl:N)", name.c_str());
        }
        if (!is_gpu_number(number)) {
            return fail(CVVDP_ERROR_ARGUMENT, "unknown device '%s' (%s:N takes a GPU number)",
                        name.c_str(), api_name.c_str());
        }
        gpu_index = std::stoi(number);
    } else if (name != "auto" && name != "cpu" && name != "cuda" && name != "metal" &&
               name != "vulkan" && name != "opencl") {
        return fail(CVVDP_ERROR_ARGUMENT, "unknown device '%s' (auto, cpu, cuda, cuda:N, metal, "
                    "vulkan, opencl or opencl:N)", name.c_str());
    }
    out = Device();
    if (image || name == "cpu") {
        return CVVDP_OK;
    }

    const std::vector<GpuApi> apis = built_gpu_apis();
    int api = -1;
    for (size_t i = 0; i < apis.size(); i++) {
        if (api_name == apis[i].name) {
            api = static_cast<int>(i);
        }
    }
    if (api == -1 && name != "auto") {
        std::string option = api_name;  // the CMake option's name
        std::transform(option.begin(), option.end(), option.begin(),
                       [](char c) { return static_cast<char>(c - 'a' + 'A'); });
        return fail(CVVDP_ERROR_UNSUPPORTED, "device %s, but this build has no %s support "
                    "(configure with -DCVVDP_%s=ON)", name.c_str(), api_name.c_str(),
                    option.c_str());
    }

    const std::lock_guard<std::mutex> lock(g_device_mutex);
    size_device_state(apis.size());
    // Halide has one context per API: while a session uses a CUDA (or
    // OpenCL) GPU, no other GPU of that API can be used (and "auto" picks
    // the GPU already in use).
    if (api >= 0) {
        if (apis[api].numbered && api_in_use(api) && gpu_index != g_gpu_index[api]) {
            return fail(CVVDP_ERROR_DEVICE, "device %s, but an open session uses %s, and only "
                        "one %s GPU can be used at a time", name.c_str(),
                        gpu_label(apis[api], g_gpu_index[api]).c_str(), apis[api].title);
        }
        if (!api_available(apis, api, gpu_index)) {
            if (apis[api].numbered && gpu_index > 0) {
                return fail(CVVDP_ERROR_DEVICE, "device %s, but there is no %s GPU %d",
                            name.c_str(), apis[api].title, gpu_index);
            }
            return fail(CVVDP_ERROR_DEVICE, "device %s, but %s", name.c_str(), apis[api].missing);
        }
        const std::string why = cant_run(apis[api], gpu_index);
        if (!why.empty()) {
            return fail(CVVDP_ERROR_DEVICE, "device %s: %s", name.c_str(), why.c_str());
        }
    } else {
        // auto: the first GPU API that works (for CUDA and OpenCL, the GPU
        // in use, if one is), else the CPU.
        for (size_t i = 0; i < apis.size(); i++) {
            const int a = static_cast<int>(i);
            const int index = (apis[i].numbered && api_in_use(a)) ? g_gpu_index[a] : 0;
            // A GPU too old for this build's pipelines is skipped.
            if (api_available(apis, a, index) && cant_run(apis[i], index).empty()) {
                api = a;
                gpu_index = index;
                break;
            }
        }
        if (api == -1) {
            return CVVDP_OK;  // the CPU
        }
    }
    out.gpu = apis[api].gpu;
    out.api = api;
    out.label = gpu_label(apis[api], gpu_index);
    g_sessions_per_api[api]++;
    // Keep the memory the pipelines free (every stored stage, every frame)
    // and hand it back on the next frame's allocations, instead of really
    // freeing it: freeing GPU memory waits for the GPU to finish, and
    // allocating it is slow.
    halide_reuse_device_allocations(nullptr, true);
    return CVVDP_OK;
}

// One session less on GPU API `api` (-1: the CPU, nothing to do). After the
// last one, the GPU memory kept for reuse (on CUDA, Halide's cache and the
// pool; on Vulkan, all of it) is really freed; the device stays set up,
// except Vulkan (see release_idle_vulkan). Call it after the session's own
// buffers are freed.
void release_device(int api) {
    if (api < 0) {
        return;
    }
    const std::lock_guard<std::mutex> lock(g_device_mutex);
    if (--g_sessions_per_api[api] > 0) {
        return;
    }
    const GpuApi gpu = built_gpu_apis()[api];
#ifdef CVVDP_CUDA
    if (is_cuda(gpu)) {
        // Halide's cache of unused allocations goes into the pool, which is
        // then freed. (Not halide_reuse_device_allocations(false): that
        // empties every API's cache, and Vulkan's is set up just for that.)
        halide_cuda_release_unused_device_allocations(nullptr);
        cvvdp::release_cuda_pool();
    }
#endif
    release_idle_vulkan(gpu, api);
}

// ---- Colour pipelines (stages 1-3) -------------------------------------------------

// Which colour pipeline one side's frames go through, and how to read them.
// Each side has its own, so test and reference can differ (Y'CbCr or R'G'B',
// 8- or 16-bit integers, or for R'G'B' float16 or float32).
struct ColourPipeline {
    bool rgb = false;  // R'G'B' frames (rgb_pipeline), else Y'CbCr (yuv_pipeline)
    decltype(&cvvdp_colour_yuv_cpu_u8) yuv_pipeline = nullptr;
    decltype(&cvvdp_colour_rgb_cpu_u8) rgb_pipeline = nullptr;
    // Y'CbCr only: how to read the planes.
    bool chroma_subsampling_x = false;  // U/V are half width (4:2:0, 4:2:2)
    bool chroma_subsampling_y = false;  // U/V are half height (4:2:0)
    cvvdp::YcbcrCoefficients ycbcr{};   // the bit depth, range and matrix
};

// One device's colour pipelines, by layout and sample type. (Every RGB one
// has the same signature, as does every Y'CbCr one: the sample type is in
// the buffers they take.)
struct DeviceColourPipelines {
    decltype(&cvvdp_colour_yuv_cpu_u8) yuv_u8;
    decltype(&cvvdp_colour_yuv_cpu_u8) yuv_u16;
    decltype(&cvvdp_colour_rgb_cpu_u8) rgb_u8;
    decltype(&cvvdp_colour_rgb_cpu_u8) rgb_u16;
    decltype(&cvvdp_colour_rgb_cpu_u8) rgb_f16;
    decltype(&cvvdp_colour_rgb_cpu_u8) rgb_f32;
};

// The colour pipelines for the CPU (gpu nullptr) or a GPU API.
DeviceColourPipelines device_colour_pipelines(const halide_device_interface_t *gpu) {
#ifdef CVVDP_CUDA
    if (gpu == halide_cuda_device_interface()) {
        return {cvvdp_colour_yuv_cuda_u8, cvvdp_colour_yuv_cuda_u16, cvvdp_colour_rgb_cuda_u8,
                cvvdp_colour_rgb_cuda_u16, cvvdp_colour_rgb_cuda_f16, cvvdp_colour_rgb_cuda_f32};
    }
#endif
#ifdef CVVDP_METAL
    if (gpu == halide_metal_device_interface()) {
        return {cvvdp_colour_yuv_metal_u8, cvvdp_colour_yuv_metal_u16, cvvdp_colour_rgb_metal_u8,
                cvvdp_colour_rgb_metal_u16, cvvdp_colour_rgb_metal_f16, cvvdp_colour_rgb_metal_f32};
    }
#endif
#ifdef CVVDP_VULKAN
    if (gpu == halide_vulkan_device_interface()) {
        return {cvvdp_colour_yuv_vulkan_u8,  cvvdp_colour_yuv_vulkan_u16,
                cvvdp_colour_rgb_vulkan_u8,  cvvdp_colour_rgb_vulkan_u16,
                cvvdp_colour_rgb_vulkan_f16, cvvdp_colour_rgb_vulkan_f32};
    }
#endif
#ifdef CVVDP_OPENCL
    if (gpu == halide_opencl_device_interface()) {
        return {cvvdp_colour_yuv_opencl_u8,  cvvdp_colour_yuv_opencl_u16,
                cvvdp_colour_rgb_opencl_u8,  cvvdp_colour_rgb_opencl_u16,
                cvvdp_colour_rgb_opencl_f16, cvvdp_colour_rgb_opencl_f32};
    }
#endif
    (void)gpu;  // unused in a CPU-only build
    return {cvvdp_colour_yuv_cpu_u8, cvvdp_colour_yuv_cpu_u16, cvvdp_colour_rgb_cpu_u8,
            cvvdp_colour_rgb_cpu_u16, cvvdp_colour_rgb_cpu_f16, cvvdp_colour_rgb_cpu_f32};
}

// The colour pipeline for frames in `format` (already checked by
// check_format), on the CPU (gpu nullptr) or the GPU. They all output float16
// (cvvdp::kRingType): ring slots, or image buffers.
ColourPipeline colour_pipeline(const cvvdp_format &format, const halide_device_interface_t *gpu) {
    const DeviceColourPipelines pipelines = device_colour_pipelines(gpu);
    const bool is_float = format.sample_type == CVVDP_SAMPLES_FLOAT;
    const bool is_16_bit = format.bit_depth > 8;
    ColourPipeline c;
    c.rgb = format.layout == CVVDP_RGB;
    c.chroma_subsampling_x = format.layout == CVVDP_YUV420 || format.layout == CVVDP_YUV422;
    c.chroma_subsampling_y = format.layout == CVVDP_YUV420;
    if (!c.rgb) {
        c.ycbcr = cvvdp::ycbcr_coefficients(format.bit_depth, format.range, format.colour_space);
        c.yuv_pipeline = is_16_bit ? pipelines.yuv_u16 : pipelines.yuv_u8;
    } else if (is_float) {
        c.rgb_pipeline = format.bit_depth == 16 ? pipelines.rgb_f16 : pipelines.rgb_f32;
    } else {
        c.rgb_pipeline = is_16_bit ? pipelines.rgb_u16 : pipelines.rgb_u8;
    }
    return c;
}

// The size of one sample of a frame in `format`, in bytes, and its Halide type.
int sample_bytes(const cvvdp_format &format) {
    if (format.sample_type == CVVDP_SAMPLES_FLOAT) {
        return format.bit_depth / 8;  // 16 or 32 bits
    }
    return format.bit_depth > 8 ? 2 : 1;
}

halide_type_t sample_halide_type(const cvvdp_format &format) {
    if (format.sample_type == CVVDP_SAMPLES_FLOAT) {
        return halide_type_t(halide_type_float, static_cast<uint8_t>(format.bit_depth));
    }
    return format.bit_depth > 8 ? halide_type_of<uint16_t>() : halide_type_of<uint8_t>();
}

// One side's frame as Halide buffers: Y'CbCr planes (x, y), or interleaved
// R'G'B' (x, y, channel); uint8 or uint16 samples.
struct Frame {
    Halide::Runtime::Buffer<void, 2> y;
    Halide::Runtime::Buffer<void, 2> u;
    Halide::Runtime::Buffer<void, 2> v;
    Halide::Runtime::Buffer<void, 3> rgb;
};

struct FramePair {
    Frame test;
    Frame ref;
};

// A frame pair's display-model preview (cvvdp_receive_preview_frame):
// linear BT.709 RGB in cd/m^2, interleaved float32.
struct PreviewPair {
    Halide::Runtime::Buffer<float, 3> test;
    Halide::Runtime::Buffer<float, 3> ref;
};

// Stages 1-3 for one frame: its A, RG, YV into `out`, (x, y, channel) with 3
// channels, at out's size (with resize_mode, a cvvdp::ResizeMode value, the
// frame is scaled to it; with None it must be the frame's size). `out` is a
// ring slot (videos) or an image buffer, both float16. (rgb2dkl isn't const:
// the pipelines take halide_buffer_t *.)
cvvdp_status run_colour_pipeline(const ColourPipeline &c, Frame &frame, int resize_mode,
                                 const cvvdp::DisplayParams &dm,
                                 Halide::Runtime::Buffer<float, 2> &rgb2dkl, halide_buffer_t *out) {
    const int eotf = static_cast<int>(dm.eotf);
    int err = 0;
    if (c.rgb) {
        err = c.rgb_pipeline(frame.rgb, resize_mode, eotf, dm.y_peak, dm.y_black, dm.y_refl,
                             dm.gamma, dm.exposure, rgb2dkl, out);
    } else {
        const cvvdp::YcbcrCoefficients &k = c.ycbcr;
        err = c.yuv_pipeline(frame.y, frame.u, frame.v, c.chroma_subsampling_x,
                             c.chroma_subsampling_y, k.y_div, k.y_sub, k.c_div, k.c_sub, k.cr_r,
                             k.cb_g, k.cr_g, k.cb_b, resize_mode, eotf, dm.y_peak, dm.y_black,
                             dm.y_refl, dm.gamma, dm.exposure, rgb2dkl, out);
    }
    if (err != 0) {
        return pipeline_failed("the colour pipeline", err);
    }
    return CVVDP_OK;
}

// ---- Frames from the caller ----------------------------------------------------------

// The caller's samples as a buffer pointing into its memory (no copy):
// width x height pixels (x, y), and for RGB 3 channels (x, y, channel); the
// strides in samples.
template<int Dims>
Halide::Runtime::Buffer<void, Dims> frame_view(const void *data, halide_type_t type, int width,
                                               int height, int32_t pixel_stride, int32_t row_stride,
                                               int32_t channel_stride) {
    halide_dimension_t shape[3] = {
        {0, width, pixel_stride},     // min, extent, stride
        {0, height, row_stride},
        {0, 3, channel_stride},       // RGB only: the channel
    };
    Halide::Runtime::Buffer<void, Dims> buffer(type, const_cast<void *>(data), Dims, shape);
    // The caller wrote these pixels, not Halide: the host copy is new, so a
    // GPU pipeline must upload it (otherwise it could read stale GPU memory).
    buffer.set_host_dirty();
    return buffer;
}

// A stride in bytes as a stride in samples, for a Halide buffer (whose
// strides are int32): false if it isn't a whole number of samples or is too
// big.
bool to_samples(ptrdiff_t bytes, int sample_bytes, int32_t &out) {
    if (bytes % sample_bytes != 0) {
        return false;
    }
    const ptrdiff_t samples = bytes / sample_bytes;
    if (samples > std::numeric_limits<int32_t>::max() ||
        samples < std::numeric_limits<int32_t>::min()) {
        return false;
    }
    out = static_cast<int32_t>(samples);
    return true;
}

// Wraps the caller's frame (in `format`) as a Frame. Y'CbCr and interleaved
// RGB aren't copied; any other RGB layout is copied into `staging`, the
// session's interleaved buffer for this side (allocated on first use, reused
// for later frames), which the RGB pipelines take. `which` is "test" or
// "reference", for messages.
// Copies an RGB frame with any strides (in samples; a negative row stride
// is a flipped view) into `out`, interleaved with packed rows, as the RGB
// pipelines take it. A plain loop over rows and pixels: much faster than
// Halide's general Buffer::copy_from, which goes element by element. The
// planar case (pixel stride 1, e.g. a torch C x H x W tensor) reads each
// channel's row straight through, which the compiler can vectorize.
template<typename T>
void copy_rgb_rows(const Halide::Runtime::Buffer<void, 3> &in, Halide::Runtime::Buffer<void, 3> &out,
                   int first_row, int end_row) {
    const int width = in.width();
    const ptrdiff_t pixel = in.dim(0).stride();
    const ptrdiff_t row = in.dim(1).stride();
    const ptrdiff_t channel = in.dim(2).stride();
    const ptrdiff_t out_row = out.dim(1).stride();
    const T *source = static_cast<const T *>(in.data());  // pixel (0, 0), channel 0
    T *destination = static_cast<T *>(out.data());
    for (int y = first_row; y < end_row; y++) {
        const T *r = source + y * row;
        T *o = destination + y * out_row;
        if (pixel == 1) {
            const T *g = r + channel;
            const T *b = r + 2 * channel;
            for (int x = 0; x < width; x++) {
                o[3 * x] = r[x];
                o[3 * x + 1] = g[x];
                o[3 * x + 2] = b[x];
            }
        } else if (pixel == 3 && channel == 1) {
            std::memcpy(o, r, sizeof(T) * 3 * static_cast<size_t>(width));
        } else {
            for (int x = 0; x < width; x++) {
                const T *p = r + x * pixel;
                o[3 * x] = p[0];
                o[3 * x + 1] = p[channel];
                o[3 * x + 2] = p[2 * channel];
            }
        }
    }
}

// The rows each task of copy_rgb copies.
constexpr int kCopyRowsPerTask = 32;

struct CopyTask {
    const Halide::Runtime::Buffer<void, 3> *in;
    Halide::Runtime::Buffer<void, 3> *out;
};

// One task of copy_rgb: rows task * kCopyRowsPerTask onwards, for any
// sample size (1, 2 or 4 bytes: only the bits are copied, so float16 and
// uint16 are the same here).
int copy_rgb_task(void * /*user_context*/, int task, uint8_t *closure) {
    const CopyTask &t = *reinterpret_cast<const CopyTask *>(closure);
    const int first = task * kCopyRowsPerTask;
    const int end = std::min(first + kCopyRowsPerTask, t.in->height());
    switch (t.in->type().bytes()) {
    case 1:
        copy_rgb_rows<uint8_t>(*t.in, *t.out, first, end);
        break;
    case 2:
        copy_rgb_rows<uint16_t>(*t.in, *t.out, first, end);
        break;
    default:
        copy_rgb_rows<uint32_t>(*t.in, *t.out, first, end);
        break;
    }
    return 0;
}

// copy_rgb_rows over the whole frame, its rows split into tasks run on
// Halide's thread pool (the one the CPU pipelines use). `out` must be
// interleaved, the same size and sample size.
void copy_rgb(const Halide::Runtime::Buffer<void, 3> &in, Halide::Runtime::Buffer<void, 3> &out) {
    CopyTask task{&in, &out};
    const int tasks = (in.height() + kCopyRowsPerTask - 1) / kCopyRowsPerTask;
    halide_do_par_for(nullptr, copy_rgb_task, 0, tasks, reinterpret_cast<uint8_t *>(&task));
}

cvvdp_status wrap_frame(const cvvdp_frame *frame, const cvvdp_format &format, const char *which,
                        bool on_gpu, Halide::Runtime::Buffer<void, 3> &staging, Frame &out) {
    if (frame == nullptr) {
        return fail(CVVDP_ERROR_ARGUMENT, "the %s frame is NULL", which);
    }
    const int bytes = sample_bytes(format);
    const halide_type_t type = sample_halide_type(format);

    if (format.layout == CVVDP_RGB) {
        if (frame->planes[0] == nullptr) {
            return fail(CVVDP_ERROR_ARGUMENT, "the %s frame's plane 0 is NULL", which);
        }
        // 0: interleaved.
        const ptrdiff_t pixel_bytes = frame->pixel_stride != 0 ? frame->pixel_stride : 3 * bytes;
        const ptrdiff_t channel_bytes = frame->channel_stride != 0 ? frame->channel_stride : bytes;
        int32_t pixel = 0, row = 0, channel = 0;
        if (!to_samples(pixel_bytes, bytes, pixel) || !to_samples(frame->row_strides[0], bytes, row) ||
            !to_samples(channel_bytes, bytes, channel)) {
            return fail(CVVDP_ERROR_ARGUMENT,
                        "the %s frame's strides (pixel %td, row %td, channel %td bytes) must be "
                        "whole numbers of %d-byte samples", which, pixel_bytes,
                        frame->row_strides[0], channel_bytes, bytes);
        }
        const bool interleaved = pixel == 3 && channel == 1;
        // Rows can't overlap: at least a whole row apart (either way: a
        // negative stride is a flipped view).
        if (interleaved && std::abs(static_cast<long long>(row)) < 3LL * format.width) {
            return fail(CVVDP_ERROR_ARGUMENT,
                        "the %s frame's row stride is %td bytes; interleaved RGB needs at least %d "
                        "(a whole row), or at most -%d (flipped)", which, frame->row_strides[0],
                        3 * format.width * bytes, 3 * format.width * bytes);
        }
        Halide::Runtime::Buffer<void, 3> view = frame_view<3>(
            frame->planes[0], type, format.width, format.height, pixel, row, channel);
        // Interleaved: used as it is, except a flipped view (negative row
        // stride) on a GPU, which Halide can't upload.
        if (interleaved && !(on_gpu && row < 0)) {
            out.rgb = view;
            return CVVDP_OK;
        }
        // Another layout (e.g. planar), or flipped on a GPU: copied into
        // interleaved order.
        if (staging.data() == nullptr) {
            staging = Halide::Runtime::Buffer<void, 3>::make_interleaved(type, format.width,
                                                                        format.height, 3);
        }
        copy_rgb(view, staging);
        staging.set_host_dirty();  // new on the CPU: a GPU pipeline must upload it
        out.rgb = staging;
        return CVVDP_OK;
    }

    // Y'CbCr: three planes; U and V sizes rounded up as FFmpeg does.
    const int chroma_width =
        format.layout == CVVDP_YUV444 ? format.width : (format.width + 1) / 2;
    const int chroma_height =
        format.layout == CVVDP_YUV420 ? (format.height + 1) / 2 : format.height;
    int32_t rows[3] = {0, 0, 0};
    for (int p = 0; p < 3; p++) {
        const int width = p == 0 ? format.width : chroma_width;
        if (frame->planes[p] == nullptr) {
            return fail(CVVDP_ERROR_ARGUMENT, "the %s frame's plane %d is NULL", which, p);
        }
        if (frame->row_strides[p] < static_cast<ptrdiff_t>(width) * bytes ||
            !to_samples(frame->row_strides[p], bytes, rows[p])) {
            return fail(CVVDP_ERROR_ARGUMENT,
                        "the %s frame's plane %d has a row stride of %td bytes; it needs at least "
                        "%d (a whole row), a multiple of %d", which, p, frame->row_strides[p],
                        width * bytes, bytes);
        }
    }
    out.y = frame_view<2>(frame->planes[0], type, format.width, format.height, 1, rows[0], 0);
    out.u = frame_view<2>(frame->planes[1], type, chroma_width, chroma_height, 1, rows[1], 0);
    out.v = frame_view<2>(frame->planes[2], type, chroma_width, chroma_height, 1, rows[2], 0);
    return CVVDP_OK;
}

// A copy of a buffer that owns its pixels (row padding dropped): a Y'CbCr
// plane in the same layout; RGB (3 dimensions) always interleaved, as the
// RGB pipelines take it. (Buffer::copy() orders the copy's dimensions by
// their strides, so a flipped view, whose row stride is negative, would come
// out with rows innermost.) An empty buffer stays empty.
template<int Dims>
Halide::Runtime::Buffer<void, Dims> owned_copy(const Halide::Runtime::Buffer<void, Dims> &buffer) {
    if (buffer.data() == nullptr) {
        return buffer;
    }
    Halide::Runtime::Buffer<void, Dims> copy;
    if constexpr (Dims == 3) {
        copy = Halide::Runtime::Buffer<void, 3>::make_interleaved(buffer.type(), buffer.width(),
                                                                  buffer.height(), 3);
        copy_rgb(buffer, copy);
    } else {
        copy = buffer.copy();
    }
    copy.set_host_dirty();
    return copy;
}

Frame owned_copy(const Frame &frame) {
    return {owned_copy(frame.y), owned_copy(frame.u), owned_copy(frame.v), owned_copy(frame.rgb)};
}

// Checks a format: a size, a known layout, a bit depth the pipelines take.
cvvdp_status check_format(const cvvdp_format *format, const char *which) {
    if (format->width < 1 || format->height < 1) {
        return fail(CVVDP_ERROR_ARGUMENT, "the %s format's size is %dx%d", which, format->width,
                    format->height);
    }
    if (format->layout != CVVDP_YUV420 && format->layout != CVVDP_YUV422 &&
        format->layout != CVVDP_YUV444 && format->layout != CVVDP_RGB) {
        return fail(CVVDP_ERROR_ARGUMENT, "the %s format's layout (%d) is unknown", which,
                    static_cast<int>(format->layout));
    }
    if (format->colour_space != CVVDP_BT709 && format->colour_space != CVVDP_BT2020 &&
        format->colour_space != CVVDP_BT601) {
        return fail(CVVDP_ERROR_ARGUMENT, "the %s format's colour space (%d) is unknown", which,
                    static_cast<int>(format->colour_space));
    }
    if (format->range != CVVDP_RANGE_LIMITED && format->range != CVVDP_RANGE_FULL) {
        return fail(CVVDP_ERROR_ARGUMENT, "the %s format's range (%d) is unknown", which,
                    static_cast<int>(format->range));
    }
    if (format->sample_type != CVVDP_SAMPLES_UINT && format->sample_type != CVVDP_SAMPLES_FLOAT) {
        return fail(CVVDP_ERROR_ARGUMENT, "the %s format's sample type (%d) is unknown", which,
                    static_cast<int>(format->sample_type));
    }
    if (format->sample_type == CVVDP_SAMPLES_FLOAT) {
        if (format->layout != CVVDP_RGB) {
            return fail(CVVDP_ERROR_UNSUPPORTED, "the %s format has float samples: only RGB can "
                        "be float", which);
        }
        if (format->bit_depth != 16 && format->bit_depth != 32) {
            return fail(CVVDP_ERROR_UNSUPPORTED, "the %s format is %d-bit float RGB: float RGB "
                        "must be 16 or 32-bit", which, format->bit_depth);
        }
    } else if (format->layout == CVVDP_RGB) {
        if (format->bit_depth != 8 && format->bit_depth != 16) {
            return fail(CVVDP_ERROR_UNSUPPORTED, "the %s format is %d-bit RGB: RGB must be 8 or "
                        "16-bit", which, format->bit_depth);
        }
    } else if (format->bit_depth < 8 || format->bit_depth > 16) {
        return fail(CVVDP_ERROR_ARGUMENT, "the %s format's bit depth (%d) isn't 8 to 16", which,
                    format->bit_depth);
    }
    if (!(format->fps >= 0.0) || std::isinf(format->fps)) {
        return fail(CVVDP_ERROR_ARGUMENT, "the %s format's fps (%g) isn't 0 or more", which,
                    format->fps);
    }
    return CVVDP_OK;
}

// Checks a display model's values: ones the official would accept, that give
// a finite ppd and luminances.
cvvdp_status check_display(const cvvdp_display_model &d) {
    const char *name = d.name != nullptr ? d.name : "the display";
    // `x > 0` is false for NaN too.
    if (!(d.max_luminance > 0.0) || !(d.contrast > 0.0) || !(d.E_ambient >= 0.0) ||
        !(d.k_refl >= 0.0) || std::isinf(d.max_luminance) || std::isinf(d.E_ambient)) {
        return fail(CVVDP_ERROR_ARGUMENT, "%s: max_luminance and contrast must be above 0, "
                    "E_ambient and k_refl 0 or more", name);
    }
    if (d.EOTF < CVVDP_EOTF_SRGB || d.EOTF > CVVDP_EOTF_GAMMA) {
        return fail(CVVDP_ERROR_ARGUMENT, "%s: unknown EOTF (%d)", name, static_cast<int>(d.EOTF));
    }
    if (d.EOTF == CVVDP_EOTF_GAMMA && !(d.gamma > 0.0)) {
        return fail(CVVDP_ERROR_ARGUMENT, "%s: EOTF gamma needs a gamma above 0", name);
    }
    if (!(d.exposure > 0.0) || std::isinf(d.exposure)) {
        return fail(CVVDP_ERROR_ARGUMENT, "%s: exposure must be above 0", name);
    }
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            if (!std::isfinite(d.rgb2xyz[r][c])) {
                return fail(CVVDP_ERROR_ARGUMENT, "%s: rgb2xyz isn't all numbers", name);
            }
        }
    }
    // Y of white (R = G = B = 1) must be above 0, or the colour space has no
    // primaries (e.g. an all-zero matrix from a struct that wasn't filled in).
    if (!(d.rgb2xyz[1][0] + d.rgb2xyz[1][1] + d.rgb2xyz[1][2] > 0.0)) {
        return fail(CVVDP_ERROR_ARGUMENT, "%s: rgb2xyz gives white no luminance (Y); fill the "
                    "display in with cvvdp_display_model_init", name);
    }
    if (d.resolution[0] < 1 || d.resolution[1] < 1) {
        return fail(CVVDP_ERROR_ARGUMENT, "%s: the resolution is %dx%d", name, d.resolution[0],
                    d.resolution[1]);
    }
    if (d.pixels_per_degree > 0.0) {
        if (std::isinf(d.pixels_per_degree)) {
            return fail(CVVDP_ERROR_ARGUMENT, "%s: pixels_per_degree is infinite", name);
        }
        return CVVDP_OK;  // the geometry isn't used
    }
    if (std::isnan(d.pixels_per_degree) || d.pixels_per_degree < 0.0) {
        return fail(CVVDP_ERROR_ARGUMENT, "%s: pixels_per_degree is %g (0: from the geometry)",
                    name, d.pixels_per_degree);
    }
    if (!(d.viewing_distance_meters > 0.0) || std::isinf(d.viewing_distance_meters)) {
        return fail(CVVDP_ERROR_ARGUMENT, "%s: viewing_distance_meters must be above 0", name);
    }
    const bool by_size = d.diagonal_size_inches > 0.0 && !std::isinf(d.diagonal_size_inches);
    const bool by_fov = d.fov_diagonal > 0.0 && d.fov_diagonal < 180.0;
    if (by_size == by_fov || (!by_size && d.diagonal_size_inches != 0.0) ||
        (!by_fov && d.fov_diagonal != 0.0)) {
        return fail(CVVDP_ERROR_ARGUMENT, "%s: set one of diagonal_size_inches (above 0) or "
                    "fov_diagonal (0 to 180 degrees), and the other to 0", name);
    }
    return CVVDP_OK;
}

// ---- Pooling over frames and the JOD score -----------------------------------------

// The official safe_pow, in float32: (x + 1e-5)^p - 1e-5^p.
float safe_pow(float x, float p) {
    const float epsilon = 0.00001f;
    return std::pow(x + epsilon, p) - std::pow(epsilon, p);
}

// The official met2jod, in float32 like the official: Q -> JOD score.
//   JOD = 10 - jod_a * Q^jod_exp           for Q > 0.1
//   JOD = 10 - jod_a * 0.1^(jod_exp-1) * Q  for Q <= 0.1 (a straight line
//         with the same value at 0.1: the power is too steep near 0)
float met2jod(float q, const cvvdp::VersionParams &version) {
    const float q_t = 0.1f;
    if (q <= q_t) {
        const float jod_a_p = version.jod_a * std::pow(q_t, version.jod_exp - 1.0f);
        return 10.0f - jod_a_p * q;
    }
    return 10.0f - version.jod_a * std::pow(q, version.jod_exp);
}

// A video's JOD score from its frames' Q (the end of the official
// do_pooling_and_jods):
//   Q = lp_norm over frames of Q_frame, beta_t, averaged
//     = safe_pow(mean of safe_pow(Q_frame, beta_t), 1/beta_t), then met2jod.
float video_jod(const std::vector<float> &q_per_frame, const cvvdp::VersionParams &version) {
    // The frames' sum in double, so a long video's total doesn't lose
    // precision; the official sums in float32 with pairwise steps.
    double sum = 0.0;
    for (float q : q_per_frame) {
        sum += safe_pow(q, version.beta_t);
    }
    const float mean = static_cast<float>(sum / static_cast<double>(q_per_frame.size()));
    return met2jod(safe_pow(mean, 1.0f / version.beta_t), version);
}

// An image's JOD (the official do_pooling_and_jods for one frame): no
// pooling over frames; Q is multiplied by image_int, the integration
// correction for images, then turned into a JOD.
float image_jod(float q_image, const cvvdp::VersionParams &version) {
    return met2jod(q_image * version.image_int, version);
}

// The grey level of the "raw" heatmap per unit of the pipeline's JOD loss / 10.
// 0.1 is the official's (its writer divides the map by 10 again), so 1 JOD of
// loss is grey 0.01, nearly black; 1.0 would show 1 JOD as grey 0.1. (Only
// used by the heatmap pipelines, so only in builds that have them.)
#ifdef CVVDP_HEATMAP
constexpr float kRawScale = 0.1f;
#endif

// On a GPU, an output a pipeline wrote is marked "device dirty": newer on the
// GPU than in its CPU memory. The ring slots are only ever read by later
// pipeline calls, on the GPU, so their CPU copy is never needed; this says
// so. (Otherwise Halide would refuse to drop the buffer view with its newer
// data on the GPU, in debug builds.) Does nothing on the CPU.
template<typename BufferType>
void keep_on_gpu(BufferType &buffer) {
    buffer.set_device_dirty(false);
}

}  // namespace

// ---- The session (opaque in cvvdp.h) --------------------------------------------------

struct cvvdp_session {
    Device device;  // where it runs (counted in g_sessions_per_api)

    // ---- The config ----
    cvvdp::VersionParams version;  // read from its file when the session opened
    std::string display_name;
    cvvdp::DisplayParams display{};
    cvvdp::TempPadding padding = cvvdp::TempPadding::Replicate;
    // Each side's resize (a cvvdp::ResizeMode value): None if its frames
    // already have the size compared at.
    int test_resize = static_cast<int>(cvvdp::ResizeMode::None);
    int ref_resize = static_cast<int>(cvvdp::ResizeMode::None);
    cvvdp_heatmap_type heatmap = CVVDP_HEATMAP_NONE;
    bool distogram = false;
    bool preview = false;  // display_preview: the display model only, no metric

    // ---- The inputs ----
    cvvdp_format test_format{};
    cvvdp_format ref_format{};
    // RGB frames that aren't interleaved are copied into these first (see
    // wrap_frame); empty until needed.
    Halide::Runtime::Buffer<void, 3> test_staging;
    Halide::Runtime::Buffer<void, 3> ref_staging;
    // Stages 1-3 for each side's frames, on the session's device.
    ColourPipeline test_colour;
    ColourPipeline ref_colour;
    int width = 0;  // the size compared at (the display's, if resized)
    int height = 0;
    double fps = 0.0;  // 0: an image (one frame only)
    int fl = 0;        // the temporal filter's length, in frames

    // ---- The model's inputs, the same for every frame ----
    std::vector<double> bands;  // each band's peak, cycles/degree; baseband last
    Halide::Runtime::Buffer<float, 2> rgb2dkl;
    Halide::Runtime::Buffer<float, 2> temporal_filters;  // (fl, 4)
    // Stage 6: the CSF table interpolated at each band's frequency.
    Halide::Runtime::Buffer<float, 3> csf_curves;
    cvvdp::MaskingParams masking;                       // stage 7
    Halide::Runtime::Buffer<float, 1> baseband_weight;  // stage 9, (4)
    // Stages 4-9 (and 10) for a video frame, from the ring buffers.
    decltype(&cvvdp_frame_cpu) frame_pipeline = nullptr;
#ifdef CVVDP_HEATMAP
    decltype(&cvvdp_frame_heatmap_cpu) frame_heatmap_pipeline = nullptr;
#endif
    std::optional<cvvdp::RingBuffers> rings;  // videos (fps > 0) only

    // ---- Progress ----
    // The first frames, copied, until fl have arrived (see the top).
    std::vector<FramePair> kept;
    bool started = false;   // the padding is done; frames are scored as pushed
    bool finished = false;  // cvvdp_session_finish succeeded
    bool failed = false;    // a push or finish failed: the session can't go on
    bool image = false;     // scored as an image (one frame)

    // ---- Results ----
    std::vector<float> q_per_frame;
    std::vector<float> band_q;  // distogram: [frame][channel][band]
    int channels = 4;           // 4 for a video, 3 for an image
    // Heatmap frames scored and not yet received, oldest first; `given` is the
    // one the last receive handed out (kept until the next one).
    std::deque<Halide::Runtime::Buffer<uint8_t, 3>> heatmaps;
    Halide::Runtime::Buffer<uint8_t, 3> given;
    int heatmaps_received = 0;
    // Display-model preview: each side's A, RG, YV (as the colour pipelines
    // write them, float16; on the GPU too, on a GPU), the matrix back to
    // BT.709 RGB, and the previews not yet received, oldest first, as the
    // heatmaps.
    Halide::Runtime::Buffer<void, 3> preview_test_dkl;
    Halide::Runtime::Buffer<void, 3> preview_ref_dkl;
    float dkl2rgb[3][3] = {};
    std::deque<PreviewPair> previews;
    PreviewPair given_preview;
    int previews_received = 0;
    int pushed = 0;  // frame pairs pushed (preview sessions)
    double jod = 0.0;
    std::string info;
};

namespace {

// ---- Scoring -------------------------------------------------------------------------

// Stages 1-3 for both frames of a pair into ring slot `slot`. The outputs are
// slices of the rings (one slot, as a 3D view with no copy), so Halide writes
// straight into them.
cvvdp_status fill_slot(cvvdp_session &s, FramePair &pair, int slot) {
    Halide::Runtime::Buffer<void, 3> test_slot = s.rings->test.sliced(3, slot);
    Halide::Runtime::Buffer<void, 3> ref_slot = s.rings->ref.sliced(3, slot);
    cvvdp_status status =
        run_colour_pipeline(s.test_colour, pair.test, s.test_resize, s.display, s.rgb2dkl, test_slot);
    if (status == CVVDP_OK) {
        status = run_colour_pipeline(s.ref_colour, pair.ref, s.ref_resize, s.display, s.rgb2dkl,
                                     ref_slot);
    }
    keep_on_gpu(test_slot);
    keep_on_gpu(ref_slot);
    return status;
}

// The next real frame: its A, RG, YV into the next ring slot, then the frame
// pipeline, which reads all fl slots (the new frame and the fl-1 before it).
// Keeps its Q, band Q (distogram) and heatmap frame.
cvvdp_status score_frame(cvvdp_session &s, FramePair &pair) {
    const int slot = s.rings->take_slot();
    cvvdp_status status = fill_slot(s, pair, slot);
    if (status != CVVDP_OK) {
        return status;
    }
    const int band_count = static_cast<int>(s.bands.size());
    Halide::Runtime::Buffer<float, 0> q = Halide::Runtime::Buffer<float, 0>::make_scalar();
    Halide::Runtime::Buffer<float, 2> band_q(4, cvvdp::kMaxBands);
    Halide::Runtime::Buffer<uint8_t, 3> heatmap;
    int err = 0;
    if (s.heatmap == CVVDP_HEATMAP_NONE) {
        err = s.frame_pipeline(s.rings->test, s.rings->ref, slot, s.temporal_filters, band_count,
                               s.csf_curves, s.version.lum_adapt_reference,
                               s.version.csf_extrapolate, s.masking.mask_p, s.masking.mask_q,
                               s.masking.xcm_pow, s.masking.d_max_pow, s.masking.mask_c_pow,
                               s.version.ch_trans_w, s.version.ch_chrom_w, s.version.beta,
                               s.version.beta_sch, s.version.beta_tch, s.baseband_weight, q,
                               band_q);
    } else {
#ifdef CVVDP_HEATMAP
        // The heatmap, RGB interleaved, as the pipeline writes it.
        heatmap = Halide::Runtime::Buffer<uint8_t, 3>::make_interleaved(s.width, s.height, 3);
        // CVVDP_HEATMAP_RAW.. are 1.., the pipeline's HeatmapType 0..
        const int type = static_cast<int>(s.heatmap) - 1;
        err = s.frame_heatmap_pipeline(s.rings->test, s.rings->ref, slot, s.temporal_filters,
                                       band_count, s.csf_curves, s.version.lum_adapt_reference,
                                       s.version.csf_extrapolate, s.masking.mask_p,
                                       s.masking.mask_q, s.masking.xcm_pow, s.masking.d_max_pow,
                                       s.masking.mask_c_pow, s.version.ch_trans_w,
                                       s.version.ch_chrom_w, s.version.beta, s.version.beta_sch,
                                       s.version.beta_tch, s.baseband_weight, s.version.jod_a,
                                       s.version.jod_exp, type, kRawScale, q, band_q, heatmap);
#else
        err = -1;  // not reached: cvvdp_session_open refuses heatmaps then
#endif
    }
    if (err != 0) {
        return pipeline_failed("the frame pipeline", err);
    }
    // On a GPU, q was computed there: copy the one float back (waits for the
    // GPU to finish the frame). On the CPU this does nothing. The same for
    // band_q and the heatmap when they're wanted.
    if (q.copy_to_host() != 0) {
        return pipeline_failed("copying the frame's Q from the GPU", -1);
    }
    s.q_per_frame.push_back(q());
    if (s.distogram) {
        if (band_q.copy_to_host() != 0) {
            return pipeline_failed("copying the frame's band Q from the GPU", -1);
        }
        for (int c = 0; c < 4; c++) {
            for (int b = 0; b < band_count; b++) {
                s.band_q.push_back(band_q(c, b));
            }
        }
    } else {
        keep_on_gpu(band_q);
    }
    if (heatmap.data() != nullptr) {
        if (heatmap.copy_to_host() != 0) {
            return pipeline_failed("copying the frame's heatmap from the GPU", -1);
        }
        heatmap.device_free();  // only the CPU copy is kept
        s.heatmaps.push_back(std::move(heatmap));
    }
    return CVVDP_OK;
}

// Starts scoring the video once the kept frames are known: `known` of them
// (fl, or the whole video if it's shorter). First the fl-1 padding frames,
// oldest first: padding frame -k (k = fl-1 down to 1) is frame 0
// (replicate) or frame k (symmetric; it bounces back and forth if the video
// is shorter). Then the kept frames, each released once scored.
cvvdp_status start_video(cvvdp_session &s) {
    const int known = static_cast<int>(s.kept.size());
    for (int source : cvvdp::padding_frame_sources(s.fl, known, s.padding)) {
        const cvvdp_status status = fill_slot(s, s.kept[source], s.rings->take_slot());
        if (status != CVVDP_OK) {
            return status;
        }
    }
    for (FramePair &pair : s.kept) {
        const cvvdp_status status = score_frame(s, pair);
        if (status != CVVDP_OK) {
            return status;
        }
        pair = FramePair();
    }
    s.kept.clear();
    s.started = true;
    return CVVDP_OK;
}

// A one-frame session, scored as an image (as the official does for a
// one-frame video): each frame's A, RG, YV from its colour pipeline on the
// CPU (resized if the config says so), then the image metric (stages 4-9
// with no transient channel, and 10), also on the CPU.
cvvdp_status score_image(cvvdp_session &s) {
    FramePair &pair = s.kept[0];
    Halide::Runtime::Buffer<void, 3> test_dkl(cvvdp::kRingType, s.width, s.height, 3);
    Halide::Runtime::Buffer<void, 3> ref_dkl(cvvdp::kRingType, s.width, s.height, 3);
    cvvdp_status status = run_colour_pipeline(colour_pipeline(s.test_format, nullptr), pair.test,
                                              s.test_resize, s.display, s.rgb2dkl, test_dkl);
    if (status == CVVDP_OK) {
        status = run_colour_pipeline(colour_pipeline(s.ref_format, nullptr), pair.ref,
                                     s.ref_resize, s.display, s.rgb2dkl, ref_dkl);
    }
    if (status != CVVDP_OK) {
        return status;
    }
    s.kept.clear();
    s.image = true;
    s.channels = 3;

    const cvvdp::VersionParams &version = s.version;
    const int band_count = static_cast<int>(s.bands.size());
    Halide::Runtime::Buffer<float, 0> q = Halide::Runtime::Buffer<float, 0>::make_scalar();
    Halide::Runtime::Buffer<float, 2> band_q(3, cvvdp::kMaxBands);
    int err = 0;
    if (s.heatmap == CVVDP_HEATMAP_NONE) {
        err = cvvdp_image_cpu(test_dkl, ref_dkl, band_count, s.csf_curves, version.lum_adapt_reference,
                          version.csf_extrapolate, s.masking.mask_p, s.masking.mask_q,
                          s.masking.xcm_pow, s.masking.d_max_pow, s.masking.mask_c_pow,
                          version.ch_chrom_w, version.beta, version.beta_sch, version.beta_tch,
                          s.baseband_weight, q, band_q);
    } else {
#ifdef CVVDP_HEATMAP
        Halide::Runtime::Buffer<uint8_t, 3> heatmap =
            Halide::Runtime::Buffer<uint8_t, 3>::make_interleaved(s.width, s.height, 3);
        err = cvvdp_image_heatmap_cpu(test_dkl, ref_dkl, band_count, s.csf_curves,
                                  version.lum_adapt_reference, version.csf_extrapolate,
                                  s.masking.mask_p, s.masking.mask_q, s.masking.xcm_pow,
                                  s.masking.d_max_pow, s.masking.mask_c_pow, version.ch_chrom_w,
                                  version.beta, version.beta_sch, version.beta_tch,
                                  s.baseband_weight, version.image_int,
                                  version.jod_a, version.jod_exp, static_cast<int>(s.heatmap) - 1,
                                  kRawScale, q, band_q, heatmap);
        if (err == 0) {
            s.heatmaps.push_back(std::move(heatmap));
        }
#else
        err = -1;  // not reached: cvvdp_session_open refuses heatmaps then
#endif
    }
    if (err != 0) {
        return pipeline_failed("the image pipeline", err);
    }
    s.q_per_frame.push_back(q());
    if (s.distogram) {
        for (int c = 0; c < 3; c++) {
            for (int b = 0; b < band_count; b++) {
                s.band_q.push_back(band_q(c, b));
            }
        }
    }
    return CVVDP_OK;
}

// One side of a preview: its A, RG, YV (float16, (x, y, channel), any
// strides; on the host) as interleaved linear BT.709 RGB, float32.
Halide::Runtime::Buffer<float, 3> preview_rgb(const Halide::Runtime::Buffer<void, 3> &dkl,
                                              const float m[3][3]) {
    const int width = dkl.width();
    const int height = dkl.height();
    Halide::Runtime::Buffer<float, 3> rgb =
        Halide::Runtime::Buffer<float, 3>::make_interleaved(width, height, 3);
    const ptrdiff_t xs = dkl.dim(0).stride();
    const ptrdiff_t ys = dkl.dim(1).stride();
    const ptrdiff_t cs = dkl.dim(2).stride();
    const uint16_t *bits = static_cast<const uint16_t *>(dkl.data());  // float16 bits
    for (int y = 0; y < height; y++) {
        float *out = &rgb(0, y, 0);
        for (int x = 0; x < width; x++) {
            const uint16_t *p = bits + y * ys + x * xs;
            const float a = halide_float16_bits_to_float(p[0]);
            const float rg = halide_float16_bits_to_float(p[cs]);
            const float yv = halide_float16_bits_to_float(p[2 * cs]);
            for (int c = 0; c < 3; c++) {
                out[3 * x + c] = m[c][0] * a + m[c][1] * rg + m[c][2] * yv;
            }
        }
    }
    return rgb;
}

// A preview session's frame pair: each side through its colour pipeline
// (stages 1-3: the display model, then A, RG, YV), copied back from the GPU
// on a GPU, and turned back into linear BT.709 RGB (as the official's
// dm-preview gives it). Kept until received.
cvvdp_status preview_pair(cvvdp_session &s, FramePair &pair) {
    cvvdp_status status = run_colour_pipeline(s.test_colour, pair.test, s.test_resize, s.display,
                                              s.rgb2dkl, s.preview_test_dkl);
    if (status == CVVDP_OK) {
        status = run_colour_pipeline(s.ref_colour, pair.ref, s.ref_resize, s.display, s.rgb2dkl,
                                     s.preview_ref_dkl);
    }
    if (status != CVVDP_OK) {
        return status;
    }
    if (s.preview_test_dkl.copy_to_host() != 0 || s.preview_ref_dkl.copy_to_host() != 0) {
        return pipeline_failed("copying the preview from the GPU", -1);
    }
    PreviewPair preview;
    preview.test = preview_rgb(s.preview_test_dkl, s.dkl2rgb);
    preview.ref = preview_rgb(s.preview_ref_dkl, s.dkl2rgb);
    s.previews.push_back(std::move(preview));
    return CVVDP_OK;
}

// One frame pair pushed (see the top).
cvvdp_status push_one(cvvdp_session &s, const cvvdp_frame *test, const cvvdp_frame *ref) {
    if (s.finished) {
        return fail(CVVDP_ERROR_STATE, "the session is finished: no more frames can be pushed");
    }
    if (s.failed) {
        return fail(CVVDP_ERROR_STATE, "an earlier call on this session failed");
    }
    FramePair pair;
    const bool on_gpu = s.device.gpu != nullptr;
    cvvdp_status status =
        wrap_frame(test, s.test_format, "test", on_gpu, s.test_staging, pair.test);
    if (status == CVVDP_OK) {
        status = wrap_frame(ref, s.ref_format, "reference", on_gpu, s.ref_staging, pair.ref);
    }
    if (status != CVVDP_OK) {
        return status;  // a bad argument: the session can go on
    }
    if (s.preview) {
        // Each pair as it's pushed (no temporal filter to fill).
        if (s.fps == 0.0 && s.pushed > 0) {
            return fail(CVVDP_ERROR_ARGUMENT, "the format's fps is 0 (an image): only one frame "
                        "can be pushed");
        }
        status = preview_pair(s, pair);
        s.pushed++;
    } else if (s.started) {
        status = score_frame(s, pair);
    } else if (!s.rings) {
        // fps 0: an image, one frame only.
        if (!s.kept.empty()) {
            return fail(CVVDP_ERROR_ARGUMENT, "the format's fps is 0 (an image): only one frame "
                        "can be pushed");
        }
        s.kept.push_back({owned_copy(pair.test), owned_copy(pair.ref)});
    } else {
        s.kept.push_back({owned_copy(pair.test), owned_copy(pair.ref)});
        if (static_cast<int>(s.kept.size()) == s.fl) {
            status = start_video(s);
        }
    }
    if (status != CVVDP_OK) {
        s.failed = true;
    }
    return status;
}

// The info text (cvvdp_session_info): the model line in the official's
// format (with its black level and reflected light added up as Lblack), then
// what's compared.
std::string session_info(const cvvdp_session &s) {
    char line[512];
    std::string info;
    std::snprintf(line, sizeof(line),
                  "ColorVideoVDP v%s, %.4g [pix/deg], Lpeak=%.5g, Lblack=%.4g [cd/m^2], (%s)\n",
                  s.version.version.c_str(), s.display.ppd, s.display.y_peak,
                  s.display.y_black + s.display.y_refl, s.display_name.c_str());
    info += line;
    if (s.test_resize != static_cast<int>(cvvdp::ResizeMode::None) ||
        s.ref_resize != static_cast<int>(cvvdp::ResizeMode::None)) {
        std::snprintf(line, sizeof(line), "Resized to the display's %dx%d\n", s.width, s.height);
        info += line;
    }
    if (s.preview) {
        info += "Display-model preview: linear BT.709 RGB in cd/m^2; no metric\n";
        return info;
    }
    if (s.rings) {
        std::snprintf(line, sizeof(line),
                      "Compared at %g fps; temporal filter: %d frames, %s padding; ring buffers "
                      "%.1f MB\n", s.fps, s.fl,
                      s.padding == cvvdp::TempPadding::Symmetric ? "symmetric" : "replicate",
                      s.rings->megabytes());
        info += line;
    }
    std::snprintf(line, sizeof(line), "Spatial bands: %zu at %.4g pixels/degree; peaks "
                  "(cycles/degree):", s.bands.size(), s.display.ppd);
    info += line;
    for (double frequency : s.bands) {
        std::snprintf(line, sizeof(line), " %.4g", frequency);
        info += line;
    }
    info += "\n";
    return info;
}

}  // namespace

// ---- The C interface ---------------------------------------------------------------------

const char *cvvdp_last_error(void) {
    return g_error.c_str();
}

cvvdp_status cvvdp_last_status(void) {
    return g_status;
}

const char *cvvdp_versions(void) {
    return cvvdp::kVersionNames;
}

const char *cvvdp_library_version(void) {
    return CVVDP_VERSION;  // as this library was built
}

const char *cvvdp_library_path(void) {
    // Found once (the library doesn't move while it's loaded).
    static const std::string path = cvvdp::module_path().u8string();
    return path.c_str();
}

const char *cvvdp_displays(const char *const *config_paths) {
    clear_error();
    // Read from the files on each call (they may have changed); kept per
    // thread until the next call.
    thread_local std::string text;
    text.clear();
    std::vector<std::string> names;
    std::string error;
    if (!cvvdp::display_names(config_paths, names, error)) {
        fail(CVVDP_ERROR_ARGUMENT, "%s", error.c_str());
        return text.c_str();
    }
    for (const std::string &name : names) {
        text += (text.empty() ? "" : " ") + name;
    }
    return text.c_str();
}

const char *cvvdp_devices(void) {
    clear_error();
    set_up_runtime();
    // Found once. CUDA and OpenCL GPUs are found by trying each number in
    // turn until one fails; that switches Halide's context for that API
    // between GPUs, so while a session uses CUDA (or OpenCL) only its GPU is
    // listed (and the list isn't remembered).
    static std::string found;
    static std::string while_in_use;
    const std::lock_guard<std::mutex> lock(g_device_mutex);
    if (!found.empty()) {
        return found.c_str();
    }
    const std::vector<GpuApi> apis = built_gpu_apis();
    size_device_state(apis.size());
    bool in_use = false;
    std::string text = "cpu";
    for (size_t i = 0; i < apis.size(); i++) {
        const int api = static_cast<int>(i);
        if (!apis[i].numbered) {
            if (api_available(apis, api, 0) && cant_run(apis[i], 0).empty()) {
                text += " " + std::string(apis[i].name);
            }
            release_idle_vulkan(apis[i], api);  // only set up to look for it
        } else if (api_in_use(api)) {
            in_use = true;
            text += " " + gpu_label(apis[i], g_gpu_index[api]);
        } else {
            // Every GPU there is, except those too old for this build's
            // pipelines.
            for (int index = 0; index < 64 && api_available(apis, api, index); index++) {
                if (cant_run(apis[i], index).empty()) {
                    text += " " + gpu_label(apis[i], index);
                }
            }
        }
    }
    if (in_use) {
        while_in_use = text;
        return while_in_use.c_str();
    }
    found = text;
    return found.c_str();
}

void cvvdp_config_init(cvvdp_config *config) {
    if (config == nullptr) {
        return;
    }
    config->device = "auto";
    config->version = kDefaultVersion;
    config->display = nullptr;
    config->config_paths = nullptr;
    config->temp_padding = CVVDP_PADDING_DEFAULT;
    config->full_screen_resize = CVVDP_RESIZE_NONE;
    config->heatmap = CVVDP_HEATMAP_NONE;
    config->distogram = 0;
    config->display_preview = 0;
}

cvvdp_status cvvdp_display_model_init(cvvdp_display_model *display, const char *name,
                                      const char *const *config_paths) {
    clear_error();
    if (display == nullptr) {
        return fail(CVVDP_ERROR_ARGUMENT, "the display is NULL");
    }
    cvvdp_display_model model;
    std::string error;
    if (!cvvdp::load_display(name != nullptr ? name : "standard_4k", config_paths, model, error)) {
        return fail(CVVDP_ERROR_ARGUMENT, "%s", error.c_str());
    }
    *display = model;
    return CVVDP_OK;
}

namespace {

// Frees a session and then (after its buffers) its share of its device
// (see release_device).
void destroy_session(cvvdp_session *s) {
    if (s == nullptr) {
        return;
    }
    const int api = s->device.api;
    delete s;
    release_device(api);
}

}  // namespace

cvvdp_session *cvvdp_session_open(const cvvdp_config *config, const cvvdp_format *test_format,
                                  const cvvdp_format *ref_format) {
    clear_error();
    if (test_format == nullptr) {
        fail(CVVDP_ERROR_ARGUMENT, "the test format is NULL");
        return nullptr;
    }
    cvvdp_config defaults;
    cvvdp_config_init(&defaults);
    const cvvdp_config &c = config != nullptr ? *config : defaults;
    if (ref_format == nullptr) {
        ref_format = test_format;
    }
    if (check_format(test_format, "test") != CVVDP_OK ||
        check_format(ref_format, "reference") != CVVDP_OK) {
        return nullptr;
    }
    // Different sizes are fine when both are scaled to the display's.
    if (c.full_screen_resize == CVVDP_RESIZE_NONE && (test_format->width != ref_format->width ||
                                          test_format->height != ref_format->height)) {
        fail(CVVDP_ERROR_ARGUMENT, "test is %dx%d but reference is %dx%d (a resize, the "
             "program's --full-screen-resize, scales both to the display's resolution)",
             test_format->width, test_format->height, ref_format->width, ref_format->height);
        return nullptr;
    }
    if (test_format->fps != ref_format->fps) {
        fail(CVVDP_ERROR_ARGUMENT, "test is %g fps but reference is %g fps (see "
             "cvvdp_get_resample_rate)", test_format->fps, ref_format->fps);
        return nullptr;
    }

    // The config.
    // The version's parameters, from its file (as pycvvdp, found through
    // config_paths).
    cvvdp::VersionParams version;
    {
        std::string error;
        if (!cvvdp::load_parameters(c.version != nullptr ? c.version : kDefaultVersion,
                                    c.config_paths, version, error)) {
            fail(CVVDP_ERROR_ARGUMENT, "%s", error.c_str());
            return nullptr;
        }
    }
    // NULL: standard_4k, from the display files (also found through
    // config_paths).
    cvvdp_display_model default_display{};
    if (c.display == nullptr) {
        std::string error;
        if (!cvvdp::load_display("standard_4k", c.config_paths, default_display, error)) {
            fail(CVVDP_ERROR_ARGUMENT, "the default display: %s", error.c_str());
            return nullptr;
        }
    }
    const cvvdp_display_model &display = c.display != nullptr ? *c.display : default_display;
    if (check_display(display) != CVVDP_OK) {
        return nullptr;
    }
    if (c.temp_padding < CVVDP_PADDING_DEFAULT || c.temp_padding > CVVDP_PADDING_SYMMETRIC ||
        c.full_screen_resize < CVVDP_RESIZE_NONE || c.full_screen_resize > CVVDP_RESIZE_AREA ||
        c.heatmap < CVVDP_HEATMAP_NONE || c.heatmap > CVVDP_HEATMAP_SUPRA_THRESHOLD) {
        fail(CVVDP_ERROR_ARGUMENT, "the config's temp_padding, full_screen_resize or heatmap "
             "is unknown");
        return nullptr;
    }
    if (c.display_preview != 0 && (c.heatmap != CVVDP_HEATMAP_NONE || c.distogram != 0)) {
        fail(CVVDP_ERROR_ARGUMENT, "a display-model preview (display_preview) can't have a heatmap "
             "or the distogram: it computes no metric");
        return nullptr;
    }
#ifndef CVVDP_HEATMAP
    if (c.heatmap != CVVDP_HEATMAP_NONE) {
        fail(CVVDP_ERROR_UNSUPPORTED, "this build has no heatmaps (configure with "
             "-DCVVDP_HEATMAP=ON)");
        return nullptr;
    }
#endif

    // The device, after everything else is checked: it's set up (and
    // counted) only for a session that can open.
    Device device;
    if (acquire_device(c.device, test_format->fps == 0.0, device) != CVVDP_OK) {
        return nullptr;
    }
    cvvdp_session *s = new (std::nothrow) cvvdp_session;
    if (s == nullptr) {
        release_device(device.api);
        fail(CVVDP_ERROR_MEMORY, "out of memory");
        return nullptr;
    }
    s->device = device;
    s->version = version;
    s->display_name = display.name != nullptr ? display.name : "custom";
    s->display = cvvdp::display_params(display);
    s->padding = c.temp_padding == CVVDP_PADDING_DEFAULT ? version.temp_padding
                 : c.temp_padding == CVVDP_PADDING_SYMMETRIC
                     ? cvvdp::TempPadding::Symmetric
                     : cvvdp::TempPadding::Replicate;
    s->heatmap = c.heatmap;
    s->distogram = c.distogram != 0;
    s->preview = c.display_preview != 0;
    s->test_format = *test_format;
    s->ref_format = *ref_format;
    s->test_colour = colour_pipeline(*test_format, device.gpu);
    s->ref_colour = colour_pipeline(*ref_format, device.gpu);
    // Resizing: the frames are compared at the display's resolution. Each
    // side is only scaled if its own size differs, as the official.
    // CVVDP_RESIZE_NEAREST.. match cvvdp::ResizeMode's numbers.
    s->width = test_format->width;
    s->height = test_format->height;
    if (c.full_screen_resize != CVVDP_RESIZE_NONE) {
        s->width = s->display.width;
        s->height = s->display.height;
        if (test_format->width != s->width || test_format->height != s->height) {
            s->test_resize = static_cast<int>(c.full_screen_resize);
        }
        if (ref_format->width != s->width || ref_format->height != s->height) {
            s->ref_resize = static_cast<int>(c.full_screen_resize);
        }
    }
    s->fps = test_format->fps;

    // A display-model preview: only the colour pipelines run, each into its
    // own buffer (on the GPU too, on a GPU), so none of the metric's inputs
    // or ring buffers are needed.
    if (s->preview) {
        s->rgb2dkl = cvvdp::rgb2dkl_buffer(s->display);
        cvvdp::dkl_to_rgb709(s->dkl2rgb);
        s->preview_test_dkl = Halide::Runtime::Buffer<void, 3>(cvvdp::kRingType, s->width, s->height, 3);
        s->preview_ref_dkl = Halide::Runtime::Buffer<void, 3>(cvvdp::kRingType, s->width, s->height, 3);
        if (device.gpu != nullptr && (s->preview_test_dkl.device_malloc(device.gpu) != 0 ||
                                      s->preview_ref_dkl.device_malloc(device.gpu) != 0)) {
            pipeline_failed("allocating the preview buffers on the GPU",
                            halide_error_code_device_malloc_failed);
            destroy_session(s);
            return nullptr;
        }
        s->info = session_info(*s);
        return s;
    }

    // Stage 5: the spatial bands, and the model's inputs from them.
    s->bands = cvvdp::band_frequencies(s->width, s->height, s->display.ppd,
                                       version.bands_below_min_freq, version.old_band_peaks);
    if (s->bands.empty()) {
        fail(CVVDP_ERROR_ARGUMENT, "%dx%d is too small to compare", s->width, s->height);
        destroy_session(s);
        return nullptr;
    }
    s->rgb2dkl = cvvdp::rgb2dkl_buffer(s->display);
    s->csf_curves = cvvdp::csf_curves(s->bands, version.sensitivity_correction);
    s->masking = cvvdp::masking_params(version);
    s->baseband_weight = Halide::Runtime::Buffer<float, 1>(4);
    for (int i = 0; i < 4; i++) {
        s->baseband_weight(i) = version.baseband_weight[i];
    }

    // A video (fps > 0): the frame pipeline for the device, the temporal
    // filters and the ring buffers. On a GPU the rings live there: the
    // pipelines write each new frame's slot and read the older slots on the
    // GPU, so the frames never travel between CPU and GPU memory.
    if (s->fps > 0.0) {
        s->fl = cvvdp::temporal_filter_length(s->fps);
        s->temporal_filters = cvvdp::temporal_filters(s->fps, version.sigma_tf, version.beta_tf);
        s->frame_pipeline = cvvdp_frame_cpu;
#ifdef CVVDP_HEATMAP
        s->frame_heatmap_pipeline = cvvdp_frame_heatmap_cpu;
#endif
#ifdef CVVDP_CUDA
        if (device.gpu == halide_cuda_device_interface()) {
            s->frame_pipeline = cvvdp_frame_cuda;
#ifdef CVVDP_HEATMAP
            s->frame_heatmap_pipeline = cvvdp_frame_heatmap_cuda;
#endif
        }
#endif
#ifdef CVVDP_METAL
        if (device.gpu == halide_metal_device_interface()) {
            s->frame_pipeline = cvvdp_frame_metal;
#ifdef CVVDP_HEATMAP
            s->frame_heatmap_pipeline = cvvdp_frame_heatmap_metal;
#endif
        }
#endif
#ifdef CVVDP_VULKAN
        if (device.gpu == halide_vulkan_device_interface()) {
            s->frame_pipeline = cvvdp_frame_vulkan;
#ifdef CVVDP_HEATMAP
            s->frame_heatmap_pipeline = cvvdp_frame_heatmap_vulkan;
#endif
        }
#endif
#ifdef CVVDP_OPENCL
        if (device.gpu == halide_opencl_device_interface()) {
            s->frame_pipeline = cvvdp_frame_opencl;
#ifdef CVVDP_HEATMAP
            s->frame_heatmap_pipeline = cvvdp_frame_heatmap_opencl;
#endif
        }
#endif
        s->rings.emplace(s->width, s->height, s->fl);
        if (device.gpu != nullptr && (s->rings->test.device_malloc(device.gpu) != 0 ||
                                      s->rings->ref.device_malloc(device.gpu) != 0)) {
            pipeline_failed("allocating the ring buffers on the GPU",
                            halide_error_code_device_malloc_failed);
            destroy_session(s);
            return nullptr;
        }
    }
    s->info = session_info(*s);
    return s;
}

const char *cvvdp_session_device(const cvvdp_session *session) {
    clear_error();
    if (session == nullptr) {
        fail(CVVDP_ERROR_ARGUMENT, "the session is NULL");
        return "";
    }
    return session->device.label.c_str();
}

const char *cvvdp_session_info(const cvvdp_session *session) {
    clear_error();
    if (session == nullptr) {
        fail(CVVDP_ERROR_ARGUMENT, "the session is NULL");
        return "";
    }
    return session->info.c_str();
}

cvvdp_status cvvdp_push_frame(cvvdp_session *session, const cvvdp_frame *test,
                              const cvvdp_frame *ref) {
    clear_error();
    if (session == nullptr) {
        return fail(CVVDP_ERROR_ARGUMENT, "the session is NULL");
    }
    return push_one(*session, test, ref);
}

cvvdp_status cvvdp_push_frames(cvvdp_session *session, const cvvdp_frame *test,
                               const cvvdp_frame *ref, size_t count) {
    clear_error();
    if (session == nullptr || (count > 0 && (test == nullptr || ref == nullptr))) {
        return fail(CVVDP_ERROR_ARGUMENT, "the session or the frames are NULL");
    }
    for (size_t i = 0; i < count; i++) {
        const cvvdp_status status = push_one(*session, &test[i], &ref[i]);
        if (status != CVVDP_OK) {
            return status;
        }
    }
    return CVVDP_OK;
}

double cvvdp_session_finish(cvvdp_session *session) {
    clear_error();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (session == nullptr) {
        fail(CVVDP_ERROR_ARGUMENT, "the session is NULL");
        return nan;
    }
    cvvdp_session &s = *session;
    if (s.finished) {
        fail(CVVDP_ERROR_STATE, "the session is already finished");
        return nan;
    }
    if (s.failed) {
        fail(CVVDP_ERROR_STATE, "an earlier call on this session failed");
        return nan;
    }
    if (s.preview) {
        // Every pair's preview was made when it was pushed; there's no JOD.
        if (s.pushed == 0) {
            fail(CVVDP_ERROR_STATE, "no frames were pushed");
            return nan;
        }
        s.finished = true;
        return 0.0;
    }
    cvvdp_status status = CVVDP_OK;
    if (!s.started) {
        if (s.kept.empty()) {
            fail(CVVDP_ERROR_STATE, "no frames were pushed");
            return nan;
        }
        // One frame: an image; more (but fewer than fl): a short video.
        status = s.kept.size() == 1 ? score_image(s) : start_video(s);
    }
    if (status != CVVDP_OK) {
        s.failed = true;
        return nan;
    }
    s.finished = true;
    s.jod = s.image ? image_jod(s.q_per_frame.front(), s.version)
                    : video_jod(s.q_per_frame, s.version);
    if (s.image) {
        s.info += "One frame: scored as an image, as the official does (on the CPU)\n";
    }
#ifdef CVVDP_PROFILE
    // Built with -DCVVDP_PROFILE=ON: prints the time spent in each pipeline
    // stage (the one place the library prints, in profiling builds only).
    halide_profiler_report(nullptr);
#endif
    return s.jod;
}

void cvvdp_session_close(cvvdp_session *session) {
    clear_error();
    destroy_session(session);
}

cvvdp_status cvvdp_session_frame_q(cvvdp_session *session, const float **q, int *frames) {
    clear_error();
    if (session == nullptr || q == nullptr || frames == nullptr) {
        return fail(CVVDP_ERROR_ARGUMENT, "the session, q or frames is NULL");
    }
    if (!session->finished) {
        return fail(CVVDP_ERROR_STATE, "the frames' Q are only there after cvvdp_session_finish");
    }
    *q = session->q_per_frame.data();
    *frames = static_cast<int>(session->q_per_frame.size());
    return CVVDP_OK;
}

double cvvdp_get_resample_rate(double test_fps, double ref_fps, double max_fps) {
    clear_error();
    if (!(test_fps > 0.0) || !(ref_fps > 0.0) || test_fps > max_fps || ref_fps > max_fps) {
        return 0.0;
    }
    if (test_fps == std::floor(test_fps) && ref_fps == std::floor(ref_fps)) {
        const long long a = static_cast<long long>(test_fps);
        const long long b = static_cast<long long>(ref_fps);
        const double common = static_cast<double>(a) * static_cast<double>(b) /
                              static_cast<double>(std::gcd(a, b));
        return std::min(common, max_fps);
    }
    return max_fps;
}

cvvdp_status cvvdp_receive_heatmap_frame(cvvdp_session *session,
                                         cvvdp_heatmap_frame *heatmap_frame) {
    clear_error();
    if (session == nullptr || heatmap_frame == nullptr) {
        return fail(CVVDP_ERROR_ARGUMENT, "the session or heatmap_frame is NULL");
    }
    cvvdp_session &s = *session;
    if (s.heatmap == CVVDP_HEATMAP_NONE) {
        return fail(CVVDP_ERROR_STATE, "the session's config has no heatmap");
    }
    s.given = Halide::Runtime::Buffer<uint8_t, 3>();  // the last one handed out is freed
    if (s.heatmaps.empty()) {
        return s.finished ? CVVDP_END : CVVDP_AGAIN;
    }
    s.given = std::move(s.heatmaps.front());
    s.heatmaps.pop_front();
    heatmap_frame->frame = s.heatmaps_received++;
    heatmap_frame->width = s.given.width();
    heatmap_frame->height = s.given.height();
    heatmap_frame->rgb = s.given.data();
    heatmap_frame->stride = static_cast<ptrdiff_t>(s.given.dim(1).stride());  // bytes: uint8
    return CVVDP_OK;
}

cvvdp_status cvvdp_receive_preview_frame(cvvdp_session *session,
                                         cvvdp_preview_frame *preview_frame) {
    clear_error();
    if (session == nullptr || preview_frame == nullptr) {
        return fail(CVVDP_ERROR_ARGUMENT, "the session or preview_frame is NULL");
    }
    cvvdp_session &s = *session;
    if (!s.preview) {
        return fail(CVVDP_ERROR_STATE, "the session's config isn't a display-model preview "
                    "(display_preview)");
    }
    s.given_preview = PreviewPair();  // the last one handed out is freed
    if (s.previews.empty()) {
        return s.finished ? CVVDP_END : CVVDP_AGAIN;
    }
    s.given_preview = std::move(s.previews.front());
    s.previews.pop_front();
    preview_frame->frame = s.previews_received++;
    preview_frame->width = s.given_preview.test.width();
    preview_frame->height = s.given_preview.test.height();
    preview_frame->test = s.given_preview.test.data();
    preview_frame->ref = s.given_preview.ref.data();
    preview_frame->stride =
        static_cast<ptrdiff_t>(s.given_preview.test.dim(1).stride()) * static_cast<ptrdiff_t>(sizeof(float));
    return CVVDP_OK;
}

cvvdp_status cvvdp_session_distogram(cvvdp_session *session, cvvdp_distogram *distogram) {
    clear_error();
    if (session == nullptr || distogram == nullptr) {
        return fail(CVVDP_ERROR_ARGUMENT, "the session or distogram is NULL");
    }
    const cvvdp_session &s = *session;
    if (!s.distogram) {
        return fail(CVVDP_ERROR_STATE, "the session's config didn't ask for the distogram");
    }
    if (!s.finished) {
        return fail(CVVDP_ERROR_STATE, "the distogram is only there after cvvdp_session_finish");
    }
    distogram->frames = static_cast<int>(s.q_per_frame.size());
    distogram->channels = s.channels;
    distogram->bands = static_cast<int>(s.bands.size());
    distogram->band_frequencies = s.bands.data();
    distogram->q = s.band_q.data();
    for (int i = 0; i < 4; i++) {
        distogram->baseband_weight[i] = s.version.baseband_weight[i];
    }
    distogram->ch_chrom_w = s.version.ch_chrom_w;
    distogram->ch_trans_w = s.version.ch_trans_w;
    distogram->jod_a = s.version.jod_a;
    distogram->jod_exp = s.version.jod_exp;
    return CVVDP_OK;
}
