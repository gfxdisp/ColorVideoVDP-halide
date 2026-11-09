// Schedule building blocks shared by the two generator files
// (cvvdp_colour_generator.cpp and cvvdp_metric_generator.cpp).

#pragma once

#include "Halide.h"

namespace cvvdp::schedule {

// ---- CPU -----------------------------------------------------------------------------

// How many rows each parallel task computes. One row per task (plain
// parallel(y)) spends a lot of time handing out tasks and waiting for them;
// a strip of rows per task amortises that.
constexpr int kRowsPerTask = 8;

// How every split handles a last vector or strip that's only partly needed
// (a width that isn't a multiple of the vector size, a height that isn't a
// multiple of kRowsPerTask): compute only the points that are needed.
// Halide's default for internal Funcs rounds the computed region up instead,
// which grows what each Func asks of the Funcs it reads, and at level 0 that
// reaches the input buffers past their edge.
constexpr Halide::TailStrategy kTail = Halide::TailStrategy::GuardWithIf;

// The basic CPU schedule for a stored Func whose first two arguments are x
// and y: computed once over everything that's read of it (compute_root), x
// in vectors of `vector_size` floats (one SIMD instruction per operation:
// the target's natural vector size, e.g. 8 with AVX2), rows in parallel in
// strips of kRowsPerTask.
inline void store_vectorized(Halide::Func f, int vector_size) {
    Halide::Var x = f.args()[0], y = f.args()[1];
    f.compute_root().vectorize(x, vector_size, kTail).parallel(y, kRowsPerTask, kTail);
}

// ---- GPU (CUDA, Vulkan) -----------------------------------------------------------------
//
// On a GPU every stored (compute_root) Func, or each stage of one, becomes
// its own kernel. gpu_tile splits the image into tiles of kGpuTile x
// kGpuTile pixels: each tile is a block, each pixel in it a thread. A simple
// first schedule, the same structure as the CPU one; tuning comes later.

constexpr int kGpuTile = 16;
// Threads per block for 1D work (one thread per row, e.g. the row sums).
constexpr int kGpuThreads1d = 64;
// How many partial sums each row of a reduction is split into on the GPU,
// one per thread (as the CPU's vector lanes, but wider).
constexpr int kGpuLanes = 32;

// A stored Func with arguments (x, y[, c]) as one GPU kernel: a thread per
// pixel in 16x16 tiles, looping over the channels inside the thread.
inline void gpu_store(Halide::Func f) {
    Halide::Var x = f.args()[0], y = f.args()[1];
    Halide::Var xi(f.name() + "_xi"), yi(f.name() + "_yi");
    f.compute_root();
    if (f.dimensions() >= 3) {
        f.reorder(f.args()[2], x, y);
    }
    f.gpu_tile(x, y, xi, yi, kGpuTile, kGpuTile, kTail);
}

}  // namespace cvvdp::schedule
