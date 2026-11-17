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

// A separable filter's result and its first (vertical) pass on the CPU. The
// result is stored as store_vectorized. The first pass isn't stored over the
// whole level: each strip of kRowsPerTask rows of the result computes just
// the part of the first pass that strip reads, uses it, and throws it away.
// That part is small enough to stay in the CPU cache, and there's no
// full-size buffer to allocate and free for it.
inline void store_vectorized_with_first_pass(Halide::Func result, Halide::Func first_pass,
                                             int vector_size) {
    store_vectorized(result, vector_size);
    // After store_vectorized's parallel(y, ...), y numbers the strips.
    Halide::Var strip = result.args()[1];
    first_pass.compute_at(result, strip).vectorize(first_pass.args()[0], vector_size, kTail);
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

// A separable filter's result and its first (vertical) pass on the GPU, as
// one kernel. The result is a kernel as gpu_store makes it. The first pass
// isn't a kernel of its own with a full-size buffer: each block first
// computes the part of it that its tile reads (the tile's 16 rows, and the
// columns the horizontal taps reach, a few more than 16) into the block's
// shared memory (fast on-chip memory each block has), then computes its tile
// of the result from there.
// The block's 16 x 16 threads compute the first pass too: a thread per
// (column, row), in steps of 16 columns, every channel inside the thread.
// (The first pass's 16 rows are the tile's: every result here reads its first
// pass on its own row.)
inline void gpu_store_with_first_pass(Halide::Func result, Halide::Func first_pass) {
    gpu_store(result);
    // After gpu_store's gpu_tile, the result's x numbers the blocks along x.
    Halide::Var block_x = result.args()[0];
    Halide::Var x = first_pass.args()[0], y = first_pass.args()[1], c = first_pass.args()[2];
    Halide::Var xo(first_pass.name() + "_xo"), xi(first_pass.name() + "_xi");
    first_pass.compute_at(result, block_x)
        .store_in(Halide::MemoryType::GPUShared)
        .split(x, xo, xi, kGpuTile, kTail)
        .reorder(c, xi, y, xo)
        .gpu_threads(xi, y);
}

}  // namespace cvvdp::schedule
