// A memory pool under Halide's CUDA runtime (see cuda_memory_pool.cpp).

#pragma once

namespace cvvdp {

// Puts the pool in place. Call once, before anything uses CUDA (Halide looks
// the driver's functions up the first time a pipeline or a device query uses
// CUDA, and keeps them).
void install_cuda_memory_pool();

// Really frees (gives back to the driver) every block in the pool that isn't
// in use. Blocks in use are untouched. Does nothing if CUDA hasn't been used.
void release_cuda_pool();

}  // namespace cvvdp
