// A memory pool under Halide's CUDA runtime (see cuda_memory_pool.cpp).

#pragma once

namespace cvvdp {

// Puts the pool in place. Call once, before anything uses CUDA (Halide looks
// the driver's functions up the first time a pipeline or a device query uses
// CUDA, and keeps them).
void install_cuda_memory_pool();

}  // namespace cvvdp
