// A memory pool under Halide's CUDA runtime (see cuda_memory_pool.cpp).

#pragma once

#include <string>

namespace cvvdp {

// Puts the pool in place. Call once, before anything uses CUDA (Halide looks
// the driver's functions up the first time a pipeline or a device query uses
// CUDA, and keeps them).
void install_cuda_memory_pool();

// Really frees (gives back to the driver) every block in the pool that isn't
// in use. Blocks in use are untouched. Does nothing if CUDA hasn't been used.
void release_cuda_pool();

// CUDA GPU number `index`'s name and compute capability (e.g. 61 for 6.1),
// asked from the driver library Halide's runtime loaded. Only once Halide has
// used CUDA (e.g. after a device allocation): returns false if it hasn't, or
// the driver can't tell.
bool cuda_gpu_info(int index, std::string &name, int &capability);

}  // namespace cvvdp
