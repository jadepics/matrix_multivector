#ifndef MV_CUDA_BLOCK_PER_ROW_INTERNAL_CUH
#define MV_CUDA_BLOCK_PER_ROW_INTERNAL_CUH

#include <cuda_runtime.h>
#include <cstddef>

/* Entrypoint C++ interno. Il contesto e gli eventi CUDA sono gestiti dal
   runtime condiviso con cuda_baseline, non replicati qui. */
cudaError_t cuda_block_per_row_launch(size_t m, size_t n, int k,
                                     const double *dA, const double *dX, double *dY,
                                     int threads, cudaStream_t stream);
cudaError_t cuda_block_per_row_launch_fp32(size_t m, size_t n, int k,
                                          const float *dA, const float *dX, float *dY,
                                          int threads, cudaStream_t stream);
#endif
