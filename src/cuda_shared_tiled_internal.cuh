#ifndef MV_CUDA_SHARED_TILED_INTERNAL_CUH
#define MV_CUDA_SHARED_TILED_INTERNAL_CUH

#include <cuda_runtime.h>
#include <cstddef>

/* Un solo algoritmo parametrico FP64/FP32 con geometrie note al compilatore.
   Nessuna variante dipende dal valore di k. */
bool cuda_shared_tiled_shape_supported(int tile_m, int tile_n, int tile_k);
cudaError_t cuda_shared_tiled_launch(size_t m, size_t n, int k,
                                     const double *dA, const double *dX, double *dY,
                                     int tile_m, int tile_n, int tile_k,
                                     cudaStream_t stream);
cudaError_t cuda_shared_tiled_launch_fp32(size_t m, size_t n, int k,
                                          const float *dA, const float *dX, float *dY,
                                          int tile_m, int tile_n, int tile_k,
                                          cudaStream_t stream);
#endif
