#ifndef MV_CUDA_SHARED_TILED_H
#define MV_CUDA_SHARED_TILED_H

#include "cuda_baseline.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Stesso contesto GPU persistente di cuda_baseline: A residente sul device,
   X H2D e Y D2H per invocazione, eventi CUDA per i tre tempi. */
typedef CudaBaseline CudaSharedTiled;

/* Geometria indipendente da k (numero di colonne del multivettore).
   I tile disponibili sono elencati in docs/CUDA_SHARED_TILED.md. */
CudaSharedTiled *cuda_shared_tiled_create(size_t m, size_t n, int k,
                                         const double *A, int device,
                                         int tile_m, int tile_n, int tile_k,
                                         char *error, size_t capacity);
CudaSharedTiled *cuda_shared_tiled_create_fp32(size_t m, size_t n, int k,
                                              const float *A, int device,
                                              int tile_m, int tile_n, int tile_k,
                                              char *error, size_t capacity);
int cuda_shared_tiled_run(CudaSharedTiled *ctx, const double *X, double *Y,
                          double *h2d_s, double *kernel_s, double *d2h_s,
                          char *error, size_t capacity);
int cuda_shared_tiled_run_fp32(CudaSharedTiled *ctx, const float *X, float *Y,
                               double *h2d_s, double *kernel_s, double *d2h_s,
                               char *error, size_t capacity);
void cuda_shared_tiled_destroy(CudaSharedTiled *ctx);

#ifdef __cplusplus
}
#endif
#endif
