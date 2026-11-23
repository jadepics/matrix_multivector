#ifndef MV_CUDA_BLOCK_PER_ROW_H
#define MV_CUDA_BLOCK_PER_ROW_H

#include "cuda_baseline.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Riutilizza lo stesso contesto persistente della baseline (A, X, Y e stream).
   Il tipo distinto indica quale kernel viene eseguito, senza duplicare buffer. */
typedef CudaBaseline CudaBlockPerRow;

/* Un blocco CUDA elabora una riga; threads = 32 * warp_per_blocco.
   La stessa implementazione gestisce ogni k positivo, incluse le code. */
CudaBlockPerRow *cuda_block_per_row_create(size_t m, size_t n, int k,
                                          const double *A, int device, int threads,
                                          char *error, size_t capacity);
CudaBlockPerRow *cuda_block_per_row_create_fp32(size_t m, size_t n, int k,
                                                const float *A, int device, int threads,
                                                char *error, size_t capacity);
int cuda_block_per_row_run(CudaBlockPerRow *ctx, const double *X, double *Y,
                           double *h2d_s, double *kernel_s, double *d2h_s,
                           char *error, size_t capacity);
int cuda_block_per_row_run_fp32(CudaBlockPerRow *ctx, const float *X, float *Y,
                                double *h2d_s, double *kernel_s, double *d2h_s,
                                char *error, size_t capacity);
void cuda_block_per_row_destroy(CudaBlockPerRow *ctx);

#ifdef __cplusplus
}
#endif
#endif
