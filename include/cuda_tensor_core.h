#ifndef MV_CUDA_TENSOR_CORE_H
#define MV_CUDA_TENSOR_CORE_H

#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct CudaTensorCore CudaTensorCore;
/* WMMA Turing: 32x8x16, input host binary16 nativo, output host float. */
CudaTensorCore *cuda_tensor_core_create(size_t m, size_t n, int k,
                                        const uint16_t *A, int device, int tile_m, int tile_k,
                                        double *h2d_a_s, double *pad_a_s,
                                        char *error, size_t capacity);
int cuda_tensor_core_run(CudaTensorCore *ctx, const uint16_t *X, float *Y,
                          double *h2d_s, double *pad_x_s,
                          double *kernel_s, double *d2h_s,
                          char *error, size_t capacity);
void cuda_tensor_core_destroy(CudaTensorCore *ctx);
#ifdef __cplusplus
}
#endif
#endif
