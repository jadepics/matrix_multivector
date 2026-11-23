#ifndef MV_CUDA_BASELINE_H
#define MV_CUDA_BASELINE_H

#include <stddef.h>

/* Interfaccia C: il solo file .cu contiene il runtime CUDA e il kernel. */
#ifdef __cplusplus
extern "C" {
#endif

typedef struct CudaBaseline CudaBaseline;

/* A viene copiata sul device una volta, fuori dal benchmark. */
CudaBaseline *cuda_baseline_create(size_t m, size_t n, int k, const double *A,
                                  int device, int threads, char *error, size_t capacity);
/* CUDA tradizionale FP32: input, accumulo e output float. */
CudaBaseline *cuda_baseline_create_fp32(size_t m, size_t n, int k, const float *A,
                                       int device, int threads, char *error, size_t capacity);
/* Per ogni iterazione: X H2D, kernel, Y D2H. Tempi CUDA Events in secondi. */
int cuda_baseline_run(CudaBaseline *ctx, const double *X, double *Y,
                      double *h2d_s, double *kernel_s, double *d2h_s,
                      char *error, size_t capacity);
int cuda_baseline_run_fp32(CudaBaseline *ctx, const float *X, float *Y,
                           double *h2d_s, double *kernel_s, double *d2h_s,
                           char *error, size_t capacity);
void cuda_baseline_destroy(CudaBaseline *ctx);

#ifdef __cplusplus
}
#endif
#endif
