#ifndef MV_KERNEL_H
#define MV_KERNEL_H

#include <stddef.h>

typedef enum {
    KERNEL_BASELINE,
    KERNEL_SIMD,
    KERNEL_SPECIALIZED,
    KERNEL_MULTIROW2,
    KERNEL_MULTIROW4,
    KERNEL_MULTIROW4_SIMD,
    KERNEL_MULTIROW4_SIMD_BLOCKED,
    KERNEL_TRANSPOSED_DOT_SIMD,
    KERNEL_TRANSPOSED_DOT_SIMD_MULTIACC,
    KERNEL_REGISTER_TILED,
    KERNEL_MULTIROW4_SIMD_BLOCKED_ACC,
    KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW2,
    KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW4,
    KERNEL_REGISTER_TILED_CACHE,
    KERNEL_REGISTER_TILED_CACHE_HIERARCHY,
    KERNEL_CUDA_BASELINE,
    KERNEL_CUDA_BLOCK_PER_ROW,
    KERNEL_CUDA_SHARED_TILED,
    KERNEL_CUDA_TENSOR_CORE
} Kernel;

/* Register blocking: usa AVX-512 quando disponibile, altrimenti un percorso portabile. */
void kernel_register_tiled(size_t m, size_t n, int k,
                           const double *A, const double *X, double *Y);

/* Varianti sperimentali: i kernel precedenti rimangono invariati. */
void kernel_register_tiled_cache(size_t m, size_t n, int k,
                                 const double *A, const double *X, double *Y);
void kernel_register_tiled_cache_hierarchy(size_t m, size_t n, int k,
                                           const double *A, const double *X, double *Y);
/* Questi due kernel richiedono XT trasposto, come transposed_dot_simd_multiacc. */
void kernel_transposed_multirow2(size_t m, size_t n, int k,
                                 const double *A, const double *XT, double *Y);
void kernel_transposed_multirow4(size_t m, size_t n, int k,
                                 const double *A, const double *XT, double *Y);

const char *kernel_name(Kernel kernel);

const char *kernel_implementation(Kernel kernel, int k);

/* Prepara XT[c*n+j] = X[j*k+c] (X originale in row-major). */
void kernel_transpose_x(size_t n, int k, const double *X, double *XT);

/* Per tutti i kernel Transposed Dot (inclusi multirow2/multirow4)
   il puntatore X indica XT (k x n).
   Negli altri kernel X e' il multivettore originale (n x k). */
void kernel_compute(Kernel kernel, size_t m, size_t n, int k,
                    const double *A, const double *X, double *Y);

void serial_compute(size_t m, size_t n, int k,
                    const double *A, const double *X, double *Y);

#endif