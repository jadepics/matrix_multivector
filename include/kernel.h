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
    KERNEL_CUDA_BASELINE,
    KERNEL_CUDA_BLOCK_PER_ROW,
    KERNEL_CUDA_SHARED_TILED
} Kernel;

/* Register blocking: usa AVX-512 quando disponibile, altrimenti un percorso portabile. */
void kernel_register_tiled(size_t m, size_t n, int k,
                           const double *A, const double *X, double *Y);

const char *kernel_name(Kernel kernel);

const char *kernel_implementation(Kernel kernel, int k);

/* Prepara XT[c*n+j] = X[j*k+c] (X originale in row-major). */
void kernel_transpose_x(size_t n, int k, const double *X, double *XT);

/* Per entrambi i kernel Transposed Dot il puntatore X indica XT (k x n).
   Negli altri kernel X e' il multivettore originale (n x k). */
void kernel_compute(Kernel kernel, size_t m, size_t n, int k,
                    const double *A, const double *X, double *Y);

void serial_compute(size_t m, size_t n, int k,
                    const double *A, const double *X, double *Y);

#endif