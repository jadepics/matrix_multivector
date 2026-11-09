#include "kernel.h"

/* Riferimento indipendente e minimale: una somma scalare per ogni Y[i,c].
   Non usa OpenMP e non richiama il kernel ottimizzato. */
void serial_compute(size_t m, size_t n, int k,
                    const double *A, const double *X, double *Y)
{
    for (size_t i = 0; i < m; ++i)
        for (int c = 0; c < k; ++c) {
            double sum = 0.0;
            for (size_t j = 0; j < n; ++j)
                sum += A[i * n + j] * X[j * (size_t)k + (size_t)c];
            Y[i * (size_t)k + (size_t)c] = sum;
        }
}
