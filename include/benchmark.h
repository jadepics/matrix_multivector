#ifndef MV_BENCHMARK_H
#define MV_BENCHMARK_H
#include "options.h"
#include "validate.h"
#include <stdio.h>

typedef struct {
    double total, bcast, compute, reduce;
    double cuda_h2d, cuda_kernel, cuda_d2h; /* GPU Events, solo backend CUDA. */
    double cuda_pad_x; /* Tensor Core WMMA, include transpose/padding FP16. */
} Sample;
typedef struct {
    double mean, median, minimum, maximum, stddev, p95;
    double bcast_mean, compute_mean, reduce_mean;
    double cuda_h2d_mean, cuda_kernel_mean, cuda_d2h_mean;
    double cuda_pad_x_mean;
} Statistics;

void benchmark_run(const Grid *g, Workspace *w, const Options *o, Sample *samples);
Statistics benchmark_statistics(const Sample *samples, int count, MPI_Comm comm);
FILE *benchmark_open_csv(const char *path, int raw, const Options *o, MPI_Comm comm);
void benchmark_write_summary(FILE *file, const Options *o, const Statistics *s,
    Validation validation, double preprocess, double checksum, double memory_total,
    double memory_max, double tc_prepare_h2d_a, double tc_prepare_pad_a);
void benchmark_write_samples(FILE *file, const Options *o, const Sample *samples);
#endif
