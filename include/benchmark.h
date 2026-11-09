#ifndef MV_BENCHMARK_H
#define MV_BENCHMARK_H
#include "options.h"
#include "validate.h"
#include <stdio.h>

typedef struct { double total, bcast, compute, reduce; } Sample;
typedef struct {
    double mean, median, minimum, maximum, stddev, p95;
    double bcast_mean, compute_mean, reduce_mean;
} Statistics;

void benchmark_run(const Grid *g, Workspace *w, const Options *o, Sample *samples);
Statistics benchmark_statistics(const Sample *samples, int count, MPI_Comm comm);
FILE *benchmark_open_csv(const char *path, int raw, MPI_Comm comm);
void benchmark_write_summary(FILE *file, const Options *o, const Statistics *s,
    Validation validation, double preprocess, double checksum, double memory_total,
    double memory_max);
void benchmark_write_samples(FILE *file, const Options *o, const Sample *samples);
#endif
