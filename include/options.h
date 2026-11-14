#ifndef MV_OPTIONS_H
#define MV_OPTIONS_H
#include "kernel.h"
#include "matgen.h"
#include <stdint.h>

typedef struct {
    size_t M, N;
    int k, P, Q, threads, reps, warmup;
    int cuda_threads, cuda_device; /* baseline/row: da CLI; tiled: tile_m*tile_k */
    int cuda_tile_m, cuda_tile_n, cuda_tile_k; /* Shared tiled: BM, BN, BK */
    int check, breakdown, print_grid;
    double atol, rtol, check_max_flops;
    uint64_t seed;
    Kernel kernel;
    Generator generator;
    char csv[1024], samples[1024], label[128];
} Options;

/* 0 = opzioni valide, 1 = help, -1 = errore. */
int options_parse(int argc, char **argv, Options *o, char *error, size_t capacity);
void options_help(const char *program);
#endif
