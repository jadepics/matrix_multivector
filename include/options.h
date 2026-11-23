#ifndef MV_OPTIONS_H
#define MV_OPTIONS_H
#include "kernel.h"
#include "matgen.h"
#include <stdint.h>

typedef enum { MV_CUDA_FP64 = 0, MV_CUDA_FP32 = 1 } MvCudaPrecision;
typedef enum { MV_INPUT_LEGACY = 0, MV_INPUT_FP16_EXACT = 1 } MvInputMode;

typedef struct {
    size_t M, N;
    int k, P, Q, threads, reps, warmup;
    int cuda_threads, cuda_device; /* baseline/row: da CLI; tiled: tile_m*tile_k */
    int cuda_tile_m, cuda_tile_n, cuda_tile_k; /* Shared tiled: BM, BN, BK */
    MvCudaPrecision cuda_precision; /* Solo tre kernel CUDA classici; default FP64. */
    MvInputMode cuda_inputs; /* Dataset condiviso con WMMA su richiesta. */
    int check, breakdown, print_grid;
    double atol, rtol, check_max_flops;
    double tc_max_norm_error; /* Errore massimo normalizzato Tensor Core. */
    uint64_t seed;
    Kernel kernel;
    Generator generator;
    char csv[1024], samples[1024], label[128];
} Options;

/* 0 = opzioni valide, 1 = help, -1 = errore. */
int options_parse(int argc, char **argv, Options *o, char *error, size_t capacity);
void options_help(const char *program);
#endif
