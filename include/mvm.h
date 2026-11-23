#ifndef MV_MVM_H
#define MV_MVM_H
#include "grid.h"
#include "kernel.h"
#include <stdint.h>

typedef struct {
    double *A, *X, *partial, *Y;
    uint16_t *A16, *X16; /* Tensor Core: host IEEE binary16 nativo. */
    float *partial32, *Y32; /* Tensor Core e CUDA FP32: output e Reduce MPI_FLOAT. */
    float *A32, *X32; /* CUDA FP32 tradizionale: input FP32, accumulo FP32. */
    int cuda_fp32; /* Selezionato esclusivamente per i tre CUDA classici. */
    struct CudaTensorCore *tensor_core;
    double *XT;  /* Tutti i Transposed Dot: buffer k x n_local. */
    struct CudaBaseline *cuda; /* Device memory persistente (solo modalita' CUDA). */
    double cuda_h2d_s, cuda_kernel_s, cuda_d2h_s; /* Ultima invocazione. */
    double cuda_pad_x_s; /* Tensor Core: layout/padding X separati da MMA. */
    double tc_prepare_h2d_a_s, tc_prepare_pad_a_s;
    int x_count, y_count;
    double memory_bytes;
} Workspace;

void workspace_create(Workspace *w, const Grid *g, int k);
/* Percorso alternativo: senza allocare buffer double per il calcolo. */
void workspace_create_tensor_core(Workspace *w, const Grid *g, int k);
void workspace_create_cuda_fp32(Workspace *w, const Grid *g, int k);
/* Chiamare dopo matgen_local e prima della prima mvm_apply.
   Prepara XT solo sulla riga 0; le altre righe lo ricevono via MPI_Bcast. */
void workspace_prepare_transposed(const Grid *g, Workspace *w, int k, Kernel kernel);
/* A va caricata una sola volta dopo matgen_local, prima di check e benchmark. */
void workspace_prepare_cuda(const Grid *g, Workspace *w, int k, Kernel kernel,
                            int cuda_device, int cuda_threads,
                            int tile_m, int tile_n, int tile_k);
void workspace_destroy(Workspace *w);
/* phases puo' essere NULL; altrimenti riceve i tempi Bcast, kernel e Reduce. */
void mvm_apply(const Grid *g, Workspace *w, int k, Kernel kernel, double *phases);
#endif
