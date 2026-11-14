#ifndef MV_MVM_H
#define MV_MVM_H
#include "grid.h"
#include "kernel.h"

typedef struct {
    double *A, *X, *partial, *Y;
    double *XT;  /* Entrambi i Transposed Dot: buffer k x n_local. */
    struct CudaBaseline *cuda; /* Device memory persistente (solo modalita' CUDA). */
    double cuda_h2d_s, cuda_kernel_s, cuda_d2h_s; /* Ultima invocazione. */
    int x_count, y_count;
    double memory_bytes;
} Workspace;

void workspace_create(Workspace *w, const Grid *g, int k);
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
