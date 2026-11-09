#ifndef MV_MVM_H
#define MV_MVM_H
#include "grid.h"
#include "kernel.h"

typedef struct {
    double *A, *X, *partial, *Y;
    double *XT;  /* Entrambi i Transposed Dot: buffer k x n_local. */
    int x_count, y_count;
    double memory_bytes;
} Workspace;

void workspace_create(Workspace *w, const Grid *g, int k);
/* Chiamare dopo matgen_local e prima della prima mvm_apply.
   Prepara XT solo sulla riga 0; le altre righe lo ricevono via MPI_Bcast. */
void workspace_prepare_transposed(const Grid *g, Workspace *w, int k, Kernel kernel);
void workspace_destroy(Workspace *w);
/* phases puo' essere NULL; altrimenti riceve i tempi Bcast, kernel e Reduce. */
void mvm_apply(const Grid *g, Workspace *w, int k, Kernel kernel, double *phases);
#endif
