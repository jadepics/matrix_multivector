#include "mvm.h"
#include "common.h"

#include <stdlib.h>

void workspace_create(Workspace *w, const Grid *g, int k)
{
    size_t a_count = mv_product(g->m_local, g->n_local, g->grid);
    size_t x_count = mv_product(g->n_local, (size_t)k, g->grid);
    size_t y_count = mv_product(g->m_local, (size_t)k, g->grid);
    w->x_count = mv_mpi_count(x_count, g->grid);
    w->y_count = mv_mpi_count(y_count, g->grid);
    w->A = mv_alloc(a_count, sizeof(double), g->grid);
    w->X = mv_alloc(x_count, sizeof(double), g->grid);
    w->XT = NULL;
    w->partial = mv_alloc(y_count, sizeof(double), g->grid);
    w->Y = g->pj == 0 ? mv_alloc(y_count, sizeof(double), g->grid) : NULL;
    w->memory_bytes = sizeof(double) * ((double)a_count + (double)x_count +
                        (double)y_count * (g->pj == 0 ? 2.0 : 1.0));
    /* First touch di Y fuori dal timing. Nel kernel Y viene comunque azzerata. */
    #pragma omp parallel for schedule(static)
    for (size_t z = 0; z < y_count; ++z) {
        w->partial[z] = 0.0;
        if (w->Y != NULL) w->Y[z] = 0.0;
    }
}

/* Allocazione e trasposizione fuori dai tempi delle invocazioni ripetute.
   Ogni processo conserva un buffer XT per ricevere il Bcast trasposto. */
void workspace_prepare_transposed(const Grid *g, Workspace *w, int k, Kernel kernel)
{
    if (kernel != KERNEL_TRANSPOSED_DOT_SIMD &&
        kernel != KERNEL_TRANSPOSED_DOT_SIMD_MULTIACC) return;
    if (w->XT != NULL)
        mv_fail(g->grid, "XT gia' preparato: preparazione duplicata.");
    size_t count = mv_product(g->n_local, (size_t)k, g->grid);
    w->XT = mv_alloc(count, sizeof(double), g->grid);
    w->memory_bytes += sizeof(double) * (double)count;
    if (g->pi == 0)
        kernel_transpose_x(g->n_local, k, w->X, w->XT);
}

void mvm_apply(const Grid *g, Workspace *w, int k, Kernel kernel, double *phases)
{
    double begin = phases != NULL ? MPI_Wtime() : 0.0;
    /* Entrambe le varianti transposed_dot usano XT distribuito via MPI.
       La trasposizione e' fuori dal benchmark, come nella baseline TD. */
    double *input = w->X;
    if (kernel == KERNEL_TRANSPOSED_DOT_SIMD ||
        kernel == KERNEL_TRANSPOSED_DOT_SIMD_MULTIACC) {
        if (w->XT == NULL) mv_fail(g->grid, "XT non preparato prima di mvm_apply.");
        input = w->XT;
    }
    MV_MPI(g->col, MPI_Bcast(input, w->x_count, MPI_DOUBLE, g->col_root, g->col));
    double after_bcast = phases != NULL ? MPI_Wtime() : 0.0;
    kernel_compute(kernel, g->m_local, g->n_local, k, w->A, input, w->partial);
    double after_compute = phases != NULL ? MPI_Wtime() : 0.0;
    /* I contributi vengono sommati sulla riga; Y finale e' sulla colonna 0. */
    MV_MPI(g->row, MPI_Reduce(w->partial, w->Y, w->y_count, MPI_DOUBLE,
                              MPI_SUM, g->row_root, g->row));
    if (phases != NULL) {
        phases[0] = after_bcast - begin;
        phases[1] = after_compute - after_bcast;
        phases[2] = MPI_Wtime() - after_compute;
    }
}

void workspace_destroy(Workspace *w)
{
    free(w->A); free(w->X); free(w->XT); free(w->partial); free(w->Y);
}
