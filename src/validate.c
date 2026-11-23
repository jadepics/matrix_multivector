#include "validate.h"
#include "common.h"
#include "partition.h"
#include "tensor_core_data.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

Validation validate_result(const Grid *g, const Workspace *w, const Options *o)
{
    const int tc=o->kernel == KERNEL_CUDA_TENSOR_CORE;
    const int fp32=w->cuda_fp32;
    Validation result = {.performed=1, .passed=0, .max_normalized_error=NAN};
    double *gathered = NULL;
    /* Solo i processi della colonna 0 possiedono il risultato completo per riga. */
    if (g->pj == 0) {
        int *counts = NULL, *displacements = NULL;
        if (g->rank == g->root) {
            size_t total = mv_product(g->M, (size_t)o->k, g->grid);
            mv_mpi_count(total, g->grid); /* Gatherv classico usa displacements int. */
            gathered = mv_alloc(total, sizeof(double), g->grid);
            counts = mv_alloc((size_t)g->P, sizeof(int), g->grid);
            displacements = mv_alloc((size_t)g->P, sizeof(int), g->grid);
            for (int rank = 0; rank < g->P; ++rank) {
                int coordinate;
                MV_MPI(g->col, MPI_Cart_coords(g->col, rank, 1, &coordinate));
                counts[rank] = mv_mpi_count(mv_product(partition_size(g->M,g->P,coordinate),
                                                       (size_t)o->k,g->grid),g->grid);
                displacements[rank] = mv_mpi_count(mv_product(
                    partition_offset(g->M,g->P,coordinate),(size_t)o->k,g->grid),g->grid);
            }
        }
        /* Questo Gatherv e' esclusivamente un controllo, MAI parte del benchmark. */
        if (tc || fp32) {
            float *gathered32=NULL;
            if (g->rank==g->root)
                gathered32=mv_alloc(mv_product(g->M,(size_t)o->k,g->grid),
                                    sizeof(float),g->grid);
            MV_MPI(g->col,MPI_Gatherv(w->Y32,w->y_count,MPI_FLOAT,
                       gathered32,counts,displacements,MPI_FLOAT,g->col_root,g->col));
            if (g->rank==g->root) {
                size_t count=mv_product(g->M,(size_t)o->k,g->grid);
                for (size_t z=0;z<count;z++) gathered[z]=(double)gathered32[z];
                free(gathered32);
            }
        } else {
            MV_MPI(g->col, MPI_Gatherv(w->Y, w->y_count, MPI_DOUBLE,
                        gathered, counts, displacements, MPI_DOUBLE, g->col_root, g->col));
        }
        free(counts); free(displacements);
    }

    if (g->rank == g->root) {
        /* Solo per piccoli test, ricostruiamo A e X e usiamo il seriale semplice. */
        size_t a_count=mv_product(o->M,o->N,g->grid);
        size_t x_count=mv_product(o->N,(size_t)o->k,g->grid);
        size_t y_count=mv_product(o->M,(size_t)o->k,g->grid);
        double *A=mv_alloc(a_count,sizeof(double),g->grid);
        double *X=mv_alloc(x_count,sizeof(double),g->grid);
        double *reference=mv_alloc(y_count,sizeof(double),g->grid);
        for (size_t i=0; i<o->M; ++i)
            for (size_t j=0; j<o->N; ++j)
                A[i*o->N+j]=(tc || o->cuda_inputs==MV_INPUT_FP16_EXACT) ?
                      tc_half_to_double(tc_generate_a(o->generator,o->seed,i,j)) :
                      fp32 ? (double)(float)matgen_a(o->generator,o->seed,i,j) :
                             matgen_a(o->generator,o->seed,i,j);
        for (size_t j=0; j<o->N; ++j)
            for (int c=0; c<o->k; ++c)
                X[j*(size_t)o->k+(size_t)c]=(tc || o->cuda_inputs==MV_INPUT_FP16_EXACT) ?
                     tc_half_to_double(tc_generate_x(o->generator,o->seed,j,c)) :
                     fp32 ? (double)(float)matgen_x(o->generator,o->seed,j,c) :
                            matgen_x(o->generator,o->seed,j,c);
        serial_compute(o->M,o->N,o->k,A,X,reference);

        double difference_norm=0.0, reference_norm=0.0, max_error=0.0, max_normalized=0.0;
        int finite=1;
        for (size_t z=0; z<y_count; ++z) {
            if (!isfinite(gathered[z]) || !isfinite(reference[z])) {
                finite=0;
                continue;
            }
            double difference=fabs(gathered[z]-reference[z]);
            difference_norm=hypot(difference_norm,difference);
            reference_norm=hypot(reference_norm,reference[z]);
            if (difference > max_error) max_error=difference;
            double normalized=difference/fmax(1.0,fabs(reference[z]));
            if (normalized>max_normalized) max_normalized=normalized;
        }
        result.passed=finite && difference_norm <= o->atol + o->rtol*reference_norm
                         && (!tc || max_normalized<=o->tc_max_norm_error);
        result.max_normalized_error=finite ? max_normalized : INFINITY;
        result.relative_error=reference_norm > 0.0 ? difference_norm/reference_norm
                              : difference_norm == 0.0 ? 0.0 : INFINITY;
        result.max_abs_error=finite ? max_error : INFINITY;
        /* L'esempio didattico ha anche un oracolo con valori espliciti. */
        if (o->generator == GENERATOR_EXAMPLE) {
            const double expected[9]={-1,0,1,9,1,5,5,-5,3};
            for (size_t z=0; z<9; ++z)
                if (gathered[z] != expected[z]) result.passed=0;
        }
        fprintf(stderr,"Validazione seriale: %s, errore relativo=%.3e, massimo assoluto=%.3e, "
                       "massimo normalizzato=%.3e\n",
                result.passed ? "PASS" : "FAIL",result.relative_error,result.max_abs_error,
                result.max_normalized_error);
        free(A); free(X); free(reference); free(gathered);
    }
    MV_MPI(g->grid, MPI_Bcast(&result.passed,1,MPI_INT,g->root,g->grid));
    MV_MPI(g->grid, MPI_Bcast(&result.relative_error,1,MPI_DOUBLE,g->root,g->grid));
    MV_MPI(g->grid, MPI_Bcast(&result.max_abs_error,1,MPI_DOUBLE,g->root,g->grid));
    MV_MPI(g->grid, MPI_Bcast(&result.max_normalized_error,1,MPI_DOUBLE,g->root,g->grid));
    return result;
}

double result_checksum(const Grid *g, const Workspace *w)
{
    double local=0.0, global=0.0;
    if (g->pj == 0)
        for (int z=0; z<w->y_count; ++z)
            local += w->Y32 ? (double)w->Y32[z] : w->Y[z];
    MV_MPI(g->grid, MPI_Reduce(&local,&global,1,MPI_DOUBLE,MPI_SUM,g->root,g->grid));
    return global;
}
