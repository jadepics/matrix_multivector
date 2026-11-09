#include "grid.h"
#include "common.h"
#include "partition.h"

#include <stdio.h>

void grid_create(Grid *g, MPI_Comm world, size_t M, size_t N, int P, int Q)
{
    int size;
    MV_MPI(world, MPI_Comm_size(world, &size));
    if (P <= 0 || Q <= 0 || (long long)P * Q != size)
        mv_fail(world, "P*Q deve essere uguale ai processi avviati da mpiexec (%d).", size);
    if (M == 0 || N == 0 || (size_t)P > M || (size_t)Q > N)
        mv_fail(world, "Richiesti M,N > 0, P <= M e Q <= N.");

    *g = (Grid){.P=P, .Q=Q, .M=M, .N=N, .size=size};
    int dimensions[2] = {P, Q};
    int periods[2] = {0, 0};
    /* reorder=1: il rank mondiale non identifica la posizione nella griglia. */
    MV_MPI(world, MPI_Cart_create(world, 2, dimensions, periods, 1, &g->grid));
    MV_MPI(g->grid, MPI_Comm_set_errhandler(g->grid, MPI_ERRORS_RETURN));
    MV_MPI(g->grid, MPI_Comm_rank(g->grid, &g->rank));
    int coordinates[2];
    MV_MPI(g->grid, MPI_Cart_coords(g->grid, g->rank, 2, coordinates));
    g->pi = coordinates[0];
    g->pj = coordinates[1];
    g->m_local = partition_size(M, P, g->pi);
    g->n_local = partition_size(N, Q, g->pj);
    g->row_offset = partition_offset(M, P, g->pi);
    g->col_offset = partition_offset(N, Q, g->pj);

    int keep_row[2] = {0, 1};  /* restano i processi della stessa riga */
    int keep_col[2] = {1, 0};  /* restano i processi della stessa colonna */
    MV_MPI(g->grid, MPI_Cart_sub(g->grid, keep_row, &g->row));
    MV_MPI(g->grid, MPI_Cart_sub(g->grid, keep_col, &g->col));
    MV_MPI(g->row, MPI_Comm_set_errhandler(g->row, MPI_ERRORS_RETURN));
    MV_MPI(g->col, MPI_Comm_set_errhandler(g->col, MPI_ERRORS_RETURN));

    /* Cerchiamo i root tramite coordinate, anche nei communicator ridotti. */
    int origin[2] = {0, 0};
    int zero[1] = {0};
    MV_MPI(g->grid, MPI_Cart_rank(g->grid, origin, &g->root));
    MV_MPI(g->row, MPI_Cart_rank(g->row, zero, &g->row_root));
    MV_MPI(g->col, MPI_Cart_rank(g->col, zero, &g->col_root));
}

void grid_print(const Grid *g)
{
    /* Stampa ordinata, usata solo fuori dal benchmark. */
    for (int rank = 0; rank < g->size; ++rank) {
        MV_MPI(g->grid, MPI_Barrier(g->grid));
        if (rank == g->rank) {
            fprintf(stderr, "grid rank=%d coord=(%d,%d) A_locale=%zux%zu offset=(%zu,%zu)\n",
                    rank, g->pi, g->pj, g->m_local, g->n_local,
                    g->row_offset, g->col_offset);
            fflush(stderr);
        }
    }
    MV_MPI(g->grid, MPI_Barrier(g->grid));
}

void grid_destroy(Grid *g)
{
    MV_MPI(g->grid, MPI_Comm_free(&g->row));
    MV_MPI(g->grid, MPI_Comm_free(&g->col));
    MV_MPI(MPI_COMM_WORLD, MPI_Comm_free(&g->grid));
}
