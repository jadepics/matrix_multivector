#ifndef MV_GRID_H
#define MV_GRID_H
#include <mpi.h>
#include <stddef.h>

typedef struct {
    MPI_Comm grid, row, col;
    int P, Q, pi, pj, rank, size;
    int root, row_root, col_root;
    size_t M, N, m_local, n_local, row_offset, col_offset;
} Grid;

void grid_create(Grid *g, MPI_Comm world, size_t M, size_t N, int P, int Q);
void grid_print(const Grid *g);
void grid_destroy(Grid *g);
#endif
