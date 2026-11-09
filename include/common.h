#ifndef MV_COMMON_H
#define MV_COMMON_H

#include <mpi.h>
#include <stddef.h>

/* Se un processo fallisce, fermiamo anche gli altri: nessuno resta in attesa. */
void mv_fail(MPI_Comm comm, const char *format, ...);
void mv_mpi_check(int code, MPI_Comm comm, const char *operation);
#define MV_MPI(comm, call) mv_mpi_check((call), (comm), #call)

/* Le moltiplicazioni tra dimensioni vengono controllate prima di allocare. */
size_t mv_product(size_t a, size_t b, MPI_Comm comm);
void *mv_alloc(size_t count, size_t element_size, MPI_Comm comm);
int mv_mpi_count(size_t count, MPI_Comm comm);

#endif
