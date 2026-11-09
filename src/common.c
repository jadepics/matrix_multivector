#define _POSIX_C_SOURCE 200112L
#include "common.h"

#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

void mv_fail(MPI_Comm comm, const char *format, ...)
{
    int rank = -1;
    MPI_Comm_rank(comm, &rank);
    fprintf(stderr, "Errore, processo %d: ", rank);
    va_list arguments;
    va_start(arguments, format);
    vfprintf(stderr, format, arguments);
    va_end(arguments);
    fputc('\n', stderr);
    MPI_Abort(comm, EXIT_FAILURE);
    abort();
}

void mv_mpi_check(int code, MPI_Comm comm, const char *operation)
{
    if (code != MPI_SUCCESS) {
        char message[MPI_MAX_ERROR_STRING];
        int length = 0;
        MPI_Error_string(code, message, &length);
        mv_fail(comm, "%s: %.*s", operation, length, message);
    }
}

size_t mv_product(size_t a, size_t b, MPI_Comm comm)
{
    if (b != 0 && a > SIZE_MAX / b)
        mv_fail(comm, "Dimensioni troppo grandi: overflow di size_t.");
    return a * b;
}

void *mv_alloc(size_t count, size_t element_size, MPI_Comm comm)
{
    size_t bytes = mv_product(count, element_size, comm);
    void *pointer = NULL;
    /* 64 byte allineano l'inizio del buffer alle cache line piu' comuni.
       Non promettiamo che ogni riga sia allineata: la lunghezza puo' variare. */
    if (posix_memalign(&pointer, 64, bytes > 0 ? bytes : 64) != 0)
        mv_fail(comm, "Memoria insufficiente: richiesti %zu byte.", bytes);
    return pointer;
}

int mv_mpi_count(size_t count, MPI_Comm comm)
{
    if (count > INT_MAX)
        mv_fail(comm, "Un messaggio supera INT_MAX elementi; ridurre il blocco locale.");
    return (int)count;
}
