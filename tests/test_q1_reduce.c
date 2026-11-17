#include "common.h"
#include "grid.h"
#include "matgen.h"
#include "mvm.h"
#include "options.h"
#include "validate.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/* Test end-to-end per Q=1 (zero MPI_Reduce) e Q>1 (riduzione invariata).
   Funziona anche in Release, senza assert() disabilitabili da NDEBUG. */
#define CHECK(cond) do { if (!(cond)) { \
    fprintf(stderr, "FAIL rank=%d linea=%d: %s\n", rank, __LINE__, #cond); \
    MPI_Abort(MPI_COMM_WORLD, 1); return 1; \
} } while (0)

int main(int argc, char **argv)
{
    int provided, rank, size;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    CHECK(provided >= MPI_THREAD_FUNNELED);
    CHECK(argc <= 2);
    CHECK(argc == 1 || strcmp(argv[1], "column") == 0 ||
                       strcmp(argv[1], "row") == 0);

    const int P = argc == 2 && strcmp(argv[1], "column") == 0 ? 1 : size;
    const int Q = size / P;
    Grid grid;
    grid_create(&grid, MPI_COMM_WORLD, 7, 11, P, Q);

    /* Verifica che FP64 e FP32 non allochino un secondo output per Q=1. */
    Workspace fp32;
    workspace_create_tensor_core(&fp32, &grid, 13);
    if (Q == 1) {
        CHECK(fp32.Y32 == fp32.partial32);
    } else if (grid.pj == 0) {
        CHECK(fp32.Y32 != NULL && fp32.Y32 != fp32.partial32);
    } else {
        CHECK(fp32.Y32 == NULL);
    }
    workspace_destroy(&fp32);

    const Kernel kernels[] = {KERNEL_BASELINE, KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW4};
    for (size_t i = 0; i < sizeof(kernels)/sizeof(kernels[0]); ++i) {
        Workspace w;
        workspace_create(&w, &grid, 13);
        if (Q == 1) {
            CHECK(w.Y == w.partial);
        } else if (grid.pj == 0) {
            CHECK(w.Y != NULL && w.Y != w.partial);
        } else {
            CHECK(w.Y == NULL);
        }
        matgen_local(&grid, 13, GENERATOR_RANDOM, 42, w.A, w.X);
        workspace_prepare_transposed(&grid, &w, 13, kernels[i]);

        Options opts = {0};
        opts.M = 7; opts.N = 11; opts.k = 13;
        opts.P = P; opts.Q = Q; opts.kernel = kernels[i];
        opts.generator = GENERATOR_RANDOM; opts.seed = 42;
        opts.atol = 1e-12; opts.rtol = 1e-10;

        /* La seconda invocazione deve sovrascrivere il risultato precedente. */
        for (int iteration = 0; iteration < 2; ++iteration) {
            double phases[3];
            mvm_apply(&grid, &w, 13, kernels[i], phases);
            CHECK(isfinite(phases[0]) && isfinite(phases[1]) && isfinite(phases[2]));
            CHECK(phases[0] >= 0.0 && phases[1] >= 0.0 && phases[2] >= 0.0);
            Validation result = validate_result(&grid, &w, &opts);
            CHECK(result.passed);
        }
        workspace_destroy(&w);
    }
    grid_destroy(&grid);
    if (rank == 0) printf("PASS: output Q=1 senza Reduce, Q>1 invariato, FP32, FP64 e riuso.\n");
    MPI_Finalize();
    return 0;
}
