#include "common.h"
#include "options.h"
#include "validate.h"

#include <omp.h>
#include <stdio.h>

/* Inverte deliberatamente i rank di ingresso: (0,0) non e' world rank 0.
   Verifica che le comunicazioni usino coordinate e root del communicator. */
int main(int argc, char **argv)
{
    int provided, rank, size;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    if (provided < MPI_THREAD_FUNNELED) mv_fail(MPI_COMM_WORLD,"Thread support insufficiente.");
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    if (size != 6) mv_fail(MPI_COMM_WORLD,"Questo test richiede sei processi.");
    MPI_Comm reversed;
    MV_MPI(MPI_COMM_WORLD,MPI_Comm_split(MPI_COMM_WORLD,0,size-1-rank,&reversed));
    omp_set_dynamic(0);
    omp_set_num_threads(1);
    Grid grid;
    grid_create(&grid,reversed,7,10,2,3);
    Workspace workspace;
    workspace_create(&workspace,&grid,13);
    Options options={.M=7,.N=10,.k=13,.P=2,.Q=3,.generator=GENERATOR_RANDOM,
                     .kernel=KERNEL_SPECIALIZED,.seed=42,.atol=1e-12,.rtol=1e-10};
    matgen_local(&grid,13,options.generator,options.seed,workspace.A,workspace.X);
    workspace_prepare_transposed(&grid,&workspace,13,KERNEL_TRANSPOSED_DOT_SIMD_MULTIACC);
    const Kernel kernels[]={KERNEL_SPECIALIZED,KERNEL_MULTIROW2,KERNEL_MULTIROW4,
                            KERNEL_MULTIROW4_SIMD,KERNEL_MULTIROW4_SIMD_BLOCKED,
                            KERNEL_TRANSPOSED_DOT_SIMD,
                            KERNEL_TRANSPOSED_DOT_SIMD_MULTIACC,
                            KERNEL_REGISTER_TILED,
                            KERNEL_REGISTER_TILED_CACHE,
                            KERNEL_MULTIROW4_SIMD_BLOCKED_ACC,
                            KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW2,
                            KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW4};
    for (size_t t=0; t<sizeof(kernels)/sizeof(kernels[0]); ++t) {
        options.kernel=kernels[t];
        mvm_apply(&grid,&workspace,13,options.kernel,NULL);
        Validation validation=validate_result(&grid,&workspace,&options);
        if (!validation.passed) mv_fail(MPI_COMM_WORLD,"Validazione con rank permutati fallita.");
    }
    if (grid.rank == grid.root)
        printf("PASS: griglia su communicator invertito; root world rank=%d.\n",rank);
    workspace_destroy(&workspace);
    grid_destroy(&grid);
    MV_MPI(MPI_COMM_WORLD,MPI_Comm_free(&reversed));
    return MPI_Finalize() == MPI_SUCCESS ? 0 : 1;
}
