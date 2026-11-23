#include "mvm.h"
#include "common.h"
#include "tensor_core_data.h"
#ifdef MV_ENABLE_CUDA
#include "cuda_baseline.h"
#include "cuda_block_per_row.h"
#include "cuda_shared_tiled.h"
#include "cuda_tensor_core.h"
#endif

#include <stdlib.h>

void workspace_create(Workspace *w, const Grid *g, int k)
{
    *w = (Workspace){0};
    size_t a_count = mv_product(g->m_local, g->n_local, g->grid);
    size_t x_count = mv_product(g->n_local, (size_t)k, g->grid);
    size_t y_count = mv_product(g->m_local, (size_t)k, g->grid);
    w->x_count = mv_mpi_count(x_count, g->grid);
    w->y_count = mv_mpi_count(y_count, g->grid);
    w->A = mv_alloc(a_count, sizeof(double), g->grid);
    w->X = mv_alloc(x_count, sizeof(double), g->grid);
    w->XT = NULL;
    w->cuda = NULL;
    w->cuda_h2d_s = w->cuda_kernel_s = w->cuda_d2h_s = 0.0;
    w->partial = mv_alloc(y_count, sizeof(double), g->grid);
    /* Q=1: il contributo locale e' gia' il risultato definitivo.
       Condividere il buffer evita sia MPI_Reduce sia una copia di Y. */
    w->Y = g->pj == 0 ? (g->Q == 1 ? w->partial :
                         mv_alloc(y_count, sizeof(double), g->grid)) : NULL;
    w->memory_bytes = sizeof(double) * ((double)a_count + (double)x_count +
                        (double)y_count * (g->pj == 0 && g->Q > 1 ? 2.0 : 1.0));
    /* First touch fuori dal timing; non inizializzare due volte il buffer alias. */
    #pragma omp parallel for schedule(static)
    for (size_t z = 0; z < y_count; ++z) {
        w->partial[z] = 0.0;
        if (w->Y != NULL && w->Y != w->partial) w->Y[z] = 0.0;
    }
}


/* Per il Tensor Core i dati host non transitano mai da matrici double:
   il campo x_count e' il numero di BYTE del broadcast FP16. */
void workspace_create_tensor_core(Workspace *w, const Grid *g, int k)
{
    *w = (Workspace){0};
    size_t ac=mv_product(g->m_local,g->n_local,g->grid);
    size_t xc=mv_product(g->n_local,(size_t)k,g->grid);
    size_t yc=mv_product(g->m_local,(size_t)k,g->grid);
    w->x_count=mv_mpi_count(mv_product(xc,sizeof(uint16_t),g->grid),g->grid);
    w->y_count=mv_mpi_count(yc,g->grid);
    w->A16=mv_alloc(ac,sizeof(uint16_t),g->grid);
    w->X16=mv_alloc(xc,sizeof(uint16_t),g->grid);
    w->partial32=mv_alloc(yc,sizeof(float),g->grid);
    /* Anche l'output FP32 dei Tensor Core con Q=1 usa un solo buffer. */
    w->Y32=g->pj==0 ? (g->Q==1 ? w->partial32 :
                       mv_alloc(yc,sizeof(float),g->grid)) : NULL;
    w->memory_bytes=(double)sizeof(uint16_t)*(double)(ac+xc)+
                    (double)sizeof(float)*(double)yc*(g->pj==0 && g->Q>1?2.0:1.0);
    #pragma omp parallel for schedule(static)
    for (size_t z=0;z<yc;z++) {
        w->partial32[z]=0.0f;
        if(w->Y32 && w->Y32!=w->partial32) w->Y32[z]=0.0f;
    }
}

/* Percorso float completo: nessuna matrice host double e nessuna conversione
   all'interno della regione cronometrata. Anche Bcast/Reduce usano MPI_FLOAT. */
void workspace_create_cuda_fp32(Workspace *w, const Grid *g, int k)
{
    *w = (Workspace){0};
    const size_t ac=mv_product(g->m_local,g->n_local,g->grid);
    const size_t xc=mv_product(g->n_local,(size_t)k,g->grid);
    const size_t yc=mv_product(g->m_local,(size_t)k,g->grid);
    w->x_count=mv_mpi_count(xc,g->grid);
    w->y_count=mv_mpi_count(yc,g->grid);
    w->cuda_fp32=1;
    w->A32=mv_alloc(ac,sizeof(float),g->grid);
    w->X32=mv_alloc(xc,sizeof(float),g->grid);
    w->partial32=mv_alloc(yc,sizeof(float),g->grid);
    w->Y32=g->pj==0 ? (g->Q==1 ? w->partial32 :
                       mv_alloc(yc,sizeof(float),g->grid)) : NULL;
    w->memory_bytes=(double)sizeof(float)*((double)ac+(double)xc+
                    (double)yc*(g->pj==0 && g->Q>1?2.0:1.0));
    #pragma omp parallel for schedule(static)
    for (size_t z=0;z<yc;++z) {
        w->partial32[z]=0.0f;
        if (w->Y32 && w->Y32!=w->partial32) w->Y32[z]=0.0f;
    }
}

/* Allocazione e trasposizione fuori dai tempi delle invocazioni ripetute.
   Ogni processo conserva un buffer XT per ricevere il Bcast trasposto. */
void workspace_prepare_transposed(const Grid *g, Workspace *w, int k, Kernel kernel)
{
    if (kernel != KERNEL_TRANSPOSED_DOT_SIMD &&
        kernel != KERNEL_TRANSPOSED_DOT_SIMD_MULTIACC &&
        kernel != KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW2 &&
        kernel != KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW4) return;
    if (w->XT != NULL)
        mv_fail(g->grid, "XT gia' preparato: preparazione duplicata.");
    size_t count = mv_product(g->n_local, (size_t)k, g->grid);
    w->XT = mv_alloc(count, sizeof(double), g->grid);
    w->memory_bytes += sizeof(double) * (double)count;
    if (g->pi == 0)
        kernel_transpose_x(g->n_local, k, w->X, w->XT);
}

void workspace_prepare_cuda(const Grid *g, Workspace *w, int k, Kernel kernel,
                            int cuda_device, int cuda_threads,
                            int tile_m, int tile_n, int tile_k)
{
    if (kernel != KERNEL_CUDA_BASELINE && kernel != KERNEL_CUDA_BLOCK_PER_ROW &&
        kernel != KERNEL_CUDA_SHARED_TILED && kernel != KERNEL_CUDA_TENSOR_CORE) return;
#ifdef MV_ENABLE_CUDA
    char error[512] = {0};
    if (kernel == KERNEL_CUDA_TENSOR_CORE)
        w->tensor_core=cuda_tensor_core_create(g->m_local,g->n_local,k,w->A16,
                         cuda_device,tile_m,tile_k,
                         &w->tc_prepare_h2d_a_s,&w->tc_prepare_pad_a_s,
                         error,sizeof(error));
    else if (kernel == KERNEL_CUDA_SHARED_TILED)
        w->cuda = w->cuda_fp32 ?
            cuda_shared_tiled_create_fp32(g->m_local,g->n_local,k,w->A32,
                                         cuda_device,tile_m,tile_n,tile_k,error,sizeof(error)) :
            cuda_shared_tiled_create(g->m_local,g->n_local,k,w->A,
                                     cuda_device,tile_m,tile_n,tile_k,error,sizeof(error));
    else if (kernel == KERNEL_CUDA_BLOCK_PER_ROW)
        w->cuda = w->cuda_fp32 ?
            cuda_block_per_row_create_fp32(g->m_local,g->n_local,k,w->A32,
                                           cuda_device,cuda_threads,error,sizeof(error)) :
            cuda_block_per_row_create(g->m_local,g->n_local,k,w->A,
                                      cuda_device,cuda_threads,error,sizeof(error));
    else
        w->cuda = w->cuda_fp32 ?
            cuda_baseline_create_fp32(g->m_local,g->n_local,k,w->A32,
                                      cuda_device,cuda_threads,error,sizeof(error)) :
            cuda_baseline_create(g->m_local,g->n_local,k,w->A,
                                 cuda_device,cuda_threads,error,sizeof(error));
    if (kernel == KERNEL_CUDA_TENSOR_CORE ? !w->tensor_core : !w->cuda)
        mv_fail(g->grid,"Impossibile inizializzare CUDA: %s",error);
#else
    (void)w; (void)k; (void)cuda_device; (void)cuda_threads;
    (void)tile_m; (void)tile_n; (void)tile_k;
    mv_fail(g->grid,"Kernel CUDA non disponibile: ricompilare con MV_ENABLE_CUDA=ON.");
#endif
}

void mvm_apply(const Grid *g, Workspace *w, int k, Kernel kernel, double *phases)
{
    double begin = phases != NULL ? MPI_Wtime() : 0.0;
    if (kernel == KERNEL_CUDA_TENSOR_CORE) {
        /* Il broadcast trasmette i bit FP16 senza conversioni implicite MPI. */
        MV_MPI(g->col,MPI_Bcast(w->X16,w->x_count,MPI_BYTE,g->col_root,g->col));
        double after_bcast=phases!=NULL ? MPI_Wtime():0.0;
#ifdef MV_ENABLE_CUDA
        char error[512]={0};
        if (!cuda_tensor_core_run(w->tensor_core,w->X16,w->partial32,
                    &w->cuda_h2d_s,&w->cuda_pad_x_s,&w->cuda_kernel_s,
                    &w->cuda_d2h_s,error,sizeof(error)))
            mv_fail(g->grid,"Esecuzione Tensor Core fallita: %s",error);
#else
        mv_fail(g->grid,"Tensor Core non compilato: MV_ENABLE_CUDA=ON richiesto.");
#endif
        double after_compute=phases!=NULL ? MPI_Wtime():0.0;
        /* Con Q=1 partial32 e Y32 coincidono: nessuna riduzione necessaria. */
        if (g->Q > 1)
            MV_MPI(g->row,MPI_Reduce(w->partial32,w->Y32,w->y_count,MPI_FLOAT,
                                      MPI_SUM,g->row_root,g->row));
        if (phases) {
            phases[0]=after_bcast-begin;
            phases[1]=after_compute-after_bcast;
            phases[2]=MPI_Wtime()-after_compute;
        }
        return;
    }
    if (w->cuda_fp32) {
        if (kernel != KERNEL_CUDA_BASELINE && kernel != KERNEL_CUDA_BLOCK_PER_ROW &&
            kernel != KERNEL_CUDA_SHARED_TILED)
            mv_fail(g->grid,"Workspace CUDA FP32 utilizzato con un kernel non CUDA.");
        MV_MPI(g->col,MPI_Bcast(w->X32,w->x_count,MPI_FLOAT,g->col_root,g->col));
        double after_bcast=phases!=NULL?MPI_Wtime():0.0;
#ifdef MV_ENABLE_CUDA
        char error[512]={0};
        int success=0;
        if (kernel == KERNEL_CUDA_SHARED_TILED)
            success=cuda_shared_tiled_run_fp32(w->cuda,w->X32,w->partial32,
                        &w->cuda_h2d_s,&w->cuda_kernel_s,&w->cuda_d2h_s,error,sizeof(error));
        else if (kernel == KERNEL_CUDA_BLOCK_PER_ROW)
            success=cuda_block_per_row_run_fp32(w->cuda,w->X32,w->partial32,
                        &w->cuda_h2d_s,&w->cuda_kernel_s,&w->cuda_d2h_s,error,sizeof(error));
        else
            success=cuda_baseline_run_fp32(w->cuda,w->X32,w->partial32,
                        &w->cuda_h2d_s,&w->cuda_kernel_s,&w->cuda_d2h_s,error,sizeof(error));
        if (!success) mv_fail(g->grid,"Esecuzione CUDA FP32 fallita: %s",error);
#else
        mv_fail(g->grid,"CUDA FP32 non compilato: MV_ENABLE_CUDA=ON richiesto.");
#endif
        double after_compute=phases!=NULL?MPI_Wtime():0.0;
        if (g->Q>1)
            MV_MPI(g->row,MPI_Reduce(w->partial32,w->Y32,w->y_count,MPI_FLOAT,
                                      MPI_SUM,g->row_root,g->row));
        if (phases) {
            phases[0]=after_bcast-begin;
            phases[1]=after_compute-after_bcast;
            phases[2]=MPI_Wtime()-after_compute;
        }
        return;
    }
    /* Tutte le varianti transposed_dot usano XT distribuito via MPI.
       La trasposizione e' fuori dal benchmark, come nella baseline TD. */
    double *input = w->X;
    if (kernel == KERNEL_TRANSPOSED_DOT_SIMD ||
        kernel == KERNEL_TRANSPOSED_DOT_SIMD_MULTIACC ||
        kernel == KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW2 ||
        kernel == KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW4) {
        if (w->XT == NULL) mv_fail(g->grid, "XT non preparato prima di mvm_apply.");
        input = w->XT;
    }
    MV_MPI(g->col, MPI_Bcast(input, w->x_count, MPI_DOUBLE, g->col_root, g->col));
    double after_bcast = phases != NULL ? MPI_Wtime() : 0.0;
    if (kernel == KERNEL_CUDA_BASELINE || kernel == KERNEL_CUDA_BLOCK_PER_ROW ||
        kernel == KERNEL_CUDA_SHARED_TILED) {
#ifdef MV_ENABLE_CUDA
        char error[512] = {0};
        int success;
        if (kernel == KERNEL_CUDA_SHARED_TILED)
            success = cuda_shared_tiled_run(w->cuda, input, w->partial,
                        &w->cuda_h2d_s, &w->cuda_kernel_s, &w->cuda_d2h_s,
                        error, sizeof(error));
        else if (kernel == KERNEL_CUDA_BLOCK_PER_ROW)
            success = cuda_block_per_row_run(w->cuda, input, w->partial,
                        &w->cuda_h2d_s, &w->cuda_kernel_s, &w->cuda_d2h_s,
                        error, sizeof(error));
        else
            success = cuda_baseline_run(w->cuda, input, w->partial,
                        &w->cuda_h2d_s, &w->cuda_kernel_s, &w->cuda_d2h_s,
                        error, sizeof(error));
        if (!w->cuda || !success)
            mv_fail(g->grid,"Esecuzione %s fallita: %s",kernel_name(kernel),error);
#else
        mv_fail(g->grid,"Kernel CUDA non compilato.");
#endif
    } else {
        w->cuda_h2d_s = w->cuda_kernel_s = w->cuda_d2h_s = 0.0;
        kernel_compute(kernel, g->m_local, g->n_local, k, w->A, input, w->partial);
    }
    double after_compute = phases != NULL ? MPI_Wtime() : 0.0;
    /* Q>1: somma i contributi fra le colonne. Q=1: Y e' gia' partial. */
    if (g->Q > 1)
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
#ifdef MV_ENABLE_CUDA
    cuda_baseline_destroy(w->cuda);
    cuda_tensor_core_destroy(w->tensor_core);
#endif
    /* In Q=1 Y e partial sono alias: liberare ciascuna allocazione una volta. */
    if (w->Y != w->partial) free(w->Y);
    if (w->Y32 != w->partial32) free(w->Y32);
    free(w->A); free(w->X); free(w->XT); free(w->partial);
    free(w->A16); free(w->X16); free(w->A32); free(w->X32); free(w->partial32);
}
