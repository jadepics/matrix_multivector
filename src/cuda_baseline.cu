#include "cuda_baseline.h"
#include "cuda_block_per_row.h"
#include "cuda_shared_tiled.h"
#include "cuda_block_per_row_internal.cuh"
#include "cuda_shared_tiled_internal.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <cstdint>

/* Un thread produce un Y[i,c]. Nel kernel baseline la riduzione su N
   resta sequenziale per thread: la successiva variante block-per-row
   parallelizzera' proprio questo asse. A, X e Y sono row-major FP64/FP32. */
template<typename T>
__global__ static void baseline_kernel(size_t m, size_t n, int k,
                                    const T *__restrict__ A,
                                    const T *__restrict__ X,
                                    T *__restrict__ Y)
{
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    const size_t output_count = m * (size_t)k;

    for (size_t out = index; out < output_count; out += stride) {
        const size_t row = out / (size_t)k;
        const int col = (int)(out % (size_t)k);
        const T *a_row = A + row * n;
        T sum = T(0);
        for (size_t j = 0; j < n; ++j)
            sum = fma(a_row[j], X[j * (size_t)k + (size_t)col], sum);
        Y[out] = sum;
    }
}

struct CudaBaseline {
    int device;
    int precision; /* 0=FP64, 1=FP32 */
    int mode; /* 0=baseline, 1=block_per_row, 2=shared_tiled */
    int tile_m, tile_n, tile_k; /* Validi solo per shared_tiled */
    int threads;
    int blocks;
    size_t x_bytes, y_bytes;
    void *dA, *dX, *dY;
    size_t m, n;
    int k;
    cudaStream_t stream;
    cudaEvent_t marks[4];  /* start, dopo H2D, dopo kernel, dopo D2H */
};

static void cuda_error(char *error, size_t capacity, const char *operation, cudaError_t status)
{
    if (error && capacity)
        std::snprintf(error, capacity, "%s: %s", operation, cudaGetErrorString(status));
}

extern "C" void cuda_baseline_destroy(CudaBaseline *ctx)
{
    if (!ctx) return;
    (void)cudaSetDevice(ctx->device);
    for (int i = 0; i < 4; ++i)
        if (ctx->marks[i]) (void)cudaEventDestroy(ctx->marks[i]);
    if (ctx->stream) (void)cudaStreamDestroy(ctx->stream);
    if (ctx->dA) (void)cudaFree(ctx->dA);
    if (ctx->dX) (void)cudaFree(ctx->dX);
    if (ctx->dY) (void)cudaFree(ctx->dY);
    std::free(ctx);
}

static CudaBaseline *cuda_create_common(size_t m, size_t n, int k,
                                               const void *A, int device, int threads,
                                               int precision, int mode, int tile_m, int tile_n, int tile_k, char *error, size_t capacity)
{
    if (error && capacity) error[0] = '\0';
    if (!A || m == 0 || n == 0 || k <= 0 || device < 0 ||
        (threads != 64 && threads != 128 && threads != 256 && threads != 512)) {
        if (error && capacity) std::snprintf(error,capacity,"Dimensioni o parametri CUDA non validi");
        return nullptr;
    }
    const size_t element_bytes=precision ? sizeof(float) : sizeof(double);
    if (m > SIZE_MAX / n || m > SIZE_MAX / (size_t)k ||
        n > SIZE_MAX / (size_t)k ||
        m*n > SIZE_MAX / element_bytes ||
        n*(size_t)k > SIZE_MAX / element_bytes ||
        m*(size_t)k > SIZE_MAX / element_bytes) {
        if (error && capacity) std::snprintf(error,capacity,"Overflow dimensioni CUDA");
        return nullptr;
    }

    CudaBaseline *ctx = (CudaBaseline *)std::calloc(1,sizeof(CudaBaseline));
    if (!ctx) {
        if (error && capacity) std::snprintf(error,capacity,"Memoria host insufficiente");
        return nullptr;
    }
    ctx->device = device;
    ctx->precision=precision;
    ctx->mode = mode;
    ctx->threads = threads;
    ctx->tile_m = tile_m; ctx->tile_n = tile_n; ctx->tile_k = tile_k;
    ctx->m = m; ctx->n = n; ctx->k = k;
    ctx->x_bytes = n * (size_t)k * element_bytes;
    ctx->y_bytes = m * (size_t)k * element_bytes;
    const size_t a_bytes = m * n * element_bytes;
    cudaDeviceProp props = {};
    cudaError_t status;

#define CUDA_CREATE(call) do { \
    status=(call); \
    if (status != cudaSuccess) { cuda_error(error,capacity,#call,status); goto failed; } \
} while(0)

    CUDA_CREATE(cudaSetDevice(device));
    CUDA_CREATE(cudaGetDeviceProperties(&props,device));
    if (props.major * 10 + props.minor < 75) {
        if (error && capacity)
            std::snprintf(error,capacity,
                "Binario sm_75: GPU richiesta compute capability >= 7.5; trovata %d.%d",
                props.major,props.minor);
        goto failed;
    }
    if (threads > props.maxThreadsPerBlock) {
        if (error && capacity) std::snprintf(error,capacity,"Troppi thread per blocco CUDA");
        goto failed;
    }
    /* Al massimo 16 blocchi per SM Turing; grid-stride per dimensioni enormi.
       256 thread/blocco e' il primo compromesso da misurare su sm_75. */
    {
        const size_t output_count = m * (size_t)k;
        size_t blocks_needed = 1 + (output_count-1)/(size_t)threads;
        size_t max_blocks = (size_t)props.multiProcessorCount * 16;
        if (blocks_needed > max_blocks) blocks_needed = max_blocks;
        if (blocks_needed > (size_t)INT_MAX) blocks_needed = INT_MAX;
        ctx->blocks = (int)blocks_needed;
    }
    CUDA_CREATE(cudaStreamCreateWithFlags(&ctx->stream,cudaStreamNonBlocking));
    for (int i = 0; i < 4; ++i)
        CUDA_CREATE(cudaEventCreate(&ctx->marks[i]));
    CUDA_CREATE(cudaMalloc((void **)&ctx->dA,a_bytes));
    CUDA_CREATE(cudaMalloc((void **)&ctx->dX,ctx->x_bytes));
    CUDA_CREATE(cudaMalloc((void **)&ctx->dY,ctx->y_bytes));
    /* A e' immutabile: copiato una volta fuori da warm-up, check e reps. */
    CUDA_CREATE(cudaMemcpyAsync(ctx->dA,A,a_bytes,cudaMemcpyHostToDevice,ctx->stream));
    CUDA_CREATE(cudaStreamSynchronize(ctx->stream));
#undef CUDA_CREATE
    return ctx;
failed:
#undef CUDA_CREATE
    cuda_baseline_destroy(ctx);
    return nullptr;
}

extern "C" CudaBaseline *cuda_baseline_create(size_t m, size_t n, int k,
                                               const double *A, int device, int threads,
                                               char *error, size_t capacity)
{
    return cuda_create_common(m,n,k,A,device,threads,0,0,0,0,0,error,capacity);
}

extern "C" CudaBlockPerRow *cuda_block_per_row_create(size_t m, size_t n, int k,
                                                      const double *A, int device, int threads,
                                                      char *error, size_t capacity)
{
    return cuda_create_common(m,n,k,A,device,threads,0,1,0,0,0,error,capacity);
}

extern "C" CudaSharedTiled *cuda_shared_tiled_create(size_t m, size_t n, int k,
                                                       const double *A, int device,
                                                       int tile_m, int tile_n, int tile_k,
                                                       char *error, size_t capacity)
{
    if (!cuda_shared_tiled_shape_supported(tile_m,tile_n,tile_k)) {
        if (error && capacity)
            std::snprintf(error,capacity,"Geometria shared tiled non supportata");
        return nullptr;
    }
    return cuda_create_common(m,n,k,A,device,tile_m*tile_k,0,2,
                              tile_m,tile_n,tile_k,error,capacity);
}

extern "C" CudaBaseline *cuda_baseline_create_fp32(size_t m, size_t n, int k,
        const float *A, int device, int threads, char *error, size_t capacity)
{
    return cuda_create_common(m,n,k,A,device,threads,1,0,0,0,0,error,capacity);
}

extern "C" CudaBlockPerRow *cuda_block_per_row_create_fp32(size_t m, size_t n, int k,
        const float *A, int device, int threads, char *error, size_t capacity)
{
    return cuda_create_common(m,n,k,A,device,threads,1,1,0,0,0,error,capacity);
}

extern "C" CudaSharedTiled *cuda_shared_tiled_create_fp32(size_t m, size_t n, int k,
        const float *A, int device, int tile_m, int tile_n, int tile_k,
        char *error, size_t capacity)
{
    if (!cuda_shared_tiled_shape_supported(tile_m,tile_n,tile_k)) {
        if (error && capacity) std::snprintf(error,capacity,"Geometria shared tiled non supportata");
        return nullptr;
    }
    return cuda_create_common(m,n,k,A,device,tile_m*tile_k,1,2,
                              tile_m,tile_n,tile_k,error,capacity);
}

extern "C" void cuda_shared_tiled_destroy(CudaSharedTiled *ctx)
{
    cuda_baseline_destroy(ctx);
}

extern "C" void cuda_block_per_row_destroy(CudaBlockPerRow *ctx)
{
    cuda_baseline_destroy(ctx);
}

static int cuda_run_common(CudaBaseline *ctx, const void *X, void *Y,
                                  int precision,
                                  double *h2d_s, double *kernel_s, double *d2h_s,
                                  char *error, size_t capacity)
{
    if (error && capacity) error[0] = '\0';
    if (!ctx || !X || !Y || !h2d_s || !kernel_s || !d2h_s ||
        ctx->precision != precision) {
        if (error && capacity) std::snprintf(error,capacity,"Argomenti CUDA nulli o precisione del buffer non coerente");
        return 0;
    }
    cudaError_t status;
#define CUDA_RUN(call) do { \
    status=(call); \
    if (status != cudaSuccess) { cuda_error(error,capacity,#call,status); return 0; } \
} while(0)
    CUDA_RUN(cudaEventRecord(ctx->marks[0],ctx->stream));
    /* X viene aggiornato da MPI_Bcast prima di ciascuna iterazione. */
    CUDA_RUN(cudaMemcpyAsync(ctx->dX,X,ctx->x_bytes,cudaMemcpyHostToDevice,ctx->stream));
    CUDA_RUN(cudaEventRecord(ctx->marks[1],ctx->stream));
    if (ctx->mode == 2) {
        if (precision)
            CUDA_RUN(cuda_shared_tiled_launch_fp32(ctx->m,ctx->n,ctx->k,
                  (const float *)ctx->dA,(const float *)ctx->dX,(float *)ctx->dY,
                  ctx->tile_m,ctx->tile_n,ctx->tile_k,ctx->stream));
        else
            CUDA_RUN(cuda_shared_tiled_launch(ctx->m,ctx->n,ctx->k,
                  (const double *)ctx->dA,(const double *)ctx->dX,(double *)ctx->dY,
                  ctx->tile_m,ctx->tile_n,ctx->tile_k,ctx->stream));
    } else if (ctx->mode == 1) {
        if (precision)
            CUDA_RUN(cuda_block_per_row_launch_fp32(ctx->m,ctx->n,ctx->k,
                  (const float *)ctx->dA,(const float *)ctx->dX,(float *)ctx->dY,
                  ctx->threads,ctx->stream));
        else
            CUDA_RUN(cuda_block_per_row_launch(ctx->m,ctx->n,ctx->k,
                  (const double *)ctx->dA,(const double *)ctx->dX,(double *)ctx->dY,
                  ctx->threads,ctx->stream));
    } else {
        if (precision)
            baseline_kernel<float><<<ctx->blocks,ctx->threads,0,ctx->stream>>>(
                  ctx->m,ctx->n,ctx->k,(const float *)ctx->dA,
                  (const float *)ctx->dX,(float *)ctx->dY);
        else
            baseline_kernel<double><<<ctx->blocks,ctx->threads,0,ctx->stream>>>(
                  ctx->m,ctx->n,ctx->k,(const double *)ctx->dA,
                  (const double *)ctx->dX,(double *)ctx->dY);
        CUDA_RUN(cudaGetLastError());
    }
    CUDA_RUN(cudaEventRecord(ctx->marks[2],ctx->stream));
    /* MPI_Reduce usa w->partial su host: questo trasferimento e' necessario. */
    CUDA_RUN(cudaMemcpyAsync(Y,ctx->dY,ctx->y_bytes,cudaMemcpyDeviceToHost,ctx->stream));
    CUDA_RUN(cudaEventRecord(ctx->marks[3],ctx->stream));
    CUDA_RUN(cudaEventSynchronize(ctx->marks[3]));
    float h2d_ms=0.0f, kernel_ms=0.0f, d2h_ms=0.0f;
    CUDA_RUN(cudaEventElapsedTime(&h2d_ms,ctx->marks[0],ctx->marks[1]));
    CUDA_RUN(cudaEventElapsedTime(&kernel_ms,ctx->marks[1],ctx->marks[2]));
    CUDA_RUN(cudaEventElapsedTime(&d2h_ms,ctx->marks[2],ctx->marks[3]));
    *h2d_s=(double)h2d_ms/1000.0;
    *kernel_s=(double)kernel_ms/1000.0;
    *d2h_s=(double)d2h_ms/1000.0;
#undef CUDA_RUN
    return 1;
}

extern "C" int cuda_baseline_run(CudaBaseline *ctx, const double *X, double *Y,
        double *h2d_s, double *kernel_s, double *d2h_s, char *error, size_t capacity)
{
    return cuda_run_common(ctx,X,Y,0,h2d_s,kernel_s,d2h_s,error,capacity);
}

extern "C" int cuda_baseline_run_fp32(CudaBaseline *ctx, const float *X, float *Y,
        double *h2d_s, double *kernel_s, double *d2h_s, char *error, size_t capacity)
{
    return cuda_run_common(ctx,X,Y,1,h2d_s,kernel_s,d2h_s,error,capacity);
}

extern "C" int cuda_block_per_row_run(CudaBlockPerRow *ctx, const double *X, double *Y,
                                      double *h2d_s, double *kernel_s, double *d2h_s,
                                      char *error, size_t capacity)
{
    return cuda_baseline_run(ctx,X,Y,h2d_s,kernel_s,d2h_s,error,capacity);
}

extern "C" int cuda_shared_tiled_run(CudaSharedTiled *ctx, const double *X, double *Y,
                                      double *h2d_s, double *kernel_s, double *d2h_s,
                                      char *error, size_t capacity)
{
    return cuda_baseline_run(ctx,X,Y,h2d_s,kernel_s,d2h_s,error,capacity);
}

extern "C" int cuda_block_per_row_run_fp32(CudaBlockPerRow *ctx, const float *X, float *Y,
        double *h2d_s, double *kernel_s, double *d2h_s, char *error, size_t capacity)
{
    return cuda_baseline_run_fp32(ctx,X,Y,h2d_s,kernel_s,d2h_s,error,capacity);
}

extern "C" int cuda_shared_tiled_run_fp32(CudaSharedTiled *ctx, const float *X, float *Y,
        double *h2d_s, double *kernel_s, double *d2h_s, char *error, size_t capacity)
{
    return cuda_baseline_run_fp32(ctx,X,Y,h2d_s,kernel_s,d2h_s,error,capacity);
}
