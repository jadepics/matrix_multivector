#include "cuda_tensor_core.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace wmma = nvcuda::wmma;

/* I dati host sono gia' half. Il padding di A e' preparato una volta; la
   versione row-major ha stride multiplo di 16 per load_matrix_sync. */
__global__ static void pad_a(size_t m, size_t n, size_t np,
                             const __half *src, __half *dst)
{
    size_t idx=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    size_t count=m*np;
    for (;idx<count;idx+=(size_t)blockDim.x*gridDim.x) {
        size_t i=idx/np, j=idx%np;
        dst[idx]=j<n ? src[i*n+j] : __float2half(0.0f);
    }
}

/* X viene distribuito row-major FP16 da MPI. La trasposizione in col-major
   con padding lungo N rende ogni inizio tile WMMA allineato a 32 byte. */
__global__ static void pack_x(size_t n, int k, int kp, size_t np,
                              const __half *src, __half *dst)
{
    size_t idx=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    size_t count=np*(size_t)kp;
    for (;idx<count;idx+=(size_t)blockDim.x*gridDim.x) {
        size_t c=idx/np, j=idx%np;
        dst[idx]=(j<n && c<(size_t)k) ? src[j*(size_t)k+c] : __float2half(0.0f);
    }
}

/* Esattamente un warp per output tile: WMMA MxNx16 con N=8,16,32.
   Lo store in shared e lo scatter in FP32 eliminano ogni padding di Y host. */
template<int TM,int TN>
__global__ static void tensor_core_wmma(size_t m, size_t n, int k, size_t np,
                                        const __half *A, const __half *X,
                                        float *Y)
{
    if (threadIdx.x >= 32) return;
    const size_t r0=(size_t)blockIdx.x*(size_t)TM;
    const size_t c0=(size_t)blockIdx.y*(size_t)TN;
    wmma::fragment<wmma::matrix_a,TM,TN,16,__half,wmma::row_major> af;
    wmma::fragment<wmma::matrix_b,TM,TN,16,__half,wmma::col_major> bf;
    wmma::fragment<wmma::accumulator,TM,TN,16,float> acc;
    wmma::fill_fragment(acc,0.0f);
    for (size_t j=0;j<np;j+=16u) {
        wmma::load_matrix_sync(af,A+r0*np+j,(int)np);
        wmma::load_matrix_sync(bf,X+c0*np+j,(int)np);
        wmma::mma_sync(acc,af,bf,acc);
    }
    __shared__ __align__(32) float output_tile[TM*TN];
    wmma::store_matrix_sync(output_tile,acc,TN,wmma::mem_row_major);
    __syncwarp();
    for (int z=threadIdx.x;z<TM*TN;z+=32) {
        size_t row=r0+(size_t)(z/TN), col=c0+(size_t)(z%TN);
        if (row<m && col<(size_t)k) Y[row*(size_t)k+col]=output_tile[z];
    }
}

/* Padded m deve essere multiplo di 32: WMMA carica 32 righe complete. */
struct CudaTensorCore {
    int device;
    size_t m,n,np,mp;
    int k,kp,tile_m,tile_k;
    size_t x_bytes,y_bytes;
    __half *dA_raw,*dA,*dX_raw,*dX;
    float *dY;
    cudaStream_t stream;
    cudaEvent_t ev[5];  /* H2D X, pack X, MMA, D2H Y. */
};

static void error_status(char *text, size_t len, const char *op, cudaError_t status)
{
    if (text && len) std::snprintf(text,len,"%s: %s",op,cudaGetErrorString(status));
}
static int blocks_for(size_t count)
{
    size_t n=(count+255u)/256u;
    return (int)(n>65535u?65535u:n);
}

extern "C" void cuda_tensor_core_destroy(CudaTensorCore *p)
{
    if (!p) return;
    (void)cudaSetDevice(p->device);
    for (int i=0;i<5;i++) if (p->ev[i]) (void)cudaEventDestroy(p->ev[i]);
    if (p->stream) (void)cudaStreamDestroy(p->stream);
    if (p->dA_raw) (void)cudaFree(p->dA_raw);
    if (p->dA) (void)cudaFree(p->dA);
    if (p->dX_raw) (void)cudaFree(p->dX_raw);
    if (p->dX) (void)cudaFree(p->dX);
    if (p->dY) (void)cudaFree(p->dY);
    std::free(p);
}

extern "C" CudaTensorCore *cuda_tensor_core_create(size_t m,size_t n,int k,
                    const uint16_t *A,int device,int tile_m,int tile_k,
                    double *h2d_a_s,double *pad_a_s,
                    char *error,size_t capacity)
{
    if (error && capacity) error[0]='\0';
    if (!A || !h2d_a_s || !pad_a_s || !m || !n || k<1 || device<0 ||
        !((tile_m==32 && tile_k==8) || (tile_m==16 && tile_k==16) ||
          (tile_m==8 && tile_k==32)) ||
        m>SIZE_MAX-31u || n>SIZE_MAX-15u) {
        if (error && capacity) std::snprintf(error,capacity,"Parametri Tensor Core non validi");
        return nullptr;
    }
    const size_t mp=((m+31u)/32u)*32u;
    const size_t np=((n+15u)/16u)*16u;
    const size_t kp=(((size_t)k+31u)/32u)*32u;
    if (np > INT_MAX || kp > INT_MAX ||
        mp > SIZE_MAX/np || np>SIZE_MAX/kp || m>SIZE_MAX/n ||
        n>SIZE_MAX/(size_t)k || m>SIZE_MAX/(size_t)k ||
        mp*np > SIZE_MAX/sizeof(__half) || np*kp > SIZE_MAX/sizeof(__half) ||
        m*n > SIZE_MAX/sizeof(__half) || n*(size_t)k>SIZE_MAX/sizeof(__half) ||
        m*(size_t)k>SIZE_MAX/sizeof(float) ||
        mp/32u > UINT_MAX || kp/8u > UINT_MAX) {
        if (error && capacity) std::snprintf(error,capacity,"Dimensioni Tensor Core troppo grandi");
        return nullptr;
    }
    CudaTensorCore *p=(CudaTensorCore *)std::calloc(1,sizeof(*p));
    if (!p) {
        if (error && capacity) std::snprintf(error,capacity,"Memoria host insufficiente");
        return nullptr;
    }
    p->tile_m=tile_m; p->tile_k=tile_k;
    p->device=device; p->m=m; p->n=n; p->mp=mp; p->np=np; p->k=k; p->kp=(int)kp;
    p->x_bytes=n*(size_t)k*sizeof(__half);
    p->y_bytes=m*(size_t)k*sizeof(float);
    cudaDeviceProp props={};
    cudaError_t status;
#define INIT(call) do {status=(call); if(status!=cudaSuccess) {error_status(error,capacity,#call,status);goto failed;}}while(0)
    INIT(cudaSetDevice(device));
    INIT(cudaGetDeviceProperties(&props,device));
    if (props.major*10+props.minor < 75) {
        if (error && capacity) std::snprintf(error,capacity,"WMMA richiede GPU SM 75 o superiore");
        goto failed;
    }
    INIT(cudaStreamCreateWithFlags(&p->stream,cudaStreamNonBlocking));
    for (int i=0;i<5;i++) INIT(cudaEventCreate(&p->ev[i]));
    INIT(cudaMalloc((void **)&p->dA_raw,m*n*sizeof(__half)));
    INIT(cudaMalloc((void **)&p->dA,mp*np*sizeof(__half)));
    INIT(cudaMalloc((void **)&p->dX_raw,p->x_bytes));
    INIT(cudaMalloc((void **)&p->dX,np*kp*sizeof(__half)));
    INIT(cudaMalloc((void **)&p->dY,p->y_bytes));
    INIT(cudaEventRecord(p->ev[0],p->stream));
    INIT(cudaMemcpyAsync(p->dA_raw,A,m*n*sizeof(__half),cudaMemcpyHostToDevice,p->stream));
    INIT(cudaEventRecord(p->ev[1],p->stream));
    pad_a<<<blocks_for(mp*np),256,0,p->stream>>>(m,n,np,p->dA_raw,p->dA);
    INIT(cudaGetLastError());
    /* Azzeriamo le righe di padding: WMMA le legge anche nell'ultimo tile. */
    if (mp>m) INIT(cudaMemsetAsync(p->dA+m*np,0,(mp-m)*np*sizeof(__half),p->stream));
    INIT(cudaEventRecord(p->ev[2],p->stream));
    INIT(cudaEventSynchronize(p->ev[2]));
    {
        float t1=0.0f,t2=0.0f;
        INIT(cudaEventElapsedTime(&t1,p->ev[0],p->ev[1]));
        INIT(cudaEventElapsedTime(&t2,p->ev[1],p->ev[2]));
        *h2d_a_s=(double)t1/1e3; *pad_a_s=(double)t2/1e3;
    }
#undef INIT
    return p;
failed:
#undef INIT
    cuda_tensor_core_destroy(p);
    return nullptr;
}

extern "C" int cuda_tensor_core_run(CudaTensorCore *p,const uint16_t *X,float *Y,
               double *h2d_s,double *pad_x_s,double *kernel_s,double *d2h_s,
               char *error,size_t capacity)
{
    if (error && capacity) error[0]='\0';
    if (!p || !X || !Y || !h2d_s || !pad_x_s || !kernel_s || !d2h_s) {
        if (error && capacity) std::snprintf(error,capacity,"Argomenti Tensor Core nulli");
        return 0;
    }
    cudaError_t status;
#define RUN(call) do {status=(call);if(status!=cudaSuccess){error_status(error,capacity,#call,status);return 0;}}while(0)
    RUN(cudaSetDevice(p->device));
    RUN(cudaEventRecord(p->ev[0],p->stream));
    RUN(cudaMemcpyAsync(p->dX_raw,X,p->x_bytes,cudaMemcpyHostToDevice,p->stream));
    RUN(cudaEventRecord(p->ev[1],p->stream));
    pack_x<<<blocks_for(p->np*(size_t)p->kp),256,0,p->stream>>>(p->n,p->k,p->kp,p->np,p->dX_raw,p->dX);
    RUN(cudaGetLastError());
    RUN(cudaEventRecord(p->ev[2],p->stream));
    dim3 grid((unsigned)((p->m+(size_t)p->tile_m-1u)/(size_t)p->tile_m),
              (unsigned)(((size_t)p->k+(size_t)p->tile_k-1u)/(size_t)p->tile_k));
    if (p->tile_m==32)
        tensor_core_wmma<32,8><<<grid,32,0,p->stream>>>(p->m,p->n,p->k,p->np,p->dA,p->dX,p->dY);
    else if (p->tile_m==16)
        tensor_core_wmma<16,16><<<grid,32,0,p->stream>>>(p->m,p->n,p->k,p->np,p->dA,p->dX,p->dY);
    else
        tensor_core_wmma<8,32><<<grid,32,0,p->stream>>>(p->m,p->n,p->k,p->np,p->dA,p->dX,p->dY);
    RUN(cudaGetLastError());
    RUN(cudaEventRecord(p->ev[3],p->stream));
    RUN(cudaMemcpyAsync(Y,p->dY,p->y_bytes,cudaMemcpyDeviceToHost,p->stream));
    RUN(cudaEventRecord(p->ev[4],p->stream));
    RUN(cudaEventSynchronize(p->ev[4]));
    float v1=0.0f,v2=0.0f,v3=0.0f,v4=0.0f;
    RUN(cudaEventElapsedTime(&v1,p->ev[0],p->ev[1]));
    RUN(cudaEventElapsedTime(&v2,p->ev[1],p->ev[2]));
    RUN(cudaEventElapsedTime(&v3,p->ev[2],p->ev[3]));
    RUN(cudaEventElapsedTime(&v4,p->ev[3],p->ev[4]));
    *h2d_s=(double)v1/1e3;
    *pad_x_s=(double)v2/1e3;
    *kernel_s=(double)v3/1e3;
    *d2h_s=(double)v4/1e3;
#undef RUN
    return 1;
}
