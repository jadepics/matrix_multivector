#include "kernel.h"
#include <string.h>

/* Cache tiling indipendente dal Register Tiled originale (punto 4).
   Per pannello di MV_CACHE_TILE_M righe elaboriamo blocchi N di
   MV_CACHE_TILE_N elementi. Le somme parziali restano in un buffer
   thread-local contiguo (dimensione <= M_tile*32*8) e Y viene scritto
   una sola volta a fine pannello. Il tile riusa X tra gruppi di righe.
   Non si assume che il pannello risieda sempre in L1: e' un'ipotesi
   da misurare sul server. Per k>32 riutilizziamo Register Tiled. */
#ifndef MV_CACHE_TILE_M
#define MV_CACHE_TILE_M 16
#endif
#ifndef MV_CACHE_TILE_N
#define MV_CACHE_TILE_N 64
#endif
#if MV_CACHE_TILE_M < 4 || MV_CACHE_TILE_M > 64 || MV_CACHE_TILE_M % 4 != 0 || MV_CACHE_TILE_N < 1
#error "MV_CACHE_TILE_M richiede multipli di 4 tra 4 e 64, MV_CACHE_TILE_N > 0"
#endif

#if defined(__AVX512F__) && defined(__FMA__)
#include <immintrin.h>

static inline __mmask8 cache_mask(int rem)
{
    return (__mmask8)((1u << (unsigned)rem) - 1u);
}

/* I quattro gruppi di accumulatori sono nominati esplicitamente:
   questo evita array di zmm indicizzati nel loop interno. */
#define CACHE_DECL_1(R) __m512d s##R##_0 = _mm512_maskz_loadu_pd(mask0,acc[(rb)+(R)]);
#define CACHE_DECL_2(R) CACHE_DECL_1(R) __m512d s##R##_1 = _mm512_maskz_loadu_pd(mask1,acc[(rb)+(R)]+8);
#define CACHE_DECL_3(R) CACHE_DECL_2(R) __m512d s##R##_2 = _mm512_maskz_loadu_pd(mask2,acc[(rb)+(R)]+16);
#define CACHE_DECL_4(R) CACHE_DECL_3(R) __m512d s##R##_3 = _mm512_maskz_loadu_pd(mask3,acc[(rb)+(R)]+24);

#define CACHE_STEP_1(R) \
    const __m512d av##R = _mm512_set1_pd(A[(first+rb+(R))*n+j]); \
    s##R##_0 = _mm512_fmadd_pd(av##R,x0,s##R##_0);
#define CACHE_STEP_2(R) CACHE_STEP_1(R) s##R##_1 = _mm512_fmadd_pd(av##R,x1,s##R##_1);
#define CACHE_STEP_3(R) CACHE_STEP_2(R) s##R##_2 = _mm512_fmadd_pd(av##R,x2,s##R##_2);
#define CACHE_STEP_4(R) CACHE_STEP_3(R) s##R##_3 = _mm512_fmadd_pd(av##R,x3,s##R##_3);

#define CACHE_SAVE_1(R) _mm512_mask_storeu_pd(acc[(rb)+(R)],mask0,s##R##_0);
#define CACHE_SAVE_2(R) CACHE_SAVE_1(R) _mm512_mask_storeu_pd(acc[(rb)+(R)]+8,mask1,s##R##_1);
#define CACHE_SAVE_3(R) CACHE_SAVE_2(R) _mm512_mask_storeu_pd(acc[(rb)+(R)]+16,mask2,s##R##_2);
#define CACHE_SAVE_4(R) CACHE_SAVE_3(R) _mm512_mask_storeu_pd(acc[(rb)+(R)]+24,mask3,s##R##_3);

#define CACHE_X_1 const __m512d x0=_mm512_maskz_loadu_pd(mask0,x);
#define CACHE_X_2 CACHE_X_1 const __m512d x1=_mm512_maskz_loadu_pd(mask1,x+8);
#define CACHE_X_3 CACHE_X_2 const __m512d x2=_mm512_maskz_loadu_pd(mask2,x+16);
#define CACHE_X_4 CACHE_X_3 const __m512d x3=_mm512_maskz_loadu_pd(mask3,x+24);

#define C4(OP) OP(0) OP(1) OP(2) OP(3)

/* Il percorso residuale vale solo per il pannello finale, non per i
   gruppi interi: non legge fuori da A o dalla memoria di Y. */
static void cache_tail(size_t first, size_t rb, size_t rem,
                       size_t n, size_t nb, size_t nend, int k,
                       const double *restrict A, const double *restrict X,
                       double acc[MV_CACHE_TILE_M][32])
{
    for (size_t r=rb;r<rb+rem;++r) {
        double *restrict y=acc[r];
        for (size_t j=nb;j<nend;++j) {
            const double av=A[(first+r)*n+j];
            const double *restrict x=X+j*(size_t)k;
            #pragma omp simd
            for (int c=0;c<k;++c) y[c]+=av*x[c];
        }
    }
}

#define DEFINE_CACHE(FUNC,VECS) \
static void FUNC(size_t m,size_t n,int k, \
                 const double *restrict A,const double *restrict X,double *restrict Y) \
{ \
    const size_t width=(size_t)k; \
    const __mmask8 mask0=cache_mask(k<8?k:8); \
    const __mmask8 mask1 __attribute__((unused)) = k>8?cache_mask(k-8<8?k-8:8):0; \
    const __mmask8 mask2 __attribute__((unused)) = k>16?cache_mask(k-16<8?k-16:8):0; \
    const __mmask8 mask3 __attribute__((unused)) = k>24?cache_mask(k-24<8?k-24:8):0; \
    _Pragma("omp parallel for schedule(static)") \
    for (size_t first=0;first<m;first+=MV_CACHE_TILE_M) { \
        const size_t rows=m-first<MV_CACHE_TILE_M?m-first:MV_CACHE_TILE_M; \
        _Alignas(64) double acc[MV_CACHE_TILE_M][32]; \
        for (size_t r=0;r<rows;++r) \
            for (int c=0;c<k;++c) acc[r][c]=0.0; \
        for (size_t nb=0;nb<n;nb+=MV_CACHE_TILE_N) { \
            const size_t end=n-nb<MV_CACHE_TILE_N?n:nb+MV_CACHE_TILE_N; \
            for (size_t rb=0;rb<rows;rb+=4) { \
                if (rows-rb<4) { \
                    cache_tail(first,rb,rows-rb,n,nb,end,k,A,X,acc); \
                    continue; \
                } \
                C4(CACHE_DECL_##VECS) \
                for (size_t j=nb;j<end;++j) { \
                    const double *restrict x=X+j*width; \
                    CACHE_X_##VECS \
                    C4(CACHE_STEP_##VECS) \
                } \
                C4(CACHE_SAVE_##VECS) \
            } \
        } \
        for (size_t r=0;r<rows;++r) \
            memcpy(Y+(first+r)*width,acc[r],width*sizeof(double)); \
    } \
}

DEFINE_CACHE(cache_1v,1)
DEFINE_CACHE(cache_2v,2)
DEFINE_CACHE(cache_3v,3)
DEFINE_CACHE(cache_4v,4)

void kernel_register_tiled_cache(size_t m,size_t n,int k,
                                 const double *A,const double *X,double *Y)
{
    if (k<=8) cache_1v(m,n,k,A,X,Y);
    else if (k<=16) cache_2v(m,n,k,A,X,Y);
    else if (k<=24) cache_3v(m,n,k,A,X,Y);
    else if (k<=32) cache_4v(m,n,k,A,X,Y);
    else kernel_register_tiled(m,n,k,A,X,Y);
}

#else
void kernel_register_tiled_cache(size_t m,size_t n,int k,
                                 const double *A,const double *X,double *Y)
{
    /* Fallback portabile, identico nei risultati al register tiled portabile. */
    kernel_register_tiled(m,n,k,A,X,Y);
}
#endif
