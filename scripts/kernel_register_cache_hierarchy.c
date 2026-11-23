#include "kernel.h"
#include <string.h>

/* Esperimento di tiling gerarchico per A(m,n) * X(n,k), con k <= 32.
   L3 -> L2 -> L1 indica l'ordine di attraversamento dei pannelli: i dati
   restano nei buffer originali e sono le cache hardware a gestirne la
   residenza. I budget nominali non garantiscono che i pannelli entrino
   effettivamente in cache, in particolare nella L3 condivisa tra core.

   Le dimensioni di default descrivono 32 KiB (L1), 1 MiB (L2),
   13.75 MiB (L3) al k=32, contando A + X + accumulatori. Poiche' L3
   e' per socket e non per core, l'esperimento L3 non e' capacity-aware
   rispetto al numero di thread: e' intenzionalmente una prova teorica.
   L'implementazione monolivello e' preservata in kernel_register_cache.c.
 */
#ifndef MV_HIER_L1_M
#define MV_HIER_L1_M 32
#endif
#ifndef MV_HIER_L1_N
#define MV_HIER_L1_N 48
#endif
#ifndef MV_HIER_L2_M
#define MV_HIER_L2_M 64
#endif
#ifndef MV_HIER_L2_N
#define MV_HIER_L2_N 1344
#endif
#ifndef MV_HIER_L3_M
#define MV_HIER_L3_M 64
#endif
#ifndef MV_HIER_L3_N
#define MV_HIER_L3_N 18752
#endif

#if MV_HIER_L1_M < 4 || MV_HIER_L1_M % 4 != 0 || \
    MV_HIER_L1_M > 64 || MV_HIER_L1_M > MV_HIER_L2_M || MV_HIER_L2_M > MV_HIER_L3_M || \
    MV_HIER_L1_N < 1 || MV_HIER_L1_N > MV_HIER_L2_N || \
    MV_HIER_L2_N > MV_HIER_L3_N || MV_HIER_L3_M < 1
#error "Hierarchical tiles must satisfy L1 <= L2 <= L3 on both axes, and L1_M multiple of 4"
#endif

#if defined(__AVX512F__) && defined(__FMA__)
#include <immintrin.h>

static inline __mmask8 hier_mask(int rem)
{
    return (__mmask8)((1u << (unsigned)rem) - 1u);
}

#define HIER_DECL_1(R) __m512d s##R##_0 = _mm512_maskz_loadu_pd(mask0,acc[(rb)+(R)]);
#define HIER_DECL_2(R) HIER_DECL_1(R) __m512d s##R##_1 = _mm512_maskz_loadu_pd(mask1,acc[(rb)+(R)]+8);
#define HIER_DECL_3(R) HIER_DECL_2(R) __m512d s##R##_2 = _mm512_maskz_loadu_pd(mask2,acc[(rb)+(R)]+16);
#define HIER_DECL_4(R) HIER_DECL_3(R) __m512d s##R##_3 = _mm512_maskz_loadu_pd(mask3,acc[(rb)+(R)]+24);

#define HIER_STEP_1(R) \
    const __m512d av##R = _mm512_set1_pd(A[(first1+rb+(R))*n+j]); \
    s##R##_0 = _mm512_fmadd_pd(av##R,x0,s##R##_0);
#define HIER_STEP_2(R) HIER_STEP_1(R) s##R##_1 = _mm512_fmadd_pd(av##R,x1,s##R##_1);
#define HIER_STEP_3(R) HIER_STEP_2(R) s##R##_2 = _mm512_fmadd_pd(av##R,x2,s##R##_2);
#define HIER_STEP_4(R) HIER_STEP_3(R) s##R##_3 = _mm512_fmadd_pd(av##R,x3,s##R##_3);

#define HIER_SAVE_1(R) _mm512_mask_storeu_pd(acc[(rb)+(R)],mask0,s##R##_0);
#define HIER_SAVE_2(R) HIER_SAVE_1(R) _mm512_mask_storeu_pd(acc[(rb)+(R)]+8,mask1,s##R##_1);
#define HIER_SAVE_3(R) HIER_SAVE_2(R) _mm512_mask_storeu_pd(acc[(rb)+(R)]+16,mask2,s##R##_2);
#define HIER_SAVE_4(R) HIER_SAVE_3(R) _mm512_mask_storeu_pd(acc[(rb)+(R)]+24,mask3,s##R##_3);

#define HIER_X_1 const __m512d x0=_mm512_maskz_loadu_pd(mask0,x);
#define HIER_X_2 HIER_X_1 const __m512d x1=_mm512_maskz_loadu_pd(mask1,x+8);
#define HIER_X_3 HIER_X_2 const __m512d x2=_mm512_maskz_loadu_pd(mask2,x+16);
#define HIER_X_4 HIER_X_3 const __m512d x3=_mm512_maskz_loadu_pd(mask3,x+24);

#define HIER_C4(OP) OP(0) OP(1) OP(2) OP(3)

static void hier_tail(size_t first1, size_t rb, size_t rem,
                      size_t n, size_t nb, size_t nend, int k,
                      const double *restrict A, const double *restrict X,
                      double acc[MV_HIER_L1_M][32])
{
    for (size_t r=rb;r<rb+rem;++r) {
        double *restrict y=acc[r];
        for (size_t j=nb;j<nend;++j) {
            const double av=A[(first1+r)*n+j];
            const double *restrict x=X+j*(size_t)k;
            #pragma omp simd
            for (int c=0;c<k;++c) y[c]+=av*x[c];
        }
    }
}

/* La gerarchia e' su entrambi gli assi M e N. Ogni thread possiede un
   tile di righe L3; al suo interno visita tutti i tile L2, quindi L1.
   Gli accumulatori sopravvivono ai tile N e sono scritti una sola volta.
   In particolare non abbiamo accessi concorrenti allo stesso Y.
   I limiti utilizzano differenze, evitando overflow sugli indici finali. */
#define DEFINE_HIER(FUNC, VECS) \
static void FUNC(size_t m,size_t n,int k, \
                 const double *restrict A,const double *restrict X,double *restrict Y) \
{ \
    const size_t width=(size_t)k; \
    const __mmask8 mask0=hier_mask(k<8?k:8); \
    const __mmask8 mask1 __attribute__((unused)) = k>8?hier_mask(k-8<8?k-8:8):0; \
    const __mmask8 mask2 __attribute__((unused)) = k>16?hier_mask(k-16<8?k-16:8):0; \
    const __mmask8 mask3 __attribute__((unused)) = k>24?hier_mask(k-24<8?k-24:8):0; \
    _Pragma("omp parallel for schedule(static)") \
    for (size_t first3=0;first3<m;first3+=MV_HIER_L3_M) { \
        const size_t end3=m-first3<MV_HIER_L3_M?m:first3+MV_HIER_L3_M; \
        for (size_t first2=first3;first2<end3;first2+=MV_HIER_L2_M) { \
            const size_t end2=end3-first2<MV_HIER_L2_M?end3:first2+MV_HIER_L2_M; \
            for (size_t first1=first2;first1<end2;first1+=MV_HIER_L1_M) { \
                const size_t rows=end2-first1<MV_HIER_L1_M?end2-first1:MV_HIER_L1_M; \
                _Alignas(64) double acc[MV_HIER_L1_M][32]; \
                for (size_t r=0;r<rows;++r) \
                    for (int c=0;c<k;++c) acc[r][c]=0.0; \
                for (size_t nb3=0;nb3<n;nb3+=MV_HIER_L3_N) { \
                    const size_t ne3=n-nb3<MV_HIER_L3_N?n:nb3+MV_HIER_L3_N; \
                    for (size_t nb2=nb3;nb2<ne3;nb2+=MV_HIER_L2_N) { \
                        const size_t ne2=ne3-nb2<MV_HIER_L2_N?ne3:nb2+MV_HIER_L2_N; \
                        for (size_t nb=nb2;nb<ne2;nb+=MV_HIER_L1_N) { \
                            const size_t end=ne2-nb<MV_HIER_L1_N?ne2:nb+MV_HIER_L1_N; \
                            for (size_t rb=0;rb<rows;rb+=4) { \
                                if (rows-rb<4) { \
                                    hier_tail(first1,rb,rows-rb,n,nb,end,k,A,X,acc); \
                                    continue; \
                                } \
                                HIER_C4(HIER_DECL_##VECS) \
                                for (size_t j=nb;j<end;++j) { \
                                    const double *restrict x=X+j*width; \
                                    HIER_X_##VECS \
                                    HIER_C4(HIER_STEP_##VECS) \
                                } \
                                HIER_C4(HIER_SAVE_##VECS) \
                            } \
                        } \
                    } \
                } \
                for (size_t r=0;r<rows;++r) \
                    memcpy(Y+(first1+r)*width,acc[r],width*sizeof(double)); \
            } \
        } \
    } \
}

DEFINE_HIER(hier_1v,1)
DEFINE_HIER(hier_2v,2)
DEFINE_HIER(hier_3v,3)
DEFINE_HIER(hier_4v,4)

void kernel_register_tiled_cache_hierarchy(size_t m,size_t n,int k,
                                           const double *A,const double *X,double *Y)
{
    if (k<=8) hier_1v(m,n,k,A,X,Y);
    else if (k<=16) hier_2v(m,n,k,A,X,Y);
    else if (k<=24) hier_3v(m,n,k,A,X,Y);
    else if (k<=32) hier_4v(m,n,k,A,X,Y);
    else kernel_register_tiled(m,n,k,A,X,Y);
}

#else
void kernel_register_tiled_cache_hierarchy(size_t m,size_t n,int k,
                                           const double *A,const double *X,double *Y)
{
    kernel_register_tiled(m,n,k,A,X,Y);
}
#endif
