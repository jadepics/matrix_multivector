#include "kernel.h"

/* Transposed Dot Multiacc esteso a 2/4 righe di A (punto 2).
   XT e' k x n: per ciascun blocco di quattro colonne carichiamo
   ogni vettore XT una sola volta per 2 o 4 righe di A.
   I prodotti scalari si accumulano in registri SIMD fino al termine N.
   Gestione esplicita di N%8, k%4 e degli ultimi gruppi di righe.
   Le implementazioni precedenti rimangono disponibili e invariate. */
#if defined(__AVX512F__) && defined(__FMA__)
#include <immintrin.h>

#define TR2(OP) OP(0) OP(1)
#define TR4(OP) TR2(OP) OP(2) OP(3)
#define TD_DECL(R) \
    __m512d s##R##0=_mm512_setzero_pd(),s##R##1=_mm512_setzero_pd(); \
    __m512d s##R##2=_mm512_setzero_pd(),s##R##3=_mm512_setzero_pd();
#define TD_STEP(R) \
    const __m512d av##R=_mm512_loadu_pd(A+(first+(R))*n+j); \
    s##R##0=_mm512_fmadd_pd(av##R,x0,s##R##0); \
    s##R##1=_mm512_fmadd_pd(av##R,x1,s##R##1); \
    s##R##2=_mm512_fmadd_pd(av##R,x2,s##R##2); \
    s##R##3=_mm512_fmadd_pd(av##R,x3,s##R##3);
#define TD_MASK_STEP(R) \
    const __m512d av##R=_mm512_maskz_loadu_pd(mask,A+(first+(R))*n+j); \
    s##R##0=_mm512_fmadd_pd(av##R,x0,s##R##0); \
    s##R##1=_mm512_fmadd_pd(av##R,x1,s##R##1); \
    s##R##2=_mm512_fmadd_pd(av##R,x2,s##R##2); \
    s##R##3=_mm512_fmadd_pd(av##R,x3,s##R##3);
#define TD_SAVE(R) \
    double *restrict yr##R=Y+(first+(R))*(size_t)k+c; \
    yr##R[0]=_mm512_reduce_add_pd(s##R##0); \
    if (cols>1) yr##R[1]=_mm512_reduce_add_pd(s##R##1); \
    if (cols>2) yr##R[2]=_mm512_reduce_add_pd(s##R##2); \
    if (cols>3) yr##R[3]=_mm512_reduce_add_pd(s##R##3);

/* Quando m non e' multiplo del gruppo, usare prodotti scalari individuali
   vettorizzati sullo stesso N: nessun fork OpenMP annidato. */
static void td_tail(size_t first,size_t m,size_t n,int k,
                    const double *restrict A,const double *restrict XT,
                    double *restrict Y)
{
    for (size_t i=first;i<m;++i) {
        for (int c=0;c<k;++c) {
            double s=0.0;
            const double *restrict a=A+i*n;
            const double *restrict x=XT+(size_t)c*n;
            #pragma omp simd reduction(+:s)
            for (size_t j=0;j<n;++j) s+=a[j]*x[j];
            Y[i*(size_t)k+(size_t)c]=s;
        }
    }
}

#define DEFINE_TD(FUNC,ROWS,ROWWORK) \
static void FUNC(size_t m,size_t n,int k, \
                 const double *restrict A,const double *restrict XT,double *restrict Y) \
{ \
    const size_t groups=m/ROWS+(m%ROWS!=0); \
    _Pragma("omp parallel for schedule(static)") \
    for (size_t group=0;group<groups;++group) { \
        const size_t first=group*ROWS; \
        if (m-first<ROWS) { \
            td_tail(first,m,n,k,A,XT,Y); \
            continue; \
        } \
        for (int c=0;c<k;c+=4) { \
            const int cols=k-c<4?k-c:4; \
            ROWWORK(TD_DECL) \
            size_t j=0; \
            for (;n-j>=8;j+=8) { \
                const __m512d x0=_mm512_loadu_pd(XT+(size_t)c*n+j); \
                const __m512d x1=cols>1?_mm512_loadu_pd(XT+((size_t)c+1)*n+j):_mm512_setzero_pd(); \
                const __m512d x2=cols>2?_mm512_loadu_pd(XT+((size_t)c+2)*n+j):_mm512_setzero_pd(); \
                const __m512d x3=cols>3?_mm512_loadu_pd(XT+((size_t)c+3)*n+j):_mm512_setzero_pd(); \
                ROWWORK(TD_STEP) \
            } \
            if (j<n) { \
                const __mmask8 mask=(__mmask8)((1u<<(unsigned)(n-j))-1u); \
                const __m512d x0=_mm512_maskz_loadu_pd(mask,XT+(size_t)c*n+j); \
                const __m512d x1=cols>1?_mm512_maskz_loadu_pd(mask,XT+((size_t)c+1)*n+j):_mm512_setzero_pd(); \
                const __m512d x2=cols>2?_mm512_maskz_loadu_pd(mask,XT+((size_t)c+2)*n+j):_mm512_setzero_pd(); \
                const __m512d x3=cols>3?_mm512_maskz_loadu_pd(mask,XT+((size_t)c+3)*n+j):_mm512_setzero_pd(); \
                ROWWORK(TD_MASK_STEP) \
            } \
            ROWWORK(TD_SAVE) \
        } \
    } \
}

DEFINE_TD(td_avx2rows,2,TR2)
DEFINE_TD(td_avx4rows,4,TR4)

void kernel_transposed_multirow2(size_t m,size_t n,int k,
                                 const double *A,const double *XT,double *Y)
{
    td_avx2rows(m,n,k,A,XT,Y);
}
void kernel_transposed_multirow4(size_t m,size_t n,int k,
                                 const double *A,const double *XT,double *Y)
{
    td_avx4rows(m,n,k,A,XT,Y);
}
#else
/* Fallback C11: stesso ordine dimensionale, senza intrinsics AVX-512. */
static void td_portable(size_t m,size_t n,int k,size_t group_rows,
                        const double *restrict A,const double *restrict XT,
                        double *restrict Y)
{
    const size_t groups=m/group_rows+(m%group_rows!=0);
    #pragma omp parallel for schedule(static)
    for (size_t g=0;g<groups;++g) {
        const size_t first=g*group_rows;
        const size_t rows=m-first<group_rows?m-first:group_rows;
        for (int c=0;c<k;c+=4) {
            const int cols=k-c<4?k-c:4;
            double sums[4][4]={{0.0}};
            for (size_t j=0;j<n;++j) {
                double x[4];
                for (int t=0;t<cols;++t) x[t]=XT[((size_t)c+(size_t)t)*n+j];
                for (size_t r=0;r<rows;++r) {
                    const double av=A[(first+r)*n+j];
                    for (int t=0;t<cols;++t) sums[r][t]+=av*x[t];
                }
            }
            for (size_t r=0;r<rows;++r)
                for (int t=0;t<cols;++t)
                    Y[(first+r)*(size_t)k+(size_t)c+(size_t)t]=sums[r][t];
        }
    }
}
void kernel_transposed_multirow2(size_t m,size_t n,int k,
                                 const double *A,const double *XT,double *Y)
{
    td_portable(m,n,k,2,A,XT,Y);
}
void kernel_transposed_multirow4(size_t m,size_t n,int k,
                                 const double *A,const double *XT,double *Y)
{
    td_portable(m,n,k,4,A,XT,Y);
}
#endif
