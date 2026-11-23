#include "kernel.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Test indipendente da MPI. Copertura di tutti i bordi AVX-512 (8 double),
   gruppi m=2/4/16, BN=64/256, BK=32, k residui e reinvocazione.
   La sentinella verifica l'assenza di scritture oltre Y. */
static int verify(size_t m,size_t n,int k,int variant)
{
    const size_t na=m*n, nx=n*(size_t)k, ny=m*(size_t)k;
    double *A=malloc(na*sizeof *A),*X=malloc(nx*sizeof *X);
    double *XT=malloc(nx*sizeof *XT),*ref=malloc(ny*sizeof *ref);
    double *Y=malloc((ny+2)*sizeof *Y);
    if (!A || !X || !XT || !ref || !Y) {
        fprintf(stderr,"Memoria insufficiente nel test\n");
        free(A);free(X);free(XT);free(ref);free(Y);
        return 0;
    }
    for (size_t i=0;i<na;++i) A[i]=((double)((i*29+17)%127)-63.0)/97.0;
    for (size_t i=0;i<nx;++i) X[i]=((double)((i*31+23)%131)-65.0)/71.0;
    /* Esercita anche piccole cancellazioni e zeri. */
    if ((m+n+(size_t)k)%3==0) {
        for (size_t i=0;i<na;i+=7) A[i]=0.0;
        for (size_t i=1;i<nx;i+=11) X[i]=-X[i];
    }
    serial_compute(m,n,k,A,X,ref);
    kernel_transpose_x(n,k,X,XT);
    const Kernel kernels[]={KERNEL_REGISTER_TILED_CACHE,
        KERNEL_REGISTER_TILED_CACHE_HIERARCHY,
        KERNEL_MULTIROW4_SIMD_BLOCKED_ACC,
        KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW2,
        KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW4};
    const Kernel ker=kernels[variant];
    const double *input=(variant>=3)?XT:X;
    int ok=1;
    for (int repeat=0;repeat<2 && ok;++repeat) {
        for (size_t i=0;i<ny+2;++i) Y[i]=123456.0;
        Y[ny]=-987654.0;Y[ny+1]=7654321.0;
        kernel_compute(ker,m,n,k,A,input,Y);
        if (Y[ny]!=-987654.0 || Y[ny+1]!=7654321.0) {
            fprintf(stderr,"Sentinella alterata: kernel=%s m=%zu n=%zu k=%d\n",
                    kernel_name(ker),m,n,k);
            ok=0;
        }
        for (size_t i=0;i<ny && ok;++i) {
            const double tolerance=1e-11+2e-11*fabs(ref[i]);
            if (!isfinite(Y[i]) || fabs(Y[i]-ref[i])>tolerance) {
                fprintf(stderr,"Errato: kernel=%s m=%zu n=%zu k=%d indice=%zu got=%.17g ref=%.17g\n",
                        kernel_name(ker),m,n,k,i,Y[i],ref[i]);
                ok=0;
            }
        }
    }
    free(A);free(X);free(XT);free(ref);free(Y);
    return ok;
}

int main(void)
{
    const size_t ms[]={1,2,3,4,5,7,8,9,15,16,17,31,32,33};
    const size_t ns[]={1,7,8,9,31,63,64,65,127,128,129,255,256,257};
    const int ks[]={1,2,3,4,6,7,8,9,15,16,17,20,23,24,25,31,32,33,65};
    size_t cases=0;
    for (size_t im=0;im<sizeof ms/sizeof ms[0];++im)
        for (size_t in=0;in<sizeof ns/sizeof ns[0];++in)
            for (size_t ik=0;ik<sizeof ks/sizeof ks[0];++ik)
                for (int v=0;v<5;++v) {
                    if (!verify(ms[im],ns[in],ks[ik],v)) return 1;
                    ++cases;
                }
    /* Attraversa anche lunghe riduzioni SIMD e tile N successivi. */
    const size_t long_ms[]={3,5,17};
    const size_t long_ns[]={511,2049,4097};
    const int long_ks[]={3,20,32,65};
    for (size_t im=0;im<sizeof long_ms/sizeof long_ms[0];++im)
        for (size_t in=0;in<sizeof long_ns/sizeof long_ns[0];++in)
            for (size_t ik=0;ik<sizeof long_ks/sizeof long_ks[0];++ik)
                for (int v=0;v<5;++v) {
                    if (!verify(long_ms[im],long_ns[in],long_ks[ik],v)) return 1;
                    ++cases;
                }
    /* Oltrepassa esplicitamente entrambi i bordi del tile L3 nominale:
       64 righe e 18752 colonne. Gli altri test coprono L1 e L2. */
    if (!verify(65,18753,32,1)) return 1;
    ++cases;
    printf("PASS: %zu casi x 2 invocazioni per 5 varianti memoria\n",cases);
    return 0;
}
