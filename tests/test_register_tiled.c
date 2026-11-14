#include "kernel.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Regressione indipendente dal launcher MPI per il microkernel registri.
   Esegue il nuovo kernel due volte, controllando anche le sentinelle.
   Non usiamo assert(): i test devono funzionare anche in Release. */
static int verify(size_t m, size_t n, int k)
{
    const size_t a_count = m*n, x_count = n*(size_t)k;
    const size_t y_count = m*(size_t)k;
    double *A = malloc(a_count*sizeof(double));
    double *X = malloc(x_count*sizeof(double));
    double *ref = malloc(y_count*sizeof(double));
    double *Y = malloc((y_count+1)*sizeof(double));
    if (!A || !X || !ref || !Y) {
        fprintf(stderr,"Allocazione fallita\n");
        free(A);free(X);free(ref);free(Y);
        return 0;
    }
    for (size_t i=0;i<a_count;++i) A[i] = ((double)((i*13+11)%73)-36.0)/73.0;
    for (size_t i=0;i<x_count;++i) X[i] = ((double)((i*19+7)%83)-41.0)/83.0;
    serial_compute(m,n,k,A,X,ref);
    int good=1;
    for (int repeat=0;repeat<2 && good;++repeat) {
        for (size_t z=0;z<y_count;++z) Y[z]=123456.0;
        Y[y_count]=-987654.0;
        kernel_compute(KERNEL_REGISTER_TILED,m,n,k,A,X,Y);
        if (Y[y_count]!=-987654.0) {
            fprintf(stderr,"Sentinella alterata: m=%zu n=%zu k=%d\n",m,n,k);
            good=0;
        }
        for (size_t z=0;z<y_count && good;++z) {
            if (!isfinite(Y[z]) || fabs(Y[z]-ref[z]) > 1e-11+2e-12*fabs(ref[z])) {
                fprintf(stderr,"Valore errato: m=%zu n=%zu k=%d z=%zu got=%g expected=%g\n",
                        m,n,k,z,Y[z],ref[z]);
                good=0;
            }
        }
    }
    free(A);free(X);free(ref);free(Y);
    return good;
}

int main(void)
{
    const size_t ms[]={1,2,3,5,6,7,8,9,11,12,13,15,16,17,23,24,25};
    const size_t ns[]={1,2,7,8,63,64,127,128,255,256,257};
    const int ks[]={1,2,3,6,7,8,9,15,16,17,20,23,24,25,31,32,33,65};
    size_t cases=0;
    for (size_t im=0;im<sizeof(ms)/sizeof(*ms);++im)
        for (size_t in=0;in<sizeof(ns)/sizeof(*ns);++in)
            for (size_t ik=0;ik<sizeof(ks)/sizeof(*ks);++ik) {
                if (!verify(ms[im],ns[in],ks[ik])) return 1;
                ++cases;
            }
    printf("PASS: %zu casi x 2 invocazioni register_tiled\n",cases);
    return 0;
}
