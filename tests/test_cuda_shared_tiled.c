#include "cuda_shared_tiled.h"
#include "kernel.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Confronto FP64, code lungo tutti gli assi, ripetizione su context persistente.
   Ogni candidato del tuning viene provato almeno su un k non multiplo di BK. */
static int check_case(size_t m, size_t n, int k, int bm, int bn, int bk)
{
    const size_t ac=m*n, xc=n*(size_t)k, yc=m*(size_t)k;
    double *A=malloc(ac*sizeof(double));
    double *X=malloc(xc*sizeof(double));
    double *Y=malloc((yc+1)*sizeof(double));
    double *reference=malloc(yc*sizeof(double));
    if (!A || !X || !Y || !reference) {
        free(A); free(X); free(Y); free(reference); return 0;
    }
    for (size_t i=0; i<m; ++i)
        for (size_t j=0; j<n; ++j)
            A[i*n+j]=(double)((int)((i*13+j*7)%23)-11)/19.0;
    for (size_t j=0; j<n; ++j)
        for (int c=0; c<k; ++c)
            X[j*(size_t)k+(size_t)c]=(double)((int)((j*11+(size_t)c*5)%29)-14)/17.0;
    serial_compute(m,n,k,A,X,reference);
    char error[512]={0};
    CudaSharedTiled *ctx=cuda_shared_tiled_create(m,n,k,A,0,bm,bn,bk,error,sizeof(error));
    if (!ctx) {
        fprintf(stderr,"Shared tiled: create failed BM=%d BN=%d BK=%d: %s\n",
                bm,bn,bk,error);
        free(A); free(X); free(Y); free(reference); return 0;
    }
    int ok=1;
    for (int rep=0; rep<2 && ok; ++rep) {
        Y[yc]=1234567.0;
        double h2d=0,kernel=0,d2h=0;
        if (!cuda_shared_tiled_run(ctx,X,Y,&h2d,&kernel,&d2h,error,sizeof(error))) {
            fprintf(stderr,"Shared tiled: run failed: %s\n",error);
            ok=0; break;
        }
        if (!isfinite(h2d) || !isfinite(kernel) || !isfinite(d2h) ||
            h2d<0 || kernel<0 || d2h<0 || Y[yc]!=1234567.0) ok=0;
        for (size_t i=0; i<yc && ok; ++i) {
            const double delta=fabs(Y[i]-reference[i]);
            if (!isfinite(Y[i]) || delta>1e-11+1e-10*fabs(reference[i])) {
                fprintf(stderr,"Shared tiled mismatch m=%zu n=%zu k=%d BM=%d BN=%d BK=%d "
                               "index=%zu expected=%.17g got=%.17g\n",
                        m,n,k,bm,bn,bk,i,reference[i],Y[i]);
                ok=0;
            }
        }
    }
    cuda_shared_tiled_destroy(ctx);
    free(A); free(X); free(Y); free(reference);
    return ok;
}

int main(void)
{
    const struct {int bm,bn,bk;} tiles[] = {
        {16,32,4}, {16,32,8}, {16,64,8}, {32,64,8}, {16,32,16}
    };
    const struct {size_t m,n; int k;} cases[] = {
        {1,1,1}, {7,5,3}, {11,17,6}, {17,33,8},
        {33,65,13}, {35,127,20}, {3,129,32}, {37,131,37},
        {5,258,65}
    };
    for (size_t t=0; t<sizeof(tiles)/sizeof(tiles[0]); ++t)
        for (size_t i=0; i<sizeof(cases)/sizeof(cases[0]); ++i)
            if (!check_case(cases[i].m,cases[i].n,cases[i].k,
                            tiles[t].bm,tiles[t].bn,tiles[t].bk))
                return EXIT_FAILURE;
    puts("CUDA Shared tiled: 45 casi x 2 iterazioni PASS");
    return EXIT_SUCCESS;
}
