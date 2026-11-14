#include "cuda_block_per_row.h"
#include "kernel.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Ogni caso include input deterministici, due chiamate sullo stesso contesto
   e una sentinella oltre Y per rilevare scritture fuori dai limiti. */
static int check_case(size_t m, size_t n, int k, int threads)
{
    size_t a_count=m*n, x_count=n*(size_t)k, y_count=m*(size_t)k;
    double *A=malloc(a_count*sizeof(double));
    double *X=malloc(x_count*sizeof(double));
    double *Y=malloc((y_count+1)*sizeof(double));
    double *reference=malloc(y_count*sizeof(double));
    if (!A || !X || !Y || !reference) {
        fprintf(stderr,"Allocazione fallita\n");
        free(A); free(X); free(Y); free(reference);
        return 0;
    }
    for (size_t i=0; i<m; ++i)
        for (size_t j=0; j<n; ++j)
            A[i*n+j]=(double)((int)((i*13+j*7)%23)-11)/19.0;
    for (size_t j=0; j<n; ++j)
        for (int c=0; c<k; ++c)
            X[j*(size_t)k+(size_t)c]=(double)((int)((j*11+(size_t)c*5)%29)-14)/17.0;
    serial_compute(m,n,k,A,X,reference);
    char err[512]={0};
    CudaBlockPerRow *ctx=cuda_block_per_row_create(m,n,k,A,0,threads,err,sizeof(err));
    if (!ctx) {
        fprintf(stderr,"Block per row: create: %s\n",err);
        free(A); free(X); free(Y); free(reference);
        return 0;
    }
    int ok=1;
    for (int repeat=0; repeat<2 && ok; ++repeat) {
        Y[y_count]=1234567.0;
        double h2d=0.0,kernel=0.0,d2h=0.0;
        if (!cuda_block_per_row_run(ctx,X,Y,&h2d,&kernel,&d2h,err,sizeof(err))) {
            fprintf(stderr,"Block per row: run: %s\n",err);
            ok=0; break;
        }
        if (!isfinite(h2d) || !isfinite(kernel) || !isfinite(d2h) ||
            h2d<0.0 || kernel<0.0 || d2h<0.0 || Y[y_count]!=1234567.0) ok=0;
        for (size_t i=0; i<y_count && ok; ++i) {
            double difference=fabs(Y[i]-reference[i]);
            if (!isfinite(Y[i]) || difference>1e-11+1e-10*fabs(reference[i])) {
                fprintf(stderr,"Block per row: mismatch m=%zu n=%zu k=%d threads=%d "
                               "index=%zu expected=%.17g obtained=%.17g\n",
                        m,n,k,threads,i,reference[i],Y[i]);
                ok=0;
            }
        }
    }
    cuda_block_per_row_destroy(ctx);
    free(A); free(X); free(Y); free(reference);
    return ok;
}

int main(void)
{
    const struct {size_t m,n; int k,threads;} cases[] = {
        {1,1,1,128}, {3,4,3,256}, {7,5,6,512},
        {11,17,8,128}, {65,127,13,256}, {129,127,20,512},
        {33,65,32,256}, {9,41,37,128}, {3,133,65,512},
        {2,1,1,256}, {7,129,5,128}, {13,258,33,512}
    };
    for (size_t i=0; i<sizeof(cases)/sizeof(cases[0]); ++i)
        if (!check_case(cases[i].m,cases[i].n,cases[i].k,cases[i].threads))
            return EXIT_FAILURE;
    puts("CUDA Block per row: 12 casi / 2 iterazioni PASS");
    return EXIT_SUCCESS;
}
