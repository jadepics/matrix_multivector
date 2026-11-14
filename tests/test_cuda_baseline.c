#include "cuda_baseline.h"
#include "kernel.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int check_case(size_t m, size_t n, int k, int threads)
{
    const size_t a_count=m*n, x_count=n*(size_t)k, y_count=m*(size_t)k;
    double *A=malloc(a_count*sizeof(double));
    double *X=malloc(x_count*sizeof(double));
    double *Y=malloc((y_count+1)*sizeof(double));
    double *ref=malloc(y_count*sizeof(double));
    if (!A || !X || !Y || !ref) return 0;
    for (size_t i=0; i<m; ++i)
        for (size_t j=0; j<n; ++j)
            A[i*n+j]=(double)((int)((i*13+j*7)%23)-11)/19.0;
    for (size_t j=0; j<n; ++j)
        for (int c=0; c<k; ++c)
            X[j*(size_t)k+c]=(double)((int)((j*11+(size_t)c*5)%29)-14)/17.0;
    serial_compute(m,n,k,A,X,ref);
    char err[512]={0};
    CudaBaseline *ctx=cuda_baseline_create(m,n,k,A,0,threads,err,sizeof(err));
    if (!ctx) { fprintf(stderr,"cuda create: %s\n",err); return 0; }
    int ok=1;
    for (int repeat=0; repeat<2; ++repeat) {
        Y[y_count]=1234567.0;
        double h2d=0,kernel=0,d2h=0;
        if (!cuda_baseline_run(ctx,X,Y,&h2d,&kernel,&d2h,err,sizeof(err))) {
            fprintf(stderr,"cuda run: %s\n",err); ok=0; break;
        }
        if (!isfinite(h2d) || !isfinite(kernel) || !isfinite(d2h) ||
            h2d < 0 || kernel < 0 || d2h < 0 || Y[y_count] != 1234567.0) ok=0;
        for (size_t i=0; i<y_count; ++i) {
            const double difference=fabs(Y[i]-ref[i]);
            if (!isfinite(Y[i]) || difference>1e-11+1e-10*fabs(ref[i])) {
                fprintf(stderr,"Mismatch m=%zu n=%zu k=%d pos=%zu expected=%.17g got=%.17g\n",
                        m,n,k,i,ref[i],Y[i]);
                ok=0; break;
            }
        }
    }
    cuda_baseline_destroy(ctx);
    free(A); free(X); free(Y); free(ref);
    return ok;
}

int main(void)
{
    const struct {size_t m,n; int k,threads;} cases[] = {
        {3,4,3,64}, {7,5,13,128}, {11,17,6,256},
        {65,127,8,256}, {129,127,32,512}, {2,1,1,64}
    };
    for (size_t i=0; i<sizeof(cases)/sizeof(cases[0]); ++i)
        if (!check_case(cases[i].m,cases[i].n,cases[i].k,cases[i].threads)) return EXIT_FAILURE;
    printf("CUDA baseline: 6 casi / 2 iterazioni PASS\n");
    return EXIT_SUCCESS;
}
