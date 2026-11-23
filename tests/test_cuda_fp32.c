#include "cuda_baseline.h"
#include "cuda_block_per_row.h"
#include "cuda_shared_tiled.h"
#include "tensor_core_data.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Testa in modo indipendente input, output, code e tutti e tre i lanci FP32.
   La reference viene accumulata in double sugli stessi valori half esatti. */
static int check_case(size_t m, size_t n, int k, int kernel,
                      int tm, int tn, int tk)
{
    const size_t ac=m*n, xc=n*(size_t)k, yc=m*(size_t)k;
    float *A=malloc(ac*sizeof(float)), *X=malloc(xc*sizeof(float));
    float *Y=malloc((yc+1)*sizeof(float));
    double *reference=calloc(yc,sizeof(double));
    if (!A || !X || !Y || !reference) return 0;
    for (size_t i=0;i<m;++i)
        for (size_t j=0;j<n;++j)
            A[i*n+j]=(float)tc_half_to_double(tc_generate_a(GENERATOR_RANDOM,7,i,j));
    for (size_t j=0;j<n;++j)
        for (int c=0;c<k;++c)
            X[j*(size_t)k+(size_t)c]=(float)tc_half_to_double(tc_generate_x(GENERATOR_RANDOM,7,j,c));
    for (size_t i=0;i<m;++i)
        for (size_t j=0;j<n;++j)
            for (int c=0;c<k;++c)
                reference[i*(size_t)k+(size_t)c]+=(double)A[i*n+j]*(double)X[j*(size_t)k+(size_t)c];
    char err[512]={0};
    CudaBaseline *ctx=NULL;
    if (kernel==0) ctx=cuda_baseline_create_fp32(m,n,k,A,0,256,err,sizeof(err));
    else if (kernel==1) ctx=cuda_block_per_row_create_fp32(m,n,k,A,0,256,err,sizeof(err));
    else ctx=cuda_shared_tiled_create_fp32(m,n,k,A,0,tm,tn,tk,err,sizeof(err));
    if (!ctx) { fprintf(stderr,"FP32 create: %s\n",err); return 0; }
    int pass=1;
    for (int rep=0;rep<2 && pass;++rep) {
        Y[yc]=12345.0f;
        double h2d=0,compute=0,d2h=0;
        const int ok=kernel==0 ? cuda_baseline_run_fp32(ctx,X,Y,&h2d,&compute,&d2h,err,sizeof(err)) :
                     kernel==1 ? cuda_block_per_row_run_fp32(ctx,X,Y,&h2d,&compute,&d2h,err,sizeof(err)) :
                                 cuda_shared_tiled_run_fp32(ctx,X,Y,&h2d,&compute,&d2h,err,sizeof(err));
        if (!ok || !isfinite(h2d) || !isfinite(compute) || !isfinite(d2h) ||
            h2d<0 || compute<0 || d2h<0 || Y[yc]!=12345.0f) {
            fprintf(stderr,"FP32 run: %s\n",err); pass=0; break;
        }
        for (size_t z=0;z<yc;++z) {
            const double delta=fabs((double)Y[z]-reference[z]);
            if (!isfinite(Y[z]) || delta>1e-4+1e-4*fabs(reference[z])) {
                fprintf(stderr,"FP32 kernel=%d M=%zu N=%zu k=%d idx=%zu expected=%.9g got=%.9g\n",
                        kernel,m,n,k,z,reference[z],(double)Y[z]);
                pass=0; break;
            }
        }
    }
    cuda_baseline_destroy(ctx);
    free(A);free(X);free(Y);free(reference);
    return pass;
}

int main(void)
{
    const struct {size_t m,n;int k;} cases[]={
        {3,4,3},{11,17,37},{33,65,13},{129,127,32},{7,5,64}
    };
    const int tiles[][3]={{16,32,4},{16,32,8},{16,64,8},{32,64,8},{16,32,16}};
    for (size_t i=0;i<sizeof(cases)/sizeof(cases[0]);++i)
        for (int kernel=0;kernel<3;++kernel) {
            int how_many=kernel==2?5:1;
            for (int t=0;t<how_many;++t)
                if (!check_case(cases[i].m,cases[i].n,cases[i].k,kernel,
                                tiles[t][0],tiles[t][1],tiles[t][2])) return EXIT_FAILURE;
        }
    puts("CUDA FP32: baseline, block per row, 5 tiled × 5 casi × 2 reps PASS");
    return EXIT_SUCCESS;
}
