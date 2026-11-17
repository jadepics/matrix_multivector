#include "cuda_tensor_core.h"
#include "tensor_core_data.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Test GPU autonomo: dimensioni irregolari, k oltre 8 e ripetizione
   dello stesso contesto. Riferimento FP64 sugli STESSI input half. */
static int test_case(size_t m, size_t n, int k, int tile_m, int tile_k)
{
    size_t ac=m*n, xc=n*(size_t)k, yc=m*(size_t)k;
    uint16_t *A=(uint16_t *)malloc(ac*sizeof(uint16_t));
    uint16_t *X=(uint16_t *)malloc(xc*sizeof(uint16_t));
    float *Y=(float *)malloc((yc+1)*sizeof(float));
    double *reference=(double *)calloc(yc,sizeof(double));
    if (!A || !X || !Y || !reference) {
        free(A);free(X);free(Y);free(reference);return 0;
    }
    for (size_t i=0;i<m;i++)
        for(size_t j=0;j<n;j++)
            A[i*n+j]=tc_generate_a(GENERATOR_RANDOM,123,i,j);
    for (size_t j=0;j<n;j++)
        for(int c=0;c<k;c++)
            X[j*(size_t)k+c]=tc_generate_x(GENERATOR_RANDOM,123,j,c);
    for (size_t i=0;i<m;i++)
        for(int c=0;c<k;c++) {
            double s=0.0;
            for(size_t j=0;j<n;j++)
                s+=tc_half_to_double(A[i*n+j])*tc_half_to_double(X[j*(size_t)k+c]);
            reference[i*(size_t)k+c]=s;
        }
    char error[512]={0};
    double ah=0,ap=0;
    CudaTensorCore *ctx=cuda_tensor_core_create(m,n,k,A,0,tile_m,tile_k,&ah,&ap,error,sizeof(error));
    if (!ctx) {
        fprintf(stderr,"Tensor Core create: %s\n",error);
        free(A);free(X);free(Y);free(reference);return 0;
    }
    int good=1;
    for(int rep=0;rep<3 && good;rep++) {
        double h=0,p=0,t=0,d=0;
        Y[yc]=12345.0f;
        if (!cuda_tensor_core_run(ctx,X,Y,&h,&p,&t,&d,error,sizeof(error))) {
            fprintf(stderr,"Tensor Core run: %s\n",error);good=0;break;
        }
        if (!isfinite(ah) || !isfinite(ap) || !isfinite(h) ||
            !isfinite(p) || !isfinite(t) || !isfinite(d) ||
            ah<0 || ap<0 || h<0 || p<0 || t<0 || d<0 ||
            Y[yc]!=12345.0f) good=0;
        for(size_t i=0;i<yc && good;i++) {
            double err=fabs((double)Y[i]-reference[i]);
            /* La soglia sperimentale e' intenzionalmente separata dal test
               di correttezza dello store e dei padding. */
            if(!isfinite(Y[i]) || err>1e-6+1e-3*fabs(reference[i]) ||
               err/fmax(1.,fabs(reference[i]))>5e-3) {
                fprintf(stderr,"Tensor Core err m=%zu n=%zu k=%d i=%zu ref=%.9g got=%.9g\n",
                        m,n,k,i,reference[i],Y[i]);good=0;
            }
        }
    }
    cuda_tensor_core_destroy(ctx);
    free(A);free(X);free(Y);free(reference);
    return good;
}

int main(void)
{
    const struct {size_t m,n;int k;} tests[]={
        {1,1,1},{3,4,3},{7,13,6},{31,15,8},{32,16,13},
        {33,17,20},{65,37,32},{35,71,37},{3,129,65},{65,257,9}
    };
    const int tiles[3][2]={{32,8},{16,16},{8,32}};
    for(int t=0;t<3;t++)
        for(size_t i=0;i<sizeof(tests)/sizeof(tests[0]);i++)
            if(!test_case(tests[i].m,tests[i].n,tests[i].k,
                          tiles[t][0],tiles[t][1])) return EXIT_FAILURE;
    puts("CUDA Tensor Core: 3 forme WMMA x 10 casi x 3 invocazioni PASS");
    return EXIT_SUCCESS;
}
