#include "matgen.h"
#include "tensor_core_data.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int check(Generator generator, int half_exact)
{
    const size_t m=7,n=11; const int k=13;
    Grid g={0};
    g.M=33;g.N=65;g.m_local=m;g.n_local=n;
    g.row_offset=9;g.col_offset=17;g.pi=0;
    float *a32=calloc(m*n,sizeof(float)), *x32=calloc(n*(size_t)k,sizeof(float));
    double *a64=calloc(m*n,sizeof(double)), *x64=calloc(n*(size_t)k,sizeof(double));
    if (!a32 || !x32 || !a64 || !x64) return 0;
    matgen_local_fp32(&g,k,generator,11,half_exact,a32,x32);
    if (half_exact) matgen_local_half_exact(&g,k,generator,11,a64,x64);
    else matgen_local(&g,k,generator,11,a64,x64);
    int ok=1;
    for (size_t i=0;i<m*n;++i) {
        if (a32[i]!=(float)a64[i] || (half_exact && (double)a32[i]!=a64[i])) ok=0;
    }
    for (size_t i=0;i<n*(size_t)k;++i) {
        if (x32[i]!=(float)x64[i] || (half_exact && (double)x32[i]!=x64[i])) ok=0;
    }
    free(a32);free(x32);free(a64);free(x64);
    return ok;
}
int main(void)
{
    for (int generator=GENERATOR_FORMULA;generator<=GENERATOR_RANDOM;++generator) {
        if (!check((Generator)generator,0) || !check((Generator)generator,1))
            return EXIT_FAILURE;
    }
    puts("Input CUDA FP32: legacy e half-exact, confronto deterministico PASS");
    return EXIT_SUCCESS;
}
