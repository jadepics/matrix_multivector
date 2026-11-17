#include "options.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(void)
{
    char error[512]={0};
    Options o;
    char *default_tc[]={"mvm","--kernel","cuda_tensor_core"};
#ifdef MV_ENABLE_CUDA
    if(options_parse(3,default_tc,&o,error,sizeof(error)) ||
       o.kernel!=KERNEL_CUDA_TENSOR_CORE || o.cuda_threads!=32 ||
       o.cuda_tile_m!=32 || o.cuda_tile_k!=8 ||
       fabs(o.rtol-1e-3)>1e-12 || fabs(o.atol-1e-6)>1e-12 ||
       fabs(o.tc_max_norm_error-5e-3)>1e-12) return EXIT_FAILURE;
    char *alternate[]={"mvm","--kernel","cuda_tensor_core",
                       "--cuda-tile-m","16","--cuda-tile-k","16"};
    if(options_parse(7,alternate,&o,error,sizeof(error)) ||
       o.cuda_tile_m!=16 || o.cuda_tile_k!=16) return EXIT_FAILURE;
    char *invalid[]={"mvm","--kernel","cuda_tensor_core",
                     "--cuda-tile-m","16","--cuda-tile-k","8"};
    if(options_parse(7,invalid,&o,error,sizeof(error))>=0) return EXIT_FAILURE;
#else
    if(options_parse(3,default_tc,&o,error,sizeof(error))>=0) return EXIT_FAILURE;
#endif
    char *cpu[]={"mvm","--kernel","baseline"};
    if(options_parse(3,cpu,&o,error,sizeof(error)) ||
       o.rtol!=1e-10 || o.atol!=1e-12) return EXIT_FAILURE;
    puts("Tensor Core CLI e FP64 defaults: PASS");
    return EXIT_SUCCESS;
}
