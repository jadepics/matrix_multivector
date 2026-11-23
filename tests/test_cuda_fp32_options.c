#include "options.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(void)
{
    Options o;
    char error[512]={0};
    char *old[]={"mvm","--kernel","cuda_baseline"};
    char *fp32[]={"mvm","--kernel","cuda_shared_tiled","--cuda-precision","fp32",
                  "--cuda-inputs","fp16-exact"};
    char *bad_cpu[]={"mvm","--kernel","baseline","--cuda-precision","fp32"};
    char *bad_tc[]={"mvm","--kernel","cuda_tensor_core","--cuda-precision","fp32"};
#ifdef MV_ENABLE_CUDA
    if (options_parse(3,old,&o,error,sizeof(error)) ||
        o.cuda_precision!=MV_CUDA_FP64 || o.cuda_inputs!=MV_INPUT_LEGACY ||
        o.rtol!=1e-10) return EXIT_FAILURE;
    if (options_parse(7,fp32,&o,error,sizeof(error)) ||
        o.cuda_precision!=MV_CUDA_FP32 || o.cuda_inputs!=MV_INPUT_FP16_EXACT ||
        fabs(o.rtol-1e-4)>1e-14 || fabs(o.atol-1e-6)>1e-14)
        return EXIT_FAILURE;
    if (options_parse(5,bad_tc,&o,error,sizeof(error))>=0) return EXIT_FAILURE;
#else
    if (options_parse(3,old,&o,error,sizeof(error))>=0) return EXIT_FAILURE;
    if (options_parse(7,fp32,&o,error,sizeof(error))>=0) return EXIT_FAILURE;
#endif
    if (options_parse(5,bad_cpu,&o,error,sizeof(error))>=0) return EXIT_FAILURE;
    puts("CUDA precision CLI: PASS");
    return EXIT_SUCCESS;
}
