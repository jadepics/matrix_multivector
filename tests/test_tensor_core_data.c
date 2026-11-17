#include "tensor_core_data.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int check(int q,unsigned shift)
{
    uint16_t bits=tc_half_from_fraction(q,shift);
    double value=tc_half_to_double(bits);
    double expected=ldexp((double)q,-(int)shift);
    if (value!=expected) {
        fprintf(stderr,"half numer=%d shift=%u bits=%x value=%.17g expected=%.17g\n",
                q,shift,bits,value,expected);
        return 0;
    }
    return 1;
}
int main(void)
{
    for(int q=-1024;q<=1024;q++) if(!check(q,10)) return EXIT_FAILURE;
    for(int q=-14;q<=14;q++) if(!check(q,4)) return EXIT_FAILURE;
    for(int q=-4;q<=4;q++) if(!check(q,0)) return EXIT_FAILURE;
    for(size_t i=0;i<19;i++)
        for(size_t j=0;j<21;j++) {
            uint16_t a=tc_generate_a(GENERATOR_RANDOM,9,i,j);
            uint16_t b=tc_generate_a(GENERATOR_RANDOM,9,i,j);
            if(a!=b || !isfinite(tc_half_to_double(a))) return EXIT_FAILURE;
            if(!isfinite(tc_half_to_double(tc_generate_x(GENERATOR_RANDOM,9,i,(int)j))))
                return EXIT_FAILURE;
        }
    if(tc_half_to_double(tc_generate_a(GENERATOR_EXAMPLE,1,0,0))!=1.0 ||
       tc_half_to_double(tc_generate_a(GENERATOR_EXAMPLE,1,2,2))!=-2.0)
        return EXIT_FAILURE;
    puts("Tensor Core host binary16: 2470+ check e riproducibilita' PASS");
    return EXIT_SUCCESS;
}
