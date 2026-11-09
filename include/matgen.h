#ifndef MV_MATGEN_H
#define MV_MATGEN_H
#include "grid.h"
#include <stdint.h>

typedef enum { GENERATOR_FORMULA, GENERATOR_RANDOM, GENERATOR_EXAMPLE } Generator;
const char *generator_name(Generator generator);
double matgen_a(Generator generator, uint64_t seed, size_t row, size_t col);
double matgen_x(Generator generator, uint64_t seed, size_t row, int col);
void matgen_local(const Grid *g, int k, Generator generator, uint64_t seed,
                  double *A, double *X);
#endif
