#ifndef MV_TENSOR_CORE_DATA_H
#define MV_TENSOR_CORE_DATA_H

#include "grid.h"
#include "matgen.h"
#include <stdint.h>

/* Rappresentazione IEEE-754 binary16 su host: bit grezzi, nessuna dipendenza
   dal tipo __half CUDA. I generatori producono direttamente valori esatti FP16. */
uint16_t tc_half_from_fraction(int numerator, unsigned denominator_pow2);
double tc_half_to_double(uint16_t bits);
uint16_t tc_generate_a(Generator generator, uint64_t seed, size_t row, size_t col);
uint16_t tc_generate_x(Generator generator, uint64_t seed, size_t row, int col);
void tc_generate_local(const Grid *g, int k, Generator generator, uint64_t seed,
                       uint16_t *A, uint16_t *X);
#endif
