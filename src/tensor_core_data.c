#include "tensor_core_data.h"

#include <math.h>
#include <stddef.h>

/* Converte una frazione binaria esatta in IEEE-754 half. Questa funzione e'
   destinata ai valori generati dal progetto, che sono sempre normali e
   rappresentabili esattamente (non implementa un convertitore half generale). */
uint16_t tc_half_from_fraction(int numerator, unsigned denominator_pow2)
{
    if (numerator == 0) return 0;
    const unsigned sign = numerator < 0 ? 0x8000u : 0u;
    const unsigned magnitude = (unsigned)(numerator < 0 ? -numerator : numerator);
    unsigned leading = 0;
    while ((1u << (leading+1u)) <= magnitude) ++leading;
    const int exponent = (int)leading - (int)denominator_pow2 + 15;
    if (exponent <= 0 || exponent >= 31) return 0x7e00u; /* Non usato dai generatori. */
    const unsigned base = 1u << leading;
    const unsigned extra = magnitude-base;
    const unsigned mantissa = (extra << (10u-leading));
    return (uint16_t)(sign | ((unsigned)exponent << 10) | mantissa);
}

/* Decodifica FP16 per l'oracolo FP64; conserva i valori originariamente
   rappresentati in half senza nuova quantizzazione. */
double tc_half_to_double(uint16_t bits)
{
    const int negative = (bits & 0x8000u) != 0;
    const int exponent = (bits >> 10) & 31;
    const unsigned fraction = bits & 1023u;
    double value;
    if (exponent == 0) value=ldexp((double)fraction,-24);
    else if (exponent == 31) value = fraction ? NAN : INFINITY;
    else value=ldexp((double)(1024u+fraction),exponent-25);
    return negative ? -value : value;
}

/* Stesso schema di hashing senza stato del generatore originale. */
static uint64_t mix64_tc(uint64_t x)
{
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static int random_fraction_tc(uint64_t seed, size_t row, size_t col, uint64_t domain)
{
    uint64_t bits=mix64_tc(seed ^ domain ^ mix64_tc((uint64_t)row +
             UINT64_C(0x9e3779b97f4a7c15)) ^
             mix64_tc((uint64_t)col + UINT64_C(0xd1b54a32d192ed03)));
    return (int)(bits & UINT64_C(2047))-1024;
}

uint16_t tc_generate_a(Generator generator, uint64_t seed, size_t row, size_t col)
{
    if (generator == GENERATOR_EXAMPLE) {
        const int values[12]={1,2,-1,0, 0,3,1,4, 2,0,-2,1};
        return tc_half_from_fraction(values[row*4+col],0);
    }
    if (generator == GENERATOR_RANDOM)
        return tc_half_from_fraction(random_fraction_tc(seed,row,col,
                        UINT64_C(0x243f6a8885a308d3)),10);
    int q=(int)(((row % 23)*3 + (col % 19)*5) % 29)-14;
    return tc_half_from_fraction(q,4);
}

uint16_t tc_generate_x(Generator generator, uint64_t seed, size_t row, int col)
{
    if (generator == GENERATOR_EXAMPLE) {
        const int values[12]={1,0,2, -1,1,0, 0,2,1, 3,-1,1};
        return tc_half_from_fraction(values[row*3+(size_t)col],0);
    }
    if (generator == GENERATOR_RANDOM)
        return tc_half_from_fraction(random_fraction_tc(seed,row,(size_t)col,
                        UINT64_C(0x13198a2e03707344)),10);
    int q=(int)(((row % 17)*7 + ((size_t)col % 13)*2) % 23)-11;
    return tc_half_from_fraction(q,4);
}

void tc_generate_local(const Grid *g, int k, Generator generator, uint64_t seed,
                       uint16_t *A, uint16_t *X)
{
    #pragma omp parallel for schedule(static)
    for (size_t i=0; i<g->m_local; ++i)
        for (size_t j=0; j<g->n_local; ++j)
            A[i*g->n_local+j]=tc_generate_a(generator,seed,
                                               g->row_offset+i,g->col_offset+j);
    #pragma omp parallel for schedule(static)
    for (size_t j=0; j<g->n_local; ++j)
        for (int c=0; c<k; ++c)
            X[j*(size_t)k+(size_t)c]=g->pi == 0 ?
                      tc_generate_x(generator,seed,g->col_offset+j,c) : 0;
}
