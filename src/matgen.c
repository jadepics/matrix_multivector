#include "matgen.h"
#include "tensor_core_data.h"

/* Hash di un intero: il PRNG non possiede uno stato dipendente dal processo. */
static uint64_t mix64(uint64_t x)
{
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static double random_value(uint64_t seed, size_t row, size_t col, uint64_t domain)
{
    uint64_t bits = mix64(seed ^ domain ^ mix64((uint64_t)row +
                         UINT64_C(0x9e3779b97f4a7c15)) ^
                         mix64((uint64_t)col + UINT64_C(0xd1b54a32d192ed03)));
    /* 53 bit rappresentabili in double; valori nell'intervallo [-1,1). */
    return 2.0 * (double)(bits >> 11) * 0x1.0p-53 - 1.0;
}

const char *generator_name(Generator generator)
{
    switch (generator) {
        case GENERATOR_FORMULA: return "formula";
        case GENERATOR_RANDOM: return "random";
        case GENERATOR_EXAMPLE: return "example";
    }
    return "unknown";
}

double matgen_a(Generator generator, uint64_t seed, size_t row, size_t col)
{
    if (generator == GENERATOR_EXAMPLE) {
        const double values[12] = {1,2,-1,0, 0,3,1,4, 2,0,-2,1};
        return values[row * 4 + col];
    }
    if (generator == GENERATOR_RANDOM)
        return random_value(seed, row, col, UINT64_C(0x243f6a8885a308d3));
    int value = (int)(((row % 23) * 3 + (col % 19) * 5) % 29) - 14;
    return (double)value / 17.0;
}

double matgen_x(Generator generator, uint64_t seed, size_t row, int col)
{
    if (generator == GENERATOR_EXAMPLE) {
        const double values[12] = {1,0,2, -1,1,0, 0,2,1, 3,-1,1};
        return values[row * 3 + (size_t)col];
    }
    if (generator == GENERATOR_RANDOM)
        return random_value(seed, row, (size_t)col, UINT64_C(0x13198a2e03707344));
    int value = (int)(((row % 17) * 7 + ((size_t)col % 13) * 2) % 23) - 11;
    return (double)value / 13.0;
}

void matgen_local(const Grid *g, int k, Generator generator, uint64_t seed,
                  double *A, double *X)
{
    /* Inizializzazione parallela: chi calcolera' una riga tocca anche le sue
       pagine di memoria. Questo e' utile sui server con memoria NUMA. */
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < g->m_local; ++i)
        for (size_t j = 0; j < g->n_local; ++j)
            A[i * g->n_local + j] = matgen_a(generator, seed,
                                             g->row_offset + i, g->col_offset + j);

    /* Solo la riga 0 genera X. Gli altri processi lo riceveranno dal Bcast. */
    #pragma omp parallel for schedule(static)
    for (size_t j = 0; j < g->n_local; ++j)
        for (int c = 0; c < k; ++c)
            X[j * (size_t)k + (size_t)c] = g->pi == 0
                ? matgen_x(generator, seed, g->col_offset + j, c) : 0.0;
}

void matgen_local_half_exact(const Grid *g, int k, Generator generator, uint64_t seed,
                             double *A, double *X)
{
    #pragma omp parallel for schedule(static)
    for (size_t i=0; i<g->m_local; ++i)
        for (size_t j=0; j<g->n_local; ++j)
            A[i*g->n_local+j]=tc_half_to_double(tc_generate_a(generator,seed,
                                     g->row_offset+i,g->col_offset+j));
    #pragma omp parallel for schedule(static)
    for (size_t j=0; j<g->n_local; ++j)
        for (int c=0;c<k;++c)
            X[j*(size_t)k+(size_t)c]=g->pi==0 ?
                tc_half_to_double(tc_generate_x(generator,seed,g->col_offset+j,c)) : 0.0;
}

void matgen_local_fp32(const Grid *g, int k, Generator generator, uint64_t seed,
                       int fp16_exact, float *A, float *X)
{
    #pragma omp parallel for schedule(static)
    for (size_t i=0; i<g->m_local; ++i)
        for (size_t j=0; j<g->n_local; ++j) {
            const size_t row=g->row_offset+i, col=g->col_offset+j;
            const double v=fp16_exact ? tc_half_to_double(tc_generate_a(generator,seed,row,col))
                                       : matgen_a(generator,seed,row,col);
            A[i*g->n_local+j]=(float)v;
        }
    #pragma omp parallel for schedule(static)
    for (size_t j=0; j<g->n_local; ++j)
        for (int c=0; c<k; ++c) {
            const double v=fp16_exact ? tc_half_to_double(tc_generate_x(generator,seed,g->col_offset+j,c))
                                       : matgen_x(generator,seed,g->col_offset+j,c);
            X[j*(size_t)k+(size_t)c]=g->pi==0 ? (float)v : 0.0f;
        }
}
