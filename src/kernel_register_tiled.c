#include "kernel.h"

/*
 * Microkernel a registri AVX-512 per la disposizione X row-major.
 *
 * Ogni thread elabora un gruppo di righe di A e mantiene i relativi
 * accumulatori in registri SIMD per TUTTA la dimensione N: Y viene
 * scritto una sola volta. X[j,*] viene caricato una volta per gruppo
 * e riutilizzato nei prodotti con ogni riga del gruppo.
 *
 * La dimensione del gruppo dipende da k per contenere la pressione
 * sui 32 registri vettoriali zmm disponibili in modalita' x86-64 AVX-512:
 *   k=1..8:  12 righe x 1 vettore -> 12 accumulatori zmm
 *   k=9..16:  8 righe x 2 vettori -> 16 accumulatori zmm
 *   k=17..24: 8 righe x 3 vettori -> 24 accumulatori zmm
 *   k=25..32: 6 righe x 4 vettori -> 24 accumulatori zmm
 *
 * Scelta sperimentale, NON superiore a priori al kernel specializzato.
 * In assenza di AVX-512+FMA la funzione segnala tramite
 * kernel_implementation() che utilizza un fallback generico.
 * Nessuna allocazione dinamica e nessun padding di A/X/Y.
 */

#if defined(__AVX512F__) && defined(__FMA__)
#include <immintrin.h>

/* Le righe incomplete utilizzano un percorso sicuro, senza accessi oltre m. */
static void register_tiled_tail(size_t first, size_t m, size_t n, int k,
                                const double *restrict A,
                                const double *restrict X,
                                double *restrict Y)
{
    const size_t width = (size_t)k;
    for (size_t i = first; i < m; ++i) {
        double *restrict y = Y + i * width;
        for (int c = 0; c < k; ++c) y[c] = 0.0;
        for (size_t j = 0; j < n; ++j) {
            const double av = A[i*n+j];
            const double *restrict x = X + j*width;
            #pragma omp simd
            for (int c = 0; c < k; ++c) y[c] += av*x[c];
        }
    }
}

/* Maschera per l'ultimo vettore; 8 -> 0xff, 1 -> 0x01. */
static inline __mmask8 tail_mask(int remaining)
{
    return (__mmask8)((1u << (unsigned)remaining) - 1u);
}

/* Il tuning cambia solo il numero di righe per i casi k=17..32.
   I default conservano esattamente la versione misurata in precedenza. */
#ifndef MV_REGISTER_ROWS_24
#define MV_REGISTER_ROWS_24 8
#endif
#ifndef MV_REGISTER_ROWS_32
#define MV_REGISTER_ROWS_32 6
#endif
#if MV_REGISTER_ROWS_24 < 4 || MV_REGISTER_ROWS_24 > 8 || MV_REGISTER_ROWS_32 < 4 || MV_REGISTER_ROWS_32 > 8
#error "Le dimensioni del register tiling devono essere comprese tra 4 e 8 righe"
#endif

#define R4(OP) OP(0) OP(1) OP(2) OP(3)
#define R5(OP) R4(OP) OP(4)
#define R6(OP) R5(OP) OP(5)
#define R7(OP) R6(OP) OP(6)
#define R8(OP) R6(OP) OP(6) OP(7)
#define R12(OP) R8(OP) OP(8) OP(9) OP(10) OP(11)

#define DECL_1(R) __m512d a##R##_0 = _mm512_setzero_pd();
#define DECL_2(R) DECL_1(R) __m512d a##R##_1 = _mm512_setzero_pd();
#define DECL_3(R) DECL_2(R) __m512d a##R##_2 = _mm512_setzero_pd();
#define DECL_4(R) DECL_3(R) __m512d a##R##_3 = _mm512_setzero_pd();

#define UPDATE_1(R) \
    const __m512d av##R = _mm512_set1_pd(A[(first+(R))*n+j]); \
    a##R##_0 = _mm512_fmadd_pd(av##R,x0,a##R##_0);
#define UPDATE_2(R) UPDATE_1(R) a##R##_1 = _mm512_fmadd_pd(av##R,x1,a##R##_1);
#define UPDATE_3(R) UPDATE_2(R) a##R##_2 = _mm512_fmadd_pd(av##R,x2,a##R##_2);
#define UPDATE_4(R) UPDATE_3(R) a##R##_3 = _mm512_fmadd_pd(av##R,x3,a##R##_3);

#define STORE_1(R) _mm512_mask_storeu_pd(Y+(first+(R))*width, mask0,a##R##_0);
#define STORE_2(R) STORE_1(R) _mm512_mask_storeu_pd(Y+(first+(R))*width+8, mask1,a##R##_1);
#define STORE_3(R) STORE_2(R) _mm512_mask_storeu_pd(Y+(first+(R))*width+16,mask2,a##R##_2);
#define STORE_4(R) STORE_3(R) _mm512_mask_storeu_pd(Y+(first+(R))*width+24,mask3,a##R##_3);

#define LOAD_1 const __m512d x0 = _mm512_maskz_loadu_pd(mask0,x);
#define LOAD_2 LOAD_1 const __m512d x1 = _mm512_maskz_loadu_pd(mask1,x+8);
#define LOAD_3 LOAD_2 const __m512d x2 = _mm512_maskz_loadu_pd(mask2,x+16);
#define LOAD_4 LOAD_3 const __m512d x3 = _mm512_maskz_loadu_pd(mask3,x+24);

/*
 * In ciascuna funzione i registri aR_C sono variabili distinte e non
 * indicizzate dinamicamente: il compilatore puo' tenerli nei registri
 * lungo l'intero ciclo j, senza vettori intermedi in stack.
 */
#define DEFINE_TILE(FUNC, ROWCOUNT, ROWMACRO, VECS) \
static void __attribute__((unused)) FUNC(size_t m, size_t n, int k, \
                 const double *restrict A, const double *restrict X, \
                 double *restrict Y) \
{ \
    const size_t width = (size_t)k; \
    const size_t groups = m / ROWCOUNT + (m % ROWCOUNT != 0); \
    const __mmask8 mask0 = tail_mask(k < 8 ? k : 8); \
    const __mmask8 mask1 __attribute__((unused)) = k > 8 ? tail_mask(k-8 < 8 ? k-8 : 8) : 0; \
    const __mmask8 mask2 __attribute__((unused)) = k > 16 ? tail_mask(k-16 < 8 ? k-16 : 8) : 0; \
    const __mmask8 mask3 __attribute__((unused)) = k > 24 ? tail_mask(k-24 < 8 ? k-24 : 8) : 0; \
    _Pragma("omp parallel for schedule(static)") \
    for (size_t group = 0; group < groups; ++group) { \
        const size_t first = group * ROWCOUNT; \
        if (m-first < ROWCOUNT) { \
            register_tiled_tail(first,m,n,k,A,X,Y); \
            continue; \
        } \
        ROWMACRO(DECL_##VECS) \
        for (size_t j = 0; j < n; ++j) { \
            const double *restrict x = X+j*width; \
            LOAD_##VECS \
            ROWMACRO(UPDATE_##VECS) \
        } \
        ROWMACRO(STORE_##VECS) \
    } \
}

DEFINE_TILE(register_tile_12x8,  12, R12, 1)
DEFINE_TILE(register_tile_8x16,   8, R8,  2)
DEFINE_TILE(register_tile_8x24,   8, R8,  3)
DEFINE_TILE(register_tile_4x24,   4, R4,  3)
DEFINE_TILE(register_tile_5x24,   5, R5,  3)
DEFINE_TILE(register_tile_6x24,   6, R6,  3)
DEFINE_TILE(register_tile_7x24,   7, R7,  3)
/* La variante 8x24 e' gia' definita sopra. */

DEFINE_TILE(register_tile_4x32,   4, R4,  4)
DEFINE_TILE(register_tile_5x32,   5, R5,  4)
DEFINE_TILE(register_tile_6x32,   6, R6,  4)
DEFINE_TILE(register_tile_7x32,   7, R7,  4)
DEFINE_TILE(register_tile_8x32,   8, R8,  4)

/* Evitiamo dispatch runtime nel ciclo caldo: la scelta e' a compilazione.
   Le varianti da 7/8 righe per k=32 sono volutamente sperimentali:
   28/32 accumulatori possono causare spilling (controllare objdump/perf). */
#define MV_CHOOSE24_(R) register_tile_##R##x24
#define MV_CHOOSE24(R) MV_CHOOSE24_(R)
#define MV_CHOOSE32_(R) register_tile_##R##x32
#define MV_CHOOSE32(R) MV_CHOOSE32_(R)

void kernel_register_tiled(size_t m, size_t n, int k,
                           const double *restrict A,
                           const double *restrict X,
                           double *restrict Y)
{
    if (k <= 8) register_tile_12x8(m,n,k,A,X,Y);
    else if (k <= 16) register_tile_8x16(m,n,k,A,X,Y);
    else if (k <= 24) MV_CHOOSE24(MV_REGISTER_ROWS_24)(m,n,k,A,X,Y);
    else if (k <= 32) MV_CHOOSE32(MV_REGISTER_ROWS_32)(m,n,k,A,X,Y);
    else {
        /* Per k>32 conserviamo la generalita' con il kernel SIMD. */
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < m; ++i)
            register_tiled_tail(i, i+1, n,k,A,X,Y);
    }
}

#else

/* Fallback portabile: nessuna assunzione sull'ISA della CPU. */
void kernel_register_tiled(size_t m, size_t n, int k,
                           const double *restrict A,
                           const double *restrict X,
                           double *restrict Y)
{
    const size_t width = (size_t)k;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < m; ++i) {
        double *restrict y = Y + i*width;
        #pragma omp simd
        for (int c = 0; c < k; ++c) y[c] = 0.0;
        for (size_t j = 0; j < n; ++j) {
            const double a = A[i*n+j];
            const double *restrict x = X+j*width;
            #pragma omp simd
            for (int c = 0; c < k; ++c) y[c] += a*x[c];
        }
    }
}
#endif
