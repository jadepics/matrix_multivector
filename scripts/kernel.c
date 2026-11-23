#include "kernel.h"
#include <stdio.h>
#include <stdlib.h>

/* Ogni thread scrive righe diverse di Y: non occorrono lock o atomiche.
   restrict specifica che A, X e Y sono buffer distinti. */
static void baseline(size_t m, size_t n, int k,
                     const double *restrict A, const double *restrict X,
                     double *restrict Y)
{
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < m; ++i) {
        for (int c = 0; c < k; ++c)
            Y[i * (size_t)k + (size_t)c] = 0.0;
        for (size_t j = 0; j < n; ++j) {
            double a = A[i * n + j];
            for (int c = 0; c < k; ++c)
                Y[i * (size_t)k + (size_t)c] += a * X[j * (size_t)k + (size_t)c];
        }
    }
}

static void simd(size_t m, size_t n, int k,
                 const double *restrict A, const double *restrict X,
                 double *restrict Y)
{
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < m; ++i) {
        double *y = Y + i * (size_t)k;
        #pragma omp simd
        for (int c = 0; c < k; ++c)
            y[c] = 0.0;
        for (size_t j = 0; j < n; ++j) {
            double a = A[i * n + j];
            const double *x = X + j * (size_t)k;
            /* SIMD: la CPU puo' aggiornare piu' colonne con un'istruzione. */
            #pragma omp simd
            for (int c = 0; c < k; ++c)
                y[c] += a * x[c];
        }
    }
}

/* La macro genera cinque funzioni C, non template C++.
   K noto in compilazione permette di ottimizzare il piccolo accumulatore.
   La velocita' effettiva e l'eventuale register spilling vanno misurati. */
#define DEFINE_FIXED_KERNEL(K) \
static void fixed_##K(size_t m, size_t n, const double *restrict A, \
                      const double *restrict X, double *restrict Y) \
{ \
    _Pragma("omp parallel for schedule(static)") \
    for (size_t i = 0; i < m; ++i) { \
        double accumulator[K] = {0.0}; \
        for (size_t j = 0; j < n; ++j) { \
            double a = A[i * n + j]; \
            _Pragma("omp simd") \
            for (int c = 0; c < (K); ++c) \
                accumulator[c] += a * X[j * (K) + (size_t)c]; \
        } \
        _Pragma("omp simd") \
        for (int c = 0; c < (K); ++c) \
            Y[i * (K) + (size_t)c] = accumulator[c]; \
    } \
}

DEFINE_FIXED_KERNEL(3)
DEFINE_FIXED_KERNEL(6)
DEFINE_FIXED_KERNEL(8)
DEFINE_FIXED_KERNEL(20)
DEFINE_FIXED_KERNEL(32)

/* Una iterazione OpenMP prende in carico un gruppo di 2 oppure 4 righe.
   Per ogni colonna j leggiamo X[j,c] una volta e la riusiamo su tutte
   le righe del gruppo. I gruppi scrivono intervalli distinti di Y.
   L'ultimo gruppo puo' contenere meno righe (anche una sola). */
static void multirow(size_t m, size_t n, int k, size_t group_rows,
                     const double *restrict A, const double *restrict X,
                     double *restrict Y)
{
    const size_t groups = m / group_rows + (m % group_rows != 0);
    const size_t width = (size_t)k;

#pragma omp parallel for schedule(static)
    for (size_t group = 0; group < groups; ++group) {

        const size_t first = group * group_rows;

        const size_t rows = m - first < group_rows
                          ? m - first
                          : group_rows;

        double *y[4];

        /* Prepariamo i puntatori alle righe e azzeriamo il risultato. */
        for (size_t r = 0; r < rows; ++r) {

            y[r] = Y + (first + r) * width;

            for (int c = 0; c < k; ++c)
                y[r][c] = 0.0;
        }

        /* Visitiamo le colonne del blocco locale di A. */
        for (size_t j = 0; j < n; ++j) {

            const double *x = X + j * width;

            double a[4];

            /* Prendiamo i coefficienti delle righe del gruppo. */
            for (size_t r = 0; r < rows; ++r)
                a[r] = A[(first + r) * n + j];

            /* Elaboriamo tutte le colonne del multivettore. */
            for (int c = 0; c < k; ++c) {

                const double value = x[c];

                /* Riutilizziamo X[j,c] per tutte le righe del gruppo. */
                for (size_t r = 0; r < rows; ++r)
                    y[r][c] += a[r] * value;
            }
        }
    }
}

/* Variante sperimentale: quattro righe per gruppo, con vettorizzazione
   esplicita lungo le colonne del multivettore (contigue in memoria).
   Ogni thread lavora su gruppi disgiunti: nessuna sincronizzazione su Y.
   Le ultime 1-3 righe usano il percorso SIMD con una riga alla volta. */
static void multirow4_simd(size_t m, size_t n, int k,
                           const double *restrict A, const double *restrict X,
                           double *restrict Y)
{
    const size_t width = (size_t)k;
    const size_t groups = m / 4 + (m % 4 != 0);

    #pragma omp parallel for schedule(static)
    for (size_t group = 0; group < groups; ++group) {
        const size_t first = group * 4;

        if (m - first >= 4) {
            double *y0 = Y + (first + 0) * width;
            double *y1 = Y + (first + 1) * width;
            double *y2 = Y + (first + 2) * width;
            double *y3 = Y + (first + 3) * width;

            /* Azzeramento a ogni chiamata, compresi i benchmark ripetuti. */
            #pragma omp simd
            for (int c = 0; c < k; ++c) {
                y0[c] = 0.0;
                y1[c] = 0.0;
                y2[c] = 0.0;
                y3[c] = 0.0;
            }

            for (size_t j = 0; j < n; ++j) {
                const double *x = X + j * width;
                const double a0 = A[(first + 0) * n + j];
                const double a1 = A[(first + 1) * n + j];
                const double a2 = A[(first + 2) * n + j];
                const double a3 = A[(first + 3) * n + j];

                /* Un valore di X aggiorna quattro risultati senza perdere
                   la contiguita' di ogni riga per la vettorizzazione SIMD. */
                #pragma omp simd
                for (int c = 0; c < k; ++c) {
                    const double value = x[c];
                    y0[c] += a0 * value;
                    y1[c] += a1 * value;
                    y2[c] += a2 * value;
                    y3[c] += a3 * value;
                }
            }
        } else {
            /* Gruppo incompleto: gestisce m = 1, 2, 3 (mod 4). */
            for (size_t i = first; i < m; ++i) {
                double *y = Y + i * width;
                #pragma omp simd
                for (int c = 0; c < k; ++c)
                    y[c] = 0.0;

                for (size_t j = 0; j < n; ++j) {
                    const double a = A[i * n + j];
                    const double *x = X + j * width;
                    #pragma omp simd
                    for (int c = 0; c < k; ++c)
                        y[c] += a * x[c];
                }
            }
        }
    }
}

/* Configurazione conclusiva del tuning nativo sul server: 256 x 32.
   Resta modificabile SOLO con -DMV_BLOCK_TUNING=ON nel CMakeLists.txt,
   per ripetere l'esperimento senza alterare il kernel di produzione.
   I valori restano costanti a compilazione per favorire l'ottimizzazione. */
#ifndef MV_BLOCK_N
#define MV_BLOCK_N 256
#endif
#ifndef MV_BLOCK_K
#define MV_BLOCK_K 32
#endif
#if MV_BLOCK_N < 1 || MV_BLOCK_K < 1
#error "MV_BLOCK_N e MV_BLOCK_K devono essere positivi"
#endif

/* Variante generica a blocchi del multirow4 SIMD.
   BN: numero di elementi di N per blocco, BK: colonne di X per blocco.
   Per ogni blocco 4 x BK accumuliamo localmente i risultati anziche'
   scrivere Y dopo ogni elemento di A. Non richiede alcun k predefinito.

   Ordine dei blocchi: N esterno, k interno. I blocchi di A restano piccoli
   e possono essere riutilizzati dalla cache nei diversi blocchi di k.
   k non multiplo di BK e N non multiplo di BN sono sempre supportati.
   L'ultimo gruppo incompleto di righe usa il SIMD generico.

   BN e BK sono ipotesi di tuning, non valori ottimali garantiti: la
   convenienza del blocking va misurata confrontando il kernel originale. */
static void multirow4_simd_blocked(size_t m, size_t n, int k,
                                   const double *restrict A,
                                   const double *restrict X,
                                   double *restrict Y)
{
    enum { BLOCK_N = MV_BLOCK_N, BLOCK_K = MV_BLOCK_K };
    const size_t width = (size_t)k;
    const size_t groups = m / 4 + (m % 4 != 0);

    #pragma omp parallel for schedule(static)
    for (size_t group = 0; group < groups; ++group) {
        const size_t first = group * 4;

        if (m - first < 4) {
            /* Non leggiamo mai A o Y oltre l'ultima riga valida. */
            for (size_t i = first; i < m; ++i) {
                double *y = Y + i * width;
                #pragma omp simd
                for (int c = 0; c < k; ++c) y[c] = 0.0;
                for (size_t j = 0; j < n; ++j) {
                    const double a = A[i * n + j];
                    const double *x = X + j * width;
                    #pragma omp simd
                    for (int c = 0; c < k; ++c) y[c] += a * x[c];
                }
            }
            continue;
        }

        const double *a0 = A + (first + 0) * n;
        const double *a1 = A + (first + 1) * n;
        const double *a2 = A + (first + 2) * n;
        const double *a3 = A + (first + 3) * n;
        double *y0 = Y + (first + 0) * width;
        double *y1 = Y + (first + 1) * width;
        double *y2 = Y + (first + 2) * width;
        double *y3 = Y + (first + 3) * width;

        for (size_t nb = 0; nb < n; nb += BLOCK_N) {
            const size_t nend = n - nb < BLOCK_N ? n : nb + BLOCK_N;

            for (size_t cb = 0; cb < width; cb += BLOCK_K) {
                const size_t cols = width - cb < BLOCK_K ? width - cb : BLOCK_K;
                double acc0[BLOCK_K], acc1[BLOCK_K];
                double acc2[BLOCK_K], acc3[BLOCK_K];

                /* Al primo blocco N iniziamo da zero; negli altri
                   riprendiamo la somma parziale gia' scritta su Y. */
                #pragma omp simd
                for (size_t c = 0; c < cols; ++c) {
                    acc0[c] = nb == 0 ? 0.0 : y0[cb + c];
                    acc1[c] = nb == 0 ? 0.0 : y1[cb + c];
                    acc2[c] = nb == 0 ? 0.0 : y2[cb + c];
                    acc3[c] = nb == 0 ? 0.0 : y3[cb + c];
                }

                /* Ogni elemento X[j,c] contribuisce a quattro righe.
                   Gli accumulatori sono locali e non condivisi tra thread. */
                for (size_t j = nb; j < nend; ++j) {
                    const double *x = X + j * width + cb;
                    const double v0 = a0[j];
                    const double v1 = a1[j];
                    const double v2 = a2[j];
                    const double v3 = a3[j];
                    #pragma omp simd
                    for (size_t c = 0; c < cols; ++c) {
                        const double value = x[c];
                        acc0[c] += v0 * value;
                        acc1[c] += v1 * value;
                        acc2[c] += v2 * value;
                        acc3[c] += v3 * value;
                    }
                }

                /* Un solo aggiornamento di Y per blocco N, non per j. */
                #pragma omp simd
                for (size_t c = 0; c < cols; ++c) {
                    y0[cb + c] = acc0[c];
                    y1[cb + c] = acc1[c];
                    y2[cb + c] = acc2[c];
                    y3[cb + c] = acc3[c];
                }
            }
        }
    }
}

/* Variante del blocking con accumulatori vivi attraverso TUTTI i blocchi N.
   L'ordine e' gruppo righe -> blocco k -> blocchi N -> j -> c:
   si evita il caricamento/salvataggio intermedio di Y ad ogni blocco N.
   I risultati vengono scritti una sola volta, anche nelle invocazioni ripetute.
   Non si assume che il compilatore mantenga tutti gli array nei registri:
   la verifica di eventuali spill richiede il disassemblato. */
static void multirow4_simd_blocked_acc(size_t m, size_t n, int k,
                                       const double *restrict A,
                                       const double *restrict X,
                                       double *restrict Y)
{
    enum { BLOCK_N = MV_BLOCK_N, BLOCK_K = MV_BLOCK_K };
    const size_t width = (size_t)k;
    const size_t groups = m / 4 + (m % 4 != 0);
    #pragma omp parallel for schedule(static)
    for (size_t group = 0; group < groups; ++group) {
        const size_t first = group * 4;
        if (m - first < 4) {
            for (size_t i = first; i < m; ++i) {
                double *restrict y = Y + i * width;
                #pragma omp simd
                for (int c = 0; c < k; ++c) y[c] = 0.0;
                for (size_t j = 0; j < n; ++j) {
                    const double av = A[i*n+j];
                    const double *restrict x = X+j*width;
                    #pragma omp simd
                    for (int c = 0; c < k; ++c) y[c] += av*x[c];
                }
            }
            continue;
        }
        const double *restrict a0 = A + first*n;
        const double *restrict a1 = a0+n;
        const double *restrict a2 = a1+n;
        const double *restrict a3 = a2+n;
        double *restrict y0 = Y + first*width;
        double *restrict y1 = y0+width;
        double *restrict y2 = y1+width;
        double *restrict y3 = y2+width;
        for (size_t cb = 0; cb < width; cb += BLOCK_K) {
            const size_t cols = width-cb < BLOCK_K ? width-cb : BLOCK_K;
            double s0[BLOCK_K],s1[BLOCK_K],s2[BLOCK_K],s3[BLOCK_K];
            #pragma omp simd
            for (size_t c = 0; c < cols; ++c)
                s0[c]=s1[c]=s2[c]=s3[c]=0.0;
            for (size_t nb = 0; nb < n; nb += BLOCK_N) {
                const size_t end = n-nb < BLOCK_N ? n : nb+BLOCK_N;
                for (size_t j = nb; j < end; ++j) {
                    const double *restrict x = X+j*width+cb;
                    const double v0=a0[j],v1=a1[j],v2=a2[j],v3=a3[j];
                    #pragma omp simd
                    for (size_t c = 0; c < cols; ++c) {
                        const double xv=x[c];
                        s0[c] += v0*xv;
                        s1[c] += v1*xv;
                        s2[c] += v2*xv;
                        s3[c] += v3*xv;
                    }
                }
            }
            #pragma omp simd
            for (size_t c = 0; c < cols; ++c) {
                y0[cb+c]=s0[c];y1[cb+c]=s1[c];
                y2[cb+c]=s2[c];y3[cb+c]=s3[c];
            }
        }
    }
}

/* La trasposizione avviene solo nella preparazione, non a ogni prodotto.
   La copia XT memorizza ogni colonna del multivettore in modo contiguo. */
void kernel_transpose_x(size_t n, int k, const double *restrict X,
                        double *restrict XT)
{
    const size_t width = (size_t)k;
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < k; ++c) {
        double *xt = XT + (size_t)c * n;
        for (size_t j = 0; j < n; ++j)
            xt[j] = X[j * width + (size_t)c];
    }
}

/* Una riga di A e una riga di XT sono contigue: il prodotto scalare
   puo' essere vettorizzato lungo n. La reduction e' privata del ciclo. */
static void transposed_dot_simd(size_t m, size_t n, int k,
                                const double *restrict A,
                                const double *restrict XT,
                                double *restrict Y)
{
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < m; ++i) {
        const double *a = A + i * n;
        for (int c = 0; c < k; ++c) {
            const double *x = XT + (size_t)c * n;
            double sum = 0.0;
            #pragma omp simd reduction(+:sum)
            for (size_t j = 0; j < n; ++j)
                sum += a[j] * x[j];
            Y[i * (size_t)k + (size_t)c] = sum;
        }
    }
}

/* Quattro prodotti scalari indipendenti nella stessa visita alla riga A.
   Si mantiene SIMD lungo N: A[i,*] e ogni XT[c,*] sono contigui.
   Per k non multiplo di quattro gestiamo anche gruppi di 3, 2 o 1
   senza leggere fuori dai limiti e senza fare prodotti inutili.
   XT e' gia' trasposto dalla preparazione MPI, come nel kernel originale. */
static void transposed_dot_simd_multiacc(size_t m, size_t n, int k,
                                         const double *restrict A,
                                         const double *restrict XT,
                                         double *restrict Y)
{
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < m; ++i) {
        const double *a = A + i * n;
        double *y = Y + i * (size_t)k;
        int c = 0;

        /* Quattro prodotti scalari: ciascun a[j] alimenta quattro somme.
           Le quattro reduction SIMD sono indipendenti e private. */
        for (; c + 3 < k; c += 4) {
            const double *x0 = XT + (size_t)c * n;
            const double *x1 = x0 + n;
            const double *x2 = x1 + n;
            const double *x3 = x2 + n;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            #pragma omp simd reduction(+:s0,s1,s2,s3)
            for (size_t j = 0; j < n; ++j) {
                const double av = a[j];
                s0 += av * x0[j];
                s1 += av * x1[j];
                s2 += av * x2[j];
                s3 += av * x3[j];
            }
            y[c] = s0;
            y[c+1] = s1;
            y[c+2] = s2;
            y[c+3] = s3;
        }

        /* Coda con tre colonne: utile, per esempio, quando k=3 o k=7. */
        if (k - c == 3) {
            const double *x0 = XT + (size_t)c * n;
            const double *x1 = x0 + n;
            const double *x2 = x1 + n;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            #pragma omp simd reduction(+:s0,s1,s2)
            for (size_t j = 0; j < n; ++j) {
                const double av = a[j];
                s0 += av * x0[j];
                s1 += av * x1[j];
                s2 += av * x2[j];
            }
            y[c] = s0;
            y[c+1] = s1;
            y[c+2] = s2;
        } else if (k - c == 2) {
            const double *x0 = XT + (size_t)c * n;
            const double *x1 = x0 + n;
            double s0 = 0.0, s1 = 0.0;
            #pragma omp simd reduction(+:s0,s1)
            for (size_t j = 0; j < n; ++j) {
                const double av = a[j];
                s0 += av * x0[j];
                s1 += av * x1[j];
            }
            y[c] = s0;
            y[c+1] = s1;
        } else if (k - c == 1) {
            const double *x0 = XT + (size_t)c * n;
            double s0 = 0.0;
            #pragma omp simd reduction(+:s0)
            for (size_t j = 0; j < n; ++j)
                s0 += a[j] * x0[j];
            y[c] = s0;
        }
    }
}

const char *kernel_name(Kernel kernel)
{
    switch (kernel) {

        case KERNEL_BASELINE:
            return "baseline";

        case KERNEL_SIMD:
            return "simd";

        case KERNEL_SPECIALIZED:
            return "specialized";

        case KERNEL_MULTIROW2:
            return "multirow2";

        case KERNEL_MULTIROW4:
            return "multirow4";

        case KERNEL_MULTIROW4_SIMD:
            return "multirow4_simd";

        case KERNEL_MULTIROW4_SIMD_BLOCKED:
            return "multirow4_simd_blocked";

        case KERNEL_MULTIROW4_SIMD_BLOCKED_ACC:
            return "multirow4_simd_blocked_acc";
        case KERNEL_REGISTER_TILED_CACHE:
            return "register_tiled_cache";
        case KERNEL_REGISTER_TILED_CACHE_HIERARCHY:
            return "register_tiled_cache_hierarchy";
        case KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW2:
            return "transposed_dot_simd_multirow2";
        case KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW4:
            return "transposed_dot_simd_multirow4";
        case KERNEL_TRANSPOSED_DOT_SIMD:
            return "transposed_dot_simd";

        case KERNEL_TRANSPOSED_DOT_SIMD_MULTIACC:
            return "transposed_dot_simd_multiacc";

        case KERNEL_REGISTER_TILED:
            return "register_tiled";

        case KERNEL_CUDA_BASELINE:
            return "cuda_baseline";
        case KERNEL_CUDA_BLOCK_PER_ROW:
            return "cuda_block_per_row";
        case KERNEL_CUDA_SHARED_TILED:
            return "cuda_shared_tiled";
        case KERNEL_CUDA_TENSOR_CORE:
            return "cuda_tensor_core";
    }

    return "unknown";
}

/* Report fedele alla dimensione di tile scelta in compilazione. */
#ifndef MV_REGISTER_ROWS_24
#define MV_REGISTER_ROWS_24 8
#endif
#ifndef MV_REGISTER_ROWS_32
#define MV_REGISTER_ROWS_32 6
#endif
#ifndef MV_CACHE_TILE_M
#define MV_CACHE_TILE_M 16
#endif
#ifndef MV_CACHE_TILE_N
#define MV_CACHE_TILE_N 64
#endif
#ifndef MV_HIER_L1_M
#define MV_HIER_L1_M 32
#endif
#ifndef MV_HIER_L1_N
#define MV_HIER_L1_N 48
#endif
#ifndef MV_HIER_L2_M
#define MV_HIER_L2_M 64
#endif
#ifndef MV_HIER_L2_N
#define MV_HIER_L2_N 1344
#endif
#ifndef MV_HIER_L3_M
#define MV_HIER_L3_M 64
#endif
#ifndef MV_HIER_L3_N
#define MV_HIER_L3_N 18752
#endif
#define MV_STR_(x) #x
#define MV_STR(x) MV_STR_(x)

const char *kernel_implementation(Kernel kernel, int k)
{
    if (kernel == KERNEL_REGISTER_TILED) {
#if defined(__AVX512F__) && defined(__FMA__)
        if (k <= 8) return "avx512_12x8";
        if (k <= 16) return "avx512_8x16";
        if (k <= 24) return "avx512_" MV_STR(MV_REGISTER_ROWS_24) "x24";
        if (k <= 32) return "avx512_" MV_STR(MV_REGISTER_ROWS_32) "x32";
        return "portable_k_gt_32";
#else
        return "portable_no_avx512";
#endif
    }
    if (kernel == KERNEL_REGISTER_TILED_CACHE_HIERARCHY) {
#if defined(__AVX512F__) && defined(__FMA__)
        return k<=32 ? "avx512_cache_hier_l1_" MV_STR(MV_HIER_L1_M) "x" MV_STR(MV_HIER_L1_N)
                       "_l2_" MV_STR(MV_HIER_L2_M) "x" MV_STR(MV_HIER_L2_N)
                       "_l3_" MV_STR(MV_HIER_L3_M) "x" MV_STR(MV_HIER_L3_N)
                     : "register_fallback_k_gt_32";
#else
        return "portable_no_avx512";
#endif
    }
    if (kernel == KERNEL_REGISTER_TILED_CACHE) {
#if defined(__AVX512F__) && defined(__FMA__)
        return k<=32 ? "avx512_cache_m" MV_STR(MV_CACHE_TILE_M) "_n" MV_STR(MV_CACHE_TILE_N) : "register_fallback_k_gt_32";
#else
        return "portable_no_avx512";
#endif
    }
    if (kernel == KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW2 ||
        kernel == KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW4) {
#if defined(__AVX512F__) && defined(__FMA__)
        return kernel == KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW2 ? "avx512_2rows_4columns" : "avx512_4rows_4columns";
#else
        return "portable_multirow";
#endif
    }
    if (kernel != KERNEL_SPECIALIZED) return kernel_name(kernel);
    switch (k) {
        case 3: return "fixed_k3";
        case 6: return "fixed_k6";
        case 8: return "fixed_k8";
        case 20: return "fixed_k20";
        case 32: return "fixed_k32";
        default: return "simd_fallback";
    }
}

void kernel_compute(Kernel kernel, size_t m, size_t n, int k,
                    const double *A, const double *X, double *Y)
{
    if (kernel == KERNEL_BASELINE) { baseline(m,n,k,A,X,Y); return; }
    if (kernel == KERNEL_REGISTER_TILED) {
        kernel_register_tiled(m,n,k,A,X,Y);
        return;
    }
    if (kernel == KERNEL_REGISTER_TILED_CACHE) {
        kernel_register_tiled_cache(m,n,k,A,X,Y);
        return;
    }
    if (kernel == KERNEL_REGISTER_TILED_CACHE_HIERARCHY) {
        kernel_register_tiled_cache_hierarchy(m,n,k,A,X,Y);
        return;
    }
    if (kernel == KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW2) {
        kernel_transposed_multirow2(m,n,k,A,X,Y);
        return;
    }
    if (kernel == KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW4) {
        kernel_transposed_multirow4(m,n,k,A,X,Y);
        return;
    }
    if (kernel == KERNEL_TRANSPOSED_DOT_SIMD) {
        transposed_dot_simd(m, n, k, A, X, Y);
        return;
    }
    if (kernel == KERNEL_TRANSPOSED_DOT_SIMD_MULTIACC) {
        transposed_dot_simd_multiacc(m, n, k, A, X, Y);
        return;
    }
    if (kernel == KERNEL_CUDA_BASELINE || kernel == KERNEL_CUDA_BLOCK_PER_ROW ||
        kernel == KERNEL_CUDA_SHARED_TILED || kernel == KERNEL_CUDA_TENSOR_CORE) {
        fprintf(stderr, "I kernel CUDA vanno invocati tramite mvm_apply, non kernel_compute.\n");
        abort();
    }
    if (kernel == KERNEL_MULTIROW2) {
        multirow(m, n, k, 2, A, X, Y);
        return;
    }

    if (kernel == KERNEL_MULTIROW4) {
        multirow(m, n, k, 4, A, X, Y);
        return;
    }
    if (kernel == KERNEL_MULTIROW4_SIMD) {
        multirow4_simd(m, n, k, A, X, Y);
        return;
    }
    if (kernel == KERNEL_MULTIROW4_SIMD_BLOCKED) {
        multirow4_simd_blocked(m, n, k, A, X, Y);
        return;
    }
    if (kernel == KERNEL_MULTIROW4_SIMD_BLOCKED_ACC) {
        multirow4_simd_blocked_acc(m, n, k, A, X, Y);
        return;
    }
    if (kernel == KERNEL_SPECIALIZED) {
        switch (k) {
            case 3: fixed_3(m,n,A,X,Y); return;
            case 6: fixed_6(m,n,A,X,Y); return;
            case 8: fixed_8(m,n,A,X,Y); return;
            case 20: fixed_20(m,n,A,X,Y); return;
            case 32: fixed_32(m,n,A,X,Y); return;
            default: break; /* k generico rimane sempre supportato. */
        }
    }
    simd(m,n,k,A,X,Y);
}
