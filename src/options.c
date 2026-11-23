#include "options.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int unsigned_number(const char *text, uint64_t *value)
{
    if (text[0] < '0' || text[0] > '9') return 0;
    errno = 0;
    char *end;
    uintmax_t parsed = strtoumax(text, &end, 10);
    if (errno || *end || parsed > UINT64_MAX) return 0;
    *value = (uint64_t)parsed;
    return 1;
}

static int real_number(const char *text, double *value)
{
    errno = 0;
    char *end;
    double parsed = strtod(text, &end);
    if (errno || end == text || *end || !isfinite(parsed) || parsed < 0.0) return 0;
    *value = parsed;
    return 1;
}

int options_parse(int argc, char **argv, Options *o, char *error, size_t capacity)
{
    *o = (Options){.M=256, .N=256, .k=3, .P=1, .Q=1, .threads=1,
        .reps=30, .warmup=3, .atol=1e-12, .rtol=1e-10,
        .check_max_flops=1e8, .tc_max_norm_error=5e-3, .seed=1,
        .cuda_threads=256, .cuda_device=0,
        // Configurazione globale selezionata dal tuning Quadro RTX 5000.
        .cuda_tile_m=16, .cuda_tile_n=32, .cuda_tile_k=4,
        .kernel=KERNEL_SPECIALIZED, .generator=GENERATOR_RANDOM};
    int cuda_threads_explicit = 0, atol_explicit=0, rtol_explicit=0;
    int cuda_precision_explicit=0, cuda_inputs_explicit=0;
    int cuda_tile_m_explicit=0, cuda_tile_k_explicit=0;
    for (int i = 1; i < argc; ++i) {
        const char *key = argv[i];
        if (!strcmp(key,"--help") || !strcmp(key,"-h")) return 1;
        if (!strcmp(key,"--check")) { o->check=1; continue; }
        if (!strcmp(key,"--breakdown")) { o->breakdown=1; continue; }
        if (!strcmp(key,"--print-grid")) { o->print_grid=1; continue; }
        if (++i == argc) {
            snprintf(error, capacity, "Manca il valore dopo %s.", key);
            return -1;
        }
        const char *value = argv[i];
        uint64_t number;
        if (!strcmp(key,"--M") || !strcmp(key,"--N")) {
            if (!unsigned_number(value,&number) || number == 0 || number > SIZE_MAX)
                goto invalid;
            if (!strcmp(key,"--M")) o->M=(size_t)number;
            else o->N=(size_t)number;
        } else if (!strcmp(key,"--seed")) {
            if (!unsigned_number(value,&o->seed)) goto invalid;
        } else if (!strcmp(key,"--k") || !strcmp(key,"--P") || !strcmp(key,"--Q") ||
                   !strcmp(key,"--threads") || !strcmp(key,"--reps") ||
                   !strcmp(key,"--warmup") || !strcmp(key,"--cuda-threads") ||
                   !strcmp(key,"--cuda-device") ||
                   !strcmp(key,"--cuda-tile-m") || !strcmp(key,"--cuda-tile-n") ||
                   !strcmp(key,"--cuda-tile-k")) {
            if (!unsigned_number(value,&number) || number > INT_MAX ||
                (number == 0 && strcmp(key,"--warmup") &&
                 strcmp(key,"--cuda-device"))) goto invalid;
            if (!strcmp(key,"--k")) o->k=(int)number;
            else if (!strcmp(key,"--P")) o->P=(int)number;
            else if (!strcmp(key,"--Q")) o->Q=(int)number;
            else if (!strcmp(key,"--threads")) o->threads=(int)number;
            else if (!strcmp(key,"--reps")) o->reps=(int)number;
            else if (!strcmp(key,"--cuda-threads")) {
                o->cuda_threads = (int)number;
                cuda_threads_explicit = 1;
            }
            else if (!strcmp(key,"--cuda-device")) o->cuda_device=(int)number;
            else if (!strcmp(key,"--cuda-tile-m")) {o->cuda_tile_m=(int)number;cuda_tile_m_explicit=1;}
            else if (!strcmp(key,"--cuda-tile-n")) o->cuda_tile_n=(int)number;
            else if (!strcmp(key,"--cuda-tile-k")) {o->cuda_tile_k=(int)number;cuda_tile_k_explicit=1;}
            else o->warmup=(int)number;
        } else if (!strcmp(key,"--atol") || !strcmp(key,"--rtol") ||
                   !strcmp(key,"--check-max-flops") || !strcmp(key,"--tc-max-norm-error")) {
            double real;
            if (!real_number(value,&real)) goto invalid;
            if (!strcmp(key,"--atol")) { o->atol=real; atol_explicit=1; }
            else if (!strcmp(key,"--rtol")) { o->rtol=real; rtol_explicit=1; }
            else if (!strcmp(key,"--tc-max-norm-error")) o->tc_max_norm_error=real;
            else {
                if (real == 0.0) goto invalid;
                o->check_max_flops=real;
            }
        } else if (!strcmp(key,"--cuda-precision")) {
            if (!strcmp(value,"fp64")) o->cuda_precision=MV_CUDA_FP64;
            else if (!strcmp(value,"fp32")) o->cuda_precision=MV_CUDA_FP32;
            else goto invalid;
            cuda_precision_explicit=1;
        } else if (!strcmp(key,"--cuda-inputs")) {
            if (!strcmp(value,"legacy")) o->cuda_inputs=MV_INPUT_LEGACY;
            else if (!strcmp(value,"fp16-exact")) o->cuda_inputs=MV_INPUT_FP16_EXACT;
            else goto invalid;
            cuda_inputs_explicit=1;
        } else if (!strcmp(key,"--kernel")) {
                       if (!strcmp(value,"baseline")) o->kernel=KERNEL_BASELINE;
                       else if (!strcmp(value,"simd")) o->kernel=KERNEL_SIMD;
                       else if (!strcmp(value,"specialized")) o->kernel=KERNEL_SPECIALIZED;
                       else if (!strcmp(value,"multirow2")) o->kernel=KERNEL_MULTIROW2;
                       else if (!strcmp(value,"multirow4")) o->kernel=KERNEL_MULTIROW4;
                       else if (!strcmp(value,"multirow4_simd")) o->kernel=KERNEL_MULTIROW4_SIMD;
                       else if (!strcmp(value,"multirow4_simd_blocked")) o->kernel=KERNEL_MULTIROW4_SIMD_BLOCKED;
                       else if (!strcmp(value,"transposed_dot_simd")) o->kernel=KERNEL_TRANSPOSED_DOT_SIMD;
                       else if (!strcmp(value,"transposed_dot_simd_multiacc")) o->kernel=KERNEL_TRANSPOSED_DOT_SIMD_MULTIACC;
                       else if (!strcmp(value,"register_tiled")) o->kernel=KERNEL_REGISTER_TILED;
                       else if (!strcmp(value,"register_tiled_cache")) o->kernel=KERNEL_REGISTER_TILED_CACHE;
                       else if (!strcmp(value,"register_tiled_cache_hierarchy")) o->kernel=KERNEL_REGISTER_TILED_CACHE_HIERARCHY;
                       else if (!strcmp(value,"multirow4_simd_blocked_acc")) o->kernel=KERNEL_MULTIROW4_SIMD_BLOCKED_ACC;
                       else if (!strcmp(value,"transposed_dot_simd_multirow2")) o->kernel=KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW2;
                       else if (!strcmp(value,"transposed_dot_simd_multirow4")) o->kernel=KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW4;
                       else if (!strcmp(value,"cuda_baseline")) o->kernel=KERNEL_CUDA_BASELINE;
                       else if (!strcmp(value,"cuda_block_per_row")) o->kernel=KERNEL_CUDA_BLOCK_PER_ROW;
                       else if (!strcmp(value,"cuda_shared_tiled")) o->kernel=KERNEL_CUDA_SHARED_TILED;
                       else if (!strcmp(value,"cuda_tensor_core")) o->kernel=KERNEL_CUDA_TENSOR_CORE;
                       else goto invalid;
        } else if (!strcmp(key,"--generator")) {
            if (!strcmp(value,"formula")) o->generator=GENERATOR_FORMULA;
            else if (!strcmp(value,"random")) o->generator=GENERATOR_RANDOM;
            else if (!strcmp(value,"example")) o->generator=GENERATOR_EXAMPLE;
            else goto invalid;
        } else if (!strcmp(key,"--csv") || !strcmp(key,"--samples") ||
                   !strcmp(key,"--label")) {
            char *destination = !strcmp(key,"--csv") ? o->csv
                              : !strcmp(key,"--samples") ? o->samples : o->label;
            size_t limit = !strcmp(key,"--label") ? sizeof(o->label) : sizeof(o->csv);
            if (strlen(value) >= limit || strchr(value,'\n') || strchr(value,'\r'))
                goto invalid;
            strcpy(destination,value);
        } else {
            snprintf(error, capacity, "Opzione sconosciuta: %s.", key);
            return -1;
        }
        continue;
invalid:
        snprintf(error, capacity, "Valore non valido per %s: %s.", key, value);
        return -1;
    }
    const int conventional_cuda = o->kernel == KERNEL_CUDA_BASELINE ||
                                  o->kernel == KERNEL_CUDA_BLOCK_PER_ROW ||
                                  o->kernel == KERNEL_CUDA_SHARED_TILED;
    if (!conventional_cuda && o->kernel != KERNEL_CUDA_TENSOR_CORE &&
        (cuda_precision_explicit || cuda_inputs_explicit)) {
        snprintf(error,capacity,"--cuda-precision e --cuda-inputs richiedono un kernel CUDA.");
        return -1;
    }
    if (o->kernel == KERNEL_CUDA_TENSOR_CORE && cuda_precision_explicit) {
        snprintf(error,capacity,"Tensor Core usa sempre input FP16 e output FP32: omettere --cuda-precision.");
        return -1;
    }
    if (o->kernel == KERNEL_CUDA_TENSOR_CORE && cuda_inputs_explicit &&
        o->cuda_inputs != MV_INPUT_FP16_EXACT) {
        snprintf(error,capacity,"Tensor Core accetta soltanto --cuda-inputs fp16-exact.");
        return -1;
    }
    if (o->kernel == KERNEL_CUDA_TENSOR_CORE)
        o->cuda_inputs=MV_INPUT_FP16_EXACT;
    if (conventional_cuda && o->cuda_precision == MV_CUDA_FP32) {
        if (!atol_explicit) o->atol=1e-6;
        if (!rtol_explicit) o->rtol=1e-4;
    }
    if (o->kernel == KERNEL_CUDA_TENSOR_CORE) {
        /* I default di tiled FP64 non si applicano a WMMA: 32x8. */
        if (!cuda_tile_m_explicit) o->cuda_tile_m=32;
        if (!cuda_tile_k_explicit) o->cuda_tile_k=8;
        if (!atol_explicit) o->atol=1e-6;
        if (!rtol_explicit) o->rtol=1e-3;
        if (cuda_threads_explicit && o->cuda_threads != 32) {
            snprintf(error,capacity,"Tensor Core WMMA usa esattamente 32 thread/blocco.");
            return -1;
        }
        o->cuda_threads=32;
        const int tm=o->cuda_tile_m, tk=o->cuda_tile_k;
        if (!((tm==32 && tk==8) || (tm==16 && tk==16) ||
              (tm==8 && tk==32))) {
            snprintf(error,capacity,"Tensor Core: --cuda-tile-m/--cuda-tile-k "
                                    "ammessi (32,8), (16,16), (8,32).");
            return -1;
        }
    }
    // Configurazione scelta dal tuning sulla Quadro RTX 5000:
    // 16 warp per blocco = 512 thread.
    if (o->kernel == KERNEL_CUDA_BLOCK_PER_ROW && !cuda_threads_explicit) {
        o->cuda_threads = 512;
    }
    if (o->kernel == KERNEL_CUDA_SHARED_TILED) {
        const int tm = o->cuda_tile_m, tn = o->cuda_tile_n, tk = o->cuda_tile_k;
        const int allowed = (tm == 16 && tn == 32 && (tk == 4 || tk == 8 || tk == 16)) ||
                            (tm == 16 && tn == 64 && tk == 8) ||
                            (tm == 32 && tn == 64 && tk == 8);
        if (!allowed) {
            snprintf(error,capacity,"Tile non supportato: usare (16,32,4), (16,32,8), "
                                    "(16,64,8), (32,64,8) o (16,32,16).");
            return -1;
        }
        if (cuda_threads_explicit && o->cuda_threads != tm*tk) {
            snprintf(error,capacity,"Per shared tiled --cuda-threads, se specificato, deve essere "
                                    "uguale a --cuda-tile-m * --cuda-tile-k.");
            return -1;
        }
        o->cuda_threads = tm*tk;
    }
    if (o->kernel == KERNEL_CUDA_BASELINE || o->kernel == KERNEL_CUDA_BLOCK_PER_ROW ||
        o->kernel == KERNEL_CUDA_SHARED_TILED || o->kernel == KERNEL_CUDA_TENSOR_CORE) {
#ifndef MV_ENABLE_CUDA
        snprintf(error,capacity,"I kernel CUDA richiedono compilazione con -DMV_ENABLE_CUDA=ON.");
        return -1;
#endif
        if ((o->kernel == KERNEL_CUDA_TENSOR_CORE && o->cuda_threads != 32) ||
            (o->kernel != KERNEL_CUDA_TENSOR_CORE && o->cuda_threads != 64 &&
             o->cuda_threads != 128 && o->cuda_threads != 256 &&
             o->cuda_threads != 512)) {
            snprintf(error,capacity,"--cuda-threads: TC=32; altri CUDA=64,128,256,512.");
            return -1;
        }
    }
    if (o->generator == GENERATOR_EXAMPLE && (o->M != 3 || o->N != 4 || o->k != 3)) {
        snprintf(error, capacity, "Il generatore example richiede M=3, N=4, k=3.");
        return -1;
    }
    if (o->csv[0] && o->samples[0] && !strcmp(o->csv,o->samples)) {
        snprintf(error, capacity, "CSV di riepilogo e campioni devono avere percorsi diversi.");
        return -1;
    }
    return 0;
}

void options_help(const char *program)
{
    printf("Uso: mpiexec -n P*Q %s [opzioni]\n"
        "  --M RIGHE --N COLONNE --k VETTORI  (default 256,256,3)\n"
        "  --P RIGHE_GRID --Q COLONNE_GRID    (default 1,1)\n"
        "  --threads T                       thread per processo, default 1\n"
        "  --cuda-threads T                  TC=32; baseline=256; block_per_row=512\n"
        "  --cuda-precision fp64|fp32        tre CUDA classici; default fp64\n"
        "  --cuda-inputs legacy|fp16-exact  input comuni rappresentabili in half; default legacy\n"
        "  --cuda-tile-m BM                  righe tile Shared tiled, default 16\n"
        "  --cuda-tile-n BN                  profondita' tile Shared tiled, default 32\n"
        "  --cuda-tile-k BK                  colonne tile Shared tiled, default 4\n"        "  --cuda-device D                   indice GPU CUDA, default 0\n"
        "  shared tiled: thread/blocco = BM*BK (default 64), geometrie nel documento CUDA_SHARED_TILED\n"
        "  tensor core: --cuda-tile-m / --cuda-tile-k = 32x8 (default),16x16,8x32; 32 thread\n"
        "  --kernel baseline|simd|specialized|multirow2|multirow4|multirow4_simd|multirow4_simd_blocked|transposed_dot_simd|transposed_dot_simd_multiacc|register_tiled|register_tiled_cache|register_tiled_cache_hierarchy|multirow4_simd_blocked_acc|transposed_dot_simd_multirow2|transposed_dot_simd_multirow4|cuda_baseline|cuda_block_per_row|cuda_shared_tiled|cuda_tensor_core (default specialized)\n"
        "  --generator formula|random|example (default random)\n"
        "  --seed S                          seed ripetibile, default 1\n"
        "  --reps R --warmup W                default 30,3\n"
        "  --check                           confronto seriale fuori dal timing\n"
        "  --atol A --rtol R                  FP64=1e-12,1e-10; FP32=1e-6,1e-4; TC=1e-6,1e-3\n"
        "  --tc-max-norm-error E             TC errore massimo normalizzato, default 0.005\n"
        "  --check-max-flops F                limite seriale, default 1e8\n"
        "  --breakdown                       misura separata delle tre fasi\n"
        "  --csv FILE --samples FILE          risultati e campioni in append\n"
        "  --label TESTO                      etichetta per distinguere le prove\n"
        "  --print-grid                      stampa blocchi e offset\n"
        "  --help\n", program);
}
