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
        .check_max_flops=1e8, .seed=1,
        .kernel=KERNEL_SPECIALIZED, .generator=GENERATOR_RANDOM};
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
                   !strcmp(key,"--warmup")) {
            if (!unsigned_number(value,&number) || number > INT_MAX ||
                (number == 0 && strcmp(key,"--warmup"))) goto invalid;
            if (!strcmp(key,"--k")) o->k=(int)number;
            else if (!strcmp(key,"--P")) o->P=(int)number;
            else if (!strcmp(key,"--Q")) o->Q=(int)number;
            else if (!strcmp(key,"--threads")) o->threads=(int)number;
            else if (!strcmp(key,"--reps")) o->reps=(int)number;
            else o->warmup=(int)number;
        } else if (!strcmp(key,"--atol") || !strcmp(key,"--rtol") ||
                   !strcmp(key,"--check-max-flops")) {
            double real;
            if (!real_number(value,&real)) goto invalid;
            if (!strcmp(key,"--atol")) o->atol=real;
            else if (!strcmp(key,"--rtol")) o->rtol=real;
            else {
                if (real == 0.0) goto invalid;
                o->check_max_flops=real;
            }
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
        "  --kernel baseline|simd|specialized|multirow2|multirow4|multirow4_simd|multirow4_simd_blocked|transposed_dot_simd|transposed_dot_simd_multiacc (default specialized)\n"
        "  --generator formula|random|example (default random)\n"
        "  --seed S                          seed ripetibile, default 1\n"
        "  --reps R --warmup W                default 30,3\n"
        "  --check                           confronto seriale fuori dal timing\n"
        "  --atol A --rtol R                  default 1e-12,1e-10\n"
        "  --check-max-flops F                limite seriale, default 1e8\n"
        "  --breakdown                       misura separata delle tre fasi\n"
        "  --csv FILE --samples FILE          risultati e campioni in append\n"
        "  --label TESTO                      etichetta per distinguere le prove\n"
        "  --print-grid                      stampa blocchi e offset\n"
        "  --help\n", program);
}
