#include "benchmark.h"
#include "kernel.h"
#include "matgen.h"
#include "partition.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* assert() sparisce con -DNDEBUG: questi controlli devono restare in Release. */
#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr,"FAIL %s:%d: %s\n",__FILE__,__LINE__,#condition); \
    MPI_Abort(MPI_COMM_WORLD,1); return 1; } } while (0)

/* Il nuovo kernel riceve XT esplicito; gli altri ricevono X row-major. */
static void compute_checked(Kernel kernel, size_t m, size_t n, int k,
                            const double *A, const double *X, double *Y)
{
    if (kernel != KERNEL_TRANSPOSED_DOT_SIMD &&
        kernel != KERNEL_TRANSPOSED_DOT_SIMD_MULTIACC &&
        kernel != KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW2 &&
        kernel != KERNEL_TRANSPOSED_DOT_SIMD_MULTIROW4) {
        kernel_compute(kernel, m, n, k, A, X, Y);
        return;
    }
    double *XT = malloc(n * (size_t)k * sizeof(double));
    if (XT == NULL) {
        fprintf(stderr, "FAIL: allocazione XT nel test_core\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
        abort();
    }
    kernel_transpose_x(n, k, X, XT);
    kernel_compute(kernel, m, n, k, A, XT, Y);
    free(XT);
}

int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    CHECK(provided >= MPI_THREAD_FUNNELED);
    for (size_t total=1; total<=40; ++total)
        for (int parts=1; parts<=(int)total; ++parts) {
            size_t next=0;
            for (int p=0; p<parts; ++p) {
                CHECK(partition_offset(total,parts,p) == next);
                next += partition_size(total,parts,p);
            }
            CHECK(next == total);
        }

    const double A[12]={1,2,-1,0,0,3,1,4,2,0,-2,1};
    const double X[12]={1,0,2,-1,1,0,0,2,1,3,-1,1};
    const double expected[9]={-1,0,1,9,1,5,5,-5,3};
    double Y[9];
    serial_compute(3,4,3,A,X,Y);
    for (size_t z=0; z<9; ++z) CHECK(Y[z] == expected[z]);
    for (Kernel kernel=KERNEL_BASELINE; kernel<=KERNEL_REGISTER_TILED_CACHE_HIERARCHY; ++kernel) {
        compute_checked(kernel,3,4,3,A,X,Y);
        for (size_t z=0; z<9; ++z) CHECK(Y[z] == expected[z]);
        /* Una seconda invocazione deve sovrascrivere Y, non accumularvi. */
        compute_checked(kernel,3,4,3,A,X,Y);
        for (size_t z=0; z<9; ++z) CHECK(Y[z] == expected[z]);
    }

    const int widths[]={1,3,6,8,13,20,32,33,65};
    for (size_t t=0; t<sizeof(widths)/sizeof(widths[0]); ++t) {
        int k=widths[t];
        double a[35], x[5*65], reference[7*65], output[7*65];
        for (size_t i=0; i<7; ++i)
            for (size_t j=0; j<5; ++j) a[i*5+j]=matgen_a(GENERATOR_RANDOM,99,i,j);
        for (size_t j=0; j<5; ++j)
            for (int c=0; c<k; ++c) x[j*(size_t)k+(size_t)c]=matgen_x(GENERATOR_RANDOM,99,j,c);
        serial_compute(7,5,k,a,x,reference);
        for (Kernel kernel=KERNEL_BASELINE; kernel<=KERNEL_REGISTER_TILED_CACHE_HIERARCHY; ++kernel) {
            compute_checked(kernel,7,5,k,a,x,output);
            for (size_t z=0; z<7*(size_t)k; ++z)
                CHECK(isfinite(output[z]) && fabs(output[z]-reference[z]) <= 1e-12);
        }
        /* Caso limite: risultato nullo con A nulla. */
        for (size_t z=0; z<35; ++z) a[z]=0.0;
        kernel_compute(KERNEL_SPECIALIZED,7,5,k,a,x,output);
        for (size_t z=0; z<7*(size_t)k; ++z) CHECK(output[z] == 0.0);
    }

    /* Gruppi completi e residui: m da 1 a 9 esercita tutti i resti
       rispetto ai gruppi 2 e 4. k generico e n=1/5 sono entrambi ammessi.
       Una sentinella subito dopo Y controlla che l'ultima riga non sfori. */
    for (size_t m=1; m<=9; ++m) {
        for (size_t n=1; n<=5; n+=4) {
            for (size_t t=0; t<sizeof(widths)/sizeof(widths[0]); ++t) {
                const int k=widths[t];
                double a[9*5], x[5*65], reference[9*65], output[9*65+1];
                for (size_t i=0; i<m; ++i)
                    for (size_t j=0; j<n; ++j)
                        a[i*n+j]=matgen_a(GENERATOR_RANDOM,123,i,j);
                for (size_t j=0; j<n; ++j)
                    for (int c=0; c<k; ++c)
                        x[j*(size_t)k+(size_t)c]=matgen_x(GENERATOR_RANDOM,123,j,c);
                serial_compute(m,n,k,a,x,reference);
                for (Kernel kernel=KERNEL_MULTIROW2; kernel<=KERNEL_REGISTER_TILED_CACHE_HIERARCHY; ++kernel) {
                    for (size_t z=0; z<m*(size_t)k; ++z) output[z]=789.0;
                    output[m*(size_t)k]=4567.0;
                    for (int repeat=0; repeat<2; ++repeat) {
                        compute_checked(kernel,m,n,k,a,x,output);
                        for (size_t z=0; z<m*(size_t)k; ++z)
                            CHECK(isfinite(output[z]) && fabs(output[z]-reference[z])<=1e-12);
                        CHECK(output[m*(size_t)k] == 4567.0);
                    }
                }
            }
        }
    }

    /* Blocking: esercitiamo i limiti di BN=256, BK=32 e anche i vecchi
       confini usati durante il tuning, oltre alle code di 1-3 righe.
       Il nuovo kernel deve funzionare anche per k non specializzati. */
    const size_t blocked_m[]={1,3,4,5,7,8,9};
    const size_t blocked_n[]={1,63,64,65,127,128,129,255,256,257};
    const int blocked_k[]={1,7,8,9,15,16,17,31,32,33,65};
    double block_a[9*257], block_x[257*65];
    double block_ref[9*65], block_out[9*65+1];
    for (size_t im=0; im<sizeof(blocked_m)/sizeof(blocked_m[0]); ++im) {
        const size_t m=blocked_m[im];
        for (size_t in=0; in<sizeof(blocked_n)/sizeof(blocked_n[0]); ++in) {
            const size_t n=blocked_n[in];
            for (size_t ik=0; ik<sizeof(blocked_k)/sizeof(blocked_k[0]); ++ik) {
                const int k=blocked_k[ik];
                for (size_t i=0; i<m; ++i)
                    for (size_t j=0; j<n; ++j)
                        block_a[i*n+j]=matgen_a(GENERATOR_RANDOM,2718,i,j);
                for (size_t j=0; j<n; ++j)
                    for (int c=0; c<k; ++c)
                        block_x[j*(size_t)k+(size_t)c]=matgen_x(GENERATOR_RANDOM,2718,j,c);
                serial_compute(m,n,k,block_a,block_x,block_ref);
                block_out[m*(size_t)k]=4567.0;
                for (int repeat=0; repeat<2; ++repeat) {
                    kernel_compute(KERNEL_MULTIROW4_SIMD_BLOCKED,m,n,k,
                                   block_a,block_x,block_out);
                    for (size_t z=0; z<m*(size_t)k; ++z) {
                        const double error=fabs(block_out[z]-block_ref[z]);
                        CHECK(isfinite(block_out[z]) &&
                              error<=1e-11+1e-10*fabs(block_ref[z]));
                    }
                    CHECK(block_out[m*(size_t)k] == 4567.0);
                }
            }
        }
    }

    /* Transposed Dot Multiacc: n lungo (SIMD), k=1..9 e k maggiori;
       m diverso da multipli di 4, confronti relativi e buffer sorvegliato. */
    const size_t td_ns[]={1,2,7,31,128,259};
    const int td_ks[]={1,2,3,4,5,6,7,8,9,13,20,31,32,33,65};
    double td_a[9*259], td_x[259*65];
    double td_ref[9*65], td_out[9*65+1];
    for (size_t im=1; im<=9; im+=2) {
        for (size_t in=0; in<sizeof(td_ns)/sizeof(td_ns[0]); ++in) {
            const size_t n=td_ns[in];
            for (size_t ik=0; ik<sizeof(td_ks)/sizeof(td_ks[0]); ++ik) {
                const int k=td_ks[ik];
                for (size_t i=0; i<im; ++i)
                    for (size_t j=0; j<n; ++j)
                        td_a[i*n+j]=matgen_a(GENERATOR_RANDOM,4321,i,j);
                for (size_t j=0; j<n; ++j)
                    for (int c=0; c<k; ++c)
                        td_x[j*(size_t)k+(size_t)c]=matgen_x(GENERATOR_RANDOM,4321,j,c);
                serial_compute(im,n,k,td_a,td_x,td_ref);
                td_out[im*(size_t)k]=9876.0;
                for (int repeat=0; repeat<2; ++repeat) {
                    compute_checked(KERNEL_TRANSPOSED_DOT_SIMD_MULTIACC,im,n,k,
                                    td_a,td_x,td_out);
                    for (size_t z=0; z<im*(size_t)k; ++z) {
                        const double error=fabs(td_out[z]-td_ref[z]);
                        CHECK(isfinite(td_out[z]) &&
                              error<=1e-11+1e-10*fabs(td_ref[z]));
                    }
                    CHECK(td_out[im*(size_t)k]==9876.0);
                }
            }
        }
    }

    /* I test MPI confrontano lo stesso problema su griglie diverse. */
    CHECK(matgen_a(GENERATOR_RANDOM,7,3,4) != matgen_a(GENERATOR_RANDOM,8,3,4));

    const Sample samples[3]={{.total=3,.bcast=1,.compute=2},
                             {.total=1,.compute=1},
                             {.total=2,.compute=2}};
    Statistics stats=benchmark_statistics(samples,3,MPI_COMM_WORLD);
    CHECK(stats.mean == 2.0 && stats.median == 2.0 && stats.stddev == 1.0);
    CHECK(stats.minimum == 1.0 && stats.maximum == 3.0 && stats.p95 == 3.0);
    printf("PASS: partizioni, oracolo esplicito, kernel, k generico, reinvocazione e statistiche.\n");
    MPI_Finalize();
    return 0;
}
