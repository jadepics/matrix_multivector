#include "benchmark.h"
#include "common.h"

#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const char *summary_header =
    "label,M,N,k,P,Q,ranks,threads,kernel,implementation,generator,seed,warmup,reps,"
    "mean_s,median_s,min_s,max_s,stddev_s,p95_s,gflops,mflops,preprocess_max_s,"
    "validation,relative_error,max_abs_error,checksum,memory_total_mib,memory_max_rank_mib,"
    "breakdown,bcast_max_mean_s,compute_max_mean_s,reduce_max_mean_s,omp_proc_bind,omp_places\n";
static const char *summary_header_cuda =
    "label,M,N,k,P,Q,ranks,threads,kernel,implementation,generator,seed,warmup,reps,"
    "mean_s,median_s,min_s,max_s,stddev_s,p95_s,gflops,mflops,preprocess_max_s,"
    "validation,relative_error,max_abs_error,checksum,memory_total_mib,memory_max_rank_mib,"
    "breakdown,bcast_max_mean_s,compute_max_mean_s,reduce_max_mean_s,omp_proc_bind,omp_places,"
    "cuda_device,cuda_threads,cuda_h2d_max_mean_s,cuda_kernel_max_mean_s,cuda_d2h_max_mean_s\n";
/* Le campagne precedenti FP64 mantengono ESATTAMENTE il formato CSV storico.
   Solo i nuovi percorsi (FP32 o dataset comune) riportano metadati espliciti. */
static const char *summary_header_cuda_precision =
    "label,M,N,k,P,Q,ranks,threads,kernel,implementation,generator,seed,warmup,reps,"
    "mean_s,median_s,min_s,max_s,stddev_s,p95_s,gflops,mflops,preprocess_max_s,"
    "validation,relative_error,max_abs_error,checksum,memory_total_mib,memory_max_rank_mib,"
    "breakdown,bcast_max_mean_s,compute_max_mean_s,reduce_max_mean_s,omp_proc_bind,omp_places,"
    "cuda_device,cuda_threads,cuda_h2d_max_mean_s,cuda_kernel_max_mean_s,cuda_d2h_max_mean_s,"
    "cuda_precision,input_dataset,max_normalized_error\n";
static const char *summary_header_tc =
    "label,M,N,k,P,Q,ranks,threads,kernel,implementation,generator,seed,warmup,reps,"
    "mean_s,median_s,min_s,max_s,stddev_s,p95_s,gflops,mflops,preprocess_max_s,"
    "validation,relative_error,max_abs_error,checksum,memory_total_mib,memory_max_rank_mib,"
    "breakdown,bcast_max_mean_s,compute_max_mean_s,reduce_max_mean_s,omp_proc_bind,omp_places,"
    "cuda_device,cuda_threads,cuda_h2d_max_mean_s,cuda_kernel_max_mean_s,cuda_d2h_max_mean_s,"
    "cuda_pad_x_max_mean_s,max_normalized_error,input_type,accum_type,output_type,"
    "tc_prepare_h2d_a_max_s,tc_prepare_pad_a_max_s\n";
static const char *raw_header =
    "label,M,N,k,P,Q,ranks,threads,kernel,implementation,generator,seed,repetition,"
    "total_max_s,bcast_max_s,compute_max_s,reduce_max_s\n";

static const char *raw_header_cuda =
    "label,M,N,k,P,Q,ranks,threads,kernel,implementation,generator,seed,repetition,"
    "total_max_s,bcast_max_s,compute_max_s,reduce_max_s,"
    "cuda_device,cuda_threads,cuda_h2d_max_s,cuda_kernel_max_s,cuda_d2h_max_s\n";
static const char *raw_header_cuda_precision =
    "label,M,N,k,P,Q,ranks,threads,kernel,implementation,generator,seed,repetition,"
    "total_max_s,bcast_max_s,compute_max_s,reduce_max_s,"
    "cuda_device,cuda_threads,cuda_h2d_max_s,cuda_kernel_max_s,cuda_d2h_max_s,"
    "cuda_precision,input_dataset\n";

static const char *raw_header_tc =
    "label,M,N,k,P,Q,ranks,threads,kernel,implementation,generator,seed,repetition,"
    "total_max_s,bcast_max_s,compute_max_s,reduce_max_s,"
    "cuda_device,cuda_threads,cuda_h2d_max_s,cuda_kernel_max_s,cuda_d2h_max_s,"
    "cuda_pad_x_max_s\n";

static int is_cuda_kernel(Kernel kernel)
{
    return kernel==KERNEL_CUDA_BASELINE || kernel==KERNEL_CUDA_BLOCK_PER_ROW ||
           kernel==KERNEL_CUDA_SHARED_TILED || kernel==KERNEL_CUDA_TENSOR_CORE;
}

void benchmark_run(const Grid *g, Workspace *w, const Options *o, Sample *samples)
{
    for (int r=0; r<o->warmup; ++r) mvm_apply(g,w,o->k,o->kernel,NULL);
    for (int r=0; r<o->reps; ++r) {
        double local[8]={0.0}, maximum[8];
        /* La barriera NON entra nel tempo. Ogni run parte dopo il warm-up. */
        MV_MPI(g->grid, MPI_Barrier(g->grid));
        double begin=MPI_Wtime();
        mvm_apply(g,w,o->k,o->kernel,o->breakdown ? local+1 : NULL);
        local[0]=MPI_Wtime()-begin;
        local[4]=w->cuda_h2d_s;
        local[5]=w->cuda_kernel_s;
        local[6]=w->cuda_d2h_s;
        local[7]=w->cuda_pad_x_s;
        /* Raccogliamo i tempi dopo aver fermato il cronometro.
           Prima max sui processi, poi media sulle ripetizioni. */
        MV_MPI(g->grid, MPI_Reduce(local,maximum,8,MPI_DOUBLE,MPI_MAX,g->root,g->grid));
        if (g->rank == g->root)
            samples[r]=(Sample){maximum[0],o->breakdown ? maximum[1] : NAN,
                o->breakdown ? maximum[2] : NAN,o->breakdown ? maximum[3] : NAN,
                is_cuda_kernel(o->kernel) ? maximum[4] : NAN,
                is_cuda_kernel(o->kernel) ? maximum[5] : NAN,
                is_cuda_kernel(o->kernel) ? maximum[6] : NAN,
                o->kernel==KERNEL_CUDA_TENSOR_CORE ? maximum[7] : NAN};
    }
}

static int compare_double(const void *a, const void *b)
{
    double left=*(const double *)a, right=*(const double *)b;
    return (left > right) - (left < right);
}

Statistics benchmark_statistics(const Sample *samples, int count, MPI_Comm comm)
{
    Statistics result={0};
    double *ordered=mv_alloc((size_t)count,sizeof(double),comm);
    /* Welford: calcola la variabilita' senza sottrarre somme quasi uguali. */
    double m2=0.0;
    for (int i=0; i<count; ++i) {
        double time=samples[i].total;
        if (!isfinite(time) || time <= 0.0)
            mv_fail(comm,"Tempo nullo/non valido: aumentare la dimensione del problema.");
        ordered[i]=time;
        double delta=time-result.mean;
        result.mean += delta/(double)(i+1);
        m2 += delta*(time-result.mean);
        result.bcast_mean += samples[i].bcast/(double)count;
        result.compute_mean += samples[i].compute/(double)count;
        result.reduce_mean += samples[i].reduce/(double)count;
        if (isfinite(samples[i].cuda_kernel)) {
            result.cuda_h2d_mean += samples[i].cuda_h2d/(double)count;
            result.cuda_kernel_mean += samples[i].cuda_kernel/(double)count;
            result.cuda_d2h_mean += samples[i].cuda_d2h/(double)count;
            if (isfinite(samples[i].cuda_pad_x))
                result.cuda_pad_x_mean += samples[i].cuda_pad_x/(double)count;
        }
    }
    result.stddev=count > 1 ? sqrt(m2/(double)(count-1)) : 0.0;
    qsort(ordered,(size_t)count,sizeof(double),compare_double);
    result.minimum=ordered[0]; result.maximum=ordered[count-1];
    result.median=count%2 ? ordered[count/2] : (ordered[count/2-1]+ordered[count/2])/2.0;
    /* Percentile con rango piu' vicino, indice compreso tra 0 e count-1. */
    result.p95=ordered[(int)ceil(0.95*(double)count)-1];
    free(ordered);
    return result;
}

FILE *benchmark_open_csv(const char *path, int raw, const Options *o, MPI_Comm comm)
{
    if (!path[0]) return NULL;
    FILE *file=fopen(path,"a+");
    if (file == NULL) mv_fail(comm,"Impossibile aprire %s: creare prima la cartella.",path);
    const int cuda=is_cuda_kernel(o->kernel);
    const int tc=o->kernel == KERNEL_CUDA_TENSOR_CORE;
    const int precision_csv=cuda && !tc &&
        (o->cuda_precision==MV_CUDA_FP32 || o->cuda_inputs==MV_INPUT_FP16_EXACT);
    const char *expected = raw ? (tc ? raw_header_tc :
                         (precision_csv ? raw_header_cuda_precision : (cuda ? raw_header_cuda : raw_header)))
                         : (tc ? summary_header_tc :
                         (precision_csv ? summary_header_cuda_precision : (cuda ? summary_header_cuda : summary_header)));
    rewind(file);
    char actual[2048];
    if (fgets(actual,sizeof(actual),file)) {
        if (strcmp(actual,expected)) mv_fail(comm,"CSV %s ha un formato incompatibile.",path);
    } else {
        if (ferror(file)) mv_fail(comm,"Impossibile leggere %s.",path);
        if (fputs(expected,file) == EOF) mv_fail(comm,"Impossibile scrivere %s.",path);
    }
    if (fseek(file,0,SEEK_END)) mv_fail(comm,"Impossibile appendere a %s.",path);
    return file;
}

static void csv_text(FILE *file, const char *text)
{
    fputc('"',file);
    for (const char *p=text ? text : ""; *p; ++p) {
        if (*p == '"') fputc('"',file);
        fputc(*p,file);
    }
    fputc('"',file);
}

static void write_identity(FILE *file, const Options *o)
{
    csv_text(file,o->label);
    fprintf(file,",%zu,%zu,%d,%d,%d,%lld,%d,%s,%s,%s,%" PRIu64,
        o->M,o->N,o->k,o->P,o->Q,(long long)o->P*o->Q,o->threads,
        kernel_name(o->kernel),kernel_implementation(o->kernel,o->k),
        generator_name(o->generator),o->seed);
}

void benchmark_write_summary(FILE *file, const Options *o, const Statistics *s,
    Validation validation, double preprocess, double checksum, double memory_total,
    double memory_max, double tc_prepare_h2d_a, double tc_prepare_pad_a)
{
    if (file == NULL) return;
    double flops=(double)(2.0L*(long double)o->M*(long double)o->N*(long double)o->k);
    write_identity(file,o);
    fprintf(file,",%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,"
        "%s,%.17g,%.17g,%.17g,%.17g,%.17g,%d,%.17g,%.17g,%.17g,",
        o->warmup,o->reps,s->mean,s->median,s->minimum,s->maximum,s->stddev,s->p95,
        flops/s->mean/1e9,flops/s->mean/1e6,preprocess,
        validation.performed ? (validation.passed ? "pass" : "fail") : "not_checked",
        validation.relative_error,validation.max_abs_error,checksum,
        memory_total/1048576.0,memory_max/1048576.0,o->breakdown,
        s->bcast_mean,s->compute_mean,s->reduce_mean);
    csv_text(file,getenv("OMP_PROC_BIND")); fputc(',',file);
    csv_text(file,getenv("OMP_PLACES"));
    if (is_cuda_kernel(o->kernel)) {
        fprintf(file,",%d,%d,%.17g,%.17g,%.17g",o->cuda_device,o->cuda_threads,
                s->cuda_h2d_mean,s->cuda_kernel_mean,s->cuda_d2h_mean);
        if (o->kernel == KERNEL_CUDA_TENSOR_CORE)
            fprintf(file,",%.17g,%.17g,FP16,FP32,FP32,%.17g,%.17g",
                    s->cuda_pad_x_mean,validation.max_normalized_error,
                    tc_prepare_h2d_a,tc_prepare_pad_a);
        else if (o->cuda_precision==MV_CUDA_FP32 || o->cuda_inputs==MV_INPUT_FP16_EXACT)
            fprintf(file,",%s,%s,%.17g",o->cuda_precision==MV_CUDA_FP32?"FP32":"FP64",
                    o->cuda_inputs==MV_INPUT_FP16_EXACT?"fp16-exact":"legacy",
                    validation.max_normalized_error);
    }
    fputc('\n',file);
}

void benchmark_write_samples(FILE *file, const Options *o, const Sample *samples)
{
    if (file == NULL) return;
    for (int r=0; r<o->reps; ++r) {
        write_identity(file,o);
        fprintf(file,",%d,%.17g,%.17g,%.17g,%.17g",r+1,samples[r].total,
                samples[r].bcast,samples[r].compute,samples[r].reduce);
        if (is_cuda_kernel(o->kernel)) {
            fprintf(file,",%d,%d,%.17g,%.17g,%.17g",o->cuda_device,o->cuda_threads,
                    samples[r].cuda_h2d,samples[r].cuda_kernel,samples[r].cuda_d2h);
            if (o->kernel == KERNEL_CUDA_TENSOR_CORE)
                fprintf(file,",%.17g",samples[r].cuda_pad_x);
            else if (o->cuda_precision==MV_CUDA_FP32 || o->cuda_inputs==MV_INPUT_FP16_EXACT)
                fprintf(file,",%s,%s",o->cuda_precision==MV_CUDA_FP32?"FP32":"FP64",
                        o->cuda_inputs==MV_INPUT_FP16_EXACT?"fp16-exact":"legacy");
        }
        fputc('\n',file);
    }
}
