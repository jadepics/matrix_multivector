#include "benchmark.h"
#include "common.h"
#include "options.h"
#include "tensor_core_data.h"

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

//punto di partenza del programma
//avvio MPI per la comunicazione fra processi
//il processo con id 0 legge le opzioni del comando e le comunica agli altri
//crea la griglia dei processi ed alloca memoria necessaria ad ogni processo
//genera blocchi locali di A e X
//se al lancio viene inserito --check esegue il calcolo per la verifica
//viene avviato il benchmark per raccogliere tempi e statistiche
//infine viene liberata la memoria allocata e chiuso MPI
//nell'header sono inseriti option.h e .c che leggono le impostazioni, il .c contiene principalmente il parse
//ci sono anche i partition.h e .c che dividono righe e colonne, il .c contiene il calcolo
//grid.h e .c organizzano i processi, Grid descrive la posizione ed il lavoro assegnato ad ogni processo
//matgen.h e .c generano i numeri di A e X come da specifica che richiede di generare matrici in 3 modi: formula, random e matrici di esempio, nel .cvwngono preparati gli input prima del benchmark
//mvm.h e .c realizzano il prodotto distribuito, .h definisce workspace che contiene i buffer di mem utilizzati dal processo, .c usa Mpi per distribuire Xj lungo la colonna e calcola il contr locale parziale
//kernel.h e .c eseguono le moltiplicazioni locali e definiscono baseline, simd, specialized e multirow2/multirow4; tutti usano OpenMP
//il .c contiene le implementazioni: baseline azzera riga del ris, poi esegue moltipl e somma
//simd esegue lo stesso calcollo aggiungento un pragma e questa direttiva permette al compilatore di usare istr CPU che elaborano + valori insime
//specialized prepara funz specifiche per k, conoscere k durante la compilazione offre al compilatore possibilita di ottimizzazione
//serial calcola il ris di riferimento di correttezza
//validate.h definisce validation che conserva info riguardo la verifica, il .c raccoglie i blocchi finali di Y e li confronta. avviene prima del benchmark
//benchmark.h e .c misurano e salvano le prestazioni, .h def sample ovvero i tempi di una ripetizione e statistics media mediana min max e dev stand/percentile
//.c benchmark run esegue il warm up inizialmente poi per ogni ripetivzione allinea i processi e raccoglie i tempi, statistics calcola la media dei campioni QUESTO FILE REALIZZA GFLOPS come richiesto da traccia
//common .h dichiara le funz di servizio e la macro mv_mpi, .c implementa tutto ciò che sono le funzioni mv ed anche la macro


int main(int argc, char **argv)
{
    int provided;
    /* Solo il thread principale chiama MPI; i thread OpenMP fanno i prodotti. */
    int initialized=MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    if (initialized != MPI_SUCCESS) return EXIT_FAILURE;
    MV_MPI(MPI_COMM_WORLD,MPI_Comm_set_errhandler(MPI_COMM_WORLD,MPI_ERRORS_RETURN));
    if (provided < MPI_THREAD_FUNNELED)
        mv_fail(MPI_COMM_WORLD,"MPI non fornisce MPI_THREAD_FUNNELED.");

    int world_rank, parse_status=0;
    MV_MPI(MPI_COMM_WORLD,MPI_Comm_rank(MPI_COMM_WORLD,&world_rank));
    Options options={0};
    char error[256]={0};
    if (world_rank == 0) parse_status=options_parse(argc,argv,&options,error,sizeof(error));
    MV_MPI(MPI_COMM_WORLD,MPI_Bcast(&parse_status,1,MPI_INT,0,MPI_COMM_WORLD));
    if (parse_status != 0) {
        if (world_rank == 0) {
            if (parse_status < 0) fprintf(stderr,"%s\n",error);
            options_help(argv[0]);
        }
        MPI_Finalize();
        return parse_status < 0 ? EXIT_FAILURE : EXIT_SUCCESS;
    }
    /* Tutti eseguono lo stesso binario/ABI sul server; inviamo una sola config. */
    MV_MPI(MPI_COMM_WORLD,MPI_Bcast(&options,(int)sizeof(options),MPI_BYTE,0,MPI_COMM_WORLD));
    if (options.check && 2.0L*(long double)options.M*(long double)options.N*options.k
                          > (long double)options.check_max_flops)
        mv_fail(MPI_COMM_WORLD,"Test seriale troppo grande: usare una matrice piccola o "
                               "aumentare esplicitamente --check-max-flops.");
    omp_set_dynamic(0);
    omp_set_num_threads(options.threads);
    int actual_threads=0;
    #pragma omp parallel
    {
        #pragma omp single
        actual_threads=omp_get_num_threads();
    }
    int min_threads, max_threads;
    MV_MPI(MPI_COMM_WORLD,MPI_Allreduce(&actual_threads,&min_threads,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD));
    MV_MPI(MPI_COMM_WORLD,MPI_Allreduce(&actual_threads,&max_threads,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD));
    if (min_threads != options.threads || max_threads != options.threads)
        mv_fail(MPI_COMM_WORLD,"Thread richiesti %d, ottenuti tra %d e %d: controllare OMP_THREAD_LIMIT.",
                options.threads,min_threads,max_threads);

    MV_MPI(MPI_COMM_WORLD,MPI_Barrier(MPI_COMM_WORLD));
    double preprocessing_begin=MPI_Wtime();
    Grid grid;
    grid_create(&grid,MPI_COMM_WORLD,options.M,options.N,options.P,options.Q);
    Workspace workspace;
    if (options.kernel == KERNEL_CUDA_TENSOR_CORE) {
        workspace_create_tensor_core(&workspace,&grid,options.k);
        tc_generate_local(&grid,options.k,options.generator,options.seed,
                          workspace.A16,workspace.X16);
    } else if ((options.kernel == KERNEL_CUDA_BASELINE ||
                options.kernel == KERNEL_CUDA_BLOCK_PER_ROW ||
                options.kernel == KERNEL_CUDA_SHARED_TILED) &&
               options.cuda_precision == MV_CUDA_FP32) {
        workspace_create_cuda_fp32(&workspace,&grid,options.k);
        matgen_local_fp32(&grid,options.k,options.generator,options.seed,
                          options.cuda_inputs==MV_INPUT_FP16_EXACT,
                          workspace.A32,workspace.X32);
    } else {
        workspace_create(&workspace,&grid,options.k);
        if (options.cuda_inputs == MV_INPUT_FP16_EXACT)
            matgen_local_half_exact(&grid,options.k,options.generator,options.seed,
                                   workspace.A,workspace.X);
        else
            matgen_local(&grid,options.k,options.generator,options.seed,
                         workspace.A,workspace.X);
    }
    workspace_prepare_transposed(&grid,&workspace,options.k,options.kernel);
    workspace_prepare_cuda(&grid,&workspace,options.k,options.kernel,
                           options.cuda_device,options.cuda_threads,
                           options.cuda_tile_m,options.cuda_tile_n,options.cuda_tile_k);
    double preprocessing=MPI_Wtime()-preprocessing_begin;
    double preprocess_max=0.0, memory_total=0.0, memory_max=0.0;
    MV_MPI(grid.grid,MPI_Reduce(&preprocessing,&preprocess_max,1,MPI_DOUBLE,MPI_MAX,grid.root,grid.grid));
    MV_MPI(grid.grid,MPI_Reduce(&workspace.memory_bytes,&memory_total,1,MPI_DOUBLE,MPI_SUM,grid.root,grid.grid));
    MV_MPI(grid.grid,MPI_Reduce(&workspace.memory_bytes,&memory_max,1,MPI_DOUBLE,MPI_MAX,grid.root,grid.grid));
    double tc_prepare_local[2]={workspace.tc_prepare_h2d_a_s,workspace.tc_prepare_pad_a_s};
    double tc_prepare_max[2]={0.0,0.0};
    MV_MPI(grid.grid,MPI_Reduce(tc_prepare_local,tc_prepare_max,2,MPI_DOUBLE,
                                MPI_MAX,grid.root,grid.grid));
    if (options.print_grid) grid_print(&grid);

    Validation validation={.performed=0,.passed=0,.relative_error=NAN,
                            .max_abs_error=NAN,.max_normalized_error=NAN};
    if (options.check) {
        mvm_apply(&grid,&workspace,options.k,options.kernel,NULL);
        validation=validate_result(&grid,&workspace,&options);
        if (!validation.passed) mv_fail(grid.grid,"Risultato non corretto: benchmark interrotto.");
    }
    Sample *samples=NULL;
    FILE *summary=NULL, *raw=NULL;
    if (grid.rank == grid.root) {
        samples=mv_alloc((size_t)options.reps,sizeof(Sample),grid.grid);
        summary=benchmark_open_csv(options.csv,0,&options,grid.grid);
        raw=benchmark_open_csv(options.samples,1,&options,grid.grid);
    }
    benchmark_run(&grid,&workspace,&options,samples);
    double checksum=result_checksum(&grid,&workspace);
    if (grid.rank == grid.root) {
        Statistics statistics=benchmark_statistics(samples,options.reps,grid.grid);
        double operations=(double)(2.0L*(long double)options.M*(long double)options.N*options.k);
        printf("M=%zu N=%zu k=%d grid=%dx%d thread/processo=%d kernel=%s\n",
            options.M,options.N,options.k,options.P,options.Q,options.threads,
            kernel_implementation(options.kernel,options.k));
        printf("Tempo medio=%.9g s; GFLOPS=%.6f; mediana=%.9g s; dev.std=%.3g s\n",
            statistics.mean,operations/statistics.mean/1e9,statistics.median,statistics.stddev);
        printf("Ripetizioni=%d warmup=%d checksum=%.17g; validazione=%s\n",
            options.reps,options.warmup,checksum,validation.performed ? "PASS" : "non richiesta");
        if (options.kernel==KERNEL_CUDA_BASELINE || options.kernel==KERNEL_CUDA_BLOCK_PER_ROW ||
            options.kernel==KERNEL_CUDA_SHARED_TILED)
            printf("CUDA precisione=%s, input=%s\n",
                   options.cuda_precision==MV_CUDA_FP32?"FP32":"FP64",
                   options.cuda_inputs==MV_INPUT_FP16_EXACT?"fp16-exact":"legacy");
        if (options.kernel == KERNEL_CUDA_BASELINE || options.kernel == KERNEL_CUDA_BLOCK_PER_ROW ||
            options.kernel == KERNEL_CUDA_SHARED_TILED ||
            options.kernel == KERNEL_CUDA_TENSOR_CORE)
            printf("CUDA device=%d, thread/blocco=%d, GPU H2D X=%.9g s, kernel=%.9g s, D2H Y=%.9g s (medie dei massimi MPI)\n",
                options.cuda_device,options.cuda_threads,
                statistics.cuda_h2d_mean,statistics.cuda_kernel_mean,statistics.cuda_d2h_mean);
        if (options.kernel == KERNEL_CUDA_TENSOR_CORE)
            printf("Tensor Core FP16xFP16 -> FP32 WMMA %dx%dx16; H2D A prep=%.9g s, "
                   "padding A prep=%.9g s, padding X medio=%.9g s; "
                   "max error norm=%.6g\n",
                   options.cuda_tile_m,options.cuda_tile_k,
                   workspace.tc_prepare_h2d_a_s,workspace.tc_prepare_pad_a_s,
                   statistics.cuda_pad_x_mean,validation.max_normalized_error);
        if (options.kernel == KERNEL_CUDA_TENSOR_CORE && statistics.cuda_kernel_mean>0.0)
            printf("Tensor Core GFLOPS utili: MMA=%.6f, "
                   "GPU pack+MMA=%.6f (medie dei massimi MPI)\n",
                   operations/statistics.cuda_kernel_mean/1e9,
                   operations/(statistics.cuda_pad_x_mean+statistics.cuda_kernel_mean)/1e9);
        if (options.kernel == KERNEL_CUDA_SHARED_TILED)
            printf("CUDA Shared tiled: BM=%d BN=%d BK=%d, shared memory/blocco=%zu byte\n",
                options.cuda_tile_m,options.cuda_tile_n,options.cuda_tile_k,
                ((size_t)options.cuda_tile_m * (size_t)(options.cuda_tile_n+1) +
                 (size_t)options.cuda_tile_n * (size_t)options.cuda_tile_k)*
                 (options.cuda_precision==MV_CUDA_FP32?sizeof(float):sizeof(double)));
        if (options.breakdown)
            printf("Media dei massimi per fase: Bcast=%.6g s, calcolo=%.6g s, Reduce=%.6g s\n",
                statistics.bcast_mean,statistics.compute_mean,statistics.reduce_mean);
        benchmark_write_summary(summary,&options,&statistics,validation,preprocess_max,
                                 checksum,memory_total,memory_max,
                                 tc_prepare_max[0],tc_prepare_max[1]);
        benchmark_write_samples(raw,&options,samples);
        if (summary && (ferror(summary) || fclose(summary))) mv_fail(grid.grid,"Scrittura CSV fallita.");
        if (raw && (ferror(raw) || fclose(raw))) mv_fail(grid.grid,"Scrittura campioni fallita.");
        free(samples);
    }
    workspace_destroy(&workspace);
    grid_destroy(&grid);
    return MPI_Finalize() == MPI_SUCCESS ? EXIT_SUCCESS : EXIT_FAILURE;
}
