/* Sostituto minimale di mvm usato esclusivamente dai test Python del runner.
   Non simula una GPU: produce CSV sintatticamente coerenti e risultati fittizi. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *arg(int argc, char **argv, const char *key, const char *fallback)
{
    for (int i=1; i+1<argc; ++i) if (!strcmp(argv[i],key)) return argv[i+1];
    return fallback;
}
static int has(int argc, char **argv, const char *key)
{
    for (int i=1; i<argc; ++i) if (!strcmp(argv[i],key)) return 1;
    return 0;
}

int main(int argc,char **argv)
{
    if (has(argc,argv,"--check")) {
        fprintf(stderr,"Validazione seriale: PASS, errore relativo=0, massimo assoluto=0\n");
        return 0;
    }
    int m=atoi(arg(argc,argv,"--M","17")), n=atoi(arg(argc,argv,"--N","19"));
    int k=atoi(arg(argc,argv,"--k","3")), reps=atoi(arg(argc,argv,"--reps","2"));
    const char *kernel=arg(argc,argv,"--kernel","cuda_baseline");
    const char *label=arg(argc,argv,"--label","test");
    const char *seed=arg(argc,argv,"--seed","1");
    const char *warmup=arg(argc,argv,"--warmup","1");
    const char *device=arg(argc,argv,"--cuda-device","0");
    int threads=!strcmp(kernel,"cuda_shared_tiled")?64:
                !strcmp(kernel,"cuda_block_per_row")?512:256;
    FILE *raw=fopen(arg(argc,argv,"--samples",""),"w");
    FILE *summary=fopen(arg(argc,argv,"--csv",""),"w");
    if (!raw || !summary) return 2;
    fprintf(raw,"label,M,N,k,P,Q,ranks,threads,kernel,implementation,generator,seed,repetition,"
            "total_max_s,bcast_max_s,compute_max_s,reduce_max_s,cuda_device,cuda_threads,"
            "cuda_h2d_max_s,cuda_kernel_max_s,cuda_d2h_max_s\n");
    fprintf(summary,"label,M,N,k,P,Q,ranks,threads,kernel,implementation,generator,seed,warmup,reps,"
            "mean_s,median_s,min_s,max_s,stddev_s,p95_s,gflops,mflops,preprocess_max_s,"
            "validation,relative_error,max_abs_error,checksum,memory_total_mib,memory_max_rank_mib,"
            "breakdown,bcast_max_mean_s,compute_max_mean_s,reduce_max_mean_s,omp_proc_bind,omp_places,"
            "cuda_device,cuda_threads,cuda_h2d_max_mean_s,cuda_kernel_max_mean_s,cuda_d2h_max_mean_s\n");
    double operations=2.0*m*n*k;
    double factor=!strcmp(kernel,"cuda_baseline")?1.0:
                  !strcmp(kernel,"cuda_block_per_row")?0.8:0.7;
    double t=0.00005 + operations/1e11*factor;
    for (int i=0; i<reps; ++i)
        fprintf(raw,"%s,%d,%d,%d,1,1,1,1,%s,%s,random,%s,%d,%.15g,0,%.15g,0,%s,%d,%.15g,%.15g,%.15g\n",
            label,m,n,k,kernel,kernel,seed,i+1,t*1.25,t*1.24,device,threads,t*.15,t,t*.05);
    fprintf(summary,"%s,%d,%d,%d,1,1,1,1,%s,%s,random,%s,%s,%d,%.15g,%.15g,%.15g,%.15g,0,%.15g,"
            "%.15g,%.15g,0.05,not_checked,nan,nan,42,22,22,1,0,%.15g,0,,,"
            "%s,%d,%.15g,%.15g,%.15g\n",
            label,m,n,k,kernel,kernel,seed,warmup,reps,t*1.25,t*1.25,t*1.25,t*1.25,t*1.25,
            operations/(t*1.25)/1e9,operations/(t*1.25)/1e6,t*1.24,
            device,threads,t*.15,t,t*.05);
    fclose(raw);fclose(summary);
    return 0;
}
