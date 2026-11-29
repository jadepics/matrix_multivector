#!/usr/bin/env python3
"""GFLOPS utili al variare di k, CPU e GPU in grafici separati."""
import argparse
from pathlib import Path
from analysis_campaign_common import *


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--openmp-root',type=Path,required=True)
    p.add_argument('--cuda-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--csv-only',action='store_true')
    a=p.parse_args(); cpu,cp=cpu_data(a.openmp_root); gpu,gp=cuda_data(a.cuda_root)
    plt=plotter(a.csv_only); out=outdir(a.out)
    write_csv(out/'gflops_openmp.csv',cpu); write_csv(out/'gflops_cuda.csv',gpu)
    if plt:
        for (m,n,c),rr in sorted(group(cpu,('M','N','config')).items()):
            fig,axs=plt.subplots(1,2,figsize=(14,5),layout='constrained')
            ks=sorted({r['k'] for r in rr})
            for ax,field,title in zip(axs,('gflops_total','gflops_compute'),('Invocazione distribuita','Solo calcolo locale (max rank)')):
                for ker,gg in sorted(group(rr,('kernel',)).items()):
                    by={r['k']:r[field] for r in gg}; ax.plot(range(len(ks)),[by[k] for k in ks],marker='o',label=ker[0])
                axes_k(ax,ks); ax.set_ylabel('GFLOPS utili'); ax.set_title(title); ax.legend(fontsize=8)
            fig.suptitle(f'OpenMP FP64 — {m}×{n} ({ratio(m,n)}) — {c}')
            save(fig,out/f'openmp_{m}x{n}_{slug(c)}',plt)
        for (m,n,p1,q),rr in sorted(group(gpu,('M','N','P','Q')).items()):
            fig,axs=plt.subplots(2,3,figsize=(16,9),layout='constrained')
            ks=sorted({r['k'] for r in rr})
            for i,(field,title) in enumerate((('gflops_total','Invocazione distribuita'),('gflops_kernel','Solo kernel / WMMA'))):
                for j,prec in enumerate(('FP64','FP32','FP16/FP32')):
                    ax=axs[i,j]
                    for (ker,prof),gg in sorted(group([r for r in rr if r['precision']==prec],('kernel','profile')).items()):
                        by={r['k']:r[field] for r in gg}; ax.plot(range(len(ks)),[by[k] for k in ks],marker='o',label=ker+'\n'+prof)
                    axes_k(ax,ks); ax.set_ylabel('GFLOPS utili'); ax.set_title(f'{prec} — {title}'); ax.legend(fontsize=7)
            fig.suptitle(f'CUDA — {m}×{n} — MPI {p1}×{q}\nInput comuni fp16-exact; precisioni distinte')
            save(fig,out/f'cuda_{m}x{n}_P{p1}Q{q}',plt)
    provenance(out,openmp_source=str(a.openmp_root.resolve()),cuda_source=str(a.cuda_root.resolve()),openmp_plan=cp,cuda_manifest=gp,method='2*M*N*k/(1e9*T). CPU mediana delle medie trial, CUDA mediana delle mediane trial.',note='Nessun confronto CPU/GPU diretto: dataset e protocolli differenti. CUDA kernel-only esclude pack X; totale lo include. Nessuna operazione su padding nel numeratore. Le forme CUDA effettivamente disponibili sono quelle del manifest, non si inventano matrici M=3N.')
    print(f'OK: {len(cpu)} casi OpenMP, {len(gpu)} casi CUDA, output {out}')

if __name__=='__main__': run(main)
