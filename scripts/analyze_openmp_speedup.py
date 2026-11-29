#!/usr/bin/env python3
"""Speedup appaiato di tutti i kernel CPU, per forma, k e assetto MPI/OpenMP."""
import argparse
import itertools
from pathlib import Path
from analysis_campaign_common import *


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reference',choices=CPU_KERNELS+('register_tiled_cache_hierarchy',),help='Riferimento dei grafici; CSV sempre con tutte le coppie ordinate. Se omesso, un pannello per riferimento.')
    p.add_argument('--cache-only',action='store_true',help='Campagna dedicata Cache/Hierarchy: tutte le forme presenti, media dei trial come nel CSV originale.')
    p.add_argument('--csv-only',action='store_true')
    a=p.parse_args()
    kernels=('register_tiled_cache','register_tiled_cache_hierarchy') if a.cache_only else CPU_KERNELS
    require(a.reference in (None,*kernels),'Riferimento non presente nella campagna selezionata')
    rows,plan=cpu_data(a.input_root,kernels,None if a.cache_only else ((1,1),(3,1),(1,2)), 'mean' if a.cache_only else 'median')
    plt=plotter(a.csv_only); out=outdir(a.out)
    cases=group(rows,('M','N','k','config'))
    pairs=[]
    for key,rr in sorted(cases.items()):
        by={r['kernel']:r for r in rr}
        require(set(by)==set(kernels) and len(rr)==len(kernels),f'Caso incompleto {key}')
        for ref,target in itertools.permutations(kernels,2):
            b,t=by[ref],by[target]
            pairs.append(dict(campaign=t['campaign'],matrix=t['matrix'],M=t['M'],N=t['N'],k=t['k'],config=t['config'],P=t['P'],Q=t['Q'],threads=t['threads'],reference=ref,kernel=target,
                reference_total_s=b['total_s'],kernel_total_s=t['total_s'],speedup_total=b['total_s']/t['total_s'],speedup_compute=b['compute_s']/t['compute_s'],estimator=t['estimator'],reference_validation=b['validation'],kernel_validation=t['validation']))
    write_csv(out/'openmp_by_case.csv',rows); write_csv(out/'speedup_pairs.csv',pairs)
    summary=[]
    for (m,n,k,ref,ker),rr in sorted(group(pairs,('M','N','k','reference','kernel')).items()):
        summary.append(dict(M=m,N=n,matrix=ratio(m,n),k=k,reference=ref,kernel=ker,configs=len(rr),median_speedup_total=st.median(r['speedup_total'] for r in rr),median_speedup_compute=st.median(r['speedup_compute'] for r in rr)))
    write_csv(out/'speedup_median_across_configs.csv',summary)
    if plt:
        for (m,n,c),rr in sorted(group(pairs,('M','N','config')).items()):
            refs=[a.reference] if a.reference else list(kernels)
            if a.cache_only and not a.reference: refs=[kernels[0]]
            fig,axs=plt.subplots((len(refs)+1)//2 if len(refs)>1 else 1,2 if len(refs)>1 else 1,squeeze=False,figsize=(14,4.2*((len(refs)+1)//2) if len(refs)>1 else 5),layout='constrained')
            ks=sorted({r['k'] for r in rr})
            for ax,ref in zip(axs.flat,refs):
                for ker in kernels:
                    if ker==ref: continue
                    vals={r['k']:r['speedup_total'] for r in rr if r['reference']==ref and r['kernel']==ker}
                    ax.plot(range(len(ks)),[vals[k] for k in ks],marker='o',label=ker)
                ax.axhline(1,color='black',ls='--',lw=1); axes_k(ax,ks); ax.set_ylabel('Speedup sul tempo totale'); ax.set_title('Riferimento: '+ref); ax.legend(fontsize=7)
            for ax in list(axs.flat)[len(refs):]: ax.set_visible(False)
            fig.suptitle(f'{m}×{n} ({ratio(m,n)}) — {c}\nT_riferimento / T_kernel, maggiore di 1 = più veloce')
            save(fig,out/f'speedup_{m}x{n}_{slug(c)}',plt)
    provenance(out,source=str(a.input_root.resolve()),plan=plan,kernels=kernels,method=rows[0]['estimator'],note='Confronti a identici M,N,k,config. Nessun merging di campagne. Il file across_configs è descrittivo, non strong scaling. Esclusi trial perf.')
    print(f'OK: {len(rows)} casi, {len(pairs)} rapporti ordinati, output {out}')

if __name__=='__main__': run(main)
