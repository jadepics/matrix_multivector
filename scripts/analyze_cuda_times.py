#!/usr/bin/env python3
"""Tempi di distribuzione MPI, trasferimento GPU e calcolo per forma e profilo."""
import argparse
from pathlib import Path
from analysis_campaign_common import *


def sample_distributions(root, rows, meta):
    """Check all sample identities and reproduce phase estimates; report empirical percentiles."""
    path=root/'all_samples.csv'
    expected={(r['M'],r['N'],r['k'],r['P'],r['Q'],r['kernel'],r['profile']):r for r in rows}
    samples=defaultdict(lambda: defaultdict(dict))
    for s in read_csv(path):
        key=tuple(int(s[x]) for x in ('M','N','k','P','Q'))+(s['kernel'],s['profile'])
        require(key in expected,f'Campione inatteso {key}')
        r=expected[key]; trial=int(s['trial']); rep=int(s['repetition'])
        require(1<=trial<=meta['trials'] and 1<=rep<=meta['reps'] and rep not in samples[key][trial], f'Campione duplicato o fuori piano {key} {trial} {rep}')
        require(s['study']=='precision' and s['precision']==r['precision'] and s['input_dataset']=='fp16-exact' and int(s['seed'])==meta['seed'], f'Metadati campione incoerenti {key}')
        samples[key][trial][rep]={f:number(s[f],f,f in ('total_max_s','cuda_kernel_max_s')) for f in (*PHASES,'total_max_s','compute_max_s') if r[f] is not None}
    require(set(samples)==set(expected),'Casi mancanti in all_samples.csv')
    result=[]
    for key,r in sorted(expected.items()):
        by_trial=samples[key]
        require(set(by_trial)==set(range(1,meta['trials']+1)) and all(set(v)==set(range(1,meta['reps']+1)) for v in by_trial.values()),f'Campioni incompleti {key}')
        for field in (*PHASES,'total_max_s','compute_max_s'):
            if r[field] is None: continue
            per_trial=[[v[field] for v in reps.values()] for reps in by_trial.values()]
            value=st.median(st.median(v) for v in per_trial)
            require(math.isclose(value,r[field],rel_tol=1e-7,abs_tol=1e-14),f'Aggregato non riproducibile dai campioni: {key} {field}')
            flat=sorted(v*1000 for t in per_trial for v in t)
            # Empirical percentiles with linear interpolation; describe samples, not CI.
            def q(p):
                i=(len(flat)-1)*p; lo=int(i); hi=math.ceil(i)
                return flat[lo]+(flat[hi]-flat[lo])*(i-lo)
            result.append({**{x:r[x] for x in ('M','N','k','P','Q','kernel','profile','precision')},'phase':field,'samples':len(flat),'min_ms':flat[0],'p10_ms':q(.1),'median_ms':st.median(flat),'p90_ms':q(.9),'max_ms':flat[-1],'median_of_trial_medians_ms':value*1000})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--csv-only',action='store_true')
    p.add_argument('--aggregate-only',action='store_true',help='Solo aggregati; non produce distribuzioni dei campioni e non verifica il ricalcolo dai campioni.')
    a=p.parse_args(); rows,meta=cuda_data(a.input_root)
    dist=None if a.aggregate_only else sample_distributions(a.input_root,rows,meta)
    plt=plotter(a.csv_only); out=outdir(a.out)
    timing=[]
    for r in rows:
        item={x:r[x] for x in ('campaign','matrix','M','N','k','P','Q','kernel','profile','precision','input_dataset','trials','reps','check_status')}
        for f in (*PHASES,'total_max_s','compute_max_s','preprocess_max_s'):
            item[f[:-2]+'_ms']=None if r[f] is None else 1000*r[f]
        item['source']=r['source']; timing.append(item)
    write_csv(out/'cuda_phase_times_ms.csv',timing)
    if dist is not None: write_csv(out/'cuda_sample_distributions_ms.csv',dist)
    if plt:
        for (m,n,ker,prof,prec),rr in sorted(group(rows,('M','N','kernel','profile','precision')).items()):
            grids=group(rr,('P','Q')); ng=len(grids)
            fig,axs=plt.subplots((ng+1)//2,2,squeeze=False,figsize=(13,4.2*((ng+1)//2)),layout='constrained',sharey=True)
            for ax,((p1,q),gg) in zip(axs.flat,sorted(grids.items())):
                ks=sorted(r['k'] for r in gg); by={r['k']:r for r in gg}
                for f,label in zip(PHASES,PHASE_LABELS):
                    if all(r[f] is None for r in gg): continue
                    ax.plot(range(len(ks)),[by[k][f]*1000 for k in ks],marker='o',label=label)
                axes_k(ax,ks); ax.set_ylabel('Tempo di fase (ms)'); ax.set_title(f'MPI {p1}×{q} — {p1*q} rank'); ax.legend(fontsize=8)
            for ax in list(axs.flat)[ng:]: ax.set_visible(False)
            fig.suptitle(f'{ker} — {prec} ({prof}) — {m}×{n}\nMediane dei massimi per fase; non sommabili')
            save(fig,out/f'times_{m}x{n}_{ker}_{slug(prof)}',plt)
    provenance(out,source=str(a.input_root.resolve()),manifest=meta,samples_verified=dist is not None,method='Mediana delle mediane dei trial, come aggregated.csv del runner. Tempi ms.',note='Bcast/Reduce MPI; H2D X e D2H Y; pack X solo Tensor Core. Preprocessing iniziale separato. Massimi per fase indipendenti tra rank e mediane non additive: niente stacked bar o percentuali additive. Una GPU condivisa, non multi-GPU.')
    print(f'OK: {len(rows)} configurazioni, output {out}')

if __name__=='__main__': run(main)
