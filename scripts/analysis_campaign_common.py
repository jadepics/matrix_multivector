"""Read-only analysis of the campaign formats produced by multivector."""
import argparse
import csv
import itertools
import json
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

CPU_KERNELS = ('register_tiled', 'register_tiled_cache', 'multirow4_simd_blocked',
               'multirow4_simd_blocked_acc', 'transposed_dot_simd_multiacc',
               'transposed_dot_simd_multirow4')
CUDA_KERNELS = ('cuda_baseline', 'cuda_block_per_row', 'cuda_shared_tiled', 'cuda_tensor_core')
PHASES = ('bcast_max_s', 'cuda_h2d_max_s', 'cuda_pad_x_max_s', 'cuda_kernel_max_s',
          'cuda_d2h_max_s', 'reduce_max_s')
PHASE_LABELS = ('MPI Bcast', 'H2D X', 'Pack X', 'Kernel / WMMA', 'D2H Y', 'MPI Reduce')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    require(rows, f'CSV vuoto: {path}')
    return rows


def write_csv(path, rows):
    require(rows, f'Nessuna riga da esportare: {path}')
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def number(value, name, positive=False):
    v = float(value)
    require(math.isfinite(v) and (v > 0 if positive else v >= 0), f'{name}: valore non valido {value}')
    return v


def ratio(m, n):
    if m == n: return 'M=N'
    if m == 3*n: return 'M=3N'
    if n == 2*m: return 'N=2M'
    return f'altro ({m}:{n})'


def slug(s):
    return re.sub(r'[^a-zA-Z0-9_-]+', '_', str(s))


def gflops(m, n, k, seconds):
    return 2*m*n*k/(1e9*seconds)


def outdir(path):
    # Never overwrite campaign input or a previous analysis.
    path = path.resolve()
    require(not path.exists() or (path.is_dir() and not any(path.iterdir())),
            f'Output non vuoto: {path}. Scegli una nuova directory.')
    path.mkdir(parents=True, exist_ok=True)
    return path


def plotter(csv_only):
    if csv_only: return None
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ValueError('Matplotlib non disponibile: installalo in un ambiente Python o usa --csv-only.') from e
    return plt


def save(fig, path, plt):
    fig.savefig(path.with_suffix('.png'), dpi=170, bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def axes_k(ax, ks):
    # Categorical k to keep irregular small k readable; exact labels are preserved.
    ax.set_xticks(range(len(ks)), [str(k) for k in ks])
    ax.set_xlabel('Numero di vettori k')
    ax.grid(alpha=.25)


def run(main):
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
        raise SystemExit(f'ERRORE: {e}')


def cpu_data(root, kernels=CPU_KERNELS, requested_ratios=((1,1),(3,1),(1,2)), estimator='median'):
    """Strict complete common design; never mix timing and perf rows."""
    result = []
    common_plan = None
    common_topology = None
    for kernel in kernels:
        folder = root/kernel
        meta = read_json(folder/'manifest.json')
        p = meta['plan']
        require(p['kernels'] == [kernel], f'{folder}: manifest kernel inatteso')
        normalized = {k:v for k,v in p.items() if k != 'kernels'}
        if common_plan is None:
            common_plan, common_topology = normalized, meta['topology']
        require(normalized == common_plan and meta['topology'] == common_topology,
                f'{folder}: piano, binario o topologia divergente fra kernel')
        require(p.get('phases', 'both') in ('both','timing'), f'{folder}: fase timing assente')
        configs = p['selected_configs']
        expected = {(a*s,b*s,k,c,t) for s,(a,b),k,c,t in itertools.product(
            p['base_sizes'],p['ratios'],p['ks'],configs,range(1,p['trials']+1))}
        seen = set()
        groups = defaultdict(list)
        for r in read_csv(folder/'summary_integrated.csv'):
            if r['phase'] != 'timing': continue
            m,n,k,trial = (int(r[v]) for v in ('M','N','k','trial'))
            c = r['config']; key = m,n,k,c,trial
            require(key in expected and key not in seen, f'{folder}: trial inatteso/duplicato {key}')
            seen.add(key)
            match = re.fullmatch(r'(physical|smt)-(\d+)x(\d+):(\d+)',c)
            require(match is not None, f'Configurazione non riconosciuta: {c}')
            mode,pp,qq,tt = match.groups()
            require(r['mode']==mode and (int(pp),int(qq),int(tt)) == tuple(int(r[x]) for x in ('P','Q','threads')),
                    f'{folder}: config incoerente {key}')
            require(r['kernel']==kernel and r['generator']=='random' and
                    all(int(r[x])==p[x] for x in ('seed','reps','warmup')),
                    f'{folder}: metadati trial incoerenti {key}')
            require(r['validation'].lower() not in ('fail','failed'), f'{folder}: validazione fallita {key}')
            t=number(r['mean_s'],'mean_s',True)
            compute=number(r['compute_max_mean_s'],'compute_max_mean_s',True)
            groups[m,n,k,c].append((t,compute,r))
        require(seen == expected, f'{folder}: trial mancanti {len(expected-seen)} / {len(expected)}; esempi {sorted(expected-seen)[:4]}')
        for (m,n,k,c), vals in sorted(groups.items()):
            if requested_ratios is not None and not any(m*b==n*a for a,b in requested_ratios): continue
            agg = st.median if estimator=='median' else st.mean
            t, comp = agg([x[0] for x in vals]), agg([x[1] for x in vals])
            r=vals[0][2]
            result.append(dict(campaign=root.name, matrix=ratio(m,n), M=m,N=n,k=k,config=c,
                P=int(r['P']),Q=int(r['Q']),threads=int(r['threads']),kernel=kernel,
                trials=len(vals),reps=p['reps'],seed=p['seed'],estimator=estimator+'_of_trial_means',
                validation='|'.join(sorted({x[2]['validation'] for x in vals})),
                implementations='|'.join(sorted({x[2]['implementation'] for x in vals})),
                total_s=t,compute_s=comp,gflops_total=gflops(m,n,k,t),gflops_compute=gflops(m,n,k,comp),
                source=str(folder/'summary_integrated.csv')))
    require(result, f'{root}: nessuna forma selezionata')
    if requested_ratios is not None:
        for a,b in requested_ratios:
            require(any(r['M']*b==r['N']*a for r in result), f'{root}: forma {a}:{b} assente')
    return result, common_plan


def cuda_data(root):
    """Accept only a complete precision campaign with fixed profiles and exact inputs."""
    meta=read_json(root/'campaign.json')
    require(meta['study']=='precision', f'{root}: non è lo studio precision; non mescolo altre campagne')
    profiles={ (x['kernel'],x['id']):x for x in meta['configs'] }
    precisions={key: ('FP16/FP32' if key[0]=='cuda_tensor_core' else 'FP32' if '--cuda-precision' in p['flags'] else 'FP64') for key,p in profiles.items()}
    require(len(profiles)==7 and len(meta['configs'])==7 and
            {(key[0],prec) for key,prec in precisions.items()} == {(k,p) for k in CUDA_KERNELS[:3] for p in ('FP64','FP32')}|{('cuda_tensor_core','FP16/FP32')},
            f'{root}: sette profili non corrispondenti al protocollo precision')
    for p in profiles.values():
        flags=p['flags']; require('--cuda-inputs' in flags and flags[flags.index('--cuda-inputs')+1]=='fp16-exact', 'Input non comuni fp16-exact')
    expected={(m,n,k,p,q,ker,prof) for (m,n),k,(p,q),(ker,prof) in itertools.product(meta['shapes'],meta['ks'],meta['grids'],profiles)}
    rows=[]; seen=set()
    for r in read_csv(root/'aggregated.csv'):
        m,n,k,p,q=tuple(int(r[x]) for x in ('M','N','k','P','Q'))
        ker,prof=r['kernel'],r['profile']; key=m,n,k,p,q,ker,prof
        require(key in expected and key not in seen, f'Caso CUDA inatteso/duplicato: {key}')
        seen.add(key)
        prec=precisions[ker,prof]
        require(r['precision']==prec and r['study']=='precision' and int(r['trials'])==meta['trials'] and int(r['reps'])==meta['reps'], f'Metadati CUDA incoerenti: {key}')
        require(r['check_status'] not in ('fail','serial_fail','failed'), f'Validazione CUDA fallita: {key}')
        vals={f:(None if f=='cuda_pad_x_max_s' and ker!='cuda_tensor_core' else number(r[f],f,f in ('total_max_s','cuda_kernel_max_s'))) for f in (*PHASES,'total_max_s','compute_max_s','preprocess_max_s')}
        for field,value in [('gflops_useful_total',gflops(m,n,k,vals['total_max_s'])),('gflops_useful_cuda_kernel',gflops(m,n,k,vals['cuda_kernel_max_s']))]:
            require(math.isclose(number(r[field],field,True),value,rel_tol=1e-7),f'GFLOPS incoerenti: {key} {field}')
        rows.append(dict(campaign=root.name,matrix=ratio(m,n),M=m,N=n,k=k,P=p,Q=q,kernel=ker,profile=prof,precision=prec,
            input_dataset='fp16-exact',trials=meta['trials'],reps=meta['reps'],seed=meta['seed'],check_status=r['check_status'],
            **vals,gflops_total=gflops(m,n,k,vals['total_max_s']),gflops_kernel=gflops(m,n,k,vals['cuda_kernel_max_s']),source=str(root/'aggregated.csv')))
    require(seen==expected,f'CUDA: casi mancanti {len(expected-seen)} / {len(expected)}; esempi {sorted(expected-seen)[:4]}')
    return rows,meta


def group(rows, fields):
    result=defaultdict(list)
    for r in rows: result[tuple(r[x] for x in fields)].append(r)
    return result


def provenance(path, **data):
    (path/'provenance.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
