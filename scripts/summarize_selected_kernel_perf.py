#!/usr/bin/env python3
"""Unifica i CSV timing e i contatori incrementali perf delle sei campagne.

Produce una riga per caso e tassi cache validati per L1/L2/LLC. Non tratta i
contatori CPU dell'intero processo come misure esclusive del kernel locale.
"""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from run_selected_kernel_campaigns import SELECTED_KERNELS

LEVELS = {
    'l1': ('L1-dcache-loads:u', 'L1-dcache-load-misses:u'),
    'l2': ('l2_rqsts.all_demand_data_rd:u', 'l2_rqsts.demand_data_rd_miss:u'),
    'llc': ('LLC-loads:u', 'LLC-load-misses:u'),
}
CORE = ('cycles:u','instructions:u','ref-cycles:u')
KEYS = ('config','M','N','k','kernel')


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def key_of(row):
    return tuple(row[k] for k in KEYS)


def valid_numeric(value):
    try:
        val = float(value)
    except (TypeError,ValueError):
        return None
    return val if math.isfinite(val) else None


def perf_per_case(rows, expected_ranks):
    """Non aggrega un evento se manca un rank o il delta è negativo."""
    events = defaultdict(dict)
    problems = set()
    for row in rows:
        event = row['event']
        rank = int(row['rank'])
        val = valid_numeric(row.get('count_per_invocation'))
        if event in events and rank in events[event]:
            problems.add('duplicate_rank')
        if row.get('nonnegative_delta') != '1' or val is None or val < 0:
            problems.add('negative_or_invalid_delta')
            events[event][rank] = None
        else:
            events[event][rank] = val
    sums = {}
    for event in (*CORE,*[v for group in LEVELS.values() for v in group]):
        values = events.get(event, {})
        if set(values) != set(range(expected_ranks)) or any(v is None for v in values.values()):
            problems.add('missing_or_invalid_'+event)
            sums[event] = None
        else:
            sums[event] = sum(values.values())
    rates = {}
    for level,(loads,misses) in LEVELS.items():
        a,b = sums[loads],sums[misses]
        if a is None or b is None or a<=0 or b>a:
            rates[level] = None
            if a is not None and b is not None and b>a:
                problems.add('implausible_rate_'+level)
        else:
            rates[level] = b/a
    return sums,rates,sorted(problems)


def summarize(root, kernels=SELECTED_KERNELS):
    records=[]
    for kernel in kernels:
        folder = root/kernel
        trows = [r for r in read_csv(folder/'summary_integrated.csv') if r['phase']=='timing']
        prows = read_csv(folder/'perf_incremental.csv')
        by_timing=defaultdict(list)
        by_perf=defaultdict(list)
        for r in trows:
            by_timing[key_of(r)].append(r)
        for r in prows:
            by_perf[key_of(r)].append(r)
        for key in sorted(set(by_timing)|set(by_perf)):
            timing=by_timing[key]
            perf=by_perf[key]
            meta = timing[0] if timing else perf[0]
            total_ops=2*int(meta['M'])*int(meta['N'])*int(meta['k'])
            alltimes=[valid_numeric(t.get('mean_s')) for t in timing]
            alltimes=[v for v in alltimes if v is not None and v>0]
            median_time=statistics.median(alltimes) if alltimes else None
            expected=int(meta['ranks_count']) if meta.get('ranks_count') else int(meta['P'])*int(meta['Q'])
            sums,rates,problems=perf_per_case(perf,expected)
            if len(timing)!=3 or len(alltimes)!=3:
                problems.append('timing_incomplete')
            if alltimes and max(alltimes)/min(alltimes)>1.10:
                problems.append('trials_span_gt_10pct')
            # Se il runner non ha ancora eseguito perf, non presentare cache valide.
            if not perf:
                problems.append('perf_missing')
            item={k:meta[k] for k in KEYS}
            item.update({'P':meta['P'],'Q':meta['Q'],'threads':meta['threads'],
                         'ranks_count':expected,'timing_trials':len(timing),
                         'median_time_s':median_time,
                         'gflops_from_median_time':total_ops/(median_time*1e9) if median_time else None,
                         'trial_max_min_ratio':max(alltimes)/min(alltimes) if alltimes else None,
                         'perf_rows':len(perf)})
            for level,(a,b) in LEVELS.items():
                item.update({level+'_loads_per_invocation':sums[a],
                             level+'_misses_per_invocation':sums[b],
                             level+'_miss_rate':rates[level],
                             level+'_mpki':(1000*sums[b]/sums['instructions:u'])
                             if sums[b] is not None and sums['instructions:u'] and sums['instructions:u']>0 else None})
            item.update({'cycles_per_invocation':sums['cycles:u'],
                         'instructions_per_invocation':sums['instructions:u'],
                         'ref_cycles_per_invocation':sums['ref-cycles:u'],
                         'status':'ok' if not problems else '|'.join(sorted(set(problems)))})
            records.append(item)
    return records


def matched_pairs(records):
    by_key={(r['kernel'],r['config'],r['M'],r['N'],r['k']):r for r in records}
    pairs=(('register_tiled_cache','register_tiled'),
           ('multirow4_simd_blocked_acc','multirow4_simd_blocked'),
           ('transposed_dot_simd_multirow4','transposed_dot_simd_multiacc'))
    results=[]
    for first,second in pairs:
        for r in records:
            if r['kernel']!=first:
                continue
            other=by_key.get((second,r['config'],r['M'],r['N'],r['k']))
            if other is None:
                continue
            ta,tb=r['median_time_s'],other['median_time_s']
            row={'kernel_a':first,'kernel_b':second,**{k:r[k] for k in ('config','M','N','k')},
                 'speedup_a_over_b':tb/ta if ta and tb else None,
                 'status_a':r['status'],'status_b':other['status']}
            for level in LEVELS:
                a,b=r[level+'_misses_per_invocation'],other[level+'_misses_per_invocation']
                row[level+'_misses_ratio_a_over_b']=a/b if a is not None and b is not None and b>0 else None
            results.append(row)
    return results


def write_csv(path,rows):
    if not rows:
        path.write_text('')
        return
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root', type=Path, default=Path('results/mpi-perf-selected-01'))
    p.add_argument('--out', type=Path, default=Path('results/mpi-perf-selected-01/analisi'))
    p.add_argument('--strict',action='store_true',help='Errore se non sono presenti 96 casi × 6 kernel')
    args=p.parse_args()
    records=summarize(args.input_root)
    args.out.mkdir(parents=True,exist_ok=True)
    write_csv(args.out/'profiling_by_case.csv', records)
    write_csv(args.out/'matched_kernel_comparisons.csv',matched_pairs(records))
    grouped=defaultdict(list)
    for r in records:
        grouped[(r['kernel'],r['k'])].append(r)
    over=[]
    for (kernel,k),rows in sorted(grouped.items()):
        item={'kernel':kernel,'k':k,'cases':len(rows)}
        for field in ('gflops_from_median_time','l1_miss_rate','l2_miss_rate','llc_miss_rate',
                      'l1_mpki','l2_mpki','llc_mpki'):
            vals=[r[field] for r in rows if r[field] is not None]
            item['median_'+field]=statistics.median(vals) if vals else None
            item['valid_'+field]=len(vals)
        over.append(item)
    write_csv(args.out/'summary_by_kernel_and_k.csv',over)
    complete = sum(all(r[l+'_miss_rate'] is not None for l in LEVELS) for r in records)
    report={'cases_present':len(records), 'cases_with_three_cache_rates':complete,
            'by_kernel':{k:sum(r['kernel']==k for r in records) for k in SELECTED_KERNELS},
            'caveats':[
                'perf stat conta l’intero processo MPI/rank, non soltanto kernel_compute.',
                'L1 e LLC sono eventi di accessi load; L2 conta demand data reads: i tre denominatori NON sono intercambiabili.',
                'I contatori incrementali sono ottenuti da due processi distinti con 100 e 200 ripetizioni.',
                'I delta negativi, i rank mancanti e le frazioni fuori [0,1] vengono esclusi.',
                'Non sommare miss dei diversi livelli: una stessa richiesta può interessare più cache.',
                'Il report perf mem separato è campionato e può identificare sorgenti/istruzioni, non la totalità dei miss.'
            ]}
    (args.out/'quality_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print('File generati in',args.out, '\n',json.dumps(report,ensure_ascii=False,indent=2))
    if args.strict:
        expected = {}
        for kernel in SELECTED_KERNELS:
            manifest = args.input_root/kernel/'manifest.json'
            if not manifest.exists():
                expected[kernel] = 96  # piano standard, utile per segnalare directory assenti
                continue
            plan = json.loads(manifest.read_text())['plan']
            expected[kernel] = (len(plan['base_sizes']) * len(plan['ratios']) *
                                len(plan['ks']) *
                                len(plan.get('selected_configs', [])))
        if any(report['by_kernel'][k]!=expected[k] for k in SELECTED_KERNELS) or complete!=sum(expected.values()):
            raise SystemExit('Campagna incompleta o contatori cache invalidi: consultare quality_report.json')


if __name__=='__main__':
    main()
