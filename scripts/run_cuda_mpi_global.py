#!/usr/bin/env python3
"""Campagne MPI/CUDA riproducibili per multivector (solo standard library).

Tre studi:
  smoke        correttezza e raccolta CSV per quattro kernel e quattro griglie;
  main         confronto MPI a configurazione CUDA congelata (3 FP64 + WMMA FP16/FP32);
  fp64-configs sensibilita' a thread/tile di tre kernel FP64, su griglie 1x1 e 2x2.
  fp32-tuning tuning FP32, solo griglia 1x1, diversi thread e tile.
  precision    confronto a input identici: FP64, FP32, FP16/FP32 WMMA.

ATTENZIONE: tutti i rank usano --cuda-device D. Su una sola GPU i risultati
misurano contesa intra-nodo, NON strong scaling su dispositivi indipendenti.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import sys

KERNELS = ('cuda_baseline', 'cuda_block_per_row', 'cuda_shared_tiled', 'cuda_tensor_core')
FP64 = KERNELS[:3]
METRICS = ('total_max_s', 'bcast_max_s', 'compute_max_s', 'reduce_max_s',
           'cuda_h2d_max_s', 'cuda_kernel_max_s', 'cuda_d2h_max_s')
PRESETS = {
    'smoke': (('256x256',), (8,), ('1x1', '2x1', '1x2', '2x2'), 1, 5, 1),
    'main': (('1024x1024', '2048x4096', '4096x4096'), (8, 32, 128),
             ('1x1', '2x1', '1x2', '2x2'), 3, 20, 3),
    'fp64-configs': (('1024x1024', '4096x4096'), (8, 128),
                     ('1x1', '2x2'), 3, 20, 3),
    'fp32-tuning': (('1024x1024', '4096x4096'), (8, 32, 128),
                    ('1x1',), 3, 20, 3),
    'precision': (('1024x1024', '2048x4096', '4096x4096'), (8, 32, 128),
                  ('1x1', '2x1', '1x2', '2x2'), 3, 20, 3),
}


def profile_precision(prof):
    if prof['kernel'] == 'cuda_tensor_core':
        return 'FP16/FP32'
    return 'FP32' if '--cuda-precision' in prof['flags'] else 'FP64'


def input_bytes(prof):
    return 2 if prof['kernel']=='cuda_tensor_core' else (4 if profile_precision(prof)=='FP32' else 8)


def output_bytes(prof):
    return 4 if prof['kernel']=='cuda_tensor_core' or profile_precision(prof)=='FP32' else 8


def profiles(study, args=None):
    base = [
        {'kernel': 'cuda_baseline', 'id': 'threads256', 'flags': ['--cuda-threads', '256']},
        {'kernel': 'cuda_block_per_row', 'id': 'threads512', 'flags': ['--cuda-threads', '512']},
        {'kernel': 'cuda_shared_tiled', 'id': 'tile16x32x4',
         'flags': ['--cuda-tile-m', '16', '--cuda-tile-n', '32', '--cuda-tile-k', '4']},
        {'kernel': 'cuda_tensor_core', 'id': 'wmma16x16x16',
         'flags': ['--cuda-tile-m', '16', '--cuda-tile-k', '16']},
    ]
    if study == 'main' or study == 'smoke':
        return base
    if study == 'precision':
        fp32_flags = [
            ['--cuda-threads',str(args.fp32_baseline_threads)],
            ['--cuda-threads',str(args.fp32_row_threads)],
            ['--cuda-tile-m',str(args.fp32_tile[0]),'--cuda-tile-n',str(args.fp32_tile[1]),
             '--cuda-tile-k',str(args.fp32_tile[2])],
        ]
        common=['--cuda-inputs','fp16-exact']
        fp64=[{'kernel':p['kernel'],'id':p['id']+'_fp64_exact',
               'flags':p['flags']+common} for p in base[:3]]
        fp32=[{'kernel':p['kernel'],'id':('fp32_t'+str(args.fp32_baseline_threads) if i==0 else
              'fp32_t'+str(args.fp32_row_threads) if i==1 else
              f'fp32_tile{args.fp32_tile[0]}x{args.fp32_tile[1]}x{args.fp32_tile[2]}'),
               'flags':fp32_flags[i]+['--cuda-precision','fp32']+common} for i,p in enumerate(base[:3])]
        return fp64+fp32+[{'kernel':'cuda_tensor_core','id':'wmma16x16x16_exact',
                           'flags':base[3]['flags']+common}]
    expanded = []
    for kernel in ('cuda_baseline', 'cuda_block_per_row'):
        for threads in (128, 256, 512):
            expanded.append({'kernel': kernel, 'id': f'threads{threads}',
                             'flags': ['--cuda-threads', str(threads)]})
    for tm, tn, tk in ((16, 32, 4), (16, 32, 8), (16, 64, 8),
                       (32, 64, 8), (16, 32, 16)):
        expanded.append({'kernel': 'cuda_shared_tiled', 'id': f'tile{tm}x{tn}x{tk}',
                         'flags': ['--cuda-tile-m', str(tm), '--cuda-tile-n', str(tn),
                                   '--cuda-tile-k', str(tk)]})
    if study == 'fp32-tuning':
        return [{**p, 'id':p['id']+'_fp32',
                 'flags':p['flags']+['--cuda-precision','fp32','--cuda-inputs','fp16-exact']}
                for p in expanded]
    return expanded


def pairs(text, opt):
    result = []
    for token in text.split(','):
        p = token.strip().lower().split('x')
        if len(p) != 2 or not all(v.isdecimal() and int(v) > 0 for v in p):
            raise ValueError(f'{opt}: atteso elenco AxB,CxD di interi positivi')
        pair = (int(p[0]), int(p[1]))
        if pair in result:
            raise ValueError(f'{opt}: valore ripetuto {token!r}')
        result.append(pair)
    return result


def ks_parse(text):
    try:
        result = [int(v.strip()) for v in text.split(',')]
    except ValueError as exc:
        raise ValueError('--k-values: interi separati da virgola') from exc
    if not result or any(x <= 0 for x in result) or len(set(result)) != len(result):
        raise ValueError('--k-values: valori positivi distinti')
    return result


def atomic_json(path, obj):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def atomic_csv(path, rows, columns):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8', newline='') as dest:
        writer = csv.DictWriter(dest, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def read_csv(path):
    with path.open('r', encoding='utf-8', newline='') as source:
        return list(csv.DictReader(source))


def finite(value, field, positive=False):
    number = float(value)
    if not math.isfinite(number) or number < 0 or (positive and number <= 0):
        raise ValueError(f'{field}: valore di tempo non valido: {value}')
    return number


def invoke(command, path, timeout):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except (subprocess.TimeoutExpired, OSError) as exc:
        path.write_text(f'COMMAND: {" ".join(command)}\nERROR: {exc}\n', encoding='utf-8')
        raise RuntimeError(f'Impossibile eseguire, vedi {path}') from exc
    path.write_text('COMMAND: ' + ' '.join(command) + '\nEXIT: ' + str(result.returncode) +
                    '\nSTDOUT:\n' + result.stdout + '\nSTDERR:\n' + result.stderr,
                    encoding='utf-8')
    if result.returncode:
        raise RuntimeError(f'Esecuzione fallita (exit {result.returncode}); vedi {path}')
    return result


def main_command(args, launcher, binary, prof, m, n, k, p, q, label='', csvpath=None,
                 samplepath=None, check=False):
    cmd = [launcher, '-n', str(p*q), str(binary), '--M', str(m), '--N', str(n),
           '--k', str(k), '--P', str(p), '--Q', str(q), '--threads', '1',
           '--kernel', prof['kernel'], *prof['flags'], '--cuda-device', str(args.device),
           '--generator', 'random', '--seed', str(args.seed),
           '--warmup', str(1 if check else args.warmup),
           '--reps', str(2 if check else args.reps), '--breakdown']
    if label:
        cmd += ['--label', label]
    if csvpath:
        cmd += ['--csv', str(csvpath)]
    if samplepath:
        cmd += ['--samples', str(samplepath)]
    if check:
        cmd += ['--check', '--check-max-flops', str(args.check_max_flops)]
    return cmd


def record_key(prof, m, n, k, p, q):
    return f'{prof["kernel"]}_{prof["id"]}_M{m}_N{n}_k{k}_P{p}_Q{q}'


def collect_run(summary_path, samples_path, expected, reps):
    summary = read_csv(summary_path)
    samples = read_csv(samples_path)
    if len(summary) != 1 or len(samples) != reps:
        raise ValueError(f'CSV incompleto: {summary_path} {samples_path}')
    for r in [summary[0], *samples]:
        for name in ('M', 'N', 'k', 'P', 'Q', 'kernel', 'label'):
            if str(r[name]) != str(expected[name]):
                raise ValueError(f'Campo {name} non coerente in {samples_path}')
        if int(r['ranks']) != int(expected['P'])*int(expected['Q']):
            raise ValueError('Numero di rank incoerente')
    if summary[0]['validation'] != 'not_checked':
        raise ValueError('Le misure devono essere separate dalla validazione --check')
    if sorted(int(r['repetition']) for r in samples) != list(range(1, reps+1)):
        raise ValueError(f'Indici dei campioni incompleti in {samples_path}')
    for r in samples:
        for metric in METRICS:
            finite(r[metric], metric, metric in ('total_max_s', 'cuda_kernel_max_s'))
        if expected['kernel'] == 'cuda_tensor_core':
            finite(r['cuda_pad_x_max_s'], 'cuda_pad_x_max_s')
    finite_signed(summary[0]['checksum'], 'checksum')
    return summary[0], samples


def safe_probe(command):
    try:
        p = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
        return {'command': command, 'exit_code': p.returncode, 'output': (p.stdout + p.stderr)[:9000]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'command': command, 'error': str(exc)}


def med(values):
    return statistics.median(values)


def finite_signed(value, field):
    number=float(value)
    if not math.isfinite(number):
        raise ValueError(f'{field}: valore non finito: {value}')
    return number


def output_tables(args, out, shapes, ks, grids, configs, run_records, checks):
    """Genera tabelle complete dalle misure conservate e riutilizzate con resume."""
    raw = []
    trials = []
    agg = []
    for m, n in shapes:
        for k in ks:
            for prof in configs:
                for p, q in grids:
                    key = record_key(prof, m, n, k, p, q)
                    ckey = 'case_' + key
                    values = []
                    for trial in range(1, args.trials + 1):
                        rid = f'{key}_t{trial}'
                        rec = run_records[rid]
                        values.append(rec)
                        trials.append(rec)
                        for s in read_csv(out / rec['samples_file']):
                            row = {'study': args.study, 'profile': prof['id'],
                                   'precision': profile_precision(prof),
                                   'trial': trial, **s}
                            # Conserva la colonna TC anche se il primo campione e' FP64.
                            row.setdefault('cuda_pad_x_max_s', '')
                            if args.study in ('precision','fp32-tuning'):
                                row['cuda_precision']=profile_precision(prof)
                                row['input_dataset']='fp16-exact'
                            row['gflops_useful_total'] = 2*m*n*k / float(s['total_max_s']) / 1e9
                            raw.append(row)
                    profile = prof['id']
                    total = med([r['total_max_s'] for r in values])
                    entry = {
                        'study': args.study, 'M': m, 'N': n, 'k': k,
                        'kernel': prof['kernel'], 'profile': profile,
                        'precision': profile_precision(prof),
                        'P': p, 'Q': q, 'ranks': p*q, 'trials': args.trials, 'reps': args.reps,
                        'check_status': checks.get(ckey, 'preflight_only'),
                        'cuda_threads': int(values[0]['cuda_threads']),
                        'preprocess_max_s': med([r['preprocess_max_s'] for r in values]),
                        'checksum': med([r['checksum'] for r in values]),
                        'bcast_payload_bytes_per_rank': input_bytes(prof) * math.ceil(n/q) * k,
                        'reduce_payload_bytes_per_rank': output_bytes(prof) * math.ceil(m/p) * k,
                        'total_trial_stdev_s': statistics.stdev(r['total_max_s'] for r in values) if args.trials > 1 else 0.0,
                    }
                    for metric in METRICS:
                        entry[metric] = med([r[metric] for r in values])
                    entry['cuda_pad_x_max_s'] = med([r['cuda_pad_x_max_s'] for r in values]) if prof['kernel'] == 'cuda_tensor_core' else None
                    entry['gflops_useful_total'] = 2*m*n*k/total/1e9
                    entry['gflops_useful_cuda_kernel'] = 2*m*n*k/entry['cuda_kernel_max_s']/1e9
                    agg.append(entry)
    base = {(r['kernel'], r['profile'], r['M'], r['N'], r['k']):r['total_max_s']
            for r in agg if r['P']==1 and r['Q']==1}
    for entry in agg:
        b = base[(entry['kernel'],entry['profile'],entry['M'],entry['N'],entry['k'])]
        entry['speedup_vs_1x1'] = b/entry['total_max_s']
        entry['efficiency'] = entry['speedup_vs_1x1']/entry['ranks']
    atomic_csv(out/'aggregated.csv', agg, list(agg[0]))
    atomic_csv(out/'trials.csv', trials, list(trials[0]))
    atomic_csv(out/'all_samples.csv', raw, list(raw[0]))
    speedups = [{f:row[f] for f in ('M','N','k','kernel','profile','precision','P','Q','ranks',
                                    'total_max_s','cuda_kernel_max_s','bcast_max_s','reduce_max_s',
                                    'speedup_vs_1x1','efficiency','gflops_useful_total','check_status')}
                for row in agg]
    atomic_csv(out/'mpi_speedup.csv', speedups, list(speedups[0]))
    # Il confronto FP64 e' a parita' di input, tipo double, griglia e dimensione.
    comparison = []
    for m, n in shapes:
        for k in ks:
            for p, q in grids:
                selected = [r for r in agg if r['M']==m and r['N']==n and r['k']==k
                            and r['P']==p and r['Q']==q and r['kernel'] in FP64
                            and r['precision']=='FP64']
                if args.study == 'fp64-configs':
                    selected = [min((r for r in selected if r['kernel']==kernel),
                                    key=lambda r:r['total_max_s']) for kernel in FP64]
                if not selected:
                    continue
                ref = next(r for r in selected if r['kernel']=='cuda_baseline')
                row = {'M':m,'N':n,'k':k,'P':p,'Q':q,'ranks':p*q,
                       'note': 'best_config_per_case_exploratory' if args.study=='fp64-configs' else 'fixed_tuned_configs'}
                for r in selected:
                    prefix = r['kernel']
                    row[prefix+'_profile'] = r['profile']
                    row[prefix+'_total_ms'] = r['total_max_s']*1000
                    row[prefix+'_kernel_ms'] = r['cuda_kernel_max_s']*1000
                    row[prefix+'_speedup_vs_baseline_total'] = ref['total_max_s']/r['total_max_s']
                row['best_fp64_by_total'] = min(selected, key=lambda r:r['total_max_s'])['kernel']
                comparison.append(row)
    if comparison:
        atomic_csv(out/'fp64_comparison.csv', comparison, list(comparison[0]))
    if args.study == 'fp32-tuning':
        # Selezione globale per ciascun algoritmo: media geometrica del rapporto
        # tempo totale / migliore tempo della stessa famiglia per ogni M,N,k,griglia.
        tuning=[]
        for kernel in FP64:
            group=[r for r in agg if r['kernel']==kernel]
            for profile in sorted({r['profile'] for r in group}):
                ratios=[]
                for r in group:
                    if r['profile']!=profile: continue
                    others=[v['total_max_s'] for v in group if
                            (v['M'],v['N'],v['k'],v['P'],v['Q'])==
                            (r['M'],r['N'],r['k'],r['P'],r['Q'])]
                    ratios.append(r['total_max_s']/min(others))
                tuning.append({'kernel':kernel,'profile':profile,'cases':len(ratios),
                               'geomean_relative_total':math.exp(statistics.mean(map(math.log,ratios)))})
        atomic_csv(out/'fp32_tuning_scores.csv',tuning,list(tuning[0]))
    if args.study == 'precision':
        # Dati direttamente confrontabili: identici valori FP16 esatti per tutti.
        comparisons=[]
        for m,n in shapes:
            for k in ks:
                for p,q in grids:
                    group=[r for r in agg if (r['M'],r['N'],r['k'],r['P'],r['Q'])==(m,n,k,p,q)]
                    for r in group:
                        comparisons.append({'M':m,'N':n,'k':k,'P':p,'Q':q,
                            'kernel':r['kernel'],'profile':r['profile'],
                            'precision':r['precision'],'input_dataset':'fp16-exact',
                            'total_ms':r['total_max_s']*1000,
                            'kernel_ms':r['cuda_kernel_max_s']*1000,
                            'bcast_ms':r['bcast_max_s']*1000,'reduce_ms':r['reduce_max_s']*1000,
                            'speedup_vs_fp64_same_kernel':
                                (next((base_r['total_max_s'] for base_r in group if
                                       base_r['kernel']==r['kernel'] and base_r['precision']=='FP64'),
                                      float('nan'))/r['total_max_s'])})
        atomic_csv(out/'precision_comparison.csv',comparisons,list(comparisons[0]))
    by_group = []
    if args.study in ('precision','fp32-tuning'):
        groups=[(prof['kernel'],prof['id'],profile_precision(prof)) for prof in configs]
    else:
        groups=[(kernel,None,None) for kernel in (FP64 if args.study=='fp64-configs' else KERNELS)]
    for kernel,profile,precision in groups:
        for p,q in grids:
            percase=[r['speedup_vs_1x1'] for r in agg if r['kernel']==kernel and
                     (profile is None or r['profile']==profile) and r['P']==p and r['Q']==q]
            entry={'kernel':kernel,'P':p,'Q':q,'ranks':p*q,
                   'cases':len(percase),'median_speedup_vs_1x1':med(percase),
                   'median_efficiency':med(percase)/(p*q)}
            if profile is not None:
                entry['profile']=profile; entry['precision']=precision
            by_group.append(entry)
    atomic_csv(out/'grid_summary.csv',by_group,list(by_group[0]))
    summary = {
        'study':args.study, 'cases':len(agg), 'runs':len(trials), 'samples':len(raw),
        'serial_case_checks':sum(v=='serial_pass' for key,v in checks.items() if key.startswith('case_')),
        'preflight_checks':sum(v=='serial_pass' for key,v in checks.items() if key.startswith('preflight_')),
        'grid_summary':by_group,
        'precision_note':('Input FP16 esatti comuni per tutte le modalita; FP32 classici o FP64 classici o WMMA misto.' if
                           args.study in ('precision','fp32-tuning') else
                           'cuda_tensor_core usa input FP16 e accumulo/output FP32; gli altri usano FP64'),
        'mpi_note':'Tutti i rank condividono --cuda-device. Sulla stessa GPU non si misura lo scaling multi-GPU.',
    }
    atomic_json(out/'summary.json',summary)
    lines = [f'# Campagna MPI CUDA: {args.study}', '',
             f'- {len(agg)} combinazioni; {len(trials)} processi mpiexec avviati; {len(raw)} campioni',
             f'- Controlli seriali sui casi misurati: {summary["serial_case_checks"]}; preflight: {summary["preflight_checks"]}',
             '- 1x1 e le griglie MPI condividono la stessa GPU se presente un solo dispositivo.',
             ('- I percorsi FP64, FP32 e WMMA usano gli stessi valori numerici binary16 esatti.'
              if args.study in ('precision','fp32-tuning') else
              '- Le tre varianti FP64 sono confrontabili tra loro a parita di dati e precisione.'),
             '- Tensor Core ha ingresso FP16 e accumulatori FP32; i classici FP32 hanno ingresso FP32.',
             '- Il preprocessing e fuori dal tempo di iterazione.',
             '- Le metriche di fase sono massimi per fase e non necessariamente sommabili.',
             '- Gli speedup sono calcolati per coppie identiche M,N,k,kernel,profilo.',
             '- In *-configs la migliore configurazione per caso e esplorativa: non e una selezione pre-congelata.',
             '', '## Speedup mediano per griglia', '',
             '| Kernel | P×Q | Casi | Speedup mediano | Efficienza mediana |',
             '|---|---|---:|---:|---:|']
    for r in by_group:
        lines.append(f'| {r["kernel"]} | {r["P"]}×{r["Q"]} | {r["cases"]} | '
                     f'{r["median_speedup_vs_1x1"]:.3f}× | {r["median_efficiency"]:.3f} |')
    lines.extend(['', '## File per i grafici', '',
                  '- `mpi_speedup.csv`: grafici speedup/efficienza per griglia, kernel, M,N,k',
                  '- `fp64_comparison.csv`: confronti fra i tre FP64, a pari M,N,k,griglia',
                  '- `aggregated.csv`: tempi di fase, GFLOPS, variabilita tra trial, profili',
                  '- `all_samples.csv`:  tutti i campioni individuali (grafici di distribuzione/boxplot)',
                  '- `graphs/`: grafici SVG degli speedup per configurazione (solo studio main)',
                  '', '## Limiti', '',
                  '- Non inferire vantaggi inter-nodo: le griglie possono essere eseguite sullo stesso nodo.',
                  '- Non inferire speedup multi-GPU: senza mappatura GPU distinta i rank condividono dispositivo 0.',
                  '- Con P×Q>1 le CUDA Events possono includere interferenze di altri contesti CUDA.',
                  '- `preflight_only` non significa validazione completa del caso grande.', ''])
    (out/'report.md').write_text('\n'.join(lines), encoding='utf-8')
    if args.study == 'main':
        write_speedup_svg(out/'graphs', agg, shapes, ks)
    print(f'COMPLETATO: {len(agg)} combinazioni, {len(trials)} esecuzioni, {len(raw)} campioni.', flush=True)
    extras=([out/'fp32_tuning_scores.csv'] if args.study=='fp32-tuning' else
            [out/'precision_comparison.csv'] if args.study=='precision' else
            [out/'fp64_comparison.csv'])
    print('Risultati:',out/'aggregated.csv',out/'mpi_speedup.csv',*extras,out/'summary.json',flush=True)


def write_speedup_svg(directory, agg, shapes, ks):
    """SVG statici portabili: un grafico per (kernel, M, N), una curva per griglia."""
    directory.mkdir(parents=True,exist_ok=True)
    colors = {(1,1):'#334155',(2,1):'#2563eb',(1,2):'#d97706',(2,2):'#059669'}
    for m,n in shapes:
        for kernel in KERNELS:
            subset = [r for r in agg if r['M']==m and r['N']==n and r['kernel']==kernel]
            if not subset: continue
            ymax = max(1.1, max(r['speedup_vs_1x1'] for r in subset)*1.15)
            xstart, xend, ytop, ybottom = 80, 780, 58, 365
            # categorie k, non spaziatura numerica lineare (k=[8,32,128]).
            xs = {k: xstart+(xend-xstart)*i/max(1,len(ks)-1) for i,k in enumerate(ks)}
            py = lambda v: ybottom-(v/ymax)*(ybottom-ytop)
            elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="450" viewBox="0 0 900 450">',
                        '<rect x="0" y="0" width="900" height="450" fill="white"/>',
                        f'<text x="40" y="29" font-size="19" font-family="sans-serif">{html.escape(kernel)} — {m}×{n}</text>',
                        '<text x="30" y="51" font-family="sans-serif" font-size="12">Speedup vs 1×1 (maggiore = migliore)</text>']
            for frac in (0,0.25,0.5,0.75,1):
                v=frac*ymax; y=py(v)
                elements += [f'<line x1="{xstart}" y1="{y:.1f}" x2="{xend}" y2="{y:.1f}" stroke="#e2e8f0"/>',
                             f'<text x="{xstart-7}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{v:.2f}</text>']
            y=py(1)
            elements.append(f'<line x1="{xstart}" y1="{y:.1f}" x2="{xend}" y2="{y:.1f}" stroke="#111827" stroke-dasharray="4 3"/>')
            for k,x in xs.items():
                elements.append(f'<text x="{x:.1f}" y="{ybottom+22}" text-anchor="middle" font-family="sans-serif" font-size="12">k={k}</text>')
            for p,q in ((1,1),(2,1),(1,2),(2,2)):
                if not all(any((r['P'],r['Q'],r['k'])==(p,q,k) for r in subset) for k in ks):
                    continue
                vals = [next(r['speedup_vs_1x1'] for r in subset if (r['P'],r['Q'],r['k'])==(p,q,k)) for k in ks]
                coords = ' '.join(f'{xs[k]:.1f},{py(v):.1f}' for k,v in zip(ks,vals))
                color=colors[p,q]
                elements.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="2.3" fill="none"/>')
                for k,v in zip(ks, vals):
                    elements.append(f'<circle cx="{xs[k]:.1f}" cy="{py(v):.1f}" r="3.5" fill="{color}"/>')
                # Legend is positioned as a stacked list for readability.
                yy=395+((0 if (p,q)==(1,1) else 1 if (p,q)==(2,1) else 2 if (p,q)==(1,2) else 3)*13)
                elements.append(f'<text x="690" y="{yy}" font-family="sans-serif" font-size="11" fill="{color}">{p}×{q}</text>')
            elements.append('</svg>')
            (directory/f'{kernel}_M{m}_N{n}_speedup.svg').write_text('\n'.join(elements),encoding='utf-8')


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--study', choices=tuple(PRESETS), default='main')
    ap.add_argument('--fp32-baseline-threads',type=int,choices=(64,128,256,512),default=256)
    ap.add_argument('--fp32-row-threads',type=int,choices=(64,128,256,512),default=512)
    ap.add_argument('--fp32-tile',type=str,default='16x32x4',help='BMxBNxBK; per studio precision')
    ap.add_argument('--binary', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--mpi-exec', default='mpiexec')
    ap.add_argument('--shapes', default=None, help='M×N,M×N; default secondo --study')
    ap.add_argument('--k-values', default=None, help='k,k; default secondo --study')
    ap.add_argument('--grids', default=None, help='P×Q,P×Q; deve includere 1x1')
    ap.add_argument('--trials', type=int, default=None)
    ap.add_argument('--reps', type=int, default=None)
    ap.add_argument('--warmup', type=int, default=None)
    ap.add_argument('--device', type=int, default=0)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--timeout', type=int, default=300)
    ap.add_argument('--check-max-flops', type=float, default=1e8)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args=ap.parse_args(argv)
    sh, kvalues, gr, trials, reps, warmup=PRESETS[args.study]
    try:
        shapes=pairs(args.shapes if args.shapes is not None else ','.join(sh),'--shapes')
        ks=ks_parse(args.k_values if args.k_values is not None else ','.join(map(str,kvalues)))
        grids=pairs(args.grids if args.grids is not None else ','.join(gr),'--grids')
    except ValueError as exc:
        ap.error(str(exc))
    args.trials=trials if args.trials is None else args.trials
    args.reps=reps if args.reps is None else args.reps
    args.warmup=warmup if args.warmup is None else args.warmup
    if any(v<=0 for v in (args.trials,args.reps,args.timeout)) or args.warmup < 0 or args.seed<0 or args.device<0:
        ap.error('trials, reps, timeout > 0; warmup, seed, device >= 0')
    if not math.isfinite(args.check_max_flops) or args.check_max_flops<=0:
        ap.error('--check-max-flops deve essere positivo')
    if (1,1) not in grids:
        ap.error('Per calcolare gli speedup serve la griglia 1x1')
    if any(p>m or q>n for m,n in shapes for p,q in grids):
        ap.error('Ogni griglia deve rispettare P<=M e Q<=N')
    try:
        tile=tuple(int(v) for v in args.fp32_tile.lower().split('x'))
        allowed={(16,32,4),(16,32,8),(16,64,8),(32,64,8),(16,32,16)}
        if tile not in allowed: raise ValueError('tile non supportato')
        args.fp32_tile=tile
    except (ValueError,TypeError) as exc:
        ap.error('--fp32-tile atteso BMxBNxBK fra le geometrie shared_tiled supportate')
    configs=profiles(args.study,args)
    run_count=len(shapes)*len(ks)*len(grids)*len(configs)*args.trials
    print(f'Studio {args.study}: {len(shapes)} forme × {len(ks)} k × {len(grids)} griglie × '
          f'{len(configs)} configurazioni × {args.trials} trial = {run_count} esecuzioni, '
          f'{run_count*args.reps} campioni.',flush=True)
    print('Profili:',', '.join(f'{p["kernel"]}/{p["id"]}' for p in configs),flush=True)
    print('Nota: tutti i rank puntano alla GPU',args.device,'; MPI intra-nodo con possibile contesa.',flush=True)
    if args.dry_run:
        print('Anteprima: nessun file creato e nessun benchmark avviato.')
        return 0
    binary=args.binary.resolve(strict=True)
    launcher=shutil.which(args.mpi_exec)
    if not launcher:
        ap.error(f'Launcher MPI non trovato: {args.mpi_exec}')
    out=args.output.resolve()
    settings={'format':1,'study':args.study,'binary':str(binary),
              'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),
              'launcher':launcher,'shapes':[list(v) for v in shapes],'ks':ks,'grids':[list(v) for v in grids],'configs':configs,
              'trials':args.trials,'reps':args.reps,'warmup':args.warmup,
              'device':args.device,'seed':args.seed,'timeout':args.timeout,
              'check_max_flops':args.check_max_flops}
    if args.study in ('precision','fp32-tuning'):
        settings.update({'fp32_baseline_threads':args.fp32_baseline_threads,
                         'fp32_row_threads':args.fp32_row_threads,
                         'fp32_tile':list(args.fp32_tile)})
    settings_path=out/'campaign.json'
    if args.resume:
        if not settings_path.is_file() or json.loads(settings_path.read_text(encoding='utf-8'))!=settings:
            ap.error('--resume richiede stessi parametri e stesso binario (hash SHA256)')
    else:
        if out.exists() and any(out.iterdir()):
            ap.error('Cartella output non vuota. Cambia --output o usa --resume.')
        out.mkdir(parents=True, exist_ok=True)
        atomic_json(settings_path,settings)
    run_dir=out/'runs'
    run_dir.mkdir(exist_ok=True)
    inv_path=out/'hardware.json'
    if not inv_path.exists():
        atomic_json(inv_path, {'timestamp_utc':datetime.now(timezone.utc).isoformat(),
                     'hostname':platform.node(),'platform':platform.platform(),
                     'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
                     'omp_proc_bind':os.environ.get('OMP_PROC_BIND'),
                     'omp_places':os.environ.get('OMP_PLACES'),
                     'mpi_version':safe_probe([launcher,'--version']),
                     'gpu_list':safe_probe(['nvidia-smi','-L']),
                     'cpu':safe_probe(['lscpu'])})
    check_path=out/'checks.json'
    checks=json.loads(check_path.read_text(encoding='utf-8')) if check_path.exists() else {}
    # Verifica MPI di ciascuna variante su un problema non multiplo del tile.
    for prof in configs:
        for p,q in grids:
            key='preflight_'+prof['kernel']+'_'+prof['id']+f'_P{p}_Q{q}'
            if checks.get(key)=='serial_pass': continue
            cmd=main_command(args,launcher,binary,prof,37,65,37,p,q,check=True)
            completed=invoke(cmd,run_dir/f'{key}.log',args.timeout)
            if 'Validazione seriale: PASS' not in completed.stderr:
                raise RuntimeError(f'Preflight non confermato: {key}, controlla il log')
            checks[key]='serial_pass';atomic_json(check_path,checks)
            print('Preflight PASS',key,flush=True)
    records_path=out/'runs.json'
    records=json.loads(records_path.read_text(encoding='utf-8')) if records_path.exists() else {}
    # L'ordine e' mescolato con seed per limitare l'effetto di drift termico/clock.
    # Ogni prova mantiene medesima dimensione, generatore e seed.
    for trial in range(1,args.trials+1):
        jobs=[(m,n,k,prof,p,q) for m,n in shapes for k in ks for prof in configs for p,q in grids]
        random.Random(args.seed+trial).shuffle(jobs)
        for m,n,k,prof,p,q in jobs:
            key=record_key(prof,m,n,k,p,q)
            rid=key+f'_t{trial}'
            if rid in records: continue
            ckey='case_'+key
            can_check=2*m*n*k <= args.check_max_flops
            if can_check and checks.get(ckey)!='serial_pass':
                cmd=main_command(args,launcher,binary,prof,m,n,k,p,q,check=True)
                result=invoke(cmd,run_dir/f'{ckey}.log',args.timeout)
                if 'Validazione seriale: PASS' not in result.stderr:
                    raise RuntimeError(f'Verifica seriale caso non confermata: {ckey}')
                checks[ckey]='serial_pass';atomic_json(check_path,checks)
            label=rid
            sum_path=run_dir/(rid+'_summary.csv')
            samples_path=run_dir/(rid+'_samples.csv')
            # Il binario mvm scrive in append: pulizia necessaria per ripetizioni di run falliti.
            for path in (sum_path,samples_path):
                if path.exists(): path.unlink()
            cmd=main_command(args,launcher,binary,prof,m,n,k,p,q,label,sum_path,samples_path)
            invoke(cmd,run_dir/(rid+'.log'),args.timeout)
            expected={'label':label,'M':m,'N':n,'k':k,'P':p,'Q':q,'kernel':prof['kernel']}
            summary,samples=collect_run(sum_path,samples_path,expected,args.reps)
            metric_rows={metric:med([finite(s[metric],metric,metric in ('total_max_s','cuda_kernel_max_s'))
                                       for s in samples]) for metric in METRICS}
            if prof['kernel']=='cuda_tensor_core':
                metric_rows['cuda_pad_x_max_s']=med([finite(s['cuda_pad_x_max_s'],'cuda_pad_x_max_s')
                                                     for s in samples])
            else:
                metric_rows['cuda_pad_x_max_s']=None
            records[rid]={
                'study':args.study,'label':label,'kernel':prof['kernel'],'profile':prof['id'],
                'M':m,'N':n,'k':k,'P':p,'Q':q,'trial':trial,'ranks':p*q,
                'cuda_threads':int(summary['cuda_threads']),
                'checksum':finite_signed(summary['checksum'],'checksum'),
                'preprocess_max_s':finite(summary['preprocess_max_s'],'preprocess_max_s'),
                'check_status':checks.get(ckey,'preflight_only'),
                'samples_file':str(samples_path.relative_to(out)),
                **metric_rows}
            atomic_json(records_path,records)
            print(f'OK {len(records)}/{run_count} {rid}',flush=True)
    output_tables(args,out,shapes,ks,grids,configs,records,checks)
    return 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except (RuntimeError,ValueError,KeyError,IndexError,OSError) as exc:
        print(f'ERRORE CAMPAGNA: {exc}',file=sys.stderr)
        sys.exit(1)
