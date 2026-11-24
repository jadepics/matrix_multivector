#!/usr/bin/env python3
"""Ultime campagne multivector: accuratezza CUDA e OpenMP-vs-CUDA (solo stdlib).

Non cambia nessun kernel. Usa l'eseguibile mvm e le configurazioni CUDA
congelate dello studio precision definito in run_cuda_mpi_global.py.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys

from run_cuda_mpi_global import profiles as precision_profiles

K_ALL = (3, 6, 8, 13, 20, 32, 37, 64, 128, 256)
CPU_ALLOWED = ('baseline', 'register_tiled', 'register_tiled_cache',
               'multirow4_simd_blocked_acc', 'transposed_dot_simd_multirow4',
               'transposed_dot_simd_multirow2', 'transposed_dot_simd_multiacc')


def parse_pairs(value):
    result = []
    for item in value.split(','):
        match = re.fullmatch(r'([1-9][0-9]*)x([1-9][0-9]*)', item.strip())
        if not match:
            raise ValueError('Dimensioni/griglie: usare MxN,MxN (interi positivi)')
        pair = tuple(map(int, match.groups()))
        if pair in result:
            raise ValueError('Dimensione/griglia ripetuta: ' + item)
        result.append(pair)
    return result


def parse_ints(value):
    result = tuple(int(x.strip()) for x in value.split(','))
    if not result or any(x <= 0 for x in result) or len(set(result)) != len(result):
        raise ValueError('Valori interi positivi distinti richiesti')
    return result


def read_one(path):
    with path.open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 1:
        raise ValueError(f'CSV incompleto (attesa una riga): {path}')
    return rows[0]


def read_many(path):
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def write_csv(path, rows, cols):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', newline='', encoding='utf-8') as dest:
        writer = csv.DictWriter(dest, fieldnames=cols, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def probe(command):
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=15, check=False)
        return {'returncode': result.returncode, 'output': (result.stdout + result.stderr)[:16000]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'error': str(exc)}


def numeric(row, field, allow_empty=False):
    raw = row.get(field, '')
    if raw == '' and allow_empty:
        return None
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f'Valore non finito in {field}: {raw}')
    return value


def plan_profiles(args):
    args.fp32_tile = tuple(map(int, args.fp32_tile.split('x')))
    if args.fp32_tile not in {(16, 32, 4), (16, 32, 8), (16, 64, 8), (32, 64, 8), (16, 32, 16)}:
        raise ValueError('Tile FP32 non supportato')
    base = precision_profiles('precision', args)
    cuda = []
    for p in base:
        precision = 'FP16/FP32' if p['kernel'] == 'cuda_tensor_core' else (
            'FP32' if '--cuda-precision' in p['flags'] else 'FP64')
        cuda.append({**p, 'precision': precision, 'dataset': 'fp16-exact', 'threads': 1})
    if args.study == 'accuracy':
        extra = []
        if args.include_legacy_controls:
            for p in cuda:
                if p['kernel'] == 'cuda_tensor_core':
                    continue  # Il binario vieta esplicitamente il dataset legacy per WMMA.
                flags = list(p['flags'])
                flags[flags.index('fp16-exact')] = 'legacy'
                extra.append({**p, 'id': p['id'] + '_legacy',
                              'flags': flags, 'dataset': 'legacy'})
        return cuda, extra
    # Confronto CPU/GPU a PARITA' di dati e di precisione (FP64 legacy).
    cpus = [{'kernel': kernel, 'id': f'{kernel}_omp{threads}', 'flags': [],
             'precision': 'FP64', 'dataset': 'legacy', 'threads': threads}
            for kernel in args.cpu_kernels for threads in args.cpu_threads]
    gpus = []
    for p in cuda[:3]:
        flags = p['flags'][:]
        idx = flags.index('--cuda-inputs')
        del flags[idx:idx+2]
        gpus.append({**p, 'id': p['id'] + '_legacy',
                     'flags': flags, 'dataset': 'legacy'})
    return cpus + gpus, []


def make_jobs(args, profiles, legacy):
    jobs = []
    if args.study == 'accuracy':
        for m, n in args.shapes:
            for k in args.k_values:
                for p, q in args.grids:
                    for prof in profiles:
                        jobs.append({'M': m, 'N': n, 'k': k, 'P': p, 'Q': q, 'profile': prof, 'trial': 1})
        if legacy:
            # Campione di controllo separato su dati non esatti in FP16.
            # Il confronto con TC su questi dati NON e' supportato dal binario.
            for m, n in args.shapes[-2:]:
                for k in (3, 20, 32, 128, 256):
                    for prof in legacy:
                        jobs.append({'M': m, 'N': n, 'k': k, 'P': 1, 'Q': 1,
                                     'profile': prof, 'trial': 1})
    else:
        for trial in range(1, args.trials + 1):
            for m, n in args.shapes:
                for k in args.k_values:
                    for prof in profiles:
                        jobs.append({'M': m, 'N': n, 'k': k, 'P': 1, 'Q': 1,
                                     'profile': prof, 'trial': trial})
    # Ordinamento riproducibile con interleaving dei profili; limita drift temporale.
    random.Random(args.seed + 2026).shuffle(jobs)
    for job in jobs:
        payload = {key: value for key, value in job.items() if key != 'profile'}
        payload['profile'] = job['profile']['kernel'] + '/' + job['profile']['id']
        job['run_id'] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    if len({j['run_id'] for j in jobs}) != len(jobs):
        raise ValueError('Collisione degli identificativi di caso')
    return jobs


def launch(args, launcher, binary, job, output, preflight=False):
    prof = job['profile']
    rid = job['run_id']
    # I CSV sono separati: i formati CPU/FP64/FP32/TC del binario differiscono.
    summary_path = output / 'runs' / f'{rid}_summary.csv'
    samples_path = output / 'runs' / f'{rid}_samples.csv'
    log_path = output / 'runs' / f'{rid}.log'
    if preflight:
        summary_path = output / 'runs' / f'preflight_{rid}_summary.csv'
        samples_path = output / 'runs' / f'preflight_{rid}_samples.csv'
        log_path = output / 'runs' / f'preflight_{rid}.log'
    command = [launcher, '-n', str(job['P'] * job['Q']), str(binary),
               '--M', str(job['M']), '--N', str(job['N']), '--k', str(job['k']),
               '--P', str(job['P']), '--Q', str(job['Q']),
               '--threads', str(prof['threads']), '--kernel', prof['kernel'],
               *prof['flags'], '--cuda-device', str(args.device),
               '--generator', 'random', '--seed', str(args.seed),
               '--warmup', str(0 if args.study == 'accuracy' or preflight else args.warmup),
               '--reps', str(1 if args.study == 'accuracy' or preflight else args.reps),
               '--breakdown', '--label', rid, '--csv', str(summary_path),
               '--samples', str(samples_path)]
    if args.study == 'accuracy' or preflight:
        command += ['--check', '--check-max-flops', str(args.check_max_flops)]
    for path in (summary_path, samples_path):
        if path.exists():
            path.unlink()  # Solo file del caso che stiamo per rifare; --resume salta i completi.
    environment = os.environ.copy()
    environment.update({'OMP_DYNAMIC': 'FALSE', 'OMP_PROC_BIND': 'close', 'OMP_PLACES': 'cores'})
    try:
        completed = subprocess.run(command, text=True, capture_output=True, timeout=args.timeout,
                                   check=False, env=environment)
    except (OSError, subprocess.TimeoutExpired) as exc:
        log_path.write_text('COMMAND: ' + ' '.join(command) + '\nERROR: ' + str(exc) + '\n', encoding='utf-8')
        raise RuntimeError(f'Errore/timeout: {log_path}') from exc
    log_path.write_text('COMMAND: ' + ' '.join(command) + '\nEXIT: ' + str(completed.returncode) +
                        '\nSTDOUT:\n' + completed.stdout + '\nSTDERR:\n' + completed.stderr,
                        encoding='utf-8')
    if completed.returncode != 0:
        if args.study == 'accuracy' and not preflight and 'Validazione seriale: FAIL' in completed.stderr:
            # Il binario interrompe prima di scrivere il CSV in caso di errore numerico.
            # Conserviamo comunque gli errori riportati dalla validazione.
            m = re.search(r'errore relativo=([\d.eE+\-]+), massimo assoluto=([\d.eE+\-]+), '
                          r'massimo normalizzato=([\d.eE+\-]+)', completed.stderr)
            if not m:
                raise RuntimeError(f'FAIL privo di metriche numeriche: {log_path}')
            return {'summary': None, 'samples': [], 'failure_errors': [float(x) for x in m.groups()]}
        raise RuntimeError(f'Esecuzione fallita (exit {completed.returncode}): {log_path}')
    summary = read_one(summary_path)
    samples = read_many(samples_path)
    expected_reps = 1 if args.study == 'accuracy' or preflight else args.reps
    if len(samples) != expected_reps or summary.get('label') != rid:
        raise RuntimeError(f'Output incompleto o etichetta non coerente: {log_path}')
    if (args.study == 'accuracy' or preflight) and summary.get('validation') != 'pass':
        raise RuntimeError(f'Check non confermato: {log_path}')
    if args.study == 'cpu-gpu' and not preflight and summary.get('validation') != 'not_checked':
        raise RuntimeError('Misure e check devono essere eseguiti separatamente')
    return {'summary': summary, 'samples': samples, 'failure_errors': None,
            'validation_stderr': completed.stderr}


def normalized_error_from_validation_log(stderr, run_id):
    """Recupera dal validatore la metrica assente nel CSV FP64 legacy.

    La stampa del binario usa %.3e: il valore ha 3 cifre dopo il punto nella
    mantissa (4 cifre significative), meno del formato numerico del CSV.
    """
    match = re.search(r'Validazione seriale: PASS,.*?massimo normalizzato=([\d.eE+\-]+)',
                      stderr, flags=re.DOTALL)
    if match is None:
        raise RuntimeError(f'Manca max_normalized_error nel CSV e nel log per {run_id}; '
                           'controllare il log del caso in runs/')
    value = float(match.group(1))
    if not math.isfinite(value) or value < 0:
        raise RuntimeError(f'max_normalized_error non valido nel log per {run_id}')
    return value


def build_accuracy_record(job, result):
    prof = job['profile']
    summary = result['summary']
    if summary is None:
        rel, absmax, normmax = result['failure_errors']
        state = 'fail'
        normmax_source = 'validation_log_3_decimal_mantissa'
    else:
        rel = numeric(summary, 'relative_error')
        absmax = numeric(summary, 'max_abs_error')
        normmax = numeric(summary, 'max_normalized_error', allow_empty=True)
        if normmax is None:
            normmax = normalized_error_from_validation_log(
                result['validation_stderr'], job['run_id'])
            normmax_source = 'validation_log_3_decimal_mantissa'
        else:
            normmax_source = 'summary_csv_full_precision'
        state = summary['validation']
    return {'id': job['run_id'], 'M': job['M'], 'N': job['N'], 'k': job['k'],
            'P': job['P'], 'Q': job['Q'], 'kernel': prof['kernel'], 'profile': prof['id'],
            'precision': prof['precision'], 'dataset': prof['dataset'],
            'status': state, 'relative_error': rel, 'max_abs_error': absmax,
            'max_normalized_error': normmax,
            'max_normalized_error_source': normmax_source,
            'reference': ('FP64 seriale sugli stessi operandi FP16 esatti' if prof['dataset'] == 'fp16-exact'
                          else ('FP64 seriale su operandi arrotondati FP32' if prof['precision'] == 'FP32'
                                else 'FP64 seriale su operandi originali')),
            'note': ('Per legacy+FP32 NON include errore della conversione degli input' if
                     prof['dataset'] == 'legacy' and prof['precision'] == 'FP32' else '')}


def build_cpu_gpu_record(job, result):
    s = result['summary']
    profile = job['profile']
    times = [numeric(row, 'total_max_s') for row in result['samples']]
    cuda = profile['kernel'].startswith('cuda_')
    kernel_times = [numeric(row, 'cuda_kernel_max_s') for row in result['samples']] if cuda else []
    m, n, k = job['M'], job['N'], job['k']
    return {'id': job['run_id'], 'M': m, 'N': n, 'k': k, 'trial': job['trial'],
            'profile': profile['id'], 'kernel': profile['kernel'], 'threads': profile['threads'],
            'architecture': 'GPU' if cuda else 'CPU', 'precision': 'FP64', 'dataset': 'legacy',
            'mean_total_s': statistics.mean(times), 'median_total_s': statistics.median(times),
            'median_cuda_kernel_s': statistics.median(kernel_times) if cuda else '',
            'preprocess_max_s': numeric(s, 'preprocess_max_s'),
            'gflops_useful_total': 2*m*n*k/statistics.median(times)/1e9,
            'gflops_useful_cuda_kernel': 2*m*n*k/statistics.median(kernel_times)/1e9 if cuda else '',
            'samples_file': f"runs/{job['run_id']}_samples.csv"}


def aggregate_cpu_gpu(records, args):
    groups = {}
    for row in records:
        key = (row['M'], row['N'], row['k'], row['profile'])
        groups.setdefault(key, []).append(row)
    result = []
    for (m, n, k, prof), rows in sorted(groups.items()):
        if len(rows) != args.trials:
            raise RuntimeError('Dati mancanti per ' + prof)
        d = rows[0]
        median_total = statistics.median(x['median_total_s'] for x in rows)
        result.append({'M': m, 'N': n, 'k': k, 'profile': prof, 'kernel': d['kernel'],
                       'threads': d['threads'], 'architecture': d['architecture'],
                       'precision': 'FP64', 'input_dataset': 'legacy',
                       'median_total_s': median_total,
                       'gflops_useful_total': 2*m*n*k/median_total/1e9,
                       'median_cuda_kernel_s': statistics.median(x['median_cuda_kernel_s'] for x in rows)
                       if d['architecture'] == 'GPU' else '',
                       'median_preprocess_s': statistics.median(x['preprocess_max_s'] for x in rows),
                       'trial_medians_std_s': statistics.stdev(x['median_total_s'] for x in rows)
                       if len(rows)>1 else 0})
    for case in {(r['M'], r['N'], r['k']) for r in result}:
        rows = [r for r in result if (r['M'], r['N'], r['k']) == case]
        cpu = [r for r in rows if r['architecture'] == 'CPU']
        best_cpu = min(r['median_total_s'] for r in cpu)
        best_profile = min(cpu, key=lambda r: r['median_total_s'])['profile']
        for row in rows:
            row['best_cpu_profile_in_candidates'] = best_profile
            row['speedup_vs_best_cpu_candidate'] = best_cpu/row['median_total_s']
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=('accuracy', 'cpu-gpu'), required=True)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mpi-exec', default='mpiexec')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--shapes', default=None)
    parser.add_argument('--k-values', default=','.join(map(str, K_ALL)))
    parser.add_argument('--grids', default='1x1,2x2', help='Solo accuracy; include 1x1 e 2x2')
    parser.add_argument('--include-legacy-controls', action='store_true',
                        help='Accuracy: controlli aggiuntivi solo per FP64/FP32 classici; non TC')
    parser.add_argument('--cpu-kernels', default='register_tiled,multirow4_simd_blocked_acc,transposed_dot_simd_multirow4')
    parser.add_argument('--cpu-threads', default='1,8,16')
    parser.add_argument('--fp32-baseline-threads', type=int, default=256)
    parser.add_argument('--fp32-row-threads', type=int, default=256)
    parser.add_argument('--fp32-tile', default='16x64x8')
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--reps', type=int, default=10)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--check-max-flops', type=float, default=6e8)
    parser.add_argument('--timeout', type=int, default=900)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    args.shapes = parse_pairs(args.shapes or ('127x131,511x513,1024x1024' if args.study == 'accuracy'
                                             else '1024x1024,2048x4096,4096x4096'))
    args.k_values = parse_ints(args.k_values)
    args.grids = parse_pairs(args.grids) if args.study == 'accuracy' else [(1, 1)]
    args.cpu_threads = parse_ints(args.cpu_threads)
    args.cpu_kernels = tuple(x.strip() for x in args.cpu_kernels.split(','))
    if any(x not in CPU_ALLOWED for x in args.cpu_kernels) or len(set(args.cpu_kernels)) != len(args.cpu_kernels):
        parser.error('--cpu-kernels include kernel CPU non supportati o duplicati')
    if any(v <= 0 for v in (args.timeout, args.reps, args.trials, args.check_max_flops)) or args.warmup < 0:
        parser.error('Timeout, reps, trials e check-max-flops devono essere positivi')
    if args.study == 'accuracy' and any(p > m or q > n for m, n in args.shapes for p, q in args.grids):
        parser.error('Griglia MPI incompatibile con una forma')
    try:
        profiles, legacy = plan_profiles(args)
        jobs = make_jobs(args, profiles, legacy)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    physical_accessible = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    if not args.dry_run and args.study == 'cpu-gpu' and max(args.cpu_threads) > physical_accessible:
        parser.error(f'CPU disponibili via affinity={physical_accessible}, richiesti={max(args.cpu_threads)}')
    print(f'Studio {args.study}: {len(jobs)} esecuzioni, {len(args.shapes)} forme, {len(args.k_values)} k.', flush=True)
    print('Profili:', ', '.join(p['id'] for p in profiles), flush=True)
    if args.study == 'accuracy':
        print('Ogni caso misura errori con --check, 1 warmup=0, 1 rep; FAIL numerici conservati.', flush=True)
        if legacy:
            print(f'Controlli legacy aggiuntivi: {len(legacy)} profili, due forme, cinque k, griglia 1x1.', flush=True)
    else:
        print(f'{args.trials} trial × {args.reps} campioni; CPU/GPU FP64 con input legacy comuni.', flush=True)
    if args.dry_run:
        print('DRY RUN: nessuna esecuzione e nessun file modificato.', flush=True)
        return 0
    binary = args.binary.resolve(strict=True)
    launcher = shutil.which(args.mpi_exec)
    if not launcher:
        parser.error('mpiexec non trovato in PATH: ' + args.mpi_exec)
    out = args.output.resolve()
    config = {'version': 1, 'study': args.study, 'binary': str(binary),
              'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
              'launcher': launcher, 'M_N': args.shapes, 'k': args.k_values,
              'grids': args.grids, 'profiles': profiles, 'legacy': legacy,
              'seed': args.seed, 'device': args.device, 'trials': args.trials,
              'reps': args.reps, 'warmup': args.warmup,
              'check_max_flops': args.check_max_flops, 'timeout': args.timeout,
              'omp_env': {'OMP_DYNAMIC': 'FALSE', 'OMP_PROC_BIND': 'close', 'OMP_PLACES': 'cores'}}
    if args.resume:
        if not (out / 'campaign.json').exists():
            parser.error('--resume richiede campaign.json preesistente')
        prev = json.loads((out / 'campaign.json').read_text(encoding='utf-8'))
        if prev != json.loads(json.dumps(config)):
            parser.error('--resume richiede stessi parametri, stesso launcher e stesso hash del binario')
    else:
        if out.exists() and any(out.iterdir()):
            parser.error('La cartella di output non deve essere piena: usare --resume o un nuovo nome')
        (out / 'runs').mkdir(parents=True, exist_ok=True)
        write_json(out / 'campaign.json', config)
    (out / 'runs').mkdir(exist_ok=True)
    if not (out / 'hardware.json').exists():
        write_json(out / 'hardware.json', {
            'captured_utc': datetime.now(timezone.utc).isoformat(),
            'cpu_affinity_count': physical_accessible,
            'lscpu': probe(['lscpu']), 'gpu': probe(['nvidia-smi', '-L']),
            'mpi': probe([launcher, '--version'])})
    records_path = out / 'records.json'
    records = json.loads(records_path.read_text(encoding='utf-8')) if records_path.exists() else {}
    if args.study == 'cpu-gpu':
        # Preflight per ogni profilo, incluso quello trasposto. Non misuriamo nel preflight.
        for p in profiles:
            key = 'preflight_' + p['id']
            if records.get(key) == 'pass':
                continue
            job = {'M': 127, 'N': 131, 'k': 37, 'P': 1, 'Q': 1, 'profile': p,
                   'trial': 1, 'run_id': hashlib.sha256(key.encode()).hexdigest()[:16]}
            launch(args, launcher, binary, job, out, preflight=True)
            records[key] = 'pass'
            write_json(records_path, records)
            print('PREFLIGHT PASS', p['id'], flush=True)
    for position, job in enumerate(jobs, 1):
        rid = job['run_id']
        if rid in records:
            continue
        outcome = launch(args, launcher, binary, job, out)
        rec = (build_accuracy_record(job, outcome) if args.study == 'accuracy' else
               build_cpu_gpu_record(job, outcome))
        records[rid] = rec
        write_json(records_path, records)
        print(f'{position}/{len(jobs)} {rec["status"] if args.study=="accuracy" else "OK"} '
              f'{job["profile"]["id"]} M={job["M"]} N={job["N"]} k={job["k"]} '
              f'P={job["P"]} Q={job["Q"]}', flush=True)
    rows = [records[job['run_id']] for job in jobs]
    if args.study == 'accuracy':
        write_csv(out / 'accuracy.csv', rows, list(rows[0]))
        write_json(out / 'summary.json', {'study': args.study, 'cases': len(rows),
                   'pass': sum(r['status'] == 'pass' for r in rows),
                   'fail': sum(r['status'] == 'fail' for r in rows),
                   'note': 'Il reference dei dati legacy FP32 usa gli operandi arrotondati; '
                           'non quantifica di per sé l’errore di conversione. '
                           'Tensor Core richiede il dataset fp16-exact. '
                   'Per FP64 legacy max_normalized_error e’ letto dal log del validatore '
                   '(stampa %.3e); la colonna *_source ne indica la provenienza.'})
    else:
        write_csv(out / 'trials.csv', rows, list(rows[0]))
        grouped = aggregate_cpu_gpu(rows, args)
        write_csv(out / 'aggregated.csv', grouped, list(grouped[0]))
        write_json(out / 'summary.json', {'study': args.study, 'runs': len(rows),
                  'samples': len(rows) * args.reps,
                  'cases': len(grouped),
                  'comparison': 'FP64 legacy 1x1, best CPU tra i soli profili selezionati',
                  'preprocess': 'Rilevato separatamente, NON sommato ai tempi ripetuti; '
                                'includerlo quando si modella una singola invocazione'})
    print('COMPLETATO:', out, flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, KeyError, OSError) as exc:
        print('ERRORE CAMPAGNA:', exc, file=sys.stderr, flush=True)
        sys.exit(1)
