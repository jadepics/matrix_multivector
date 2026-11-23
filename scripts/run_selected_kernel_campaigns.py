#!/usr/bin/env python3
"""Lancia separatamente sei campagne MPI/OpenMP con il runner esistente.

Non profila una macchina diversa da calcpar: il preflight hardware rimane al
runner originale. Stesso piano e medesimo binario per tutti i kernel.
"""
import argparse
import csv
import math
from collections import defaultdict
import subprocess
import sys
from pathlib import Path

SELECTED_KERNELS = (
    'register_tiled',
    'register_tiled_cache',
    'multirow4_simd_blocked',
    'multirow4_simd_blocked_acc',
    'transposed_dot_simd_multiacc',
    'transposed_dot_simd_multirow4',
)
# Quattro configurazioni richieste: 1:40, 2:20, 4:10 con SMT;
# 5:4 con venti core fisici. Tutte hanno Q=1.
CONFIGS = ('smt-1x1:40', 'smt-2x1:20', 'smt-4x1:10', 'physical-5x1:4')
KS = '3,6,8,20,32,64,128,256'
RATIOS = '1:1,3:1,1:2'
PERF_GROUPS = 'core,l1,l2,llc'
CACHE_COMPARISON_KERNELS = ('register_tiled_cache', 'register_tiled_cache_hierarchy')


def build_command(repo, args, kernel):
    command = [sys.executable, str(repo/'scripts'/'run_hybrid_campaign.py'),
               '--output', str(args.output_root/kernel),
               '--base-sizes', args.base_sizes, '--ratios', args.ratios,
               '--ks', args.ks, '--modes', 'both',
               '--configs', args.configs if args.configs is not None else
               (','.join(CONFIGS) if not args.include_q2
                else ','.join(CONFIGS + ('smt-1x2:20',))),
               '--kernels', kernel, '--seed', '42', '--order-seed', '2026',
               '--warmup', '3', '--reps', '20', '--trials', '3',
               '--perf-reps', '100,200', '--perf-groups', PERF_GROUPS,
               '--phases', 'timing' if args.timing_only else 'both',
               '--timeout', str(args.timeout),
               '--progress-every', '5']
    if args.action == 'export':
        command.append('--export-only')
    else:
        command.extend(['--binary', str(args.binary)])
        if args.action == 'verify':
            command.append('--verify-only')
        elif args.action == 'pilot':
            command.extend(['--limit-cases', str(args.pilot_cases)])
        elif args.action == 'dry':
            command.append('--dry-run')
    if args.action not in ('dry', 'export') and (args.output_root/kernel/'manifest.json').exists():
        command.append('--resume')
    return command


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    pick = p.add_mutually_exclusive_group(required=True)
    pick.add_argument('--kernel', choices=SELECTED_KERNELS + ('register_tiled_cache_hierarchy',))
    pick.add_argument('--compare-cache', action='store_true',
                      help='Esegue il kernel cache originale e quello gerarchico con lo stesso piano')
    pick.add_argument('--all', action='store_true', help='Sei campagne in ordine, una alla volta')
    act = p.add_mutually_exclusive_group(required=True)
    act.add_argument('--plan', dest='action', action='store_const', const='plan')
    act.add_argument('--dry-run', dest='action', action='store_const', const='dry')
    act.add_argument('--verify-only', dest='action', action='store_const', const='verify')
    act.add_argument('--pilot', dest='action', action='store_const', const='pilot')
    act.add_argument('--run', dest='action', action='store_const', const='run')
    act.add_argument('--export', dest='action', action='store_const', const='export')
    p.add_argument('--binary', type=Path, default=Path('build-native/mvm'))
    p.add_argument('--output-root', type=Path, default=Path('results/mpi-perf-selected-01'))
    p.add_argument('--base-sizes', default='1024',
                   help='Default 1024, una sola scala. Modificarlo cambia l’intero piano.')
    p.add_argument('--ratios', default=RATIOS,
                   help='Forme dei casi: include 1:1 e altre due forme distinte')
    p.add_argument('--ks', default=KS, help='Valori k, separati da virgole')
    p.add_argument('--configs', default=None,
                   help='Config MPI/OpenMP, es. physical-1x1:20')
    p.add_argument('--pilot-cases', type=int, default=2)
    p.add_argument('--include-q2', action='store_true',
                   help='Aggiunge smt-1x2:20 come controllo comunicazioni (120 casi/kernel)')
    p.add_argument('--timeout', type=int, default=600)
    p.add_argument('--timing-only', action='store_true',
                   help='Misura solo i tempi, senza i contatori perf (consigliato per il primo confronto)')
    args = p.parse_args(argv)
    if args.pilot_cases < 1 or args.timeout < 1:
        p.error('--pilot-cases e --timeout devono essere positivi')
    if args.action not in ('plan','export') and not args.binary.is_file():
        p.error(f'Binario mancante: {args.binary}. Compila build-native prima.')
    for label, value in (('--base-sizes', args.base_sizes), ('--ks', args.ks)):
        pieces = value.split(',')
        if not pieces or any(not x.isdigit() or int(x) <= 0 for x in pieces) or len(set(pieces)) != len(pieces):
            p.error(f'{label} deve essere un elenco di interi positivi distinti')
    if args.configs is not None and not args.configs.strip():
        p.error('--configs non puo essere vuoto')
    return args




def export_cache_comparison(output_root):
    """Confronto medio fra trial timing abbinati sullo stesso caso."""
    profiles = {}
    case_keys = ('mode', 'config', 'M', 'N', 'k', 'P', 'Q', 'threads')
    for kernel in CACHE_COMPARISON_KERNELS:
        csv_path = output_root / kernel / 'summary_integrated.csv'
        if not csv_path.is_file():
            raise FileNotFoundError(f'Risultati mancanti: {csv_path}')
        grouped = defaultdict(list)
        with csv_path.open(newline='') as file:
            for row in csv.DictReader(file):
                if row['phase'] != 'timing':
                    continue
                key = tuple(row[field] for field in case_keys)
                value = float(row['mean_s'])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f'Tempo non valido in {csv_path}: {value}')
                grouped[key].append(value)
        profiles[kernel] = grouped
    original, hierarchical = (profiles[k] for k in CACHE_COMPARISON_KERNELS)
    shared = sorted(set(original) & set(hierarchical))
    if not shared:
        print('Confronto: nessun caso timing comune (verificare che entrambe le campagne siano state eseguite).')
        return
    output_csv = output_root / 'cache_comparison.csv'
    fields = [*case_keys, 'original_trials', 'hierarchy_trials', 'original_mean_s',
              'hierarchy_mean_s', 'original_gflops', 'hierarchy_gflops',
              'speedup_hierarchy_vs_original', 'time_reduction_pct']
    with output_csv.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        speeds = []
        for key in shared:
            b = sum(original[key]) / len(original[key])
            h = sum(hierarchical[key]) / len(hierarchical[key])
            dims = dict(zip(case_keys, key))
            flops = 2 * int(dims['M']) * int(dims['N']) * int(dims['k'])
            speed = b / h
            speeds.append(speed)
            writer.writerow({**dims, 'original_trials': len(original[key]),
                             'hierarchy_trials': len(hierarchical[key]),
                             'original_mean_s': f'{b:.12g}', 'hierarchy_mean_s': f'{h:.12g}',
                             'original_gflops': f'{flops/b/1e9:.9g}',
                             'hierarchy_gflops': f'{flops/h/1e9:.9g}',
                             'speedup_hierarchy_vs_original': f'{speed:.8f}',
                             'time_reduction_pct': f'{(1-h/b)*100:.6f}'})
    print(f'Confronto cache: {len(shared)} casi comuni, CSV: {output_csv}', flush=True)
    print(f'Speedup medio geometrico: '
          f'{math.exp(sum(math.log(x) for x in speeds)/len(speeds)):.4f}x; '
          f'gerarchico piu veloce in {sum(x > 1 for x in speeds)}/{len(speeds)} casi', flush=True)
    if len(set(original) ^ set(hierarchical)):
        print('ATTENZIONE: esistono casi non abbinati tra le due campagne.', flush=True)

def main(argv=None):
    args = parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    args.output_root = args.output_root.resolve()
    args.binary = args.binary.resolve()
    kernels = (CACHE_COMPARISON_KERNELS if args.compare_cache else
               SELECTED_KERNELS if args.all else (args.kernel,))
    n_sizes = len(args.base_sizes.split(','))
    n_configs = (len(args.configs.split(',')) if args.configs is not None else
                 (5 if args.include_q2 else 4))
    cases = n_sizes * len(args.ks.split(',')) * len(args.ratios.split(',')) * n_configs
    for kernel in kernels:
        if args.action == 'plan':
            print(f'{kernel}: {cases} casi, {3*cases} lanci timing, '
                  f'{0 if args.timing_only else 8*cases} lanci perf, '
                  f'{(3 if args.timing_only else 11)*cases} lanci totali, '
                  f'{n_configs*4} validazioni preliminari')
            continue
        command = build_command(repo, args, kernel)
        print('\n===== CAMPAGNA', kernel, '=====\n', flush=True)
        print(' '.join(__import__('shlex').quote(x) for x in command), flush=True)
        subprocess.run(command, check=True, cwd=repo)
    if args.compare_cache and args.action in ('run', 'pilot', 'export'):
        export_cache_comparison(args.output_root)
    return 0


if __name__ == '__main__':
    sys.exit(main())
