#!/usr/bin/env python3
"""Campagna MPI per cuda_tensor_core: topologie P×Q, tempi e validazione.

Usa il binario mvm esistente senza modificare i kernel. Ogni rank usa la GPU
scelta da --device: con una sola GPU la contesa e' parte del risultato, quindi
NON interpretare gli speedup come scalabilita' GPU o inter-nodo.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

PHASES = (
    'total_max_s', 'bcast_max_s', 'compute_max_s', 'reduce_max_s',
    'cuda_h2d_max_s', 'cuda_pad_x_max_s', 'cuda_kernel_max_s', 'cuda_d2h_max_s',
)


def parse_pairs(value, desc):
    pairs = []
    for token in value.split(','):
        parts = token.lower().strip().split('x')
        if len(parts) != 2:
            raise ValueError(f'{desc}: atteso MxN,MxN oppure PxQ,PxQ')
        try:
            a, b = map(int, parts)
        except ValueError as exc:
            raise ValueError(f'{desc}: valori non interi in {token!r}') from exc
        if min(a, b) < 1 or (a, b) in pairs:
            raise ValueError(f'{desc}: valori positivi, senza duplicati')
        pairs.append((a, b))
    return pairs


def parse_ks(value):
    try:
        values = [int(v) for v in value.split(',')]
    except ValueError as exc:
        raise ValueError('--k-values: elenco di interi separati da virgole') from exc
    if not values or any(v < 1 for v in values) or len(set(values)) != len(values):
        raise ValueError('--k-values: valori positivi distinti')
    return values


def save_json(path, payload):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def save_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_one(path):
    with path.open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 1:
        raise RuntimeError(f'Attesa una riga nel riepilogo {path}; trovate {len(rows)}')
    return rows[0]


def read_samples(path, reps, m, n, k, p, q, label):
    with path.open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    if len(rows) != reps:
        raise RuntimeError(f'Campioni incompleti per {label}: {len(rows)} invece di {reps}')
    for idx, row in enumerate(rows, 1):
        if (int(row['M']), int(row['N']), int(row['k']), int(row['P']), int(row['Q'])) != (m, n, k, p, q):
            raise RuntimeError(f'Identita incoerente nel CSV: {label}')
        if row['label'] != label or int(row['repetition']) != idx:
            raise RuntimeError(f'Etichetta o indice incoerenti: {label}')
        for phase in PHASES:
            v = float(row[phase])
            if not math.isfinite(v) or v < 0 or (phase == 'total_max_s' and v == 0):
                raise RuntimeError(f'Misura non valida {phase}={v}: {label}')
    return rows


def run(command, log_path, timeout):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        log_path.write_text('TIMEOUT\n' + ' '.join(map(str, command)), encoding='utf-8')
        raise RuntimeError(f'Timeout; vedi {log_path}') from exc
    log_path.write_text('COMMAND: ' + ' '.join(map(str, command)) +
                        f'\nRETURN: {result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}',
                        encoding='utf-8')
    if result.returncode:
        raise RuntimeError(f'Esecuzione MPI fallita (exit={result.returncode}): {log_path}')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mpi-exec', default='mpiexec', help='comando MPI (default mpiexec)')
    parser.add_argument('--shapes', default='1024x1024,2048x4096,4096x4096')
    parser.add_argument('--k-values', default='8,32,128')
    parser.add_argument('--grids', default='1x1,2x1,1x2,2x2')
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--reps', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--check-max-flops', type=float, default=1e8)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    try:
        shapes = parse_pairs(args.shapes, '--shapes')
        grids = parse_pairs(args.grids, '--grids')
        ks = parse_ks(args.k_values)
    except ValueError as exc:
        parser.error(str(exc))
    if any(v < 1 for v in (args.trials, args.reps, args.timeout)) or min(args.warmup,args.device,args.seed) < 0:
        parser.error('trials/reps/timeout positivi; warmup/device/seed non negativi')
    if not math.isfinite(args.check_max_flops) or args.check_max_flops <= 0:
        parser.error('--check-max-flops deve essere positivo')
    if any(p > m or q > n for m, n in shapes for p, q in grids):
        parser.error('Ogni griglia deve avere P <= M e Q <= N per tutte le forme')
    binary = args.binary.resolve(strict=True)
    mpi_exe = shutil.which(args.mpi_exec)
    if not mpi_exe:
        parser.error('mpiexec non trovato; specifica --mpi-exec percorso/programma corretto')
    output = args.output.resolve()
    config = dict(format=1, binary=str(binary), sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  mpi_executable=mpi_exe, shapes=[list(x) for x in shapes], k_values=ks, grids=[list(x) for x in grids], trials=args.trials,
                  reps=args.reps, warmup=args.warmup, device=args.device, seed=args.seed,
                  timeout=args.timeout, check_max_flops=args.check_max_flops, tile_m=16, tile_k=16)
    config_path = output / 'mpi_campaign.json'
    if args.resume:
        if not config_path.exists() or json.loads(config_path.read_text(encoding='utf-8')) != config:
            parser.error('--resume: configurazione o binario non coincidenti')
    else:
        if output.exists() and any(output.iterdir()):
            parser.error('--output gia occupato: usa una nuova directory o --resume')
        output.mkdir(parents=True, exist_ok=True)
        save_json(config_path, config)
    log_dir = output / 'runs'
    log_dir.mkdir(exist_ok=True)
    inventory_path = output / 'hardware.txt'
    if not inventory_path.exists():
        inventory = ['MPI e GPU: inventario iniziale', 'CUDA_VISIBLE_DEVICES=' + os.environ.get('CUDA_VISIBLE_DEVICES','(non impostato)')]
        for command in ([mpi_exe, '--version'], ['nvidia-smi', '-L']):
            try:
                result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
                inventory += ['COMMAND: ' + ' '.join(command), result.stdout, result.stderr]
            except (FileNotFoundError, subprocess.TimeoutExpired):
                inventory += ['Comando non disponibile: ' + ' '.join(command)]
        inventory_path.write_text('\n'.join(inventory), encoding='utf-8')
    print('NOTA: tutti i rank CUDA utilizzano --cuda-device',args.device,
          ': con una sola GPU questa e una campagna MPI con contesa GPU, non uno scaling multi-GPU.',flush=True)
    print('Il confronto Q=1 vs Q>1 include anche la copia locale di MPI_Reduce,',
          'non solo il costo comunicativo fra rank.',flush=True)

    # Verifica della correttezza in tutte le topologie prima delle misure.
    check_path = output / 'checks.json'
    checks = json.loads(check_path.read_text(encoding='utf-8')) if check_path.exists() else {}
    for p, q in grids:
        grid_id=f'{p}x{q}'
        if grid_id in checks:
            continue
        label=f'preflight_P{p}_Q{q}'
        cmd=[mpi_exe,'-n',str(p*q),str(binary),'--M','37','--N','65',
             '--k','37','--P',str(p),'--Q',str(q),'--threads','1',
             '--kernel','cuda_tensor_core','--cuda-device',str(args.device),
             '--cuda-tile-m','16','--cuda-tile-k','16',
             '--generator','random','--seed',str(args.seed),
             '--warmup','1','--reps','2','--check','--breakdown','--print-grid']
        result=run(cmd,log_dir/f'{label}.log',args.timeout)
        if 'Validazione seriale: PASS' not in result.stderr:
            raise RuntimeError(f'Validazione MPI non confermata: {label}')
        checks[grid_id]='serial_pass'
        save_json(check_path,checks)
        print(f'Preflight MPI {grid_id}: PASS',flush=True)

    entries_path=output/'mpi_runs.json'
    entries=json.loads(entries_path.read_text(encoding='utf-8')) if entries_path.exists() else {}
    for trial in range(1,args.trials+1):
        for m,n in shapes:
            for k in ks:
                # Ruotiamo le griglie tra le prove per ridurre effetti di drift.
                ordered_grids=grids[(trial-1)%len(grids):]+grids[:(trial-1)%len(grids)]
                for p,q in ordered_grids:
                    tag=f'M{m}_N{n}_k{k}_P{p}_Q{q}_trial{trial}'
                    if tag in entries:
                        continue
                    path_csv=log_dir/f'{tag}_summary.csv'
                    path_samples=log_dir/f'{tag}_samples.csv'
                    check=trial==1 and 2*m*n*k<=args.check_max_flops
                    cmd=[mpi_exe,'-n',str(p*q),str(binary),
                         '--M',str(m),'--N',str(n),'--k',str(k),
                         '--P',str(p),'--Q',str(q),'--threads','1',
                         '--kernel','cuda_tensor_core','--cuda-device',str(args.device),
                         '--cuda-tile-m','16','--cuda-tile-k','16',
                         '--generator','random','--seed',str(args.seed),
                         '--warmup',str(args.warmup),'--reps',str(args.reps),
                         '--breakdown','--label',tag,
                         '--csv',str(path_csv),'--samples',str(path_samples)]
                    if check:
                        cmd += ['--check','--check-max-flops',str(args.check_max_flops)]
                    run(cmd,log_dir/f'{tag}.log',args.timeout)
                    summary=read_one(path_csv)
                    samples=read_samples(path_samples,args.reps,m,n,k,p,q,tag)
                    if check and summary['validation'] != 'pass':
                        raise RuntimeError(f'Validazione attesa ma non passata: {tag}')
                    metrics={name: statistics.median(float(r[name]) for r in samples) for name in PHASES}
                    entries[tag]=dict(label=tag,trial=trial,M=m,N=n,k=k,P=p,Q=q,
                                      ranks=p*q,check=bool(check),validation=summary['validation'],
                                      checksum=summary['checksum'],
                                      preprocess_max_s=float(summary['preprocess_max_s']),
                                      **metrics)
                    save_json(entries_path,entries)
                    print('OK',tag,flush=True)

    rows=[]
    for m,n in shapes:
        for k in ks:
            for p,q in grids:
                items=[entries[f'M{m}_N{n}_k{k}_P{p}_Q{q}_trial{trial}']
                       for trial in range(1,args.trials+1)]
                medians={phase: statistics.median(item[phase] for item in items) for phase in PHASES}
                row=dict(M=m,N=n,k=k,P=p,Q=q,ranks=p*q,
                         gpu_device=args.device,trials=args.trials,reps=args.reps,
                         serial_checks=sum(item['validation']=='pass' for item in items),
                         bcast_payload_bytes_per_rank=2*math.ceil(n/q)*k,
                         reduce_payload_bytes_per_rank=4*math.ceil(m/p)*k,
                         **medians)
                row['gflops_useful_total']=2*m*n*k/row['total_max_s']/1e9
                row['total_speedup_vs_1x1']=float('nan')
                rows.append(row)
    bases={(r['M'],r['N'],r['k']):r['total_max_s'] for r in rows if r['P']==r['Q']==1}
    for r in rows:
        base=bases.get((r['M'],r['N'],r['k']))
        if base:
            r['total_speedup_vs_1x1']=base/r['total_max_s']
    save_csv(output/'mpi_aggregated.csv',rows)
    save_json(output/'mpi_summary.json',dict(cases=len(rows),runs=len(entries),samples=len(entries)*args.reps,
                 grid_check_status=checks,totals_by_grid={f'{p}x{q}':{
                     'median_speedup_vs_1x1':statistics.median(
                         r['total_speedup_vs_1x1'] for r in rows if (r['P'],r['Q'])==(p,q)),
                     'median_total_ms':statistics.median(
                         r['total_max_s']*1000 for r in rows if (r['P'],r['Q'])==(p,q)),
                  } for p,q in grids}))
    print('COMPLETATA. Risultati:',output/'mpi_aggregated.csv',output/'mpi_summary.json',flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
