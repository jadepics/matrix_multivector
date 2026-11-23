#!/usr/bin/env python3
"""Campionamento PEBS/perf mem dei load: funzione, istruzione e livello memoria.

Esegue UN caso rappresentativo senza confonderlo con i contatori quantitativi
perf stat. Può non essere supportato dal kernel/PMU/permessi del server.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_hybrid_campaign as hybrid
from run_selected_kernel_campaigns import SELECTED_KERNELS, CONFIGS


def commands_for_case(args, outdir, place):
    helper = Path(__file__).resolve().with_name('mpi_pin_rank.py')
    base = ['mpiexec', '--use-hwthread-cpus', '--bind-to', 'none',
            '-n', str(place['P'] * place['Q']), sys.executable, str(helper),
            '--placement-file', str(outdir/'placement.json'),
            '--perf-mem-output-dir', str(outdir/'perf-data'),
            '--perf-mem-ldlat', str(args.ldlat), '--', str(args.binary),
            '--M', str(args.M), '--N', str(args.N), '--k', str(args.k),
            '--P', str(place['P']), '--Q', str(place['Q']),
            '--threads', str(place['threads']), '--kernel', args.kernel,
            '--generator', 'random', '--seed', '42', '--warmup', '3',
            '--reps', str(args.reps), '--label', 'memory-hotspots-'+args.kernel]
    return base


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kernel', required=True, choices=SELECTED_KERNELS)
    p.add_argument('--config', choices=CONFIGS, default='smt-1x1:40')
    p.add_argument('--M', type=int, default=1024)
    p.add_argument('--N', type=int, default=1024)
    p.add_argument('--k', type=int, default=128)
    p.add_argument('--reps', type=int, default=1000,
                   help='Più ripetizioni per avere campioni sufficienti')
    p.add_argument('--ldlat', type=int, default=30, help='Soglia di latenza dei load (cicli)')
    p.add_argument('--binary', type=Path, default=Path('build-native/mvm'))
    p.add_argument('--output', type=Path, default=Path('results/memory-hotspots'))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true', help='Verifica solo supporto perf mem')
    mode.add_argument('--run', action='store_true', help='Esegue un campionamento per rank')
    args = p.parse_args(argv)
    if min(args.M, args.N, args.k, args.reps, args.ldlat) < 1:
        p.error('M, N, k, reps e ldlat devono essere positivi')
    if not args.binary.is_file():
        p.error('Binario non trovato: '+str(args.binary))
    if not shutil.which('perf'):
        p.error('perf non presente')
    if args.preflight:
        # Non crea file nella root del progetto. Eventualmente potrebbe non
        # produrre campioni: serve principalmente a intercettare permessi e PMU.
        with tempfile.TemporaryDirectory(prefix='mv-mem-preflight-') as tmp:
            data = Path(tmp)/'perf.data'
            cmd = ['perf','mem','record','-t','load','--ldlat',str(args.ldlat),
                   '-o',str(data),'--',sys.executable,'-c',
                   'x=bytearray(16*1024*1024); sum(x[::64])']
            result = subprocess.run(cmd, text=True, capture_output=True, timeout=60)
            if result.returncode or not data.is_file():
                print('perf mem NON disponibile: verificare permessi/PMU.\n'+result.stderr, file=sys.stderr)
                return 2
            print('Preflight perf mem PASS: avvio consentito; la presenza e qualità dei campioni va verificata sul caso reale.')
        return 0

    if not shutil.which('mpiexec'):
        p.error('mpiexec non presente')
    try:
        topology = hybrid.cpu_topology()
        mode_name, spec = args.config.split('-', 1)
        conf = hybrid.parse_config(mode_name, spec)
        place = hybrid.placement_for(conf, topology)
    except Exception as exc:
        p.error(str(exc))
    outdir = (args.output/args.kernel/f"{args.config}__{args.M}x{args.N}__k{args.k}").resolve()
    if outdir.exists():
        p.error(f'La cartella {outdir} esiste già; non sovrascrivere un profilo')
    (outdir/'perf-data').mkdir(parents=True)
    (outdir/'placement.json').write_text(json.dumps(place, indent=2)+'\n')
    cmd = commands_for_case(args, outdir, place)
    (outdir/'command.json').write_text(json.dumps(cmd, indent=2)+'\n')
    env = os.environ.copy()
    env.update({'OMP_PLACES':'cores' if conf['mode']=='physical' else 'threads',
                'OMP_PROC_BIND':'close','OMP_DYNAMIC':'FALSE',
                'OMP_NUM_THREADS':str(conf['threads']),'LC_ALL':'C'})
    env.pop('OMP_THREAD_LIMIT', None)
    print('Profilazione:', args.kernel, args.config, args.M,args.N,args.k,flush=True)
    with (outdir/'run.log').open('w') as log:
        completed = subprocess.run(cmd, env=env, text=True, stdout=log,
                                   stderr=subprocess.STDOUT, timeout=1200)
    if completed.returncode:
        print('Errore durante perf mem: controllare',outdir/'run.log',file=sys.stderr)
        return completed.returncode
    datas = sorted((outdir/'perf-data').glob('rank-*.data'))
    if len(datas) != conf['ranks_count']:
        print('Mancano file perf.data dei rank:',len(datas),'/',conf['ranks_count'],file=sys.stderr)
        return 3
    for data in datas:
        report = subprocess.run(['perf','mem','report','-i',str(data),'--stdio'],
                                text=True,capture_output=True,timeout=120)
        target = outdir/f'{data.stem}.memory-report.txt'
        target.write_text(report.stdout+'\n'+report.stderr)
        if report.returncode:
            print('Impossibile generare il report:',target,file=sys.stderr)
            return report.returncode
        print('Creato:',target)
        if 'Samples:' not in report.stdout or 'Samples: 0 ' in report.stdout or 'no samples' in report.stdout.lower():
            print('ATTENZIONE: perf mem non riporta campioni utilizzabili per',data.name,
                  '- aumentare --reps o verificare PMU/permessi',file=sys.stderr)
        # Annotazione a livello di istruzione/sorgente, dove disponibili i simboli -g.
        annotated=subprocess.run(['perf','annotate','-i',str(data),'--stdio','--source'],
                                 text=True,capture_output=True,timeout=120)
        (outdir/f'{data.stem}.annotate.txt').write_text(annotated.stdout+'\n'+annotated.stderr)
        if annotated.returncode:
            print('Annotazione sorgente non disponibile per',data.name,
                  '(report mem comunque salvato)',file=sys.stderr)
    (outdir/'README.txt').write_text(
        'Ogni file rank-XXX.memory-report.txt riporta un campione statistico '
        'di LOAD, simboli/istruzioni e livelli di provenienza ove disponibili.\n'
        'I campioni NON sono tutti i miss e non rappresentano quote esatte.\n'
        'Non sono indirizzi fisici univoci: i virtual address possono variare fra processi.\n'
        'Per la localizzazione a righe sorgente compilare con -g, senza -O0.\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
