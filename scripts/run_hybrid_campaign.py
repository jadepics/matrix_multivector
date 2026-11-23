#!/usr/bin/env python3
"""Campagna MPI/OpenMP fisica+SMT con tempi non profilati e contatori perf per rank.

Nessuna modifica al codice C: i contatori descrivono l'intera vita del processo,
non soltanto kernel_compute. Le prestazioni affidabili vengono da passaggi separati.
"""

import argparse
import csv
import hashlib
import itertools
import io
import json
import math
import os
import random
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


KERNELS = ('baseline', 'specialized', 'register_tiled', 'register_tiled_cache',
           'register_tiled_cache_hierarchy',
           'multirow4_simd_blocked', 'multirow4_simd_blocked_acc',
           'transposed_dot_simd_multiacc', 'transposed_dot_simd_multirow2',
           'transposed_dot_simd_multirow4')
PERF_GROUPS = {
    'core': ('cycles:u', 'instructions:u', 'ref-cycles:u'),
    'l1': ('L1-dcache-loads:u', 'L1-dcache-load-misses:u'),
    'l2': ('l2_rqsts.all_demand_data_rd:u', 'l2_rqsts.demand_data_rd_miss:u'),
    'llc': ('LLC-loads:u', 'LLC-load-misses:u'),
}
# Fisici: 10 socket-local + un processo sui due socket.
PHYSICAL = ('1x1:1', '1x1:10', '1x1:20', '1x2:10', '2x1:10',
            '1x4:5', '2x2:5', '4x1:5', '2x10:1', '10x2:1')
# Configurazione aggiuntiva disponibile SOLO con --configs.
# Non altera il piano/numero di casi delle campagne storiche.
EXTRA_PHYSICAL = ('5x1:4',)
# SMT: 40 thread logici, inclusi quelli in cui più rank condividono un core fisico.
SMT = ('1x1:40', '1x2:20', '2x1:20', '1x4:10', '2x2:10', '4x1:10',
       '1x8:5', '2x4:5', '4x2:5', '8x1:5', '2x10:2', '10x2:2',
       '4x10:1', '10x4:1')


def ints(s):
    items = [int(x) for x in s.split(',')]
    if len(set(items)) != len(items) or min(items, default=0) <= 0:
        raise argparse.ArgumentTypeError('Interi positivi distinti, separati da virgole')
    return items


def parse_ratios(s):
    values = []
    for x in s.split(','):
        if not re.fullmatch(r'[1-9][0-9]*:[1-9][0-9]*', x):
            raise argparse.ArgumentTypeError('Rapporti nel formato 1:1,3:1,1:2')
        a, b = map(int, x.split(':'))
        values.append((a, b))
    if (1, 1) not in values or len({a/b for a, b in values}) < 3:
        raise argparse.ArgumentTypeError('Sono richieste tre forme distinte, incluso 1:1')
    return values


def parse_config(mode, spec):
    match = re.fullmatch(r'([1-9][0-9]*)x([1-9][0-9]*):([1-9][0-9]*)', spec)
    if not match:
        raise ValueError(spec)
    p, q, threads = map(int, match.groups())
    resources = p*q*threads
    if mode == 'physical' and resources not in (1, 10, 20):
        raise ValueError('Risorse fisiche non previste: ' + spec)
    if mode == 'smt' and resources != 40:
        raise ValueError('La configurazione SMT deve usare esattamente 40 CPU logiche: ' + spec)
    return {'mode': mode, 'name': f'{mode}-{spec}', 'P': p, 'Q': q,
            'threads': threads, 'ranks_count': p*q, 'logical_cpus': resources}


def filter_configs(configs, names):
    """Seleziona un sottoinsieme esplicito, mantenendo l'ordine dichiarato."""
    if names is None:
        return configs
    requested = [x.strip() for x in names.split(',')]
    if not requested or any(not x for x in requested) or len(requested) != len(set(requested)):
        raise ValueError('Elenco --configs vuoto, con elementi vuoti o duplicati')
    available = {item['name']: item for item in configs}
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise ValueError(f'Configurazioni sconosciute {unknown}. Disponibili: {list(available)}')
    return [available[name] for name in requested]


def cpu_topology():
    result = subprocess.run(['lscpu', '-p=CPU,CORE,SOCKET,ONLINE'], text=True,
                            capture_output=True, check=True, timeout=20)
    allowed = os.sched_getaffinity(0)
    sockets = {}
    for line in result.stdout.splitlines():
        if not line or line.startswith('#'):
            continue
        fields = [x.strip() for x in line.split(',')]
        if len(fields) < 4 or fields[3].lower() not in ('yes', 'y', 'si', '1'):
            continue
        cpu, core, socket = map(int, fields[:3])
        if cpu in allowed:
            sockets.setdefault(socket, {}).setdefault(core, []).append(cpu)
    sockets = {s: {c: sorted(v) for c, v in sorted(cores.items())}
               for s, cores in sorted(sockets.items())}
    if len(sockets) != 2 or any(len(v) != 10 for v in sockets.values()):
        raise RuntimeError(f'Topologia non compatibile con 2×10 core fisici: {sockets}')
    if any(len(ids) != 2 for cores in sockets.values() for ids in cores.values()):
        raise RuntimeError('Non sono accessibili entrambe le CPU logiche di ogni core: ' + str(sockets))
    return sockets


def placement_for(config, sockets):
    mode, ranks, threads = config['mode'], config['ranks_count'], config['threads']
    per_socket = [list(cores.values()) for cores in sockets.values()]
    if mode == 'physical':
        # Core distinti, preferendo prima un socket intero.
        logical = [ids[0] for sock in per_socket for ids in sock]
        groups = [logical[i*threads:(i+1)*threads] for i in range(ranks)]
    elif ranks == 8 and threads == 5:
        # Due rank su ciascun gruppo di 5 core fisici (SMT sibling separati).
        groups = []
        for sock in per_socket:
            groups.extend([[ids[0] for ids in sock[:5]], [ids[1] for ids in sock[:5]],
                           [ids[0] for ids in sock[5:]], [ids[1] for ids in sock[5:]]])
    else:
        # Coppie SMT contigue su ciascun core: evita mapping casuale fra socket.
        logical = [cpu for sock in per_socket for pair in sock for cpu in pair]
        groups = [logical[i*threads:(i+1)*threads] for i in range(ranks)]
    if len(groups) != ranks or any(len(g) != threads for g in groups):
        raise RuntimeError(f'Mapping incompleto: {config}')
    flat = [x for g in groups for x in g]
    if len(set(flat)) != len(flat):
        raise RuntimeError(f'CPU logica assegnata a più rank: {config}')
    return {'mode': mode, 'name': config['name'], 'P': config['P'],
            'Q': config['Q'], 'threads': threads, 'ranks': groups,
            'cpu_flat': flat}


def init_db(db):
    with db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE IF NOT EXISTS completed (run_id TEXT PRIMARY KEY, '
                   'phase TEXT NOT NULL, case_json TEXT NOT NULL, summary_json TEXT, '
                   'finished_utc TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS samples (run_id TEXT, repetition INTEGER, '
                   'row_json TEXT NOT NULL, PRIMARY KEY (run_id, repetition))')
        db.execute('CREATE TABLE IF NOT EXISTS counters (run_id TEXT, rank INTEGER, '
                   'event TEXT, value REAL, raw TEXT, PRIMARY KEY (run_id, rank, event))')
        db.execute('CREATE TABLE IF NOT EXISTS validations (config TEXT, kernel TEXT, k INTEGER, '
                   'PRIMARY KEY (config, kernel, k))')


def normalize_perf_event(name):
    """Normalizza le etichette: perf può omettere :u nell'output CSV.

    Non cambia gli eventi richiesti: serve soltanto per associare una riga
    di output al nome canonico usato nel database.
    """
    name = name.strip().lower()
    # Alcune versioni di perf mostrano cpu/evento/ anziché evento.
    if name.startswith('cpu/'):
        name = name[4:].split('/', 1)[0]
    return re.sub(r':(?:[ukhg])+$', '', name)


def parse_perf_text(text, expected, source='<perf stat>'):
    """Legge un output perf stat -x ';' e restituisce chiavi canoniche.

    Esempio: l'evento richiesto 'L1-dcache-load-misses:u' può comparire
    nell'output come 'L1-dcache-load-misses'.
    """
    canonical = {normalize_perf_event(e): e for e in expected}
    if len(canonical) != len(expected):
        raise ValueError(f'Eventi perf ambigui dopo normalizzazione: {expected}')
    found = {}
    for row in csv.reader(io.StringIO(text), delimiter=';'):
        if len(row) < 3:
            continue
        event = canonical.get(normalize_perf_event(row[2]))
        if event is None:
            continue
        if event in found:
            raise RuntimeError(f'Evento perf duplicato {event!r} in {source}')
        raw = row[0].strip()
        if any(x in raw.lower() for x in ('not counted', 'not supported')):
            raise RuntimeError(f'Perf ha restituito {raw!r} per {event} in {source}')
        try:
            value = float(raw)
        except ValueError as exc:
            raise RuntimeError(f'Valore perf non numerico {raw!r} in {source}') from exc
        if not math.isfinite(value) or value < 0:
            raise RuntimeError(f'Valore perf non valido: {raw} ({event})')
        # Nel formato perf stat -x, colonna 5 = percentuale di tempo attivo.
        if len(row) >= 5 and row[4].strip():
            try:
                active = float(row[4].strip().rstrip('%'))
            except ValueError:
                active = None
            if active is not None and active < 95.0:
                raise RuntimeError(f'Contatore {event} attivo solo al {active:.1f}% in {source}')
        found[event] = (value, ';'.join(row))
    missing = set(expected) - set(found)
    if missing:
        raise RuntimeError(f'Eventi perf non trovati in {source}: {sorted(missing)}; testo:\n{text[:1500]}')
    return found


def read_perf(path, expected):
    """Legge un CSV perf per rank conservando i nomi canonici richiesti."""
    return parse_perf_text(path.read_text(errors='replace'), expected, str(path))


def export(db, output):
    """Esporta CSV completi da SQLite, anche dopo un'interruzione della campagna."""
    basic = ['run_id', 'phase', 'mode', 'config', 'M', 'N', 'k', 'P', 'Q',
             'threads', 'ranks_count', 'kernel', 'trial', 'event_group', 'perf_repetitions']
    rows = db.execute('SELECT run_id,phase,case_json,summary_json FROM completed ORDER BY run_id').fetchall()
    summaries = []
    for key, phase, case_json, stats in rows:
        case = json.loads(case_json)
        summary = json.loads(stats) if stats else {}
        summaries.append(dict(zip(basic, [key, phase, *(case.get(k, '') for k in basic[2:])]), **summary))
    preferred = basic + sorted({k for row in summaries for k in row} - set(basic))
    with (output/'summary_integrated.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=preferred)
        writer.writeheader()
        writer.writerows(summaries)
    with (output/'samples_integrated.csv').open('w', newline='') as f:
        samples = db.execute('SELECT s.run_id,s.repetition,s.row_json,c.case_json '
                             'FROM samples s JOIN completed c ON s.run_id=c.run_id '
                             'ORDER BY s.run_id,s.repetition')
        header = basic + ['repetition','total_max_s','bcast_max_s','compute_max_s','reduce_max_s']
        writer = csv.DictWriter(f, fieldnames=header, extrasaction='ignore')
        writer.writeheader()
        for key, rep, row, case_json in samples:
            case = json.loads(case_json)
            base = {'run_id':key,'phase':'timing','repetition':rep, **case, **json.loads(row)}
            writer.writerow(base)
    with (output/'perf_counters.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(basic+['rank','event','count','raw_perf_line'])
        for key, rank, event, count, raw, phase, case_json in db.execute(
            'SELECT p.run_id,p.rank,p.event,p.value,p.raw,c.phase,c.case_json '
            'FROM counters p JOIN completed c ON p.run_id=c.run_id ORDER BY p.run_id,p.rank,p.event'):
            case = json.loads(case_json)
            writer.writerow([key,phase,*(case.get(k, '') for k in basic[2:]),rank,event,count,raw])
    with (output/'perf_incremental.csv').open('w', newline='') as f:
        header = [k for k in basic if k not in ('run_id','phase','trial','perf_repetitions')]
        header += ['rank','event','reps_short','reps_long','count_short','count_long',
                   'count_delta','count_per_invocation','nonnegative_delta']
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        manifest = json.loads((output/'manifest.json').read_text())
        n1,n2 = manifest['plan']['perf_reps']
        for group in manifest['plan']['perf_groups']:
            short_suffix = f'__perf-{group}-N{n1}'
            long_suffix = f'__perf-{group}-N{n2}'
            sql = ('SELECT p.rank,p.event,p.value,q.value,c.case_json '
                   'FROM counters p JOIN counters q ON '
                   'q.run_id=REPLACE(p.run_id,?,?) AND q.rank=p.rank AND q.event=p.event '
                   'JOIN completed c ON c.run_id=p.run_id '
                   'WHERE p.run_id LIKE ? ORDER BY p.run_id,p.rank,p.event')
            for rank,event,short,long,case_json in db.execute(
                sql,(short_suffix,long_suffix,'%'+short_suffix)):
                case=json.loads(case_json)
                delta=long-short
                row={k:case.get(k,'') for k in header}
                row.update({'rank':rank,'event':event,'reps_short':n1,'reps_long':n2,
                            'count_short':short,'count_long':long,'count_delta':delta,
                            'count_per_invocation':delta/(n2-n1),
                            'nonnegative_delta':int(delta>=0)})
                writer.writerow(row)
    print('Esportati summary_integrated.csv, samples_integrated.csv, perf_counters.csv, perf_incremental.csv', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', help="Percorso dell'eseguibile mvm (non richiesto con --export-only)")
    parser.add_argument('--output', required=True)
    parser.add_argument('--base-sizes', type=ints, default=ints('512,1024,2048'))
    parser.add_argument('--ratios', type=parse_ratios, default=parse_ratios('1:1,3:1,1:2'))
    parser.add_argument('--ks', type=ints, default=ints('3,6,8,20,32,64,128,256'))
    parser.add_argument('--kernels', default=','.join(KERNELS))
    parser.add_argument('--modes', choices=('physical', 'smt', 'both'), default='both')
    parser.add_argument('--configs', help='Sottoinsieme esplicito: physical-2x2:5,smt-2x2:10,...')
    parser.add_argument('--phases', choices=('both', 'timing', 'perf'), default='both',
                        help='Esegui solo timing, solo perf, o entrambe le fasi')
    parser.add_argument('--reps', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--perf-reps', type=ints, default=ints('100,200'),
                        help='Due lunghezze della serie profilata, es. 100,200; i contatori incrementali sono differenziati')
    parser.add_argument('--perf-groups', default='core,l1,l2,llc')
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--max-memory-gib', type=float, default=4.0)
    parser.add_argument('--order-seed', type=int, default=2026)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--verify-only', action='store_true', help='Valida mapping, kernel ed eventi perf, senza eseguire la campagna')
    parser.add_argument('--export-only', action='store_true', help='Esporta i CSV dal database esistente')
    parser.add_argument('--limit-cases', type=int, help='Solo per il pilota; al riavvio omettere e usare --resume')
    parser.add_argument('--progress-every', type=int, default=10)
    args = parser.parse_args()
    kernels = args.kernels.split(',')
    perf_names = args.perf_groups.split(',')
    if not kernels or len(set(kernels)) != len(kernels) or not set(kernels).issubset(KERNELS):
        parser.error('Kernel non validi; ammessi: ' + ','.join(KERNELS))
    if not perf_names or len(set(perf_names)) != len(perf_names) or not set(perf_names).issubset(PERF_GROUPS):
        parser.error('Gruppi perf ammessi: ' + ','.join(PERF_GROUPS))
    if args.reps < 1 or args.trials < 1 or len(args.perf_reps) != 2 or args.perf_reps[0] >= args.perf_reps[1] or args.warmup < 0 or args.timeout < 1:
        parser.error('reps/trials/timeout positivi; perf-reps: due interi crescenti; warmup >= 0')
    if args.limit_cases is not None and args.limit_cases < 1:
        parser.error('--limit-cases deve essere positivo')
    if args.progress_every < 1:
        parser.error('--progress-every deve essere positivo')
    if not args.binary and not args.export_only:
        parser.error('--binary è richiesto per eseguire la campagna')
    binary = Path(args.binary).resolve() if args.binary else None
    if not args.export_only and not binary.is_file():
        parser.error('Binario non trovato: ' + str(binary))
    output = Path(args.output).resolve()
    if args.export_only:
        if not (output/'campaign.sqlite3').is_file():
            parser.error('Database inesistente nella cartella di output')
        with sqlite3.connect(output/'campaign.sqlite3') as db:
            export(db, output)
        return

    modes = ('physical','smt') if args.modes=='both' else (args.modes,)
    configs = [parse_config(mode, spec) for mode in modes
               for spec in (PHYSICAL if mode=='physical' else SMT)]
    if args.configs is not None:
        configs += [parse_config('physical', spec) for spec in EXTRA_PHYSICAL]
    try:
        configs = filter_configs(configs, args.configs)
    except ValueError as exc:
        parser.error(str(exc))
    topology = cpu_topology()
    placements = {c['name']:placement_for(c, topology) for c in configs}
    cases = []
    for size, (a,b), k, conf, kernel in itertools.product(
        sorted(args.base_sizes), args.ratios, args.ks, configs, kernels):
        M, N, P, Q = a*size, b*size, conf['P'], conf['Q']
        if P>M or Q>N:
            parser.error(f'Griglia {P}x{Q} incompatibile con {M}x{N}')
        extra = P*N*k if kernel.startswith('transposed_dot') else 0
        memory = 8*(M*N + P*N*k+(Q+1)*M*k+extra)
        if memory > args.max_memory_gib*2**30:
            parser.error(f'Memoria stimata eccessiva: {M}x{N}, k={k}, config={conf["name"]}')
        case = {key: conf[key] for key in ('mode','name','P','Q','threads','ranks_count')}
        case.update({'config':conf['name'],'M':M,'N':N,'k':k,'kernel':kernel})
        cases.append(case)
    random.Random(args.order_seed).shuffle(cases)
    plan = {'base_sizes':args.base_sizes,'ratios':args.ratios,'ks':args.ks,
            'kernels':kernels,'modes':modes,'reps':args.reps,'warmup':args.warmup,
            'trials':args.trials,'perf_reps':args.perf_reps,'perf_groups':perf_names,
            'order_seed':args.order_seed,'seed':args.seed,
            'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),
            'max_memory_gib':args.max_memory_gib}
    # Nessuna differenza di hash quando sono richiesti i default della versione precedente.
    if args.configs is not None:
        plan['selected_configs'] = [c['name'] for c in configs]
    if args.phases != 'both':
        plan['phases'] = args.phases
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    timing_launches = args.trials if args.phases in ('timing','both') else 0
    perf_launches = len(perf_names)*len(args.perf_reps) if args.phases in ('perf','both') else 0
    total_runs = len(cases)*(timing_launches+perf_launches)
    print(f'Piano: {len(cases)} casi × ('
          f'{timing_launches} repliche timing + {perf_launches} lanci perf) = '
          f'{total_runs} lanci MPI. Griglie: {len(configs)}.', flush=True)
    if args.dry_run:
        print('Esempio primo caso:', json.dumps(cases[0], sort_keys=True))
        print('Esempio binding:', json.dumps(placements[cases[0]['config']], sort_keys=True))
        return
    if not (shutil.which('mpiexec') and shutil.which('perf')):
        parser.error('mpiexec e perf devono essere presenti sul server')
    if output.exists() and any(output.iterdir()) and not args.resume:
        parser.error('Output non vuoto: scegliere un nome nuovo o usare --resume')
    output.mkdir(parents=True, exist_ok=True)
    manifest = output/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())['plan_sha256'] != digest:
            parser.error('Piano/binary cambiato: impossibile riprendere in sicurezza')
    else:
        manifest.write_text(json.dumps({'created_utc':datetime.now(timezone.utc).isoformat(),
            'plan_sha256':digest,'plan':plan,'topology':topology,
            'configs':configs,'perf_events':PERF_GROUPS,
            'scope':'perf stat per rank: intero processo, inclusi preprocessing/MPI/warmup',
            'measurement':'tempi MPI da esecuzioni indipendenti senza perf'},indent=2)+'\n')
    (output/'placements').mkdir(exist_ok=True)
    for name, place in placements.items():
        (output/'placements'/f'{name}.json').write_text(json.dumps(place,indent=2)+'\n')
    (output/'errors').mkdir(exist_ok=True)
    db = sqlite3.connect(output/'campaign.sqlite3')
    init_db(db)
    helper = str(Path(__file__).with_name('mpi_pin_rank.py').resolve())

    # Solo per le campagne hardware: evitare il preflight perf nel timing puro.
    for group in (perf_names if args.phases in ('perf', 'both') else []):
        command = ['perf','stat','--no-big-num','-x',';', '-e', ','.join(PERF_GROUPS[group]),
                   '--',sys.executable,'-c', 'sum(i*i for i in range(200000))']
        result = subprocess.run(command, capture_output=True, text=True, timeout=30,
                                env={**os.environ,'LC_ALL':'C'})
        if result.returncode:
            raise RuntimeError(f'Preflight perf {group} fallita:\n{result.stdout}\n{result.stderr}')
        lines = result.stdout+result.stderr
        if any(x in lines.lower() for x in ('not supported','not counted','no permission')):
            raise RuntimeError(f'Preflight perf {group}: eventi indisponibili\n{lines}')
        # Validare anche il formato reale di perf, non soltanto il return code.
        parse_perf_text(lines, PERF_GROUPS[group], f'preflight perf {group}')

    def mvm_args(case, prefix, reps, checking):
        M,N,k,P,Q,t = (case[x] for x in ('M','N','k','P','Q','threads'))
        command = [str(binary), '--M',str(M),'--N',str(N),'--k',str(k),
                   '--P',str(P),'--Q',str(Q),'--threads',str(t),
                   '--kernel',case['kernel'],'--generator','random',
                   '--seed',str(args.seed),'--label',prefix,'--reps',str(reps),
                   '--warmup',str(1 if checking else args.warmup)]
        if checking:
            command.append('--check')
        else:
            command += ['--breakdown','--csv',str(work/'summary.csv'),
                        '--samples',str(work/'samples.csv')]
        return command

    def launch(case, label, group=None, check=False, affinity=False, profile_reps=None):
        env = os.environ.copy()
        env.update({'OMP_PLACES': 'cores' if case['mode']=='physical' else 'threads',
                    'OMP_PROC_BIND':'close', 'OMP_DYNAMIC':'FALSE',
                    'OMP_NUM_THREADS':str(case['threads']), 'LC_ALL':'C'})
        env.pop('OMP_THREAD_LIMIT', None)
        spec = str(output/'placements'/f"{case['config']}.json")
        command = ['mpiexec', '--use-hwthread-cpus', '--bind-to', 'none',
                   '-n',str(case['ranks_count']),sys.executable,helper,
                   '--placement-file',spec]
        if affinity:
            command += ['--affinity-log',str(work)]
        if group:
            (work/'perf').mkdir(exist_ok=True)
            command += ['--perf-events',','.join(PERF_GROUPS[group]),
                        '--perf-output-dir',str(work/'perf')]
        command += ['--', *mvm_args(case,label,2 if check else
                                   (profile_reps if group else args.reps),check)]
        with (work/'run.log').open('w') as log:
            log.write('COMMAND: '+shlex.join(command)+'\n')
            log.flush()
            result = subprocess.run(command, env=env, text=True, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=args.timeout)
        if result.returncode:
            raise RuntimeError(f'Lancio MPI fallito ({result.returncode}) per {label}')

    # Le validazioni sono indipendenti dal profilo prestazionale e checkpointate.
    try:
        for ci, config in enumerate(configs):
            for kernel in kernels:
                for k in (3,32,128,256):
                    if db.execute('SELECT 1 FROM validations WHERE config=? AND kernel=? AND k=?',
                                  (config['name'],kernel,k)).fetchone():
                        continue
                    check_case = {'mode':config['mode'],'config':config['name'],
                                  'P':config['P'],'Q':config['Q'],'threads':config['threads'],
                                  'ranks_count':config['ranks_count'],'kernel':kernel,
                                  'k':k,'M':2*config['P']+1,'N':3*config['Q']+1}
                    with tempfile.TemporaryDirectory(prefix='mv-preflight-',dir=output) as tmp:
                        work = Path(tmp)
                        name = f'validation-{config["name"]}-{kernel}-k{k}'
                        try:
                            launch(check_case,name,check=True,affinity=(kernel==kernels[0] and k==3))
                        except Exception:
                            shutil.copy2(work/'run.log', output/'errors'/f'{name}.log')
                            raise
                        if kernel==kernels[0] and k==3:
                            logs=[]
                            for file in sorted(work.glob('rank-*.json')):
                                logs.append(json.loads(file.read_text()))
                            if len(logs) != config['ranks_count']:
                                raise RuntimeError(f'Log binding incompleti per {config["name"]}')
                            (output/'placements'/f'{config["name"]}-observed.json').write_text(json.dumps(logs,indent=2)+'\n')
                    with db:
                        db.execute('INSERT INTO validations VALUES (?,?,?)',(config['name'],kernel,k))
            print(f'Preflight configurazione {ci+1}/{len(configs)} PASS: {config["name"]}', flush=True)
        if args.verify_only:
            print('Tutte le validazioni superate: --verify-only completato. Usare --resume per la campagna.',flush=True)
            return

        selected = cases if args.limit_cases is None else cases[:args.limit_cases]
        for ci, case in enumerate(selected, 1):
            case_tag = f"{case['config']}__{case['M']}x{case['N']}__k{case['k']}__{case['kernel']}"
            phases = []
            if args.phases in ('timing', 'both'):
                phases += [('timing',trial,None,None) for trial in range(1,args.trials+1)]
            if args.phases in ('perf', 'both'):
                phases += [('perf',0,group,pr) for group in perf_names for pr in args.perf_reps]
            for phase,trial,group,pr in phases:
                run_id = case_tag + (f'__trial{trial}' if phase=='timing' else f'__perf-{group}-N{pr}')
                if db.execute('SELECT 1 FROM completed WHERE run_id=?',(run_id,)).fetchone():
                    continue
                with tempfile.TemporaryDirectory(prefix='mv-run-',dir=output) as tmp:
                    work = Path(tmp)
                    label = run_id.replace(' ','_')
                    try:
                        launch(case,label,group=group,profile_reps=pr)
                        summary={}
                        samples=[]
                        if (work/'summary.csv').is_file():
                            with (work/'summary.csv').open(newline='') as f:
                                summary_rows=list(csv.DictReader(f))
                            if len(summary_rows) != 1:
                                raise RuntimeError(f'Attesa una riga di summary, ottenute {len(summary_rows)}')
                            summary=summary_rows[0]
                            with (work/'samples.csv').open(newline='') as f:
                                samples=list(csv.DictReader(f))
                            if len(samples) != (pr if group else args.reps):
                                raise RuntimeError('Numero di campioni non corrispondente a --reps')
                        else:
                            raise RuntimeError('Il processo MPI non ha prodotto summary.csv')
                        counters=[]
                        if group:
                            for rank in range(case['ranks_count']):
                                file = work/'perf'/f'rank-{rank:03d}.csv'
                                if not file.is_file():
                                    raise RuntimeError(f'Perf mancante per rank {rank}')
                                readings=read_perf(file, PERF_GROUPS[group])
                                counters.extend((run_id,rank,event,value,raw)
                                                for event,(value,raw) in readings.items())
                    except Exception:
                        shutil.copy2(work/'run.log',output/'errors'/f'{label}.log')
                        for file in (work/'perf').glob('*.csv') if (work/'perf').exists() else []:
                            shutil.copy2(file,output/'errors'/f'{label}-{file.name}')
                        raise
                    entry = {**case, 'mode':case['mode'],'trial':trial,
                             'event_group':group or '', 'perf_repetitions':pr or ''}
                    with db:
                        db.execute('INSERT INTO completed VALUES (?,?,?,?,?)',
                                   (run_id,phase,json.dumps(entry),json.dumps(summary),
                                    datetime.now(timezone.utc).isoformat()))
                        if phase=='timing':
                            db.executemany('INSERT INTO samples VALUES (?,?,?)',
                                           [(run_id,int(r['repetition']),json.dumps(r)) for r in samples])
                        if counters:
                            db.executemany('INSERT INTO counters VALUES (?,?,?,?,?)',counters)
            if ci%args.progress_every==0 or ci==len(selected):
                done=db.execute('SELECT COUNT(*) FROM completed').fetchone()[0]
                print(f'[{ci}/{len(selected)} casi] completati {done}/{total_runs} lanci MPI',flush=True)
        if args.limit_cases is None:
            print('Campagna completa.',flush=True)
        else:
            print('Pilota terminato: usare --resume senza --limit-cases per completare il piano.',flush=True)
    finally:
        export(db,output)
        db.close()


if __name__ == '__main__':
    main()
