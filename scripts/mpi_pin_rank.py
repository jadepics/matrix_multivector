#!/usr/bin/env python3
"""Assegna a un rank MPI le CPU previste e avvia mvm (eventualmente tramite perf)."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--placement-file', required=True)
    parser.add_argument('--affinity-log')
    parser.add_argument('--perf-events')
    parser.add_argument('--perf-output-dir')
    parser.add_argument('--perf-mem-output-dir', help='Profilazione statistica degli accessi a memoria tramite perf mem')
    parser.add_argument('--perf-mem-ldlat', type=int, default=30)
    parser.add_argument('binary_and_args', nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    args = opts.binary_and_args
    if args and args[0] == '--':
        args = args[1:]
    if not args:
        parser.error('Manca il programma da avviare')
    rank_text = next((os.environ[x] for x in (
        'OMPI_COMM_WORLD_RANK', 'PMI_RANK', 'PMIX_RANK') if x in os.environ), None)
    if rank_text is None:
        parser.error('Variabile di rank MPI assente; usare mpiexec')
    rank = int(rank_text)
    placement = json.loads(Path(opts.placement_file).read_text())
    cpus = placement['ranks'][rank]
    os.sched_setaffinity(0, set(cpus))
    observed = sorted(os.sched_getaffinity(0))
    if observed != sorted(cpus):
        raise RuntimeError(f'Rank {rank}: affinità inattesa: richiesta {cpus}, ottenuta {observed}')
    if opts.affinity_log:
        path = Path(opts.affinity_log) / f'rank-{rank:03d}.json'
        path.write_text(json.dumps({'world_rank': rank, 'requested_cpus': cpus,
                                   'effective_cpus': observed, 'mode': placement['mode'],
                                   'config': placement['name'], 'pid': os.getpid()}) + '\n')
    if opts.perf_mem_output_dir and opts.perf_events:
        parser.error('Non combinare perf stat e perf mem nello stesso processo')
    if opts.perf_mem_output_dir:
        if opts.perf_mem_ldlat < 1:
            parser.error('La latenza di campionamento deve essere positiva')
        perf = shutil.which('perf')
        if not perf:
            raise RuntimeError('perf non presente nel PATH')
        path = Path(opts.perf_mem_output_dir) / f'rank-{rank:03d}.data'
        args = [perf, 'mem', 'record', '-t', 'load', '--ldlat',
                str(opts.perf_mem_ldlat), '-o', str(path), '--', *args]
    if opts.perf_events:
        perf = shutil.which('perf')
        if not perf:
            raise RuntimeError('perf non presente nel PATH')
        if not opts.perf_output_dir:
            parser.error('--perf-events richiede --perf-output-dir')
        path = Path(opts.perf_output_dir) / f'rank-{rank:03d}.csv'
        args = [perf, 'stat', '--no-big-num', '-x', ';', '-o', str(path),
                '-e', opts.perf_events, '--', *args]
    os.execvpe(args[0], args, os.environ.copy())


if __name__ == '__main__':
    main()
