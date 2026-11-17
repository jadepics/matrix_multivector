#!/usr/bin/env python3
"""Campagna FP16/FP32 Tensor Core Turing con report GFLOPS/precisione.

Da eseguire DOPO i preflight e l'autotuning. Nessuna dipendenza Python esterna.
Una GPU: P=Q=1 per misure pulite; il percorso MPI multi-rank si prova separatamente.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import re
from pathlib import Path
import statistics
import subprocess
import sys

FULL_SHAPES = ((256,256),(512,512),(1024,1024),(2048,2048),
               (4096,4096),(8192,8192),(1024,4096),(4096,1024),
               (2048,8192),(8192,2048))
QUICK_SHAPES = ((17,37),(256,256),(1024,1024))
FULL_K = (3,6,8,13,20,32,37)
QUICK_K = (3,8,37)


def parse_extra_shapes(text):
    """Converte 6144x2048,2048x4096 in coppie positive distinte."""
    if not text:
        return ()
    shapes=[]
    try:
        for token in text.split(','):
            pair=token.strip().lower().split('x')
            if len(pair)!=2:
                raise ValueError
            m,n=map(int,pair)
            if m<=0 or n<=0 or (m,n) in shapes:
                raise ValueError
            shapes.append((m,n))
    except ValueError as exc:
        raise ValueError('--extra-shapes: usa MxN,MxN con dimensioni positive e distinte') from exc
    return tuple(shapes)


def parse_extra_ks(text):
    """Legge una lista di nuovi k, senza duplicati."""
    if not text:
        return ()
    try:
        ks=tuple(int(v.strip()) for v in text.split(','))
    except ValueError as exc:
        raise ValueError('--extra-k-values: usa 64,128,256') from exc
    if any(k<=0 for k in ks) or len(set(ks))!=len(ks):
        raise ValueError('--extra-k-values: servono interi positivi distinti')
    return ks

FIELDS = ("total_max_s","bcast_max_s","compute_max_s","reduce_max_s",
          "cuda_h2d_max_s","cuda_pad_x_max_s","cuda_kernel_max_s","cuda_d2h_max_s")


def atomic_json(path,obj):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    temp.replace(path)


def write_csv(path,rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)


def do_run(cmd,log,timeout,allow_fail=False):
    try:
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)
        log.write_text('COMMAND: '+' '.join(cmd)+'\nRETURN: '+str(p.returncode)+
                       '\nSTDOUT:\n'+p.stdout+'\nSTDERR:\n'+p.stderr,encoding='utf8')
        if p.returncode and not allow_fail:
            raise RuntimeError(f"mvm fallito: {log}")
        return p
    except subprocess.TimeoutExpired as exc:
        log.write_text('TIMEOUT: '+' '.join(cmd),encoding='utf8')
        raise RuntimeError(f"Timeout: {log}") from exc


def args_for(binary,m,n,k,tm,tk,device,seed,warmup,reps):
    return [str(binary),'--M',str(m),'--N',str(n),'--k',str(k),
            '--P','1','--Q','1','--threads','1',
            '--kernel','cuda_tensor_core','--cuda-device',str(device),
            '--cuda-tile-m',str(tm),'--cuda-tile-k',str(tk),
            '--generator','random','--seed',str(seed),
            '--warmup',str(warmup),'--reps',str(reps),'--breakdown']


def read_csv(path):
    with path.open(newline='',encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def read_samples(path,kernel,reps,label):
    rows=read_csv(path)
    if len(rows)!=reps or any(x.get('kernel')!=kernel or x.get('label')!=label for x in rows):
        raise RuntimeError(f"Campioni incompleti/incoerenti: {path}")
    if sorted(int(x['repetition']) for x in rows)!=list(range(1,reps+1)):
        raise RuntimeError(f"Ripetizioni errate: {path}")
    for r in rows:
        for fld in FIELDS:
            v=float(r[fld])
            if not math.isfinite(v) or v<0 or (fld=='cuda_kernel_max_s' and v<=0):
                raise RuntimeError(f"Campione {fld} non valido: {path}")
    return rows


def stats(rows, m,n,k,tm,tk):
    metrics={fld:statistics.median(float(r[fld]) for r in rows) for fld in FIELDS}
    total=metrics['total_max_s']
    mma=metrics['cuda_kernel_max_s']
    gpu_operational=statistics.median(float(r['cuda_pad_x_max_s'])+
                                     float(r['cuda_kernel_max_s']) for r in rows)
    flops=2*m*n*k
    pm=((m+tm-1)//tm)*tm
    pn=((n+15)//16)*16
    pk=((k+tk-1)//tk)*tk
    return {**metrics,
            'gpu_compute_median_s':gpu_operational,
            'gflops_useful_mma':flops/mma/1e9,
            'gflops_useful_gpu_compute':flops/gpu_operational/1e9,
            'gflops_useful_total':flops/total/1e9,
            'wmma_padded_ops':2*pm*pn*pk,
            'logical_ops':flops,
            'padding_ops_ratio':pm*pn*pk/(m*n*k),
            'x_pack_fraction_of_gpu_compute':metrics['cuda_pad_x_max_s']/gpu_operational}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--preset',choices=('quick','full'),default='quick')
    parser.add_argument('--extra-shapes',default='',help='forme aggiuntive al preset, es. 6144x2048,2048x4096')
    parser.add_argument('--extra-k-values',default='',help='k aggiuntivi al preset, es. 64,128,256')
    parser.add_argument('--trials',type=int,default=None)
    parser.add_argument('--reps',type=int,default=20)
    parser.add_argument('--warmup',type=int,default=3)
    parser.add_argument('--tile-m',type=int,default=32)
    parser.add_argument('--tile-k',type=int,default=8)
    parser.add_argument('--device',type=int,default=0)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--check-max-flops',type=float,default=1e8)
    parser.add_argument('--timeout',type=int,default=240)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv)
    if args.trials is None:args.trials=2 if args.preset=='quick' else 5
    if (args.tile_m,args.tile_k) not in ((32,8),(16,16),(8,32)):
        parser.error('Forme WMMA consentite: 32x8, 16x16, 8x32')
    if min(args.trials,args.reps,args.timeout)<=0 or min(args.warmup,args.device,args.seed)<0:
        parser.error('Parametri negativi/non validi')
    binary=args.binary.resolve(strict=True)
    output=args.output.resolve()
    if args.resume and not output.is_dir():parser.error('--resume richiede una directory esistente')
    output.mkdir(parents=True,exist_ok=True)
    (output/'runs').mkdir(exist_ok=True)
    try:
        more_shapes=parse_extra_shapes(args.extra_shapes)
        more_ks=parse_extra_ks(args.extra_k_values)
    except ValueError as exc:
        parser.error(str(exc))
    shapes=tuple(dict.fromkeys((QUICK_SHAPES if args.preset=='quick' else FULL_SHAPES)+more_shapes))
    ks=tuple(dict.fromkeys((QUICK_K if args.preset=='quick' else FULL_K)+more_ks))
    configuration={'format':1,'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),
                   'binary':str(binary),'shapes':[list(pair) for pair in shapes],'ks':list(ks),'trials':args.trials,
                   'reps':args.reps,'warmup':args.warmup,'tile_m':args.tile_m,
                   'tile_k':args.tile_k,'device':args.device,'seed':args.seed,
                   'check_max_flops':args.check_max_flops,'timeout':args.timeout}
    config_file=output/'campaign.json'
    if args.resume:
        if json.loads(config_file.read_text(encoding='utf8'))!=configuration:
            parser.error('Resume non permesso: protocollo/binario modificato')
    elif config_file.exists():
        parser.error('Directory di output gia\' usata. Scegli un nuovo --output o --resume')
    else:atomic_json(config_file,configuration)
    results_file=output/'runs.json'
    validation_file=output/'validations.json'
    runs=json.loads(results_file.read_text(encoding='utf8')) if args.resume and results_file.exists() else {}
    validations=json.loads(validation_file.read_text(encoding='utf8')) if args.resume and validation_file.exists() else {}
    metrics_path=output/'validation_metrics.json'
    error_metrics=json.loads(metrics_path.read_text(encoding='utf8')) if args.resume and metrics_path.exists() else {}
    # Preflight obbligatorio su code di padding per la geometria selezionata.
    if '_preflight' not in validations:
        for m,n,k in ((1,1,1),(7,13,3),(33,17,13),(37,65,37),(7,13,128),(37,65,256)):
            tag=f'preflight_M{m}_N{n}_k{k}'
            cmd=args_for(binary,m,n,k,args.tile_m,args.tile_k,args.device,args.seed,1,2)+['--check']
            res=do_run(cmd,output/'runs'/f'{tag}.log',args.timeout)
            if 'Validazione seriale: PASS' not in res.stderr:
                raise RuntimeError('Preflight senza validazione PASS: '+tag)
        validations['_preflight']='pass'
        atomic_json(validation_file,validations)
        print('Preflight WMMA: 6 casi PASS',flush=True)
    for m,n in shapes:
        for k in ks:
            case=f'M{m}_N{n}_k{k}'
            if case not in validations:
                if 2*m*n*k<=args.check_max_flops:
                    cmd=args_for(binary,m,n,k,args.tile_m,args.tile_k,args.device,args.seed,1,1)+[
                        '--check','--check-max-flops',str(args.check_max_flops)]
                    res=do_run(cmd,output/'runs'/f'{case}_validation.log',args.timeout,allow_fail=True)
                    validation='serial_pass' if res.returncode==0 and \
                                    'Validazione seriale: PASS' in res.stderr else 'serial_fail'
                    pattern=r'Validazione seriale: (PASS|FAIL), errore relativo=([^,]+), massimo assoluto=([^,]+), massimo normalizzato=([^\s]+)'
                    match=re.search(pattern,res.stderr)
                    error_metrics[case]=({
                         'relative_error':float(match[2]),
                         'max_abs_error':float(match[3]),
                         'max_normalized_error':float(match[4]),
                         'status':validation} if match else {'status':validation})
                    atomic_json(metrics_path,error_metrics)
                else:validation='preflight_only'
                validations[case]=validation
                atomic_json(validation_file,validations)
            # Un output grezzo separato per ogni prova impedisce sovrascritture.
            for t in range(1,args.trials+1):
                tag=f'{case}_trial{t}'
                if tag in runs:continue
                sample=output/'runs'/f'{tag}_samples.csv'
                summary=output/'runs'/f'{tag}_summary.csv'
                for path in (sample,summary):
                    if path.exists():path.unlink()
                cmd=args_for(binary,m,n,k,args.tile_m,args.tile_k,args.device,args.seed,
                             args.warmup,args.reps)+['--label',tag,'--samples',str(sample),
                                                    '--csv',str(summary)]
                do_run(cmd,output/'runs'/f'{tag}.log',args.timeout)
                samples=read_samples(sample,'cuda_tensor_core',args.reps,tag)
                summar=read_csv(summary)
                if len(summar)!=1 or summar[0]['validation']!='not_checked':
                    raise RuntimeError('Summary non valida: '+str(summary))
                values=stats(samples,m,n,k,args.tile_m,args.tile_k)
                runs[tag]={'M':m,'N':n,'k':k,'trial':t,'tag':tag,'checksum':summar[0]['checksum'],
                           'validation':validations[case],**values,
                           'samples_csv':str(sample)}
                atomic_json(results_file,runs)
                print(f"{len(runs)}/{len(shapes)*len(ks)*args.trials} {tag}: "
                      f"{values['gflops_useful_gpu_compute']:.2f} GFLOPS GPU compute",flush=True)
    aggregates=[]
    for m,n in shapes:
        for k in ks:
            rows=[runs[f'M{m}_N{n}_k{k}_trial{t}'] for t in range(1,args.trials+1)]
            aggregated={'M':m,'N':n,'k':k,'shape':f'{m}x{n}',
                        'validation':validations[f'M{m}_N{n}_k{k}'],
                        'tile_m':args.tile_m,'tile_k':args.tile_k,'trials':args.trials}
            for key in FIELDS+('gpu_compute_median_s','gflops_useful_mma',
                               'gflops_useful_gpu_compute','gflops_useful_total',
                               'padding_ops_ratio','x_pack_fraction_of_gpu_compute'):
                aggregated[key]=statistics.median(float(r[key]) for r in rows)
            if f'M{m}_N{n}_k{k}' in error_metrics:
                for name in ('relative_error','max_abs_error','max_normalized_error'):
                    aggregated[name]=error_metrics[f'M{m}_N{n}_k{k}'].get(name,float('nan'))
            else:
                aggregated.update(relative_error=float('nan'),max_abs_error=float('nan'),
                                  max_normalized_error=float('nan'))
            aggregates.append(aggregated)
    write_csv(output/'aggregated.csv',aggregates)
    write_csv(output/'trials.csv',list(runs.values()))
    failed=[x for x in aggregates if x['validation']=='serial_fail']
    summary={'cases':len(aggregates),'runs':len(runs),
             'samples':len(runs)*args.reps,'serial_pass':sum(x['validation']=='serial_pass' for x in aggregates),
             'serial_fail':len(failed),'preflight_only':sum(x['validation']=='preflight_only' for x in aggregates),
             'max_gflops_gpu_compute':max(x['gflops_useful_gpu_compute'] for x in aggregates),
             'timestamp_utc':datetime.now(timezone.utc).isoformat()}
    atomic_json(output/'summary.json',summary)
    report=['# Campagna Tensor Core FP16/FP32', '',
            f"- WMMA: {args.tile_m}×{args.tile_k}×16 (Turing SM 75)",
            '- Input FP16 nativi, output FP32 e MPI_FLOAT; riferimento FP64 sugli stessi half',
            '- A: H2D/padding solo in preprocessing; ogni iterazione: H2D X, pack X, WMMA, D2H Y',
            '- GFLOPS utili: 2MNk / tempo (non contiamo le operazioni sul padding)',
            '- Tempo GPU compute = padding/layout X + WMMA, senza H2D/D2H',
            f"- Casi {summary['cases']}, trials {summary['runs']}, campioni {summary['samples']}",
            f"- Validazioni PASS {summary['serial_pass']}, FAIL {summary['serial_fail']}, preflight_only {summary['preflight_only']}",
            f"- Picco GFLOPS utili GPU compute {summary['max_gflops_gpu_compute']:.3f}",'',
            '| M×N | k | GPU compute ms | WMMA ms | GFLOPS utili GPU | Err. relativo | Err. max norm. | Validazione |',
            '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in aggregates:
        report.append(f"| {r['shape']} | {r['k']} | {1e3*r['gpu_compute_median_s']:.5f} | "
                      f"{1e3*r['cuda_kernel_max_s']:.5f} | "
                      f"{r['gflops_useful_gpu_compute']:.2f} | "
                      f"{r['relative_error']:.3e} | {r['max_normalized_error']:.3e} | "
                      f"{r['validation']} |")
    (output/'report.md').write_text('\n'.join(report)+'\n',encoding='utf8')
    print('CAMPAGNA COMPLETATA:',output,flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    return 0 if not failed else 2

if __name__=='__main__':
    try:sys.exit(main())
    except (RuntimeError,ValueError,OSError) as exc:
        print('ERRORE:',exc,file=sys.stderr);sys.exit(1)
