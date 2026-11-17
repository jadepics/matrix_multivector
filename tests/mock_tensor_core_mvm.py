#!/usr/bin/env python3
"""Simulatore SOLO per testare gli script Python, NON prestazioni CUDA reali."""
import csv
import sys
from pathlib import Path


def main():
    args=sys.argv[1:]
    def get(key,default=None):
        return args[args.index(key)+1] if key in args else default
    m=int(get('--M','256'));n=int(get('--N','256'));k=int(get('--k','3'))
    tm=int(get('--cuda-tile-m','32'));tk=int(get('--cuda-tile-k','8'))
    reps=int(get('--reps','20'));label=get('--label','')
    if '--check' in args:
        print('Validazione seriale: PASS, errore relativo=2.000e-7, massimo assoluto=1.000e-6, massimo normalizzato=3.000e-6',file=sys.stderr)
    factor={(32,8):1.0,(16,16):1.2,(8,32):1.5}[(tm,tk)]
    duration=max(0.0001,(m*n*k)/1e10)*factor
    base={'label':label,'M':m,'N':n,'k':k,'kernel':'cuda_tensor_core',
          'cuda_threads':32,'generator':'random','seed':get('--seed','1')}
    summary_path=get('--csv')
    if summary_path:
        with Path(summary_path).open('w',newline='') as f:
            row={**base,'validation':'not_checked','checksum':12.5,
                 'mean_s':duration+0.00003,'cuda_pad_x_max_mean_s':0.00002}
            writer=csv.DictWriter(f,fieldnames=list(row))
            writer.writeheader();writer.writerow(row)
    samples_path=get('--samples')
    if samples_path:
        with Path(samples_path).open('w',newline='') as f:
            row={**base,'repetition':1,'total_max_s':duration+0.00003,
                 'bcast_max_s':0.0,'compute_max_s':duration+0.00003,
                 'reduce_max_s':0.0,'cuda_h2d_max_s':0.000005,
                 'cuda_pad_x_max_s':0.00002,'cuda_kernel_max_s':duration,
                 'cuda_d2h_max_s':0.000005}
            writer=csv.DictWriter(f,fieldnames=list(row))
            writer.writeheader()
            for r in range(reps):
                row['repetition']=r+1
                writer.writerow(row)
    print(f'M={m} N={n} k={k} kernel=cuda_tensor_core')
    return 0

if __name__=='__main__':sys.exit(main())
