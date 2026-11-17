#!/usr/bin/env python3
"""Tuning WMMA Turing: una geometria globale su tutte le forme e i k.

Confronta 32x8x16,16x16x16,8x32x16 con il tempo operativo GPU
(pack X + MMA). Accetta una o piu' matrici con --shapes MxN,MxN.
"""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path
import subprocess
import sys

SHAPES = ((32, 8), (16, 16), (8, 32))
KS = (3, 6, 8, 13, 20, 32, 37)


def parse_shapes(text):
    """Legge dimensioni MxN da CLI senza cambiare le geometrie WMMA."""
    pairs = []
    try:
        for token in text.split(","):
            parts = token.strip().lower().split("x")
            if len(parts) != 2:
                raise ValueError
            m, n = map(int, parts)
            if m <= 0 or n <= 0 or (m, n) in pairs:
                raise ValueError
            pairs.append((m, n))
    except ValueError as exc:
        raise ValueError("--shapes: usa MxN,MxN con dimensioni positive e distinte") from exc
    if not pairs:
        raise ValueError("--shapes non puo' essere vuoto")
    return tuple(pairs)



def shape_label(shape):
    return f"WMMA{shape[0]}x{shape[1]}x16"


def command(binary, m, n, k, shape, device, seed, warmup, reps, label=None, samples=None, check=False):
    result = [str(binary), "--M", str(m), "--N", str(n), "--k", str(k),
              "--P", "1", "--Q", "1", "--threads", "1",
              "--kernel", "cuda_tensor_core", "--cuda-device", str(device),
              "--cuda-tile-m", str(shape[0]), "--cuda-tile-k", str(shape[1]),
              "--generator", "random", "--seed", str(seed),
              "--warmup", str(warmup), "--reps", str(reps), "--breakdown"]
    if label: result += ["--label", label]
    if samples: result += ["--samples", str(samples)]
    if check: result += ["--check"]
    return result


def run(cmd, timeout):
    result = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"Errore eseguendo {' '.join(cmd)}:\n{result.stdout}\n{result.stderr}")
    return result


def read_samples(path, reps, label):
    with path.open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != reps or any(r["kernel"] != "cuda_tensor_core" or r["label"] != label for r in rows):
        raise ValueError(f"Campioni mancanti/incompatibili: {path}")
    vals = []
    for row in rows:
        pad = float(row["cuda_pad_x_max_s"])
        mma = float(row["cuda_kernel_max_s"])
        if not all(math.isfinite(v) and v >= 0 for v in (pad, mma)) or mma <= 0:
            raise ValueError(f"Tempi non validi: {path}")
        vals.append((pad, mma, pad + mma))
    return vals


def score(medians, shapes, cases):
    """Media geometrica degli slowdown su tutte le coppie (M,N,k)."""
    best = {case: min(medians[(s, *case)] for s in shapes) for case in cases}
    scores = {s: math.exp(statistics.mean(
                  math.log(medians[(s, *case)]/best[case]) for case in cases))
              for s in shapes}
    return min(shapes, key=lambda s: (scores[s], shapes.index(s))), scores


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/cuda_tensor_core_tuning"))
    parser.add_argument("--M", type=int, default=4096)
    parser.add_argument("--N", type=int, default=4096)
    parser.add_argument("--shapes", default=None, help="es. 4096x4096,6144x2048,2048x4096; sovrascrive --M/--N")
    parser.add_argument("--k-values", default=",".join(map(str,KS)))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=240)
    args=parser.parse_args(argv)
    try:
        ks = tuple(int(x.strip()) for x in args.k_values.split(','))
        shapes = parse_shapes(args.shapes) if args.shapes is not None else ((args.M, args.N),)
    except ValueError as exc:
        parser.error(str(exc))
    if not ks or any(x<=0 for x in (*ks,args.M,args.N,args.reps,args.trials,args.timeout)) or \
       args.warmup<0 or args.device<0 or len(ks)!=len(set(ks)):
        parser.error("Dimensioni/ripetizioni/k devono essere validi e positivi")
    binary=args.binary.resolve(strict=True)
    output=args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)

    for shape in SHAPES:
        for m,n,k in ((1,1,1),(7,13,3),(37,65,37),(3,71,65),(7,13,128),(3,71,256)):
            result=run(command(binary,m,n,k,shape,args.device,args.seed,1,2,check=True),args.timeout)
            if "Validazione seriale: PASS" not in result.stderr:
                raise RuntimeError("Validazione non confermata")
    print("Preflight: 3 geometrie x 6 casi PASS",flush=True)

    runs=[]
    for trial in range(1,args.trials+1):
        for si,(m,n) in enumerate(shapes):
            for ki,k in enumerate(ks):
                shift=(trial+ki+si)%len(SHAPES)
                for shape in SHAPES[shift:]+SHAPES[:shift]:
                    label=f"M{m}_N{n}_k{k}_{shape_label(shape)}_trial{trial}"
                    sample_path=output/f"{label}_samples.csv"
                    if sample_path.exists(): sample_path.unlink()
                    cmd=command(binary,m,n,k,shape,args.device,args.seed,
                                args.warmup,args.reps,label,sample_path)
                    run(cmd,args.timeout)
                    data=read_samples(sample_path,args.reps,label)
                    record={"trial":trial,"M":m,"N":n,"k":k,"shape":shape_label(shape),
                            "tile_m":shape[0],"tile_k":shape[1],
                            "median_pad_x_s":statistics.median(x[0] for x in data),
                            "median_mma_s":statistics.median(x[1] for x in data),
                            "median_gpu_compute_s":statistics.median(x[2] for x in data),
                            "samples_csv":str(sample_path),"command":cmd}
                    runs.append(record)
                    print(f"trial={trial}/{args.trials} M={m} N={n} k={k:<3} "
                          f"{shape_label(shape)} GPU compute="
                          f"{record['median_gpu_compute_s']*1000:.3f} ms",flush=True)
    cases=tuple((m,n,k) for m,n in shapes for k in ks)
    medians={(shape,m,n,k):statistics.median(x['median_gpu_compute_s'] for x in runs
                   if x['shape']==shape_label(shape) and x['M']==m and x['N']==n and x['k']==k)
             for shape in SHAPES for m,n,k in cases}
    winner,scores=score(medians,SHAPES,cases)
    output_report={"kernel":"cuda_tensor_core","input":"FP16","accumulator":"FP32",
                   "output":"FP32","metric":"pack_X + WMMA kernel (CUDA Events)",
                   "shapes":[list(s) for s in shapes],"k_values":ks,"trials":args.trials,
                   "reps":args.reps,"warmup":args.warmup,"device":args.device,
                   "seed":args.seed,"preflight":"PASS","winner":shape_label(winner),
                   "scores":{shape_label(s):scores[s] for s in SHAPES},"runs":runs}
    if len(shapes)==1:
        output_report["M"],output_report["N"]=shapes[0]
    (output/"tensor_core_tuning_summary.json").write_text(
         json.dumps(output_report,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    with (output/"tensor_core_tuning_summary.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.writer(f)
        writer.writerow(["shape","M","N","k","median_gpu_compute_s","score"])
        for shape in SHAPES:
            for m,n,k in cases:
                writer.writerow([shape_label(shape),m,n,k,medians[shape,m,n,k],scores[shape]])
    print(f"SCELTA GLOBALE: {shape_label(winner)}; score={scores[winner]:.6f}")
    print(f"CLion: --kernel cuda_tensor_core --cuda-tile-m {winner[0]} --cuda-tile-k {winner[1]}")
    print("Risultati:",output,flush=True)
    return 0

if __name__=="__main__":
    try: sys.exit(main())
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"Tuning Tensor Core non riuscito: {exc}",file=sys.stderr)
        sys.exit(1)
