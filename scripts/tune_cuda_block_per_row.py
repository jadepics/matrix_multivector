#!/usr/bin/env python3
"""Tuning riproducibile dei warp per blocco del kernel CUDA Block per row.

Si seleziona UNA configurazione globale per qualsiasi k, non percorsi dedicati.
Ogni candidato esegue esattamente lo stesso kernel; varia --cuda-threads.
La metrica e' la mediana dei tempi CUDA Events del solo kernel, non MPI wall.
"""

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path


# Quadro RTX 5000: 32 lane/warp; 4,8,16 warp = 128,256,512 thread.
# 8 warp / 256 thread e' il punto iniziale gia' verificato con CUDA baseline.
DEFAULT_WARPS = (4, 8, 16)
DEFAULT_K = (3, 13, 32)  # include k=13, NON presente fra i casi minimi richiesti


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Il valore deve essere positivo")
    return number


def parse_numbers(raw, kind, minimum=1):
    try:
        values = tuple(int(part.strip()) for part in raw.split(","))
    except ValueError as exc:
        raise ValueError(f"{kind}: lista di interi richiesta") from exc
    if not values or any(value < minimum for value in values) or len(values) != len(set(values)):
        raise ValueError(f"{kind}: numeri >= {minimum}, senza duplicati")
    return values


def run_command(command, timeout):
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(
            f"Comando fallito (exit {result.returncode}):\n"
            f"{' '.join(command)}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    return result


def small_correctness_checks(binary, warps, device, timeout):
    # Include M=1, k=1, un k non presente nel gruppo di valutazione e k>32.
    cases = ((1, 5, 1), (17, 37, 7), (37, 63, 37), (7, 19, 65))
    for warp in warps:
        for m, n, k in cases:
            cmd = [str(binary), "--M", str(m), "--N", str(n),
                   "--k", str(k), "--P", "1", "--Q", "1",
                   "--threads", "1", "--kernel", "cuda_block_per_row",
                   "--cuda-device", str(device), "--cuda-threads", str(32 * warp),
                   "--warmup", "1", "--reps", "2", "--check"]
            result = run_command(cmd, timeout)
            if "Validazione seriale: PASS" not in result.stderr:
                raise RuntimeError(f"Validazione seriale assente per {m}x{n} k={k}, {warp} warp")
    print("Validazione CUDA: tutti i candidati PASS, anche k=1,7,37,65", flush=True)


def read_kernel_samples(path, expected):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != expected:
        raise ValueError(f"{path}: attesi {expected} campioni, trovati {len(rows)}")
    times = [float(row["cuda_kernel_max_s"]) for row in rows]
    if any(not math.isfinite(item) or item <= 0.0 for item in times):
        raise ValueError(f"Tempi CUDA Events invalidi in {path}")
    if any(row["kernel"] != "cuda_block_per_row" for row in rows):
        raise ValueError(f"{path}: CSV di un kernel differente")
    return times


def choose_global_winner(medians):
    """Punteggio: media geometrica degli slowdown rispetto al migliore per caso.

    Ogni k pesa uguale, indipendentemente dalla durata del problema. Le scelte
    in parita' esatta preferiscono 8 warp, poi il valore piu' vicino a 8.
    """
    cases = sorted({k for (_, k) in medians})
    warps = sorted({warp for (warp, _) in medians})
    if not cases or len(medians) != len(cases) * len(warps):
        raise ValueError("Matrice di misure incompleta")
    best_by_k = {k: min(medians[warp, k] for warp in warps) for k in cases}
    scores = {
        warp: math.exp(statistics.mean(
            math.log(medians[warp, k] / best_by_k[k]) for k in cases
        )) for warp in warps
    }
    winner = min(warps, key=lambda warp: (scores[warp], abs(warp - 8), warp))
    return winner, scores


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True,
                        help="Percorso al binario mvm compilato con MV_ENABLE_CUDA=ON")
    parser.add_argument("--output", type=Path, default=Path("results/cuda_block_per_row_tuning"))
    parser.add_argument("--M", type=positive_int, default=4096)
    parser.add_argument("--N", type=positive_int, default=4096)
    parser.add_argument("--k-values", default=",".join(map(str, DEFAULT_K)))
    parser.add_argument("--warps", default=",".join(map(str, DEFAULT_WARPS)))
    parser.add_argument("--trials", type=positive_int, default=2,
                        help="Numero di lanci completi indipendenti per configurazione")
    parser.add_argument("--reps", type=positive_int, default=20,
                        help="Ripetizioni CUDA Events in ciascun lancio")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timeout", type=positive_int, default=240)
    parser.add_argument("--skip-checks", action="store_true",
                        help="Disabilita i test di correttezza preliminari (sconsigliato)")
    args = parser.parse_args(argv)
    try:
        ks = parse_numbers(args.k_values, "k-values")
        warps = parse_numbers(args.warps, "warps")
        if not set(warps).issubset({2, 4, 8, 16}):
            raise ValueError("warp ammessi: 2, 4, 8, 16 (64..512 thread)")
        if args.warmup < 0 or args.device < 0 or args.seed < 0:
            raise ValueError("warmup, device e seed devono essere >= 0")
        binary = args.binary.resolve(strict=True)
        if not binary.is_file():
            raise ValueError(f"Non e' un binario: {binary}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not args.skip_checks:
        small_correctness_checks(binary, warps, args.device, args.timeout)

    runs = []
    print(f"Tuning M={args.M} N={args.N} k={ks} warp={warps}, "
          f"trials={args.trials}, reps={args.reps}", flush=True)
    # La rotazione dell'ordine attenua i vantaggi di eseguire sempre per primi.
    for trial in range(args.trials):
        for index, k in enumerate(ks):
            offset = (trial + index) % len(warps)
            order = warps[offset:] + warps[:offset]
            for warp in order:
                label = f"M{args.M}_N{args.N}_k{k}_w{warp}_trial{trial+1}"
                raw_path = output / (label + "_samples.csv")
                if raw_path.exists():
                    raw_path.unlink()  # evita append di ripetizioni precedenti
                cmd = [str(binary), "--M", str(args.M), "--N", str(args.N),
                       "--k", str(k), "--P", "1", "--Q", "1",
                       "--threads", "1", "--generator", "random", "--seed", str(args.seed),
                       "--kernel", "cuda_block_per_row", "--cuda-device", str(args.device),
                       "--cuda-threads", str(warp * 32), "--warmup", str(args.warmup),
                       "--reps", str(args.reps), "--samples", str(raw_path)]
                run_command(cmd, args.timeout)
                samples = read_kernel_samples(raw_path, args.reps)
                median = statistics.median(samples)
                runs.append({"trial": trial + 1, "k": k, "warps": warp,
                             "cuda_threads": warp * 32, "median_kernel_s": median,
                             "mean_kernel_s": statistics.mean(samples),
                             "samples_csv": str(raw_path), "command": cmd})
                print(f"  trial={trial+1}/{args.trials} k={k:<4} "
                      f"warp={warp:<2} median(kernel)={median*1e6:.2f} us", flush=True)

    medians = {(warp, k): statistics.median(
        run["median_kernel_s"] for run in runs
        if run["warps"] == warp and run["k"] == k)
        for warp in warps for k in ks}
    winner, scores = choose_global_winner(medians)
    report = {"hardware_target": "NVIDIA Quadro RTX 5000 / Turing sm_75",
              "kernel": "cuda_block_per_row", "metric": "CUDA Events kernel-only, median",
              "selection": "min geometric mean slowdown across k values",
              "M": args.M, "N": args.N, "k_values": ks, "warps_candidates": warps,
              "trials": args.trials, "reps": args.reps, "warmup": args.warmup,
              "device": args.device, "seed": args.seed,
              "correctness_checked": not args.skip_checks,
              "winner_warps": winner, "winner_cuda_threads": winner * 32,
              "scores": {str(w): scores[w] for w in warps},
              "median_kernel_seconds": {str(w): {str(k): medians[w, k] for k in ks}
                                        for w in warps}, "runs": runs}
    path = output / "warp_tuning_summary.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    csv_path = output / "warp_tuning_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("warps_per_block", "cuda_threads", "k", "median_kernel_s", "score"))
        for warp in warps:
            for k in ks:
                writer.writerow((warp, warp*32, k, format(medians[warp,k], ".17g"),
                                 format(scores[warp], ".17g")))
    print("\nRisultato tuning (punteggio 1 = migliore su tutti i casi):", flush=True)
    for warp in sorted(warps, key=lambda x: scores[x]):
        print(f"  {warp:2} warp / {warp*32:3} thread: score={scores[warp]:.5f}")
    print(f"\nSCELTA GLOBALE: {winner} warp per blocco = {winner*32} thread per blocco")
    print(f"Usa in CLion: --kernel cuda_block_per_row --cuda-threads {winner*32}")
    print(f"Report: {path}\nCSV: {csv_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, subprocess.TimeoutExpired, OSError) as exc:
        print(f"Errore durante il tuning: {exc}", file=sys.stderr)
        sys.exit(1)
