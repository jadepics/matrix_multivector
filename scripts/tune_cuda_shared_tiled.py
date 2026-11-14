#!/usr/bin/env python3
"""Autotuning del singolo algoritmo CUDA Shared tiled FP64 su Turing sm_75.

Ogni configurazione (BM, BK, BN) usa lo stesso kernel matematico: nessuna
specializzazione per k. Si seleziona UNA geometria globale, non una per caso.
Metrica: mediana CUDA Events del SOLO kernel; non tempo MPI end-to-end.
"""

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

# Tuple (BM, BK, BN): righe Y, colonne Y, profondita' di riduzione.
SUPPORTED = ((16, 4, 32), (16, 8, 32), (16, 8, 64),
             (32, 8, 64), (16, 16, 32))
DEFAULT_K = (3, 6, 8, 13, 20, 32, 37)
DEFAULT_TILE = (16, 8, 64)


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Richiesto un intero positivo")
    return n


def parse_integers(raw, label):
    try:
        data = tuple(int(s.strip()) for s in raw.split(","))
    except ValueError as exc:
        raise ValueError(f"{label}: lista di interi non valida") from exc
    if not data or any(n <= 0 for n in data) or len(set(data)) != len(data):
        raise ValueError(f"{label}: valori positivi e senza ripetizioni")
    return data


def tile_label(tile):
    bm, bk, bn = tile
    return f"BM{bm}_BK{bk}_BN{bn}"


def parse_tiles(raw):
    try:
        data = tuple(tuple(int(s) for s in item.lower().split("x"))
                     for item in raw.split(","))
    except ValueError as exc:
        raise ValueError("--tiles: richieste terne BMxBKxBN") from exc
    if not data or any(t not in SUPPORTED for t in data) or len(set(data)) != len(data):
        raise ValueError("--tiles: ammesse " + ", ".join(tile_label(t) for t in SUPPORTED)
                         + "; usare formato BMxBKxBN")
    return data


def run_command(command, timeout):
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"Comando fallito ({result.returncode}): {' '.join(command)}\n"
                           f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")
    return result


def arguments(binary, m, n, k, tile, device, seed, warmup, reps,
              label=None, sample_path=None, check=False):
    bm, bk, bn = tile
    cmd = [str(binary), "--M", str(m), "--N", str(n), "--k", str(k),
           "--P", "1", "--Q", "1", "--threads", "1", "--generator", "random",
           "--seed", str(seed), "--kernel", "cuda_shared_tiled",
           "--cuda-device", str(device),
           "--cuda-tile-m", str(bm), "--cuda-tile-n", str(bn),
           "--cuda-tile-k", str(bk),
           "--warmup", str(warmup), "--reps", str(reps)]
    if check:
        cmd.append("--check")
    if label is not None:
        cmd += ["--label", label]
    if sample_path is not None:
        cmd += ["--samples", str(sample_path)]
    return cmd


def correctness_checks(binary, tiles, device, seed, timeout):
    # M,N,k dispari, anche non multipli dei tile, k>32, M e N molto piccoli.
    cases = ((1, 1, 1), (7, 13, 3), (17, 37, 7), (37, 65, 37), (3, 71, 65))
    for tile in tiles:
        for m, n, k in cases:
            cmd = arguments(binary, m, n, k, tile, device, seed, 1, 2, check=True)
            result = run_command(cmd, timeout)
            if "Validazione seriale: PASS" not in result.stderr:
                raise RuntimeError(f"Validazione seriale non confermata: {tile}, {m}x{n}, k={k}")
    print(f"Test di correttezza: {len(tiles)} geometrie x {len(cases)} casi PASS", flush=True)


def read_kernel_samples(path, expected, label):
    with path.open(newline="", encoding="utf-8") as infile:
        rows = list(csv.DictReader(infile))
    if len(rows) != expected:
        raise ValueError(f"{path}: attesi {expected} campioni, ricevuti {len(rows)}")
    if any(r.get("kernel") != "cuda_shared_tiled" or r.get("label") != label
           for r in rows):
        raise ValueError(f"{path}: kernel o etichetta incoerente")
    try:
        samples = [float(r["cuda_kernel_max_s"]) for r in rows]
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{path}: campo cuda_kernel_max_s assente/non numerico") from exc
    if any(not math.isfinite(s) or s <= 0.0 for s in samples):
        raise ValueError(f"{path}: tempi CUDA non validi")
    return samples


def select_global(medians, tiles=SUPPORTED):
    """Minima media geometrica degli slowdown per caso (tutti i k peso uguale)."""
    ks = sorted({k for _, k in medians})
    if not ks or set(medians) != {(tile, k) for tile in tiles for k in ks}:
        raise ValueError("Tabella dei risultati incompleta")
    if any(not math.isfinite(v) or v <= 0 for v in medians.values()):
        raise ValueError("Tempi di tuning non validi")
    best = {k: min(medians[tile, k] for tile in tiles) for k in ks}
    scores = {tile: math.exp(statistics.mean(
        math.log(medians[tile, k] / best[k]) for k in ks)) for tile in tiles}
    winner = min(tiles, key=lambda tile: (scores[tile], tile != DEFAULT_TILE, tile))
    return winner, scores


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/cuda_shared_tiled_tuning"))
    parser.add_argument("--M", type=positive, default=4096)
    parser.add_argument("--N", type=positive, default=4096)
    parser.add_argument("--k-values", default=",".join(map(str, DEFAULT_K)))
    parser.add_argument("--tiles", default=",".join("x".join(map(str, t)) for t in SUPPORTED),
                        help="Terne BMxBKxBN, es. 16x8x64,32x8x64")
    parser.add_argument("--trials", type=positive, default=2)
    parser.add_argument("--reps", type=positive, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timeout", type=positive, default=240)
    parser.add_argument("--skip-checks", action="store_true",
                        help="Omette i test di correttezza: sconsigliato")
    args = parser.parse_args(argv)
    try:
        tiles = parse_tiles(args.tiles)
        ks = parse_integers(args.k_values, "k-values")
        if min(args.warmup, args.device, args.seed) < 0:
            raise ValueError("warmup, device e seed devono essere >= 0")
        binary = args.binary.resolve(strict=True)
        if not binary.is_file():
            raise ValueError(f"Non e' un binario: {binary}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not args.skip_checks:
        correctness_checks(binary, tiles, args.device, args.seed, args.timeout)

    runs = []
    print(f"Shared tiled: M={args.M}, N={args.N}, k={ks}, "
          f"tiles={[tile_label(t) for t in tiles]}, trials={args.trials}", flush=True)
    for trial in range(args.trials):
        for ki, k in enumerate(ks):
            offset = (ki + trial) % len(tiles)
            order = tiles[offset:] + tiles[:offset]
            for tile in order:
                tag = f"M{args.M}_N{args.N}_k{k}_{tile_label(tile)}_trial{trial+1}"
                file_path = output / f"{tag}_samples.csv"
                if file_path.exists():
                    file_path.unlink()  # campioni vecchi non devono contaminare le misure
                cmd = arguments(binary, args.M, args.N, k, tile,
                                args.device, args.seed, args.warmup, args.reps,
                                tag, file_path)
                run_command(cmd, args.timeout)
                samples = read_kernel_samples(file_path, args.reps, tag)
                median = statistics.median(samples)
                runs.append({"trial": trial+1, "k": k, "tile": tile_label(tile),
                             "BM": tile[0], "BK": tile[1], "BN": tile[2],
                             "cuda_threads": tile[0]*tile[1],
                             "shared_bytes": (tile[0]*(tile[2]+1)+tile[2]*tile[1])*8,
                             "median_kernel_s": median,
                             "mean_kernel_s": statistics.mean(samples),
                             "samples_csv": str(file_path), "command": cmd})
                print(f" trial={trial+1}/{args.trials} k={k:<3} {tile_label(tile):<13} "
                      f"kernel={median*1e6:.2f} us", flush=True)

    medians = {(tile, k): statistics.median(
        r["median_kernel_s"] for r in runs
        if r["tile"] == tile_label(tile) and r["k"] == k)
        for tile in tiles for k in ks}
    winner, scores = select_global(medians, tiles)
    report = {"hardware_target": "NVIDIA Quadro RTX 5000 / Turing sm_75",
              "kernel": "cuda_shared_tiled",
              "metric": "CUDA Events kernel-only, median delle mediane per trial",
              "selection": "min geometric mean slowdown across k values",
              "M": args.M, "N": args.N, "k_values": ks,
              "tiles": [tile_label(t) for t in tiles], "trials": args.trials,
              "reps": args.reps, "warmup": args.warmup,
              "device": args.device, "seed": args.seed,
              "correctness_checked": not args.skip_checks,
              "winner": {"BM": winner[0], "BK": winner[1], "BN": winner[2],
                         "cuda_threads": winner[0]*winner[1], "tile": tile_label(winner)},
              "scores": {tile_label(t): scores[t] for t in tiles},
              "median_kernel_seconds": {tile_label(t): {str(k): medians[t,k] for k in ks}
                                        for t in tiles}, "runs": runs}
    json_path = output / "tiled_tuning_summary.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n",encoding="utf-8")
    csv_path = output / "tiled_tuning_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as outfile:
        writer = csv.writer(outfile)
        writer.writerow(["tile", "BM", "BK", "BN", "cuda_threads", "shared_bytes",
                         "k", "median_kernel_s", "score"])
        for tile in tiles:
            for k in ks:
                writer.writerow([tile_label(tile),tile[0],tile[1],tile[2],
                                 tile[0]*tile[1],(tile[0]*(tile[2]+1)+tile[2]*tile[1])*8,
                                 k, format(medians[tile,k],".17g"),format(scores[tile],".17g")])
    print("\nScore globale (minore = meglio, 1.0 = migliore per tutti i k):", flush=True)
    for t in sorted(tiles, key=lambda t: scores[t]):
        print(f"  {tile_label(t):<13}: {scores[t]:.6f}",flush=True)
    print(f"\nSCELTA GLOBALE: {tile_label(winner)} = {winner[0]*winner[1]} thread/blocco")
    print(f"CLion Program arguments: --kernel cuda_shared_tiled --cuda-tile-m {winner[0]} "
          f"--cuda-tile-n {winner[2]} --cuda-tile-k {winner[1]}")
    print(f"JSON: {json_path}\nCSV:  {csv_path}",flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, subprocess.TimeoutExpired, ValueError) as exc:
        print(f"Autotuning fallito: {exc}", file=sys.stderr)
        sys.exit(1)
