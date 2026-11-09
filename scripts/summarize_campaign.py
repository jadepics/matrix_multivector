import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

"""Aggrega lanci indipendenti e calcola speedup per problema e configurazione."""


IDENTITY = ("M", "N", "k", "P", "Q", "threads", "kernel", "implementation", "generator", "seed", "breakdown")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="summary.csv della campagna")
    parser.add_argument("--output", default="results/aggregated.csv")
    args = parser.parse_args()
    source = Path(args.input).resolve()
    destination = Path(args.output).resolve()
    if source == destination:
        parser.error("Output e input devono essere file diversi")
    groups = defaultdict(list)
    with source.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = set(IDENTITY) | {"mean_s", "reps", "warmup", "omp_proc_bind", "omp_places"}
        if not required.issubset(reader.fieldnames or []):
            parser.error("Il CSV non ha il formato atteso")
        settings = set()
        for row in reader:
            settings.add((row["reps"], row["warmup"], row["omp_proc_bind"], row["omp_places"]))
            if float(row["mean_s"]) <= 0 or not math.isfinite(float(row["mean_s"])):
                parser.error("Tempo non valido nel CSV")
            groups[tuple(row[field] for field in IDENTITY)].append(float(row["mean_s"]))
        if len(settings) != 1:
            parser.error("Non aggregare campagne con ripetizioni, warmup o affinity diversi")
    if not groups:
        parser.error("Nessun risultato")
    means = {key: statistics.mean(times) for key, times in groups.items()}
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = list(IDENTITY)+["independent_runs", "mean_s", "between_run_stddev_s", "gflops",
                           "parallel_speedup_same_kernel", "parallel_efficiency_workers",
                           "kernel_speedup_vs_baseline_same_config"]
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for key in sorted(groups, key=lambda v: (int(v[0]), int(v[1]), int(v[2]), v[6], int(v[3]), int(v[4]), int(v[5]))):
            row = dict(zip(IDENTITY, key))
            mean = means[key]
            serial = list(key)
            serial[3:6] = ["1", "1", "1"]
            serial_mean = means.get(tuple(serial))
            baseline = list(key)
            baseline[6:8] = ["baseline", "baseline"]
            baseline_mean = means.get(tuple(baseline))
            speedup = serial_mean/mean if serial_mean is not None else None
            workers = int(row["P"])*int(row["Q"])*int(row["threads"])
            row.update({"independent_runs": len(groups[key]), "mean_s": mean,
                "between_run_stddev_s": statistics.stdev(groups[key]) if len(groups[key]) > 1 else "",
                "gflops": 2*int(row["M"])*int(row["N"])*int(row["k"])/mean/1e9,
                "parallel_speedup_same_kernel": speedup if speedup is not None else "",
                "parallel_efficiency_workers": speedup/workers if speedup is not None else "",
                "kernel_speedup_vs_baseline_same_config": baseline_mean/mean if baseline_mean is not None else ""})
            writer.writerow(row)
    print(f"PASS: {len(groups)} configurazioni aggregate in {destination}")


if __name__ == "__main__":
    main()
