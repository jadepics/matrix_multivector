#!/usr/bin/env python3
"""Tuning BN/BK del kernel multirow4_simd_blocked su MPI/OpenMP.

Per ciascuna coppia BN/BK:
  1) compila Release in una cartella indipendente, senza toccare CLion;
  2) esegue test_core e le validazioni MPI di run_campaign.py;
  3) misura original vs blocked nello stesso binario e nella stessa campagna;
  4) salva CSV, metadata, comandi e log dei singoli processi.

Infine genera confronti.csv, riepilogo_per_k.csv e classifica.csv.
Non richiede pacchetti Python esterni (solo libreria standard).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shlex
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
RUNNER = PROJECT / "scripts" / "run_campaign.py"
KERNELS = "multirow4_simd,multirow4_simd_blocked"


def positive_csv(text: str) -> list[int]:
    try:
        values = [int(v) for v in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Lista di interi positivi separati da virgole") from exc
    if not values or len(set(values)) != len(values) or any(v <= 0 or v > 2048 for v in values):
        raise argparse.ArgumentTypeError("Servono interi distinti tra 1 e 2048")
    return values


def run(command: list[str], *, env: dict[str, str], name: str, log_dir: Path):
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{name}.command.txt").write_text(shlex.join(command) + "\n")
    print("    " + shlex.join(command), flush=True)
    with (log_dir / f"{name}.log").open("w") as stream:
        proc = subprocess.run(command, cwd=PROJECT, env=env, stdout=stream,
                              stderr=subprocess.STDOUT, check=False)
    if proc.returncode:
        raise RuntimeError(f"{name} fallito (codice {proc.returncode}): vedere "
                           f"{log_dir / (name + '.log')}")


def load_summary(path: Path, trials: int):
    if not path.exists():
        raise ValueError(f"CSV mancante: {path}")
    grouped: dict[tuple, dict[str, list[dict]]] = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"M", "N", "k", "P", "Q", "threads", "kernel", "mean_s",
                    "median_s", "gflops", "compute_max_mean_s", "validation", "reps"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Formato CSV inatteso: {path}")
        for row in reader:
            if row["kernel"] not in KERNELS.split(","):
                raise ValueError(f"Kernel inatteso: {row['kernel']}")
            if not (math.isfinite(float(row["mean_s"])) and float(row["mean_s"]) > 0):
                raise ValueError(f"Tempo non valido: {row}")
            # La campagna esegue validazioni dedicate prima del timing;
            # validation=not_checked sui casi lunghi e' intenzionale.
            key = tuple(row[f] for f in ("M", "N", "k", "P", "Q", "threads"))
            grouped.setdefault(key, {}).setdefault(row["kernel"], []).append(row)
    if not grouped:
        raise ValueError(f"Nessun caso nel CSV: {path}")
    for key, kernels in grouped.items():
        for name in KERNELS.split(","):
            if len(kernels.get(name, [])) != trials:
                raise ValueError(f"Campagna incompleta per {key}/{name}: "
                                 f"attesi {trials} trial, trovati {len(kernels.get(name, []))}")
    return grouped


def write_csv(path: Path, rows: list[dict], columns: list[str]):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(root: Path, variants: list[tuple[int, int]], trials: int):
    comparisons = []
    expected_cases = None
    for bn, bk in sorted(variants):
        summary = root / f"bn{bn}_bk{bk}" / "summary.csv"
        grouped = load_summary(summary, trials)
        if expected_cases is None:
            expected_cases = set(grouped)
        elif set(grouped) != expected_cases:
            raise ValueError(f"Configurazioni non allineate nel CSV {summary}")
        for key in sorted(grouped, key=lambda a: tuple(map(int, a))):
            old = grouped[key]["multirow4_simd"]
            blocked = grouped[key]["multirow4_simd_blocked"]
            t_old = statistics.mean(float(v["mean_s"]) for v in old)
            t_new = statistics.mean(float(v["mean_s"]) for v in blocked)
            c_old = statistics.mean(float(v["compute_max_mean_s"]) for v in old)
            c_new = statistics.mean(float(v["compute_max_mean_s"]) for v in blocked)
            operations = 2 * int(key[0]) * int(key[1]) * int(key[2])
            speedup = t_old / t_new
            g_old, g_new = operations / t_old / 1e9, operations / t_new / 1e9
            comparisons.append({
                "block_n": bn, "block_k": bk,
                **dict(zip(("M", "N", "k", "P", "Q", "threads"), map(int, key))),
                "trials": trials,
                "mean_original_ms": 1000 * t_old,
                "mean_blocked_ms": 1000 * t_new,
                "time_saved_pct": (1 - t_new / t_old) * 100,
                "speedup": speedup,
                "gflops_original": g_old,
                "gflops_blocked": g_new,
                "gflops_gain_pct": (speedup - 1) * 100,
                "compute_original_ms": 1000 * c_old,
                "compute_blocked_ms": 1000 * c_new,
                "compute_speedup": c_old / c_new if c_new > 0 else float("nan"),
            })

    cols = ["block_n", "block_k", "M", "N", "k", "P", "Q", "threads", "trials",
            "mean_original_ms", "mean_blocked_ms", "time_saved_pct", "speedup",
            "gflops_original", "gflops_blocked", "gflops_gain_pct",
            "compute_original_ms", "compute_blocked_ms", "compute_speedup"]
    write_csv(root / "confronti.csv", comparisons, cols)

    per_k = []
    rankings = []
    for bn, bk in sorted(variants):
        rs = [r for r in comparisons if (r["block_n"], r["block_k"]) == (bn, bk)]
        speeds = [r["speedup"] for r in rs]
        rankings.append({
            "block_n": bn, "block_k": bk, "cases": len(rs),
            "improved": sum(s > 1 for s in speeds),
            "median_speedup": statistics.median(speeds),
            "geomean_speedup": math.exp(statistics.mean(math.log(s) for s in speeds)),
            "min_speedup": min(speeds), "max_speedup": max(speeds),
            "median_compute_speedup": statistics.median(r["compute_speedup"] for r in rs),
        })
        for k in sorted({r["k"] for r in rs}):
            kr = [r for r in rs if r["k"] == k]
            ks = [r["speedup"] for r in kr]
            per_k.append({
                "block_n": bn, "block_k": bk, "k": k,
                "cases": len(kr), "improved": sum(s > 1 for s in ks),
                "median_speedup": statistics.median(ks),
                "geomean_speedup": math.exp(statistics.mean(math.log(s) for s in ks)),
                "min_speedup": min(ks),
            })
    rankings.sort(key=lambda r: (-r["median_speedup"], -r["improved"]))
    write_csv(root / "classifica.csv", rankings,
              ["block_n", "block_k", "cases", "improved", "median_speedup",
               "geomean_speedup", "min_speedup", "max_speedup", "median_compute_speedup"])
    write_csv(root / "riepilogo_per_k.csv", per_k,
              ["block_n", "block_k", "k", "cases", "improved", "median_speedup",
               "geomean_speedup", "min_speedup"])
    print("\nCLASSIFICA (confronto sul tempo totale MPI+OpenMP):")
    print("  BN  BK   vincenti/tot  speedup mediano  speedup geometrico  minimo")
    for r in rankings:
        print(f"{r['block_n']:4d}{r['block_k']:4d}    {r['improved']:2d}/{r['cases']:<2d}"
              f"          {r['median_speedup']:6.3f}x"
              f"             {r['geomean_speedup']:6.3f}x"
              f"       {r['min_speedup']:6.3f}x")
    print("\nFile: confronti.csv, riepilogo_per_k.csv, classifica.csv")
    print("ATTENZIONE: confrontare anche i casi k=20/32 e le anomalie prima di scegliere.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compiler", default="", help="GCC del server (es. /opt/gnu/14.3.0/bin/gcc)")
    ap.add_argument("--mpi-compiler", default="", help="Wrapper mpicc del server")
    ap.add_argument("--cmake", default="cmake")
    ap.add_argument("--launcher", default="mpiexec")
    ap.add_argument("--launcher-args", default="")
    ap.add_argument("--binding", choices=("auto", "external"), default="auto")
    ap.add_argument("--report-bindings", action="store_true")
    ap.add_argument("--block-ns", type=positive_csv, default=[64, 128, 256])
    ap.add_argument("--block-ks", type=positive_csv, default=[8, 16, 32])
    ap.add_argument("--base-sizes", default="512,1024,2048")
    ap.add_argument("--ratios", default="1:1,3:1,1:2")
    ap.add_argument("--ks", default="3,6,8,20,32")
    ap.add_argument("--configs", default="2x2:10")
    ap.add_argument("--max-total-threads", type=int, default=40)
    ap.add_argument("--generator", choices=("random", "formula"), default="random")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--trials", type=int, default=2,
                    help="Lanci indipendenti per ciascuna matrice/kernel/variante")
    ap.add_argument("--order-seed", type=int, default=2026)
    ap.add_argument("--variant-order-seed", type=int, default=2026)
    ap.add_argument("--omp-places", default="threads")
    ap.add_argument("--omp-proc-bind", default="close")
    ap.add_argument("--build-root", default="build/blocking-tuning")
    ap.add_argument("--output", default="results/blocking-tuning-40t")
    ap.add_argument("--resume", action="store_true", help="Salta soltanto le varianti gia' complete")
    ap.add_argument("--dry-run", action="store_true", help="Mostra il piano senza creare file")
    args = ap.parse_args()
    if args.reps < 1 or args.warmup < 0 or args.trials < 1:
        ap.error("reps e trials positivi; warmup >= 0")
    if args.max_total_threads < 1:
        ap.error("--max-total-threads deve essere positivo")
    variants = [(n, k) for n in args.block_ns for k in args.block_ks]
    order = variants[:]
    random.Random(args.variant_order_seed).shuffle(order)
    output = (PROJECT / args.output).resolve()
    build_root = (PROJECT / args.build_root).resolve()
    if output == build_root or output == PROJECT or build_root == PROJECT:
        ap.error("Usare cartelle distinte per build, output e sorgenti")
    print("Compilazione: Release, MV_NATIVE=ON (-march=native)", flush=True)
    print(f"Tuning: {len(variants)} binari Release distinti; "
          f"BN={args.block_ns}; BK={args.block_ks}; ordine={order}", flush=True)
    if args.dry_run:
        print("Nessuna compilazione o misurazione eseguita (--dry-run).")
        print(f"Output previsto: {output}")
        print("Ogni variante esegue test_core e run_campaign.py con " + KERNELS)
        return
    if output.exists() and any(output.iterdir()) and not args.resume:
        ap.error("Output gia' presente: scegliere un'altra --output o usare --resume")
    output.mkdir(parents=True, exist_ok=True)
    build_root.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update({"OMP_PLACES": args.omp_places,
                        "OMP_PROC_BIND": args.omp_proc_bind, "OMP_DYNAMIC": "FALSE"})
    if args.compiler:
        environment["CC"] = args.compiler
    parent_metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "arguments": vars(args), "variants": order,
        "kernels": KERNELS.split(","),
        "source_sha256": {
            str(path.relative_to(PROJECT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [PROJECT / "src/kernel.c", PROJECT / "CMakeLists.txt", RUNNER]},
        "status": "running", "completed_variants": [],
        "build_mv_native": True,
    }
    metadata_path = output / "tuning_metadata.json"
    if args.resume and metadata_path.exists():
        previous = json.loads(metadata_path.read_text())
        oldargs = previous["arguments"]
        mismatched = [key for key, value in vars(args).items()
                      if key not in ("resume", "dry_run") and oldargs.get(key) != value]
        if mismatched or previous.get("source_sha256") != parent_metadata["source_sha256"]:
            ap.error(f"--resume incompatibile con parametri o sorgenti cambiati: {mismatched}")
        parent_metadata["created_utc"] = previous["created_utc"]
        parent_metadata["completed_variants"] = previous["completed_variants"]

    def save():
        metadata_path.write_text(json.dumps(parent_metadata, indent=2) + "\n")

    save()
    try:
        for number, (bn, bk) in enumerate(order, 1):
            name = f"bn{bn}_bk{bk}"
            result_dir = output / name
            build_dir = build_root / name
            logs = output / "build_logs" / name
            if name in parent_metadata["completed_variants"]:
                load_summary(result_dir / "summary.csv", args.trials)
                print(f"[{number}/{len(order)}] {name}: gia' completato, salto.", flush=True)
                continue
            print(f"\n[{number}/{len(order)}] {name}: compilo + verifico + misuro", flush=True)
            command = [args.cmake, "-S", str(PROJECT), "-B", str(build_dir),
                       "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=ON",
                       "-DMV_NATIVE=ON", "-DMV_BLOCK_TUNING=ON", f"-DMV_BLOCK_N={bn}", f"-DMV_BLOCK_K={bk}"]
            if args.compiler:
                command += [f"-DCMAKE_C_COMPILER={args.compiler}"]
            if args.mpi_compiler:
                command += [f"-DMPI_C_COMPILER={args.mpi_compiler}"]
            run(command, env=environment, name="cmake-configure", log_dir=logs)
            run([args.cmake, "--build", str(build_dir), "--config", "Release", "-j", "2"],
                env=environment, name="cmake-build", log_dir=logs)
            run(["ctest", "--test-dir", str(build_dir), "-C", "Release", "-R", "^core$",
                 "--output-on-failure"], env=environment, name="test-core", log_dir=logs)
            binary = build_dir / "mvm"
            if not binary.is_file():
                raise RuntimeError(f"Binario mancante: {binary}")
            run_command = [sys.executable, str(RUNNER), "--binary", str(binary),
                           "--launcher", args.launcher,
                           "--binding", args.binding,
                           "--base-sizes", args.base_sizes,
                           "--ratios", args.ratios, "--ks", args.ks,
                           "--configs", args.configs, "--kernels", KERNELS,
                           "--max-total-threads", str(args.max_total_threads),
                           "--generator", args.generator, "--seed", str(args.seed),
                           "--reps", str(args.reps), "--warmup", str(args.warmup),
                           "--trials", str(args.trials), "--order-seed", str(args.order_seed),
                           "--breakdown", "--output", str(result_dir)]
            if args.launcher_args:
                run_command += ["--launcher-args", args.launcher_args]
            if args.report_bindings:
                run_command += ["--report-bindings"]
            # Durante il benchmark l'output va sia nel log sia nel terminale,
            # senza nascondere il progresso dei casi.
            print("    " + shlex.join(run_command), flush=True)
            with (logs / "benchmark.command.txt").open("w") as s:
                s.write(shlex.join(run_command) + "\n")
            with (logs / "benchmark.log").open("w") as stream:
                proc = subprocess.Popen(run_command, cwd=PROJECT, env=environment,
                                        text=True, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, bufsize=1)
                assert proc.stdout is not None
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    stream.write(line)
                code = proc.wait()
            if code:
                raise RuntimeError(f"run_campaign ha fallito con codice {code}: vedere {logs / 'benchmark.log'}")
            load_summary(result_dir / "summary.csv", args.trials)
            parent_metadata["completed_variants"].append(name)
            save()
        aggregate(output, variants, args.trials)
        parent_metadata["status"] = "complete"
        print(f"\nPASS: tuning completato. Risultati in {output}")
    except (Exception, KeyboardInterrupt) as exc:
        parent_metadata["status"] = "failed"
        parent_metadata["error"] = str(exc)
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
