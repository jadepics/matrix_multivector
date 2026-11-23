#!/usr/bin/env python3
"""Confronta i tile OpenMP originali con pannelli dimensionati per L1/L2/L3.

Il benchmark non usa risultati simulati: compila varianti Release separate,
valida ogni variante e delega le misure MPI a run_campaign.py.
Ogni variante cache e' dimensionata per UN k specifico: e' essenziale per
confrontare correttamente i footprint con 3 e con 32 colonne di X.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import shlex
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "scripts" / "run_campaign.py"
KERNELS = ("register_tiled_cache", "multirow4_simd_blocked", "register_tiled")
TUNABLE = KERNELS[:2]


def positive_list(value: str) -> list[int]:
    try:
        numbers = [int(x.strip()) for x in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Specificare interi positivi separati da virgole") from error
    if not numbers or any(x <= 0 for x in numbers) or len(set(numbers)) != len(numbers):
        raise argparse.ArgumentTypeError("Specificare interi positivi distinti")
    return numbers


def fractions(value: str) -> list[float]:
    try:
        numbers = [float(x.strip()) for x in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Frazioni non valide") from error
    if (not numbers or any(not math.isfinite(x) or not 0.2 <= x <= 0.9 for x in numbers)
            or len(set(numbers)) != len(numbers)):
        raise argparse.ArgumentTypeError("Frazioni distinte nell'intervallo [0.2, 0.9]")
    return numbers


def register_bytes(m: int, n: int, k: int) -> int:
    """Stima conservativa: pannello A + X + accumulatori con stride 32.

    Il codice C alloca effettivamente acc[M][32], anche quando k < 32.
    """
    return 8 * (m * n + n * k + m * 32)


def blocked_bytes(n: int, k: int, bk: int = 32) -> int:
    """Blocco locale: 4 righe A + blocco X + 4 accumulatori."""
    cols = min(k, bk)
    return 8 * (4 * n + n * cols + 4 * cols)


def floor_multiple(value: int, granularity: int) -> int:
    return max(granularity, value // granularity * granularity)


def budget_for(tier: str, args: argparse.Namespace) -> int:
    cache = {"l1": args.l1_kib * 1024, "l2": args.l2_kib * 1024,
             "l3": args.l3_kib * 1024}[tier]
    # L3 e' condivisa nello STESSO socket; non si sommano i due socket.
    return cache // args.threads_per_socket if tier == "l3" else cache


def plan_profile(tier: str, k: int, fraction: float, args: argparse.Namespace) -> dict:
    budget = budget_for(tier, args)
    limit = math.floor(budget * fraction)
    m = args.l1_rows if tier == "l1" else args.outer_rows
    # Per la cache si tiene conto anche di X e degli accumulatori Y.
    raw_n = (limit // 8 - m * 32) // (m + k)
    if raw_n < 1:
        raise ValueError(f"Budget {tier} insufficiente per M={m}, k={k}")
    n = min(args.max_tile_n, floor_multiple(raw_n, 8))
    # Per i casi davvero piccoli non forzare oltre il budget.
    if register_bytes(m, n, k) > limit:
        n = min(args.max_tile_n, raw_n)
    if n < 1 or register_bytes(m, n, k) > limit:
        raise ValueError(f"Impossibile dimensionare cache tile per {tier} k={k}")
    raw_bn = (limit // 8 - 4 * min(k, 32)) // (4 + min(k, 32))
    if raw_bn < 1:
        raise ValueError(f"Budget {tier} insufficiente per blocked k={k}")
    bn = min(args.max_tile_n, floor_multiple(raw_bn, 32))
    if blocked_bytes(bn, k) > limit:
        bn = min(args.max_tile_n, raw_bn)
    if bn < 1 or blocked_bytes(bn, k) > limit:
        raise ValueError(f"Impossibile dimensionare blocked tile per {tier} k={k}")
    pct_label = round(100 * fraction)
    return {
        "name": f"{tier}_p{pct_label}_k{k}", "tier": tier, "design_k": k,
        "fraction": fraction, "budget_bytes": budget,
        "target_bytes": limit, "cache_m": m, "cache_n": n,
        "block_n": bn, "block_k": 32,
        "register_bytes": register_bytes(m, n, k),
        "blocked_bytes": blocked_bytes(bn, k),
    }


def signature() -> dict[str, str]:
    paths = [ROOT / "CMakeLists.txt", ROOT / "src/kernel_register_cache.c",
             ROOT / "src/kernel.c", RUNNER, Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def execute(command: list[str], name: str, folder: Path, env: dict[str, str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.command.txt").write_text(shlex.join(command) + "\n")
    print("  " + shlex.join(command), flush=True)
    with (folder / f"{name}.log").open("w") as log:
        result = subprocess.run(command, cwd=ROOT, env=env,
                                stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"{name} ha fallito ({result.returncode}): {folder / (name + '.log')}")


def load_summary(path: Path, expected_ks: list[int], trials: int) -> dict[tuple, dict[str, dict]]:
    """Aggrega prima i trial; restituisce per caso e kernel il tempo medio."""
    grouped: dict[tuple, dict[str, list[dict]]] = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"M", "N", "k", "P", "Q", "threads", "kernel", "mean_s",
                    "gflops", "compute_max_mean_s"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Colonne mancanti in {path}")
        for row in reader:
            if row["kernel"] not in KERNELS or int(row["k"]) not in expected_ks:
                raise ValueError(f"Kernel/k inatteso in {path}: {row}")
            key = tuple(int(row[f]) for f in ("M", "N", "k", "P", "Q", "threads"))
            grouped.setdefault(key, {}).setdefault(row["kernel"], []).append(row)
    if not grouped:
        raise ValueError(f"Nessun risultato in {path}")
    result = {}
    for key, by_kernel in grouped.items():
        result[key] = {}
        for kernel in KERNELS:
            rows = by_kernel.get(kernel, [])
            if len(rows) != trials:
                raise ValueError(f"Attesi {trials} trial per {key}/{kernel}, ottenuti {len(rows)}")
            metrics = {}
            for field in ("mean_s", "gflops", "compute_max_mean_s"):
                values = [float(row[field]) for row in rows]
                if any(not math.isfinite(v) or v <= 0 for v in values):
                    raise ValueError(f"Misura non valida in {path}: {key}/{kernel}/{field}")
                metrics[field] = statistics.mean(values)
            result[key][kernel] = metrics
    return result


def analyze(output: Path, profiles: list[dict], ks: list[int], trials: int) -> None:
    original = load_summary(output / "original" / "summary.csv", ks, trials)
    comparisons = []
    for profile in profiles:
        name, k = profile["name"], profile["design_k"]
        measured = load_summary(output / name / "summary.csv", [k], trials)
        expected = {key for key in original if key[2] == k}
        if set(measured) != expected:
            raise ValueError(f"Casi mancanti o imprevisti per {name}: {expected.symmetric_difference(set(measured))}")
        for key in sorted(expected):
            M, N, value_k, P, Q, threads = key
            for kernel in TUNABLE:
                old = original[key][kernel]
                new = measured[key][kernel]
                base_register = original[key]["register_tiled"]
                comparisons.append({
                    "profile": name, "cache_level": profile["tier"], "target_k": k,
                    "fraction": profile["fraction"], "cache_m": profile["cache_m"],
                    "cache_n": profile["cache_n"], "block_n": profile["block_n"],
                    "block_k": profile["block_k"], "budget_kib": profile["budget_bytes"] / 1024,
                    "estimated_register_kib": profile["register_bytes"] / 1024,
                    "estimated_blocked_kib": profile["blocked_bytes"] / 1024,
                    "M": M, "N": N, "k": value_k, "P": P, "Q": Q,
                    "threads": threads, "kernel": kernel,
                    "original_mean_ms": old["mean_s"] * 1000,
                    "new_mean_ms": new["mean_s"] * 1000,
                    "speedup_total": old["mean_s"] / new["mean_s"],
                    "time_saved_pct": (1 - new["mean_s"] / old["mean_s"]) * 100,
                    "original_compute_ms": old["compute_max_mean_s"] * 1000,
                    "new_compute_ms": new["compute_max_mean_s"] * 1000,
                    "speedup_compute": old["compute_max_mean_s"] / new["compute_max_mean_s"],
                    "original_gflops": old["gflops"], "new_gflops": new["gflops"],
                    "speedup_vs_original_register_tiled": base_register["mean_s"] / new["mean_s"],
                })
    columns = list(comparisons[0]) if comparisons else []
    with (output / "confronti.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(comparisons)
    ranking = []
    for profile in profiles:
        for kernel in TUNABLE:
            selected = [r for r in comparisons if r["profile"] == profile["name"] and r["kernel"] == kernel]
            speeds = [r["speedup_total"] for r in selected]
            computes = [r["speedup_compute"] for r in selected]
            ranking.append({
                "profile": profile["name"], "cache_level": profile["tier"],
                "k": profile["design_k"], "kernel": kernel, "cases": len(selected),
                "improved": sum(speed > 1 for speed in speeds),
                "median_speedup": statistics.median(speeds),
                "geomean_speedup": math.exp(statistics.mean(math.log(speed) for speed in speeds)),
                "worst_speedup": min(speeds),
                "median_compute_speedup": statistics.median(computes),
            })
    ranking.sort(key=lambda r: (r["kernel"], r["k"], -r["geomean_speedup"]))
    with (output / "classifica.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(ranking[0]))
        writer.writeheader()
        writer.writerows(ranking)
    print("\n=== RIEPILOGO vs configurazione ORIGINALE (tempo MPI totale) ===", flush=True)
    for row in ranking:
        print(f"{row['kernel']:27s} k={row['k']:2d} {row['profile']:14s} "
              f"speedup geom.={row['geomean_speedup']:.3f}x "
              f"vittorie={row['improved']}/{row['cases']} "
              f"compute mediana={row['median_compute_speedup']:.3f}x", flush=True)
    print(f"CSV finali: {output / 'confronti.csv'} e {output / 'classifica.csv'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default="", help="Percorso GCC, es. /opt/gnu/14.3.0/bin/gcc")
    parser.add_argument("--mpi-compiler", default="", help="Percorso wrapper mpicc")
    parser.add_argument("--cmake", default="cmake")
    parser.add_argument("--launcher", default="mpiexec")
    parser.add_argument("--launcher-args", default="")
    parser.add_argument("--binding", choices=("auto", "external"), default="auto")
    parser.add_argument("--report-bindings", action="store_true")
    parser.add_argument("--ks", type=positive_list, default=[3, 6, 8, 20, 32])
    parser.add_argument("--fractions", type=fractions, default=[0.75],
                        help="Occupazione teorica per livello cache, es. 0.6,0.75,0.9")
    parser.add_argument("--tiers", default="l1,l2,l3", help="Livelli di cache, es. l1,l2")
    parser.add_argument("--l1-kib", type=int, default=32)
    parser.add_argument("--l2-kib", type=int, default=1024)
    parser.add_argument("--l3-kib", type=int, default=14080,
                        help="Per SOCKET (13.75 MiB = 14080 KiB), non per thread")
    parser.add_argument("--threads-per-socket", type=int, default=20,
                        help="Stima concorrenti sul socket; 2 rank/socket x 10 thread=20")
    parser.add_argument("--l1-rows", type=int, default=16)
    parser.add_argument("--outer-rows", type=int, default=64)
    parser.add_argument("--max-tile-n", type=int, default=4096)
    parser.add_argument("--base-sizes", default="1024,2048")
    parser.add_argument("--ratios", default="1:1,3:1,1:2")
    parser.add_argument("--configs", default="2x2:10")
    parser.add_argument("--max-total-threads", type=int, default=40)
    parser.add_argument("--generator", choices=("random", "formula"), default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--order-seed", type=int, default=2026)
    parser.add_argument("--variant-order-seed", type=int, default=2026)
    parser.add_argument("--omp-places", choices=("threads", "cores", "sockets"), default="threads")
    parser.add_argument("--omp-proc-bind", choices=("close", "spread"), default="close")
    parser.add_argument("--build-root", default="build/cache-hierarchy-tuning")
    parser.add_argument("--output", default="results/cache-hierarchy-tuning-40t")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    tiers = args.tiers.split(",")
    if not tiers or any(t not in ("l1", "l2", "l3") for t in tiers) or len(tiers) != len(set(tiers)):
        parser.error("--tiers richiede l1,l2,l3 senza duplicati")
    if any(x <= 0 for x in (args.l1_kib, args.l2_kib, args.l3_kib,
                              args.threads_per_socket, args.max_tile_n, args.max_total_threads,
                              args.reps, args.trials)) or args.warmup < 0:
        parser.error("Cache, thread, reps e trials positivi; warmup >= 0")
    if args.l1_rows < 4 or args.l1_rows > 64 or args.l1_rows % 4 or args.outer_rows < 4 or args.outer_rows > 64 or args.outer_rows % 4:
        parser.error("--l1-rows e --outer-rows richiedono multipli di 4 tra 4 e 64")
    if any(k > 32 for k in args.ks):
        parser.error("Il cache tuning supporta solo k<=32; oltre k=32 il kernel fa fallback")
    profiles = [plan_profile(tier, k, fraction, args)
                for k in args.ks for tier in tiers for fraction in args.fractions]
    names = [profile["name"] for profile in profiles]
    if len(names) != len(set(names)):
        parser.error("Profili con nomi duplicati: scegliere frazioni distinguibili al punto percentuale")
    random.Random(args.variant_order_seed).shuffle(profiles)
    output = (ROOT / args.output).resolve()
    build_root = (ROOT / args.build_root).resolve()
    if output == build_root or output == ROOT or build_root == ROOT:
        parser.error("Scegliere cartelle separate per output/build/sorgenti")
    print("CPU di riferimento: 2 x Xeon Silver 4210; L1D 32 KiB/core, L2 1024 KiB/core, "
          "L3 14080 KiB/socket", flush=True)
    print(f"Budget L3 conservativo PER THREAD: {budget_for('l3', args) / 1024:.1f} KiB "
          f"(L3/socket divisa per {args.threads_per_socket}).", flush=True)
    print("L3 e' condivisa: questi sono target di *working set*, non prenotazioni cache.", flush=True)
    print("Originale: register_tiled_cache=16x64; multirow4_simd_blocked=256x32.", flush=True)
    print(f"Varianti: originale + {len(profiles)} proposte (una build per variante).", flush=True)
    for p in sorted(profiles, key=lambda item: (item["design_k"], item["tier"], item["fraction"])):
        print(f"  {p['name']:14s}: cache {p['cache_m']}x{p['cache_n']}="
              f"{p['register_bytes']/1024:.1f} KiB, blocked 4x{p['block_n']}x32="
              f"{p['blocked_bytes']/1024:.1f} KiB; budget={p['budget_bytes']/1024:.1f} KiB", flush=True)
    if args.dry_run:
        print("--dry-run: nessuna compilazione o misura; il report e' disponibile dopo il run.")
        return
    if output.exists() and any(output.iterdir()) and not args.resume:
        parser.error("Output gia' popolato; specificare --output nuovo o --resume")
    output.mkdir(parents=True, exist_ok=True)
    build_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({"OMP_PLACES": args.omp_places, "OMP_PROC_BIND": args.omp_proc_bind,
                "OMP_DYNAMIC": "FALSE"})
    if args.compiler:
        env["CC"] = args.compiler
    definitions = signature()
    metadata_file = output / "tuning_metadata.json"
    metadata = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "arguments": vars(args), "source_sha256": definitions,
                "profiles": profiles, "completed": [], "status": "running",
                "cache_model": "conservative A+X+acc per thread; L3/socket / threads_per_socket",
                "measurement": "mean of per-invocation process maxima, including MPI Bcast + kernel + Reduce"}
    if args.resume:
        if not metadata_file.exists():
            parser.error("Per --resume manca tuning_metadata.json")
        existing = json.loads(metadata_file.read_text())
        old = existing["arguments"]
        diffs = [key for key, value in vars(args).items()
                 if key not in ("dry_run", "resume") and old.get(key) != value]
        if diffs or existing["source_sha256"] != definitions:
            parser.error(f"Resume incompatibile, opzioni diverse: {diffs}")
        metadata = existing

    def save():
        metadata_file.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")

    def build_and_run(name: str, k_values: list[int], profile: dict | None):
        folder = output / name
        build = build_root / name
        logs = output / "build_logs" / name
        if name in metadata["completed"]:
            load_summary(folder / "summary.csv", k_values, args.trials)
            print(f"{name}: esito precedente verificato, salto.", flush=True)
            return
        if folder.exists() and any(folder.iterdir()):
            if not args.resume:
                raise RuntimeError(f"Output parziale esistente: {folder}")
            # La cartella appartiene alla campagna e NON era stata completata:
            # per riprendere bisogna eliminare i CSV parziali del solo profilo.
            print(f"{name}: cancello solo l'output incompleto per rieseguirlo.", flush=True)
            shutil.rmtree(folder)
        cmd = [args.cmake, "-S", str(ROOT), "-B", str(build),
               "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=ON",
               "-DMV_NATIVE=ON", "-DMV_ENABLE_CUDA=OFF",
               "-DMV_BLOCK_TUNING=OFF", "-DMV_CACHE_TUNING=OFF"]
        if args.compiler:
            cmd.append(f"-DCMAKE_C_COMPILER={args.compiler}")
        if args.mpi_compiler:
            cmd.append(f"-DMPI_C_COMPILER={args.mpi_compiler}")
        if profile:
            cmd.extend(["-DMV_CACHE_TUNING=ON", f"-DMV_CACHE_TILE_M={profile['cache_m']}",
                        f"-DMV_CACHE_TILE_N={profile['cache_n']}", "-DMV_BLOCK_TUNING=ON",
                        f"-DMV_BLOCK_N={profile['block_n']}", f"-DMV_BLOCK_K={profile['block_k']}"])
        print(f"\n=== {name}: compilo, verifico, misuro ===", flush=True)
        execute(cmd, "configure", logs, env)
        execute([args.cmake, "--build", str(build), "-j", "2", "--target", "mvm", "test_memory_kernels"],
                "build", logs, env)
        execute(["ctest", "--test-dir", str(build), "--output-on-failure", "-R", "^memory_kernels$"],
                "ctest-memory-kernels", logs, env)
        binary = build / "mvm"
        if not binary.is_file():
            raise RuntimeError(f"Binario non trovato: {binary}")
        runner_cmd = [sys.executable, str(RUNNER), "--binary", str(binary),
                      "--launcher", args.launcher, "--binding", args.binding,
                      "--base-sizes", args.base_sizes, "--ratios", args.ratios,
                      "--ks", ",".join(map(str, k_values)), "--configs", args.configs,
                      "--kernels", ",".join(KERNELS),
                      "--max-total-threads", str(args.max_total_threads),
                      "--generator", args.generator, "--seed", str(args.seed),
                      "--reps", str(args.reps), "--warmup", str(args.warmup),
                      "--trials", str(args.trials), "--order-seed", str(args.order_seed),
                      "--omp-places", args.omp_places,
                      "--omp-proc-bind", args.omp_proc_bind,
                      "--breakdown", "--output", str(folder)]
        if args.launcher_args:
            runner_cmd.extend(["--launcher-args", args.launcher_args])
        if args.report_bindings:
            runner_cmd.append("--report-bindings")
        logs.mkdir(parents=True, exist_ok=True)
        (logs / "benchmark.command.txt").write_text(shlex.join(runner_cmd) + "\n")
        print("  " + shlex.join(runner_cmd), flush=True)
        with (logs / "benchmark.log").open("w") as stream:
            process = subprocess.Popen(runner_cmd, cwd=ROOT, env=env, text=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
            code = process.wait()
        if code:
            raise RuntimeError(f"Benchmark {name} fallito ({code}): {logs / 'benchmark.log'}")
        load_summary(folder / "summary.csv", k_values, args.trials)
        metadata["completed"].append(name)
        save()

    save()
    try:
        build_and_run("original", args.ks, None)
        for profile in profiles:
            build_and_run(profile["name"], [profile["design_k"]], profile)
        analyze(output, profiles, args.ks, args.trials)
        metadata["status"] = "complete"
        print("\nCampagna completa: i GFLOPS e gli speedup sono stati misurati sul server.", flush=True)
    except (Exception, KeyboardInterrupt) as error:
        metadata["status"] = "failed"
        metadata["error"] = str(error)
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
