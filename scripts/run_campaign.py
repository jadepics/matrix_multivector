import argparse
import hashlib
import itertools
import json
import os
import random
import re
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path

"""Esegue la campagna sul server: dimensioni, rapporti, k, griglie e kernel."""


def positive_list(text):
    values = [int(value) for value in text.split(",")]
    if not values or any(value <= 0 for value in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("Servono interi positivi distinti separati da virgole")
    return values


def configurations(text):
    result = []
    for value in text.split(","):
        match = re.fullmatch(r"([1-9][0-9]*)x([1-9][0-9]*):([1-9][0-9]*)", value)
        if not match:
            raise argparse.ArgumentTypeError("Formato configurazione: PxQ:thread, per esempio 2x2:2")
        result.append(tuple(map(int, match.groups())))
    if len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("Configurazioni duplicate")
    return result


def ratios(text):
    result = []
    for value in text.split(","):
        match = re.fullmatch(r"([1-9][0-9]*):([1-9][0-9]*)", value)
        if not match:
            raise argparse.ArgumentTypeError("Formato rapporto: a:b, per esempio 3:1")
        result.append(tuple(map(int, match.groups())))
    # Le dimensioni sono M=a*s, N=b*s. La campagna completa include il quadrato.
    if (1, 1) not in result or len({a/b for a, b in result}) < 3:
        raise argparse.ArgumentTypeError("Servono almeno 3 rapporti diversi, incluso 1:1")
    return result


def launcher_family(launcher):
    result = subprocess.run(launcher+["--version"], text=True, capture_output=True, timeout=15)
    version = result.stdout+result.stderr
    if "open mpi" in version.lower() or "openrte" in version.lower():
        return "openmpi", version
    if "hydra" in version.lower() or "mpich" in version.lower():
        return "mpich", version
    return "unknown", version


def binding_arguments(family, threads, mode):
    if mode == "external":
        return []
    if family == "openmpi":
        return ["--map-by", f"slot:PE={threads}", "--bind-to", "core"]
    if family == "mpich":
        return ["-bind-to", f"core:{threads}"]
    raise ValueError("Launcher sconosciuto: specificare --binding external e la politica del server")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="build/mvm")
    parser.add_argument("--launcher", default="mpiexec")
    parser.add_argument("--launcher-args", default="")
    parser.add_argument("--binding", choices=("auto", "external"), default="auto")
    parser.add_argument(
        "--report-bindings",
        action="store_true",
        help="Registra il binding MPI durante i test preliminari"
    )
    parser.add_argument("--base-sizes", type=positive_list, default=positive_list("512,1024,2048"))
    parser.add_argument("--ratios", type=ratios, default=ratios("1:1,3:1,1:2"))
    parser.add_argument("--ks", type=positive_list, default=positive_list("3,6,8,20,32"))
    parser.add_argument("--configs", type=configurations,
                        default=configurations("1x1:1,1x1:4,1x4:1,2x2:1,4x1:1"))
    parser.add_argument(
        "--kernels",
        default="baseline,simd,specialized,multirow2,multirow4,multirow4_simd,multirow4_simd_blocked,transposed_dot_simd,transposed_dot_simd_multiacc,register_tiled"
    )
    parser.add_argument("--omp-places", choices=("cores", "threads", "sockets"),
                        help="Sovrascrive OMP_PLACES; default: ambiente o cores")
    parser.add_argument("--omp-proc-bind", choices=("close", "spread", "true", "false"),
                        help="Sovrascrive OMP_PROC_BIND; default: ambiente o close")
    parser.add_argument("--generator", choices=("formula", "random"), default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--trials", type=int, default=1, help="Lanci indipendenti per configurazione")
    parser.add_argument("--order-seed", type=int, default=2026)
    parser.add_argument("--max-memory-gib", type=float, default=4.0,
                        help="Limite della memoria complessiva stimata del programma")
    parser.add_argument("--max-total-threads", type=int,
                        help="Risorse assegnate; default CPU logiche accessibili, adatto a un nodo")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--output", default="results/campaign")
    parser.add_argument("--breakdown", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    kernels = args.kernels.split(",")
    if len(kernels) != len(set(kernels)) or any(
            k not in (
                    "baseline",
                    "simd",
                    "specialized",
                    "multirow2",
                    "multirow4",
                    "multirow4_simd",
                    "multirow4_simd_blocked",
                    "transposed_dot_simd",
                    "transposed_dot_simd_multiacc",
                    "register_tiled",
                    "register_tiled_cache",
                    "multirow4_simd_blocked_acc",
                    "transposed_dot_simd_multirow2",
                    "transposed_dot_simd_multirow4"
            )
            for k in kernels
    ):
        parser.error(
            "Kernel ammessi, senza duplicati: "
            "baseline,simd,specialized,multirow2,multirow4,multirow4_simd,multirow4_simd_blocked,transposed_dot_simd,transposed_dot_simd_multiacc,register_tiled,register_tiled_cache,multirow4_simd_blocked_acc,transposed_dot_simd_multirow2,transposed_dot_simd_multirow4"
        )
    if args.reps < 1 or args.warmup < 0 or args.trials < 1 or args.timeout < 1:
        parser.error("reps, trials e timeout devono essere positivi; warmup >= 0")
    if not 0 <= args.seed < 2**64 or not (0 < args.max_memory_gib < float("inf")):
        parser.error("Seed o limite memoria non valido")
    try:
        accessible_cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        accessible_cpus = os.cpu_count() or 1
    budget = args.max_total_threads if args.max_total_threads is not None else accessible_cpus
    if budget < 1:
        parser.error("Il numero massimo di thread deve essere positivo")
    if any(P*Q*t > budget for P, Q, t in args.configs):
        parser.error("Una configurazione supera --max-total-threads; usare le risorse assegnate dal server")

    binary = Path(args.binary).resolve()
    if not binary.is_file():
        parser.error(f"Compilare prima il programma: {binary}")
    launcher = shlex.split(args.launcher)
    extra = shlex.split(args.launcher_args)
    family, version = launcher_family(launcher)
    if args.binding == "auto" and extra:
        parser.error("Con --launcher-args usare --binding external per evitare politiche duplicate")
    if args.binding == "auto" and family == "unknown":
        parser.error("Launcher sconosciuto: usare --binding external e le opzioni del server")

    cases = []
    largest_memory = 0
    for s, (a, b), k, (P, Q, threads), kernel, trial in itertools.product(
            sorted(args.base_sizes), args.ratios, args.ks, args.configs, kernels, range(1, args.trials+1)):
        M, N = a*s, b*s
        if P > M or Q > N:
            parser.error(f"Griglia {P}x{Q} non valida per M={M}, N={N}")
        transpose_extra = P*N*k if kernel in (
            "transposed_dot_simd", "transposed_dot_simd_multiacc",
            "transposed_dot_simd_multirow2", "transposed_dot_simd_multirow4") else 0
        memory = 8*(M*N + P*N*k + (Q+1)*M*k + transpose_extra) + args.reps*32
        largest_memory = max(memory, largest_memory)
        if memory > args.max_memory_gib*2**30:
            parser.error(f"M={M}, N={N}, k={k} supera il limite di memoria ({memory/2**30:.3f} GiB)")
        if max((N+Q-1)//Q*k, (M+P-1)//P*k) > 2**31-1:
            parser.error("Un messaggio MPI supera INT_MAX elementi")
        cases.append((M, N, k, P, Q, threads, kernel, trial))
    random.Random(args.order_seed).shuffle(cases)
    print(f"Campagna: {len(cases)} esecuzioni; {args.reps} ripetizioni + {args.warmup} warmup ciascuna.", flush=True)
    print(f"Massima memoria stimata: {largest_memory/2**30:.3f} GiB; launcher: {family}.", flush=True)
    print("L'ordine dei casi e' mescolato con seed registrato per limitare derive temporali.", flush=True)

    output = Path(args.output).resolve()
    environment = os.environ.copy()
    if args.omp_proc_bind:
        environment["OMP_PROC_BIND"] = args.omp_proc_bind
    else:
        environment.setdefault("OMP_PROC_BIND", "close")
    if args.omp_places:
        environment["OMP_PLACES"] = args.omp_places
    else:
        environment.setdefault("OMP_PLACES", "cores")
    environment["OMP_DYNAMIC"] = "FALSE"

    def command_for(case, label, checking=False):
        M, N, k, P, Q, threads, kernel, trial = case
        mpi_binding = binding_arguments(family, threads, args.binding)

        # Durante la validazione preliminare registra i core assegnati.
        if args.report_bindings and checking and family == "openmpi":
            mpi_binding += ["--report-bindings"]

        command = launcher + extra + mpi_binding + [
            "-n", str(P*Q), str(binary), "--M", str(M), "--N", str(N), "--k", str(k),
            "--P", str(P), "--Q", str(Q), "--threads", str(threads), "--kernel", kernel,
            "--generator", args.generator, "--seed", str(args.seed), "--label", label,
            "--reps", "2" if checking else str(args.reps),
            "--warmup", "1" if checking else str(args.warmup)]
        if checking:
            command.append("--check")
        else:
            command += ["--csv", str(output/"summary.csv"), "--samples", str(output/"samples.csv")]
            if args.breakdown:
                command.append("--breakdown")
        return command

    if args.dry_run:
        for number, case in enumerate(cases[:8], 1):
            print(shlex.join(command_for(case, f"case-{number:05d}")))
        print("Dry-run completato: nessun benchmark eseguito e nessun file creato.")
        return
    if output.exists() and any(output.iterdir()):
        parser.error("La cartella di output contiene gia' risultati: scegliere un nome nuovo")
    output.mkdir(parents=True, exist_ok=True)
    logs = output/"logs"
    logs.mkdir()
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "arguments": vars(args), "binary": str(binary),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "launcher_family": family, "launcher_version": version,
        "accessible_logical_cpus": accessible_cpus, "thread_budget": budget,
        "environment": {key: value for key, value in environment.items()
                        if key.startswith("OMP_") or key in ("SLURM_JOB_ID", "SLURM_CPUS_PER_TASK")},
        "measurement": "mean of per-invocation process maxima; Bcast + OpenMP + Reduce",
        "cases": cases, "status": "running", "completed_cases": 0,
        "coverage_complete": {3,6,8,20,32}.issubset(args.ks) and len(args.base_sizes) >= 2,
    }
    metadata_path = output/"metadata.json"

    def save_metadata():
        metadata_path.write_text(json.dumps(metadata, indent=2)+"\n")

    def execute(command, name):
        (logs/f"{name}.command.txt").write_text(shlex.join(command)+"\n")
        with (logs/f"{name}.log").open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                    env=environment, timeout=args.timeout)
        if result.returncode:
            raise RuntimeError(f"Esecuzione fallita: leggere {logs/f'{name}.log'}")

    save_metadata()
    try:
        inspector = Path(__file__).with_name("inspect_server.sh")
        inspection = subprocess.run(["bash", str(inspector)], capture_output=True,
                                    text=True, timeout=45)
        (output/"server_info.txt").write_text(inspection.stdout+inspection.stderr)
        # Piccoli test su ogni configurazione/kernel prima dei benchmark grandi.
        for P, Q, threads in args.configs:
            for kernel in kernels:
                case = (2*P+1, 3*Q+1, 13, P, Q, threads, kernel, 0)
                name = f"validation-{P}x{Q}-t{threads}-{kernel}"
                execute(command_for(case, name, checking=True), name)
        for number, case in enumerate(cases, 1):
            label = f"case-{number:05d}-trial-{case[-1]}"
            print(f"[{number}/{len(cases)}] M={case[0]} N={case[1]} k={case[2]} "
                  f"grid={case[3]}x{case[4]} thread={case[5]} kernel={case[6]}", flush=True)
            execute(command_for(case, label), label)
            metadata["completed_cases"] = number
            save_metadata()
        metadata["status"] = "complete"
        print(f"PASS: risultati in {output}", flush=True)
    except (Exception, KeyboardInterrupt) as error:
        metadata["status"] = "failed"
        metadata["error"] = str(error)
        raise
    finally:
        save_metadata()


if __name__ == "__main__":
    main()
