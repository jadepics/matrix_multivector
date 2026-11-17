import argparse
import csv
import math
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

"""Controlli funzionali reali su MPI, compresi CSV, griglie e casi invalidi."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="build/mvm")
    parser.add_argument("--launcher", default="mpiexec")
    parser.add_argument("--launcher-args", default="")
    parser.add_argument("--timeout", type=int, default=45)
    args = parser.parse_args()
    binary = str(Path(args.binary).resolve())
    launcher = shlex.split(args.launcher) + shlex.split(args.launcher_args)
    environment = os.environ.copy()
    # Questi test verificano la correttezza; non sono misure di performance.
    environment.setdefault("OMP_PROC_BIND", "false")

    count = 0
    with tempfile.TemporaryDirectory(prefix="mvm-tests-") as temporary:
        summary = Path(temporary) / "summary.csv"
        samples = Path(temporary) / "samples.csv"
        checksums = {}

        def run(P, Q, parameters, success=True):
            nonlocal count
            command = launcher + ["-n", str(P*Q), binary, "--P", str(P), "--Q", str(Q)] + parameters
            result = subprocess.run(command, text=True, capture_output=True,
                                    env=environment, timeout=args.timeout)
            count += 1
            if (result.returncode == 0) != success:
                raise RuntimeError(f"Esito inatteso: {shlex.join(command)}\n{result.stdout}\n{result.stderr}")
            if success and "Validazione seriale: PASS" not in result.stderr:
                raise RuntimeError(f"Validazione assente: {result.stdout}\n{result.stderr}")

        for generator in ("formula", "random"):
            for kernel in (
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
            ):
                for k in (1, 3, 6, 8, 13, 20, 32, 33):
                    for P, Q in ((1, 1), (2, 3)):
                        label = f"{generator}-{kernel}-{k}-{P}x{Q}"
                        run(P, Q, ["--M", "7", "--N", "10", "--k", str(k),
                            "--kernel", kernel, "--generator", generator, "--seed", "42",
                            "--threads", "2", "--reps", "3", "--warmup", "1", "--check",
                            "--csv", str(summary), "--samples", str(samples), "--label", label])
        # Un rank puo' avere meno di 2/4 righe oppure un gruppo incompleto.
        for kernel in ("multirow2", "multirow4", "multirow4_simd",
                       "multirow4_simd_blocked", "transposed_dot_simd",
                       "transposed_dot_simd_multiacc", "register_tiled",
                       "register_tiled_cache", "multirow4_simd_blocked_acc",
                       "transposed_dot_simd_multirow2", "transposed_dot_simd_multirow4"):
            for M in (1, 2, 3, 5, 9):
                run(
                1, 2,
            [
                    "--M", str(M),
                    "--N", "5",
                    "--k", "13",
                    "--kernel", kernel,
                    "--threads", "2",
                    "--reps", "2",
                    "--warmup", "0",
                    "--check"
                    ]
            )
        # Attraversa il confine definitivo BLOCK_N=256 nei blocchi MPI.
        # k=33 attraversa BLOCK_K=32; verificare anche XT su diverse griglie.
        for M, N, k in ((9, 515, 17), (10, 520, 33)):
            run(2, 2, ["--M", str(M), "--N", str(N), "--k", str(k),
                       "--kernel", "multirow4_simd_blocked", "--generator", "random",
                       "--threads", "2", "--reps", "2", "--warmup", "1", "--check"])
        for P, Q in ((1, 4), (4, 1), (2, 2)):
            run(P, Q, ["--M", "7", "--N", "11", "--k", "65", "--threads", "1",
                        "--reps", "2", "--warmup", "0", "--check", "--breakdown"])
        # Controlliamo con MPI 2D anche il percorso XT del nuovo kernel,
        # gruppi di 3 o 4 somme e code con k=5/7/9/33/65.
        for k in (3, 4, 5, 7, 9, 33, 65):
            run(2, 3, ["--M", "11", "--N", "260", "--k", str(k),
                       "--kernel", "transposed_dot_simd_multiacc",
                       "--threads", "2", "--reps", "2", "--warmup", "1", "--check"])
        # Un oracolo esplicito riprende esattamente il precedente esempio didattico.
        for P, Q in ((1, 1), (1, 4), (3, 1), (3, 2)):
            run(P, Q, ["--M", "3", "--N", "4", "--k", "3", "--generator", "example",
                        "--threads", "1", "--reps", "2", "--check"])
        run(1, 1, ["--M", "1", "--N", "1", "--k", "1", "--reps", "2", "--check"])

        # Gli errori devono terminare tutti i processi, senza blocchi collettivi.
        for P, Q, parameters in (
            (1, 1, ["--M", "0"]),
            (1, 1, ["--k", "0"]),
            (1, 1, ["--reps", "0"]),
            (1, 1, ["--threads", "-1"]),
            (1, 1, ["--rtol", "nan"]),
            (4, 1, ["--M", "2"]),
            (1, 1, ["--P", "2"]),
            (1, 1, ["--M", "1", "--N", "2147483648", "--k", "1"]),
            (1, 1, ["--M", "1000", "--N", "1000", "--k", "32", "--check",
                    "--check-max-flops", "1"]),
            (1, 1, ["--generator", "example"]),
        ):
            run(P, Q, parameters, success=False)

        with summary.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        with samples.open(newline="") as stream:
            raw = list(csv.DictReader(stream))
        if len(rows) != 448 or len(raw) != 448*3:
            raise RuntimeError("Numero di righe CSV errato")
        for row in rows:
            if (
                    row["kernel"] in ("multirow2", "multirow4", "multirow4_simd",
                                      "multirow4_simd_blocked", "transposed_dot_simd",
                                      "transposed_dot_simd_multiacc")
                    and row["implementation"] != row["kernel"]
            ):
                raise RuntimeError(
                    "CSV non distingue correttamente le varianti multirow e Transposed Dot"
                )
            times = [float(item["total_max_s"]) for item in raw if item["label"] == row["label"]]
            mean = sum(times)/len(times)
            if not math.isclose(mean, float(row["mean_s"]), rel_tol=1e-14):
                raise RuntimeError("La media nel CSV non coincide con quella dei campioni")
            flops = 2*int(row["M"])*int(row["N"])*int(row["k"])
            if not math.isclose(flops/mean/1e9, float(row["gflops"]), rel_tol=1e-14):
                raise RuntimeError("GFLOPS errati")
            if row["validation"] != "pass":
                raise RuntimeError("Test non validato")
            key = row["generator"], row["k"]
            checksum = float(row["checksum"])
            if key in checksums and not math.isclose(checksum, checksums[key], abs_tol=1e-10, rel_tol=1e-10):
                raise RuntimeError("L'input o il risultato dipendono dalla griglia/kernel")
            checksums[key] = checksum

        incompatible = Path(temporary)/"wrong.csv"
        incompatible.write_text("incompatible_header\n")
        run(1, 1, ["--M", "3", "--N", "4", "--k", "3", "--csv", str(incompatible)], success=False)
    print(f"PASS: {count} lanci MPI; k richiesti e generici, griglie, oracolo, errori e CSV.")


if __name__ == "__main__":
    main()
