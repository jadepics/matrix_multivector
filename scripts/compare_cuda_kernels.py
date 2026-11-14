#!/usr/bin/env python3
"""Campagna comparativa CUDA FP64: baseline, Block per row e Shared tiled.

Un unico lancio esegue le matrici quadrate/rettangolari e tutti i k scelti.
Ogni kernel mantiene i parametri fissati mediante tuning: 256, 512 e 16x4x32.
Misure: CUDA Events per kernel/H2D/D2H e MPI_Wtime per il totale, come in mvm.
Richiede soltanto Python 3 standard library. Esegue P=Q=1 sulla stessa GPU.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import sys


KERNELS = ("cuda_baseline", "cuda_block_per_row", "cuda_shared_tiled")
CONFIG = {
    "cuda_baseline": ("--cuda-threads", "256"),
    "cuda_block_per_row": ("--cuda-threads", "512"),
    "cuda_shared_tiled": ("--cuda-tile-m", "16", "--cuda-tile-n", "32",
                          "--cuda-tile-k", "4"),
}
FULL_SHAPES = ((256, 256), (512, 512), (1024, 1024), (2048, 2048),
               (4096, 4096), (8192, 8192), (1024, 4096), (4096, 1024),
               (2048, 8192), (8192, 2048))
QUICK_SHAPES = ((256, 256), (1024, 1024), (1024, 2048))
FULL_K = (3, 6, 8, 13, 20, 32, 37)
QUICK_K = (3, 8, 32)
METRICS = ("total_max_s", "cuda_kernel_max_s", "cuda_h2d_max_s",
           "cuda_d2h_max_s", "bcast_max_s", "compute_max_s", "reduce_max_s")


def positive(value):
    try:
        number = int(value)
        if number > 0:
            return number
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Serve un intero positivo")


def nonnegative(value):
    try:
        number = int(value)
        if number >= 0:
            return number
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Serve un intero non negativo")


def parse_ks(value):
    try:
        values = tuple(int(piece.strip()) for piece in value.split(","))
    except ValueError as exc:
        raise ValueError("--k-values deve contenere interi separati da virgole") from exc
    if not values or any(k < 1 for k in values) or len(set(values)) != len(values):
        raise ValueError("--k-values: valori positivi senza duplicati")
    return values


def parse_shapes(value):
    shapes = []
    for part in value.split(","):
        match = re.fullmatch(r"\s*([1-9]\d*)[xX]([1-9]\d*)\s*", part)
        if not match:
            raise ValueError("--shapes richiede MxN,MxN (esempio: 256x256,1024x4096)")
        shapes.append((int(match[1]), int(match[2])))
    if len(shapes) != len(set(shapes)):
        raise ValueError("--shapes contiene matrici duplicate")
    return tuple(shapes)


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows, columns):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    temp.replace(path)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def finite_float(value, label, strictly_positive=False):
    number = float(value)
    if not math.isfinite(number) or (strictly_positive and number <= 0):
        raise ValueError(f"{label}: valore numerico non valido {value!r}")
    return number


def median(values):
    return statistics.median(values)


def stdev(values):
    return statistics.stdev(values) if len(values) >= 2 else 0.0


def percentile_nearest(values, percentage):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * percentage) - 1)]


def flops(m, n, k):
    return 2 * m * n * k


def kernel_command(binary, m, n, k, kernel, device, seed, reps, warmup,
                   label, summary=None, samples=None, check=False, check_limit=100_000_000):
    command = [str(binary), "--M", str(m), "--N", str(n), "--k", str(k),
               "--P", "1", "--Q", "1", "--threads", "1",
               "--kernel", kernel, *CONFIG[kernel], "--cuda-device", str(device),
               "--generator", "random", "--seed", str(seed),
               "--warmup", str(warmup), "--reps", str(reps), "--label", label,
               "--breakdown"]
    if summary is not None:
        command += ["--csv", str(summary)]
    if samples is not None:
        command += ["--samples", str(samples)]
    if check:
        command += ["--check", "--check-max-flops", str(check_limit)]
    return command


def capture_optional(command, timeout=15):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        return {"command": command, "exit_code": result.returncode,
                "output": (result.stdout + result.stderr).strip()[:6000]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": command, "error": str(exc)}


def inspect_hardware(binary):
    return {"timestamp_utc": now_utc(), "hostname": platform.node(),
            "platform": platform.platform(), "python": sys.version,
            "binary": str(binary), "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "nvidia_smi": capture_optional(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version",
                                             "--format=csv,noheader"]),
            "nvidia_smi_full": capture_optional(["nvidia-smi", "-L"]),
            "git_commit": capture_optional(["git", "-C", str(binary.parent.parent), "rev-parse", "HEAD"])}


def run_process(command, timeout, logfile):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        logfile.write_text("COMMAND: " + " ".join(command) + "\nTIMEOUT\n" +
                           str(exc), encoding="utf-8")
        raise RuntimeError(f"Timeout: {logfile}") from exc
    except OSError as exc:
        logfile.write_text("COMMAND: " + " ".join(command) + "\nERROR: " + str(exc),
                           encoding="utf-8")
        raise RuntimeError(f"Impossibile avviare il processo: {logfile}") from exc
    logfile.write_text("COMMAND: " + " ".join(command) + "\nRETURN CODE: " +
                       str(result.returncode) + "\nSTDOUT:\n" + result.stdout +
                       "\nSTDERR:\n" + result.stderr, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"mvm e' fallito (exit {result.returncode}): {logfile}")
    return result


def verify_files(summary_path, samples_path, m, n, k, kernel, reps, expected_label):
    summary = read_csv(summary_path)
    samples = read_csv(samples_path)
    if len(summary) != 1 or len(samples) != reps:
        raise ValueError(f"CSV incompleto: {summary_path}, {samples_path}")
    entry = summary[0]
    for row in [entry, *samples]:
        if any(row[key] != expected for key, expected in
               (("label", expected_label), ("M", str(m)), ("N", str(n)),
                ("k", str(k)), ("kernel", kernel))):
            raise ValueError(f"Identita' del campione incoerente: {samples_path}")
    if entry["validation"] != "not_checked":
        raise ValueError("Le misure devono essere senza --check: validazioni separate")
    if sorted(int(row["repetition"]) for row in samples) != list(range(1, reps+1)):
        raise ValueError(f"Ripetizioni mancanti: {samples_path}")
    expected_threads = 64 if kernel == "cuda_shared_tiled" else (512 if kernel == "cuda_block_per_row" else 256)
    for row in [entry, *samples]:
        if int(row["cuda_threads"]) != expected_threads:
            raise ValueError(f"Thread CUDA inattesi in {samples_path}")
    for row in samples:
        for name in METRICS:
            finite_float(row[name], name, name in ("total_max_s", "cuda_kernel_max_s"))
    finite_float(entry["checksum"], "checksum")
    return entry, samples


def run_id(m, n, k, trial, kernel):
    return f"M{m}_N{n}_k{k}_trial{trial}_{kernel}"


def prepare_campaign(args, binary, shapes, ks):
    return {"format_version": 1, "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "binary": str(binary), "preset": args.preset, "shapes": [list(x) for x in shapes],
            "k_values": list(ks), "trials": args.trials, "reps": args.reps,
            "warmup": args.warmup, "device": args.device, "seed": args.seed,
            "timeout": args.timeout, "check_limit_flops": args.check_limit_flops,
            "kernel_configuration": CONFIG, "kernels": KERNELS}


def preflight_cases(ks):
    # Controlla anche k=1,7,65 e dimensioni irregolari, oltre a tutti i k del benchmark.
    test_ks = sorted(set(ks) | {1, 7, 37, 65})
    return [(17, 19, k) for k in test_ks] + [(257, 259, k) for k in test_ks]


def validation_specs(shapes, ks, threshold):
    # La verifica seriale e' fuori dal benchmark; dimensioni grandi sono coperte
    # dal preflight e dal confronto dei checksum (quest'ultimo NON e' un oracolo).
    cases = [((m, n, k), "campaign") for m, n in shapes for k in ks
             if flops(m, n, k) <= threshold]
    cases += [((m, n, k), "preflight") for m, n, k in preflight_cases(ks)]
    return cases


def validate_cases(args, binary, output, shapes, ks):
    logs = output / "validation_logs"
    logs.mkdir(exist_ok=True)
    records = []
    specs = validation_specs(shapes, ks, args.check_limit_flops)
    total = len(specs) * len(KERNELS)
    nrun = 0
    for ((m, n, k), category) in specs:
        for kernel in KERNELS:
            nrun += 1
            name = f"{category}_M{m}_N{n}_k{k}_{kernel}"
            ok_path = logs / f"{name}.ok.json"
            log_path = logs / f"{name}.log"
            command = kernel_command(binary, m, n, k, kernel, args.device, args.seed,
                                     2, 1, name, check=True,
                                     check_limit=max(args.check_limit_flops, flops(m,n,k)))
            if ok_path.exists():
                record = json.loads(ok_path.read_text(encoding="utf-8"))
                if record.get("command") != command or record.get("status") != "pass":
                    raise RuntimeError(f"Validazione precedentemente salvata incompatibile: {ok_path}")
            else:
                result = run_process(command, args.timeout, log_path)
                if "Validazione seriale: PASS" not in result.stderr:
                    raise RuntimeError(f"Manca la conferma di validazione: {log_path}")
                record = {"category": category, "M": m, "N": n, "k": k, "kernel": kernel,
                          "status": "pass", "command": command, "log": str(log_path)}
                write_json_atomic(ok_path, record)
            records.append({key: record[key] for key in
                            ("category", "M", "N", "k", "kernel", "status", "log")})
            if nrun % 12 == 0 or nrun == total:
                print(f"  Verifica correttezza: {nrun}/{total}", flush=True)
    write_csv(output / "validations.csv", records,
              ("category", "M", "N", "k", "kernel", "status", "log"))
    return {(m, n, k) for (m, n, k), category in specs if category == "campaign"}


def trial_record(m, n, k, kernel, trial, summary, samples, paths):
    t_total = [finite_float(r["total_max_s"], "total_max_s", True) for r in samples]
    t_kernel = [finite_float(r["cuda_kernel_max_s"], "cuda_kernel_max_s", True) for r in samples]
    h2d = [finite_float(r["cuda_h2d_max_s"], "cuda_h2d_max_s") for r in samples]
    d2h = [finite_float(r["cuda_d2h_max_s"], "cuda_d2h_max_s") for r in samples]
    operations = flops(m, n, k)
    result = {"M": m, "N": n, "k": k, "shape": f"{m}x{n}", "kernel": kernel,
              "trial": trial, "flops": operations,
              "kernel_median_s": median(t_kernel), "kernel_mean_s": statistics.mean(t_kernel),
              "kernel_min_s": min(t_kernel), "kernel_p95_s": percentile_nearest(t_kernel, .95),
              "kernel_stdev_s": stdev(t_kernel),
              "total_median_s": median(t_total), "total_mean_s": statistics.mean(t_total),
              "total_p95_s": percentile_nearest(t_total, .95), "total_stdev_s": stdev(t_total),
              "h2d_median_s": median(h2d), "d2h_median_s": median(d2h),
              "compute_median_s": median([float(r["compute_max_s"]) for r in samples]),
              "bcast_median_s": median([float(r["bcast_max_s"]) for r in samples]),
              "reduce_median_s": median([float(r["reduce_max_s"]) for r in samples]),
              "kernel_gflops": operations / median(t_kernel) / 1e9,
              "total_gflops": operations / median(t_total) / 1e9,
              "mvm_gflops_mean": float(summary["gflops"]),
              "preprocess_s": float(summary["preprocess_max_s"]),
              "memory_total_mib": float(summary["memory_total_mib"]),
              "memory_max_rank_mib": float(summary["memory_max_rank_mib"]),
              "checksum": float(summary["checksum"]),
              "cuda_threads": int(summary["cuda_threads"]),
              "sample_csv": str(paths["samples"]), "summary_csv": str(paths["summary"]),
              "log_file": str(paths["log"]), "validation": "not_checked"}
    return result


def summarize_trials(trial_rows, validated):
    by_case = {}
    for item in trial_rows:
        by_case.setdefault((item["M"], item["N"], item["k"], item["kernel"]), []).append(item)
    results = []
    for (m, n, k, kernel), items in sorted(by_case.items()):
        kernel_times = [item["kernel_median_s"] for item in items]
        total_times = [item["total_median_s"] for item in items]
        operations = flops(m, n, k)
        output = {"M": m, "N": n, "shape": f"{m}x{n}", "k": k, "kernel": kernel,
                  "trials": len(items), "flops": operations,
                  "kernel_median_s": median(kernel_times),
                  "kernel_trials_stdev_s": stdev(kernel_times),
                  "kernel_min_trial_median_s": min(kernel_times),
                  "kernel_max_trial_median_s": max(kernel_times),
                  "total_median_s": median(total_times),
                  "total_trials_stdev_s": stdev(total_times),
                  "h2d_median_s": median([item["h2d_median_s"] for item in items]),
                  "d2h_median_s": median([item["d2h_median_s"] for item in items]),
                  "compute_median_s": median([item["compute_median_s"] for item in items]),
                  "bcast_median_s": median([item["bcast_median_s"] for item in items]),
                  "reduce_median_s": median([item["reduce_median_s"] for item in items]),
                  "preprocess_median_s": median([item["preprocess_s"] for item in items]),
                  "memory_total_mib": median([item["memory_total_mib"] for item in items]),
                  "checksum": median([item["checksum"] for item in items]),
                  "cuda_threads": items[0]["cuda_threads"],
                  "validation": "serial_pass" if (m, n, k) in validated else "preflight_only"}
        output["kernel_gflops"] = operations / output["kernel_median_s"] / 1e9
        output["total_gflops"] = operations / output["total_median_s"] / 1e9
        output["gpu_phases_sum_s"] = (output["h2d_median_s"] + output["kernel_median_s"] +
                                      output["d2h_median_s"])
        output["kernel_gpu_phase_pct"] = (100 * output["kernel_median_s"] /
                                           output["gpu_phases_sum_s"])
        results.append(output)
    return results


def comparisons(aggregate_rows, trial_rows):
    by_case = {}
    for row in aggregate_rows:
        by_case.setdefault((row["M"], row["N"], row["k"]), {})[row["kernel"]] = row
    trial_map = {(row["M"], row["N"], row["k"], row["trial"], row["kernel"]): row
                 for row in trial_rows}
    output = []
    for (m, n, k), kernels in sorted(by_case.items()):
        if set(kernels) != set(KERNELS):
            raise ValueError(f"Confronto incompleto per {m}x{n} k={k}")
        base = kernels["cuda_baseline"]
        block = kernels["cuda_block_per_row"]
        shared = kernels["cuda_shared_tiled"]
        best = min(KERNELS, key=lambda name: kernels[name]["kernel_median_s"])
        checksums = [kernels[name]["checksum"] for name in KERNELS]
        checksum_diff = max(checksums) - min(checksums)
        checksum_relative = checksum_diff / max(1.0, *(abs(x) for x in checksums))
        if checksum_relative > 1e-8:
            raise ValueError(f"Checksum diversi per {m}x{n} k={k}: {checksums}")
        paired = {}
        count = len([x for x in trial_rows if x["M"] == m and x["N"] == n and x["k"] == k and
                     x["kernel"] == "cuda_baseline"])
        for name, reference, contender in (
            ("block_vs_baseline", "cuda_baseline", "cuda_block_per_row"),
            ("shared_vs_baseline", "cuda_baseline", "cuda_shared_tiled"),
            ("shared_vs_block", "cuda_block_per_row", "cuda_shared_tiled"),
        ):
            ratios = [trial_map[(m,n,k,t,reference)]["kernel_median_s"] /
                      trial_map[(m,n,k,t,contender)]["kernel_median_s"]
                      for t in range(1, count+1)]
            paired[name] = median(ratios)
        row = {"M": m, "N": n, "shape": f"{m}x{n}", "k": k,
               "fastest_kernel": best,
               "baseline_kernel_ms": base["kernel_median_s"]*1e3,
               "block_kernel_ms": block["kernel_median_s"]*1e3,
               "shared_kernel_ms": shared["kernel_median_s"]*1e3,
               "baseline_kernel_gflops": base["kernel_gflops"],
               "block_kernel_gflops": block["kernel_gflops"],
               "shared_kernel_gflops": shared["kernel_gflops"],
               "baseline_total_ms": base["total_median_s"]*1e3,
               "block_total_ms": block["total_median_s"]*1e3,
               "shared_total_ms": shared["total_median_s"]*1e3,
               "block_speedup_vs_baseline": base["kernel_median_s"]/block["kernel_median_s"],
               "shared_speedup_vs_baseline": base["kernel_median_s"]/shared["kernel_median_s"],
               "shared_speedup_vs_block": block["kernel_median_s"]/shared["kernel_median_s"],
               "block_paired_speedup": paired["block_vs_baseline"],
               "shared_paired_speedup": paired["shared_vs_baseline"],
               "shared_paired_speedup_vs_block": paired["shared_vs_block"],
               "checksum_relative_gap": checksum_relative,
               "validation": base["validation"]}
        output.append(row)
    return output


def geometric_mean(values):
    return math.exp(statistics.mean(math.log(value) for value in values))



def write_svg_line_chart(path, title, xlabels, series, y_label, reference=None):
    """Grafici SVG offline senza matplotlib e senza dipendenze aggiuntive."""
    width, height = 960, 480
    left, right, top, bottom = 105, 50, 70, 78
    pw, ph = width-left-right, height-top-bottom
    all_values = [value for _, values, _ in series for value in values]
    if reference is not None:
        all_values.append(reference)
    vmax = max(all_values) * 1.12 if all_values else 1.0
    if vmax <= 0:
        vmax = 1.0
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 480">',
             '<rect width="960" height="480" fill="white"/>',
             f'<text x="105" y="36" font-family="sans-serif" font-size="22" font-weight="bold">{title}</text>',
             f'<text x="105" y="55" font-family="sans-serif" font-size="13" fill="#52525b">{y_label} · Meno e meglio per i tempi; piu e meglio per GFLOPS/speedup</text>']
    for tick in range(6):
        y=top+ph*(1-tick/5)
        value=vmax*tick/5
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-family="sans-serif" font-size="12" fill="#52525b">{value:.2f}</text>')
    lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}" stroke="#71717a"/>')
    lines.append(f'<line x1="{left}" y1="{top+ph}" x2="{width-right}" y2="{top+ph}" stroke="#71717a"/>')
    def at_x(idx):
        return left+pw*(idx/(len(xlabels)-1) if len(xlabels)>1 else .5)
    def at_y(val):
        return top+ph*(1-val/vmax)
    for i,label in enumerate(xlabels):
        lines.append(f'<text x="{at_x(i):.1f}" y="{top+ph+24}" text-anchor="middle" font-family="sans-serif" font-size="14">{label}</text>')
    lines.append(f'<text x="{left+pw/2:.1f}" y="{height-16}" text-anchor="middle" font-family="sans-serif" font-size="15">k (numero di vettori)</text>')
    if reference is not None:
        y=at_y(reference)
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#777" stroke-dasharray="5 5"/>')
    for idx,(name,values,color) in enumerate(series):
        coords = ' '.join(f'{at_x(i):.1f},{at_y(value):.1f}' for i,value in enumerate(values))
        lines.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3"/>')
        for i,value in enumerate(values):
            lines.append(f'<circle cx="{at_x(i):.1f}" cy="{at_y(value):.1f}" r="4" fill="{color}"/>')
        legend_x=left+idx*260
        lines.append(f'<line x1="{legend_x}" y1="{height-50}" x2="{legend_x+24}" y2="{height-50}" stroke="{color}" stroke-width="4"/>')
        lines.append(f'<text x="{legend_x+32}" y="{height-45}" font-family="sans-serif" font-size="13">{name}</text>')
    lines.append('</svg>')
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def make_graphs(pairs, output):
    folder=output/'graphs'
    folder.mkdir(exist_ok=True)
    by_shape={}
    for row in pairs:
        by_shape.setdefault(row['shape'], []).append(row)
    colors=('#2563eb','#ea580c','#15803d')
    for shape,rows in by_shape.items():
        rows.sort(key=lambda r:r['k'])
        klabels=[str(row['k']) for row in rows]
        time_series=[(name,[row[field] for row in rows],color) for name,field,color in (
            ('Baseline', 'baseline_kernel_ms',colors[0]),
            ('Block per row','block_kernel_ms',colors[1]),
            ('Shared tiled','shared_kernel_ms',colors[2]))]
        gflops_series=[(name,[row[field] for row in rows],color) for name,field,color in (
            ('Baseline','baseline_kernel_gflops',colors[0]),
            ('Block per row','block_kernel_gflops',colors[1]),
            ('Shared tiled','shared_kernel_gflops',colors[2]))]
        speedup_series=[('Block / Baseline', [row['block_speedup_vs_baseline'] for row in rows],colors[1]),
                        ('Shared / Baseline',[row['shared_speedup_vs_baseline'] for row in rows],colors[2])]
        write_svg_line_chart(folder/f'{shape}_times.svg', f'Tempi kernel · {shape}',
                             klabels,time_series,'millisecondi')
        write_svg_line_chart(folder/f'{shape}_gflops.svg', f'GFLOPS kernel · {shape}',
                             klabels,gflops_series,'GFLOPS')
        write_svg_line_chart(folder/f'{shape}_speedups.svg', f'Speedup vs baseline · {shape}',
                             klabels,speedup_series,'speedup (×)',reference=1.0)

def make_report(spec, aggregated, pairs, output):
    winners = {name: sum(r["fastest_kernel"] == name for r in pairs) for name in KERNELS}
    groups = [("block / baseline", "block_speedup_vs_baseline"),
              ("shared / baseline", "shared_speedup_vs_baseline"),
              ("shared / block", "shared_speedup_vs_block")]
    lines = ["# Campagna CUDA FP64 — confronto tre kernel", "",
             f"- Data UTC report: {now_utc()}",
             f"- Matrici: {len(spec['shapes'])} forme (quadrate, larghe e alte)",
             f"- k: {', '.join(map(str, spec['k_values']))}",
             f"- Repliche per caso: {spec['trials']} lanci indipendenti × {spec['reps']} campioni",
             "- Metriche: CUDA Events kernel/H2D/D2H; MPI_Wtime total/bcast/compute/reduce",
             "- Configurazioni: baseline 256 thread; block-per-row 512 thread; "
             "shared tiled BM16×BK4×BN32 (64 thread)",
             "- A GPU: copia iniziale fuori dalle misure; a ogni ripetizione X H2D e Y D2H",
             "- GFLOPS kernel = 2×M×N×k / tempo mediano kernel CUDA Events / 10⁹",
             "- GFLOPS totale = 2×M×N×k / tempo mediano end-to-end MPI / 10⁹",
             "- Valori aggregati: mediana delle mediane delle repliche indipendenti",
             "- Le verifiche seriali sono state eseguite solo per i casi sotto la soglia impostata;",
             "  per gli altri casi i preflight piccoli e il checksum NON provano la correttezza completa.",
             "", "## Risultati aggregati", "",
             f"Casi M×N×k: **{len(pairs)}**. Kernel migliore per tempo CUDA Events: " +
             ", ".join(f"{name} {winners[name]}" for name in KERNELS) + ".", "",
             "Media geometrica degli speedup (tutti i casi con peso uguale):", ""]
    for label, key in groups:
        lines.append(f"- {label}: **{geometric_mean([r[key] for r in pairs]):.4f}×**")
    lines += ["", "| M×N | k | Baseline ms | Block ms | Shared ms | "
              "GFLOPS shared | Migliore | Validazione |",
              "|---|---:|---:|---:|---:|---:|---|---|"]
    for r in pairs:
        lines.append(f"| {r['shape']} | {r['k']} | {r['baseline_kernel_ms']:.4f} | "
                     f"{r['block_kernel_ms']:.4f} | {r['shared_kernel_ms']:.4f} | "
                     f"{r['shared_kernel_gflops']:.2f} | {r['fastest_kernel']} | "
                     f"{r['validation']} |")
    lines += ["", "## File disponibili", "",
              "- `comparison.csv`: una riga per M,N,k, tempi e GFLOPS per kernel, speedup",
              "- `aggregated.csv`: una riga per M,N,k,kernel; tempi di tutte le fasi e GFLOPS",
              "- `trials.csv`: una riga per lancio indipendente; dispersione e tempi",
              "- `all_samples.csv`: una riga per ripetizione, con GFLOPS del kernel e del totale",
              "- `validations.csv`: esiti delle verifiche seriali effettivamente eseguite",
              "- `runs/`: CSV originali e log per ogni lancio, utili per la replicabilità",
              "- `graphs/`: grafici SVG offline (tempi, GFLOPS, speedup) per ciascuna matrice",
              "- `hardware.json` e `campaign.json`: GPU, ambiente, binario e protocollo", "",
              "**Nota**: la velocità del solo kernel non include trasferimenti, allocazioni o "
              "comunicazioni MPI. Il tempo totale misurato non comprende la preparazione iniziale "
              "di A e la sua copia GPU: questa si trova separatamente in `preprocess_median_s`.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def generate_outputs(spec, output, shapes, ks, validated):
    trial_rows = []
    sample_rows = []
    for m, n in shapes:
        for k in ks:
            for trial in range(1, spec["trials"]+1):
                for kernel in KERNELS:
                    name = run_id(m,n,k,trial,kernel)
                    paths = {"summary": output / "runs" / f"{name}_summary.csv",
                             "samples": output / "runs" / f"{name}_samples.csv",
                             "log": output / "runs" / f"{name}.log"}
                    header, samples = verify_files(paths["summary"], paths["samples"],
                                                    m,n,k,kernel,spec["reps"],name)
                    trial_rows.append(trial_record(m,n,k,kernel,trial,header,samples,paths))
                    for raw in samples:
                        item = {"case_id": name, "trial": trial, **raw}
                        item["kernel_gflops"] = flops(m,n,k)/float(raw["cuda_kernel_max_s"])/1e9
                        item["total_gflops"] = flops(m,n,k)/float(raw["total_max_s"])/1e9
                        sample_rows.append(item)
    aggregated = summarize_trials(trial_rows, validated)
    paired = comparisons(aggregated, trial_rows)
    write_csv(output / "trials.csv", trial_rows, list(trial_rows[0]))
    write_csv(output / "aggregated.csv", aggregated, list(aggregated[0]))
    write_csv(output / "comparison.csv", paired, list(paired[0]))
    write_csv(output / "all_samples.csv", sample_rows, list(sample_rows[0]))
    write_json_atomic(output / "summary.json", {
        "cases": len(paired), "runs": len(trial_rows), "samples": len(sample_rows),
        "winner_counts": {kernel: sum(row["fastest_kernel"] == kernel for row in paired)
                          for kernel in KERNELS},
        "geometric_mean_speedups": {
            key: geometric_mean([row[key] for row in paired]) for key in
            ("block_speedup_vs_baseline", "shared_speedup_vs_baseline",
             "shared_speedup_vs_block")},
        "max_checksum_relative_gap": max(row["checksum_relative_gap"] for row in paired),
        "full_serial_validated_cases": len(validated),
        "preflight_only_cases": len(paired)-len(validated)})
    make_graphs(paired, output)
    make_report(spec, aggregated, paired, output)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--binary", type=Path, required=True, help="Eseguibile mvm compilato CUDA")
    parser.add_argument("--output", type=Path, default=Path("results/cuda_kernel_comparison"))
    parser.add_argument("--preset", choices=("full", "quick"), default="full")
    parser.add_argument("--shapes", help="Sostituisce le matrici predefinite: 256x256,1024x4096,...")
    parser.add_argument("--k-values", help="Sostituisce i k predefiniti: 3,6,8,13,20,32,37")
    parser.add_argument("--trials", type=positive, help="Lanci indipendenti per combinazione")
    parser.add_argument("--reps", type=positive, help="Campioni misurati per lancio")
    parser.add_argument("--warmup", type=nonnegative, help="Warmup per lancio")
    parser.add_argument("--device", type=nonnegative, default=0)
    parser.add_argument("--seed", type=nonnegative, default=1)
    parser.add_argument("--timeout", type=positive, default=600, help="Timeout per esecuzione di mvm, secondi")
    parser.add_argument("--check-limit-flops", type=positive, default=100_000_000,
                        help="Esegue anche il seriale completo sui casi con FLOP <= soglia")
    parser.add_argument("--resume", action="store_true", help="Riprende una campagna interrotta, senza sovrascrivere i run completati")
    parser.add_argument("--dry-run", action="store_true", help="Stampa la campagna senza eseguirla")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.trials = args.trials if args.trials is not None else (5 if args.preset == "full" else 2)
    args.reps = args.reps if args.reps is not None else (20 if args.preset == "full" else 5)
    args.warmup = args.warmup if args.warmup is not None else (3 if args.preset == "full" else 1)
    try:
        shapes = parse_shapes(args.shapes) if args.shapes else (FULL_SHAPES if args.preset == "full" else QUICK_SHAPES)
        ks = parse_ks(args.k_values) if args.k_values else (FULL_K if args.preset == "full" else QUICK_K)
        binary = args.binary.resolve(strict=True)
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError("--binary deve indicare il file mvm eseguibile")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    spec = prepare_campaign(args, binary, shapes, ks)
    cases = len(shapes) * len(ks)
    total = cases * len(KERNELS) * args.trials
    if args.dry_run:
        print(f"DRY RUN: {len(shapes)} matrici, {len(ks)} k, 3 kernel, {args.trials} trial = {total} lanci")
        print(f"Campioni cronometrati: {total*args.reps}; warmup per run: {args.warmup}")
        print("Matrici:", ", ".join(f"{m}x{n}" for m,n in shapes))
        print("k:", ", ".join(map(str, ks)))
        print("Correttezza: preflight su dimensioni irregolari e seriale per casi fino a",
              args.check_limit_flops, "FLOP")
        print("Esempio:", " ".join(kernel_command(binary, *shapes[0], ks[0],
                 KERNELS[0], args.device, args.seed, args.reps, args.warmup,
                 run_id(*shapes[0], ks[0], 1, KERNELS[0]))))
        return 0
    output = args.output.expanduser().resolve()
    spec_path = output / "campaign.json"
    if args.resume:
        if not spec_path.exists():
            parser.error(f"Nessuna campagna riprendibile in {output}")
        previous = json.loads(spec_path.read_text(encoding="utf-8"))
        if previous["spec"] != json.loads(json.dumps(spec)):
            parser.error("Il protocollo/binario e' cambiato: impossibile riprendere. Scegli un'altra cartella.")
    else:
        if output.exists() and any(output.iterdir()):
            parser.error(f"Output non vuoto: {output}. Scegli un'altra directory o --resume.")
        output.mkdir(parents=True, exist_ok=True)
        write_json_atomic(spec_path, {"spec": spec, "status": "started",
                                      "started_utc": now_utc(), "completed_runs": 0})
        write_json_atomic(output / "hardware.json", inspect_hardware(binary))
    (output / "runs").mkdir(exist_ok=True)
    manifest = json.loads(spec_path.read_text(encoding="utf-8"))
    try:
        print(f"CUDA FP64: {len(shapes)} matrici × {len(ks)} k × 3 kernel × {args.trials} trial "
              f"= {total} esecuzioni (campioni={total*args.reps})", flush=True)
        print("Fase 1: validazione seriale preliminare (fuori dai tempi)", flush=True)
        validated = validate_cases(args, binary, output, shapes, ks)
        print("Fase 2: misure CUDA e MPI; ordine kernel alternato per trial", flush=True)
        finished = 0
        for trial in range(1, args.trials+1):
            cases = [(m, n, k) for m, n in shapes for k in ks]
            random.Random(args.seed + 1009 * trial).shuffle(cases)
            for m, n, k in cases:
                # Ordine randomizzato riproducibile, senza percorsi dipendenti da k.
                order = list(KERNELS)
                random.Random(args.seed + 101*trial + 17*m + 31*n + 73*k).shuffle(order)
                for kernel in order:
                    name = run_id(m,n,k,trial,kernel)
                    paths = {"summary": output/"runs"/f"{name}_summary.csv",
                             "samples": output/"runs"/f"{name}_samples.csv",
                             "log": output/"runs"/f"{name}.log"}
                    if args.resume and all(paths[p].exists() for p in ("summary", "samples")):
                        verify_files(paths["summary"],paths["samples"],m,n,k,kernel,args.reps,name)
                    else:
                        # Elimina eventuali file lasciati incompleti da un arresto precedente.
                        paths["summary"].unlink(missing_ok=True)
                        paths["samples"].unlink(missing_ok=True)
                        command = kernel_command(binary,m,n,k,kernel,args.device,args.seed,
                                                 args.reps,args.warmup,name,
                                                 paths["summary"],paths["samples"])
                        run_process(command,args.timeout,paths["log"])
                        verify_files(paths["summary"],paths["samples"],m,n,k,kernel,args.reps,name)
                    finished += 1
                    manifest["completed_runs"] = finished
                    manifest["status"] = "running"
                    manifest["updated_utc"] = now_utc()
                    write_json_atomic(spec_path, manifest)
                    print(f"  [{finished}/{total}] trial {trial}/{args.trials} "
                          f"{m}x{n} k={k} {kernel}", flush=True)
        print("Fase 3: aggregazione, speedup e report", flush=True)
        generate_outputs(spec,output,shapes,ks,validated)
        manifest["status"]="complete"
        manifest["finished_utc"] = now_utc()
        write_json_atomic(spec_path, manifest)
        print(f"PASS: campagna completa. Leggi {output/'report.md'} e {output/'comparison.csv'}", flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        manifest["status"] = "interrupted"
        manifest["error"] = str(exc)
        manifest["updated_utc"] = now_utc()
        write_json_atomic(spec_path,manifest)
        raise


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError) as exc:
        print(f"ERRORE: {exc}", file=sys.stderr)
        sys.exit(1)
