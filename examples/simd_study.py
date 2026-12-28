"""Run the execution-mode comparison on one existing trial, or audit its results."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from audioprox.engines import replay, verify
from audioprox.indexes import NATIVE, ROUTED

# Alternate which engine runs first. Repeat the combined configuration.
MODES = {
    "neon8": ("neon", 8, 1),
    "portable1": ("portable", 1, 2),
    "neon1": ("neon", 1, 1),
    "portable8": ("portable", 8, 1),
    "neon4": ("neon", 4, 2),
    "neon8b": ("neon", 8, 2),
    "neon8c": ("neon", 8, 3),
}
REPEATED = ("neon8", "neon8b", "neon8c")
ENGINES = (("cpp", "C++"), ("rust", "Rust"))
SINGLE = ("linear", "cascade-64", "cascade-128")


def run(folder, out):
    out.mkdir(parents=True, exist_ok=False)
    for mode, (kernel, threads, number) in MODES.items():
        replay(folder, out / mode, ["linear", "cascade"], [64, 128],
               kernel=kernel, threads=threads, round_number=number)
    replay(folder, out / "batch", ["linear", "vp", "mvp", "kd", "laesa", "lc", "perm", "bk"],
           kernel="neon", threads=8, batch_size=111)


def audit(paths):
    """Check every result against the portable run, including across batches."""
    trials = {mode: json.loads((path / "engines.json").read_text()) for mode, path in paths.items()}
    first = trials["portable1"]
    tolerance = 1e-12 if first["fingerprint"] == "sfs" else 0
    keys = ("fingerprint", "tracks", "windows", "seed", "seconds", "snr_db", "query_source")
    results = {}
    for mode, trial in trials.items():
        kernel, threads, number = MODES.get(mode, ("neon", 8, 1))
        if (not trial["complete"] or trial["parallel"] or trial["include_copy"]
                or trial["round_number"] != number
                or trial["threads"] != threads or trial["kernel"] != kernel
                or trial.get("batch_size", 1) != (111 if mode == "batch" else 1)
                or any(trial[k] != first[k] for k in keys)):
            raise ValueError(f"Incompatible measurement: {mode}")
        results[mode] = {r["cpp"]["index"]: r for r in trial["methods"]}
        expected = set(NATIVE) - {"cascade", *ROUTED} if mode == "batch" else set(SINGLE)
        if set(results[mode]) != expected:
            raise ValueError(f"Incomplete index selection: {mode}")
        for method, pair in results[mode].items():
            # Trees are checked against linear during replay. Permutations have
            # their own semantics, so compare their C++ and Rust output directly.
            ref_mode = "batch" if method == "perm" else "portable1"
            ref_method = method if method in SINGLE or method == "perm" else "linear"
            with np.load(paths[ref_mode] / f"{ref_method}-cpp.npz") as ref:
                for engine, _ in ENGINES:
                    row = pair[engine]
                    if (row["engine"] != engine or row["index"] != method
                            or row["threads"] != threads or row["kernel"] != kernel
                            or row.get("batch_size", 1) != trial.get("batch_size", 1)):
                        raise ValueError(f"Inconsistent run settings: {mode}/{method}/{engine}")
                    if row["queries_per_case"] != first["tracks"]:
                        raise ValueError("Expected the full query set")
                    with np.load(paths[mode] / f"{method}-{engine}.npz") as current:
                        verify(ref, current, tolerance=tolerance)
    return results


def tables(results):
    times = ["| Índice | Motor | Portable 1 | NEON 1 | NEON 4 | Portable 8 | NEON 8 | Aceleración |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    memory = ["| Índice | Motor | Pico P1 | Pico N8 | Rango N8 | Construcción N8 (ms) | "
              "p95 limpio N8 (ms) | p50 ruido N8 (ms) | Top 1 limpio / ruido |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in SINGLE:
        for engine, label in ENGINES:
            base = results["portable1"][method][engine]
            rows = [results[m][method][engine] for m in REPEATED]
            peaks = [r["peak_mib"] for r in rows]
            fast = median(r["clean"]["p50_ms"] for r in rows)
            vals = [results[m][method][engine]["clean"]["p50_ms"]
                    for m in ("portable1", "neon1", "neon4", "portable8")]
            times.append(f"| {method} | {label} | " + " | ".join(f"{v:.3f}" for v in [*vals, fast])
                         + f" | {vals[0]/fast:.2f}× |")
            memory.append(
                f'| {method} | {label} | {base["peak_mib"]:.1f} | {median(peaks):.1f} | '
                f'{min(peaks):.1f}–{max(peaks):.1f} | {1000*median(r["build_s"] for r in rows):.1f} | '
                f'{median(r["clean"]["p95_ms"] for r in rows):.3f} | '
                f'{median(r["noisy"]["p50_ms"] for r in rows):.3f} | '
                f'{base["clean"]["top1"]} / {base["noisy"]["top1"]} |'
            )
    batch = ["| Índice | C++ consultas/s | Rust consultas/s | C++ pico (MiB) | Rust pico (MiB) |",
             "|---|---:|---:|---:|---:|"]
    for name, pair in results.get("batch", {}).items():
        a, b = pair["cpp"], pair["rust"]
        batch.append(f'| {name} | {a["qps"]:.1f} | {b["qps"]:.1f} | '
                     f'{a["peak_mib"]:.1f} | {b["peak_mib"]:.1f} |')
    return ["\n".join(lines) for lines in (times, memory, batch)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trial", type=Path, help="Run first. Omit to recheck an existing study")
    args = parser.parse_args()
    if args.trial:
        run(args.trial, args.output)
    records = audit({m: args.output / m for m in (*MODES, "batch")})
    headings = ["Latencia mediana en limpio (ms)", "Memoria (MiB) y aciertos. P1 portable, N8 NEON",
                "Rendimiento por lotes con NEON y ocho hilos"]
    report = "\n\n".join(f"## {title}\n\n{table}" for title, table in zip(headings, tables(records)))
    (args.output / "study.md").write_text(report + "\n", encoding="utf-8")
