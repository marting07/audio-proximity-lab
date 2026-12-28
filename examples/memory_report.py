"""Aggregate sequential, paired --include-copy trials, checking every saved hit."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from audioprox.engines import MIB, verify

ENGINES = (("cpp", "C++"), ("rust", "Rust compartido"), ("rust-copy", "Rust con copia"))


def summarize(folders):
    trials = [json.loads((path / "engines.json").read_text()) for path in folders]
    first = trials[0]
    fields = ("fingerprint", "tracks", "windows", "seed", "seconds", "snr_db", "query_source")
    methods = [pair["cpp"]["index"] for pair in first["methods"]]
    for trial in trials:
        if trial.get("batch_size", 1) != 1:
            raise ValueError("Expected timings of individual queries")
        if any(trial.get(k) != first.get(k) for k in ("threads", "kernel")):
            raise ValueError("Execution settings differ")
        if not trial["complete"] or trial["parallel"] or not trial["include_copy"]:
            raise ValueError("Expected complete sequential --include-copy trials")
        if (any(trial[field] != first[field] for field in fields)
                or methods != [pair["cpp"]["index"] for pair in trial["methods"]]):
            raise ValueError("Incompatible trials")
    rounds = {trial.get("round_number", 1) for trial in trials}
    if len(rounds) != len(trials):
        raise ValueError("Repeated round number")
    count = first["methods"][0]["cpp"]["queries_per_case"]
    lines = [
        f'### {first["fingerprint"].upper()}',
        "",
        f'{len(trials)} rondas de {count} consultas por condición. '
        f'Rust comparte {first["methods"][0]["rust"]["shared_bytes"] / MIB:.2f} MiB por índice.',
        "",
        "| Índice | Motor | Construcción (ms) | p50 limpio (ms) | p95 limpio (ms) | "
        "p50 ruido (ms) | RSS listo (MiB) | Δ RSS (MiB) | Pico (MiB) | Rango del pico (MiB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, method in enumerate(methods):
        for engine, label in ENGINES:
            rows = [trial["methods"][i][engine] for trial in trials]
            with np.load(folders[0] / f"{method}-cpp.npz") as reference:
                for folder, row in zip(folders, rows):
                    if row["queries_per_case"] != count:
                        raise ValueError("Query counts differ")
                    with np.load(folder / f"{method}-{engine}.npz") as current:
                        verify(reference, current, tolerance=1e-12 if first["fingerprint"] == "sfs" else 0)
            peaks = [r["peak_mib"] for r in rows]
            delta = median(r["ready_mib"] - r["baseline_mib"] for r in rows)
            lines.append(
                f'| {method} | {label} | {1000 * median(r["build_s"] for r in rows):.1f} | '
                f'{median(r["clean"]["p50_ms"] for r in rows):.3f} | '
                f'{median(r["clean"]["p95_ms"] for r in rows):.3f} | '
                f'{median(r["noisy"]["p50_ms"] for r in rows):.3f} | '
                f'{median(r["ready_mib"] for r in rows):.1f} | {delta:.1f} | {median(peaks):.1f} | '
                f'{min(peaks):.1f}–{max(peaks):.1f} |'
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    print(summarize(parser.parse_args().folders))
