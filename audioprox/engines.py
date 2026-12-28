"""Replay one immutable trial in fresh processes and check per-query parity."""
import json
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from .catalog import Catalog
from .compare import trial_keys
from .features import RATE
from .indexes import EXACT, NATIVE, native_module

CASES = ("clean", "noisy")
MIB = 1024**2


def worker(folder, engine, key, count, kernel="auto", threads=1, batch_size=1):
    import psutil
    import resource

    meta = json.loads((folder / "trial.json").read_text())
    db = Catalog.load(folder / "catalog.npz")
    names = list(db.tracks)
    width = meta["width"]
    if len(names) != meta["tracks"] or db.kind != meta["fingerprint"]:
        raise ValueError("Trial and catalog metadata differ")
    if sum(max(0, len(seq) - width + 1) for seq in db.tracks.values()) != meta["windows"]:
        raise ValueError("Inconsistent window count")
    with np.load(folder / "queries.npz", allow_pickle=False) as archive:
        queries = [archive[case] for case in CASES]
    if any(a.shape != (len(names), width, db.feature.dimensions) for a in queries):
        raise ValueError("Inconsistent query shape")
    ids = np.arange(len(names))
    if count:
        if not 1 <= count <= len(ids):
            raise ValueError("Invalid query count")
        ids = np.random.default_rng(meta["seed"]).permutation(ids)[:count]
    method, _, budget = key.partition("-")
    native_module(engine)
    process = psutil.Process()
    before = process.memory_info().rss / MIB
    start = perf_counter_ns()
    index = db.index(width, method, candidates=int(budget) if budget else None, engine=engine,
                     kernel=kernel, threads=threads)
    build = (perf_counter_ns() - start) / 1e9
    ready = process.memory_info().rss / MIB
    labels = {name: i for i, name in enumerate(names)}
    k = min(5, len(index.names))
    shape = (2, len(ids))
    ranks = np.empty((*shape, k), dtype=np.int32)
    starts = np.empty_like(ranks)
    distances = np.empty_like(ranks, dtype=np.float64)
    def save(c, j, hits):
        if len(hits) != k:
            raise RuntimeError("Incomplete result set")
        for h, hit in enumerate(hits):
            ranks[c, j, h] = labels[hit.track]
            starts[c, j, h] = round(hit.seconds * RATE / db.feature.hop)
            distances[c, j, h] = hit.distance

    ms = np.empty((2, (len(ids) + batch_size - 1) // batch_size))
    evaluations = np.empty_like(ms)
    if batch_size == 1:
        for q in queries[0][:3]:
            index.search(q, k)
        for j, i in enumerate(ids):
            for c in range(2):
                seq = queries[c][i]
                start = perf_counter_ns()
                hits = index.search(seq, k)
                ms[c, j] = (perf_counter_ns() - start) / 1e6
                evaluations[c, j] = index.backend.evaluations
                save(c, j, hits)
    else:
        index.search_batch(queries[0][ids[:batch_size]], k)
        for j in range(0, len(ids), batch_size):
            subset = ids[j:j + batch_size]
            for c in range(2):
                block = queries[c][subset]
                start = perf_counter_ns()
                results = index.search_batch(block, k)
                ms[c, j // batch_size] = (perf_counter_ns() - start) / 1e6
                evaluations[c, j // batch_size] = index.backend.evaluations
                if len(results) != len(subset):
                    raise RuntimeError("Incomplete batch")
                for offset, hits in enumerate(results):
                    save(c, j + offset, hits)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak /= MIB if sys.platform == "darwin" else 1024
    result = dict(engine=engine, index=key, queries_per_case=len(ids),
                  batch_size=batch_size, qps=round(2000 * len(ids) / float(ms.sum()), 2),
                  kernel=index.backend.engine.kernel, threads=index.backend.engine.threads,
                  build_s=round(build, 5), baseline_mib=round(before, 2),
                  ready_mib=round(ready, 2), peak_mib=round(peak, 2),
                  p50_ms=round(float(np.median(ms)), 5),
                  p95_ms=round(float(np.percentile(ms, 95)), 5))
    if engine != "cpp":
        result["shared_bytes"] = index.backend.engine.shared_bytes
    for c, case in enumerate(CASES):
        found = ranks[c] == ids[:, None]
        result[case] = dict(top1=int(found[:, 0].sum()), top5=int(found.any(axis=1).sum()),
                            p50_ms=round(float(np.median(ms[c])), 5),
                            p95_ms=round(float(np.percentile(ms[c], 95)), 5),
                            qps=round(1000 * len(ids) / float(ms[c].sum()), 2),
                            evaluations=round(float(evaluations[c].sum()) / len(ids), 1))
    return result, dict(ids=ids, ranks=ranks, starts=starts, distances=distances, ms=ms)


def verify(a, b, *, tolerance=1e-12):
    for key in ("ids", "ranks", "starts"):
        if not np.array_equal(a[key], b[key]):
            raise RuntimeError(f"Engine mismatch in {key}")
    x, y = a["distances"], b["distances"]
    if (x.shape != y.shape or not np.isfinite(x).all()
            or not np.allclose(x, y, rtol=tolerance, atol=tolerance)):
        raise RuntimeError("Engine mismatch in distances")
    return float(np.max(np.abs(x - y)))


def report(summary):
    """Format aggregate results without paths or track identities."""
    mode = "simultáneos" if summary["parallel"] else "sucesivos"
    state = "completa" if summary["complete"] else "parcial"
    source = "MiniShazam" if summary.get("query_source") == "minishazam" else "laboratorio"
    rows = summary["methods"]
    labels = [("cpp", "C++"), ("rust", "Rust")]
    if "rust-copy" in rows[0]:
        labels.append(("rust-copy", "Rust con copia"))
    count = rows[0]["cpp"]["queries_per_case"]
    error = max(pair["max_distance_error"] for pair in rows)
    lines = [
        f'## {summary["fingerprint"].upper()} · comparación {state}',
        "",
        f'{summary["tracks"]} pistas, {summary["windows"]} ventanas, {count} consultas por condición. '
        f"Se usaron recortes de {source}. Procesos {mode}. "
        f"Error absoluto máximo entre motores de {error:.3g}.",
        f'Ruta de cálculo `{summary.get("kernel", "anterior")}`, hilos por índice {summary.get("threads", 1)}.',
        "",
        "| Índice | Motor | Construcción (s) | p50 (ms) | p95 (ms) | RSS base (MiB) | "
        "RSS listo (MiB) | Pico (MiB) | Top 1 limpio / ruido | Top 5 limpio / ruido |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pair in rows:
        for engine, name in labels:
            row = pair[engine]
            clean, noisy = row["clean"], row["noisy"]
            lines.append(
                f'| {row["index"]} | {name} | {row["build_s"]:.3f} | {row["p50_ms"]:.3f} | '
                f'{row["p95_ms"]:.3f} | {row["baseline_mib"]:.1f} | {row["ready_mib"]:.1f} | '
                f'{row["peak_mib"]:.1f} | {clean["top1"]} / {noisy["top1"]} | '
                f'{clean["top5"]} / {noisy["top5"]} |'
            )
    lines.extend([
        "",
        f'Consultas de {summary["seconds"]} s con semilla {summary["seed"]}. '
        f'Ruido blanco a {summary["snr_db"]} dB de relación señal/ruido. '
        "La tabla anterior combina las dos condiciones y el pico incluye el proceso completo.",
        "",
        "| Índice | Motor | p50 limpio (ms) | p95 limpio (ms) | p50 ruido (ms) | p95 ruido (ms) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for pair in rows:
        for engine, name in labels:
            row = pair[engine]
            clean, noisy = row["clean"], row["noisy"]
            lines.append(
                f'| {row["index"]} | {name} | {clean["p50_ms"]:.3f} | {clean["p95_ms"]:.3f} | '
                f'{noisy["p50_ms"]:.3f} | {noisy["p95_ms"]:.3f} |'
            )
    if summary.get("batch_size", 1) > 1:
        lines.insert(3, f'**p50 y p95 por lote de hasta {summary["batch_size"]} consultas.**')
        lines.extend(["", "| Índice | Motor | Consultas/s |", "|---|---|---:|"])
        for pair in rows:
            for engine, name in labels:
                row = pair[engine]
                lines.append(f'| {row["index"]} | {name} | {row["qps"]:.1f} |')
    if "shared_bytes" in rows[0]["rust"]:
        shared = rows[0]["rust"]["shared_bytes"]
        lines.extend(["", f"Rust comparte {shared} bytes por índice con NumPy ({shared / MIB:.2f} MiB)."])
    return "\n".join(lines) + "\n"


def replay(folder, out, methods, budgets=None, count=None, *, parallel=False, include_copy=False,
           round_number=1, kernel="auto", threads=1, batch_size=1):
    if not 1 <= threads <= 64:
        raise ValueError("Expected 1 to 64 threads")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if round_number < 1:
        raise ValueError("Round number must be positive")
    if include_copy and parallel:
        raise ValueError("Run the copy control sequentially")
    if not set(methods) <= set(NATIVE):
        raise ValueError("Select only indexes implemented by the native engines")
    keys = trial_keys(methods, budgets)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    meta = json.loads((folder / "trial.json").read_text())
    tolerance = 1e-12 if meta["fingerprint"] == "sfs" else 0
    if count is not None and not 1 <= count <= meta["tracks"]:
        raise ValueError("Invalid query count")
    for engine in ("cpp", "rust"):
        native_module(engine)
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for pos, key in enumerate(keys):
        rows = {}

        def execute(engine):
            dest = out / f"{key}-{engine}.npz"
            cmd = [sys.executable, "-m", "audioprox.engines", str(folder), engine,
                   key, str(count or 0), str(dest), kernel, str(threads), str(batch_size)]
            return json.loads(subprocess.check_output(cmd, text=True, env=env))

        engines = ("cpp", "rust", "rust-copy") if include_copy else ("cpp", "rust")
        shift = (pos + round_number - 1) % len(engines)
        order = engines[shift:] + engines[:shift]
        with ThreadPoolExecutor(max_workers=2 if parallel else 1) as pool:
            records = list(pool.map(execute, order))
        for record in records:
            rows[record["engine"]] = record
            print(json.dumps(record), flush=True)
        with (np.load(out / f"{key}-cpp.npz") as cpp,
              np.load(out / f"{key}-rust.npz") as rust):
            rows["max_distance_error"] = verify(cpp, rust, tolerance=tolerance)
            if include_copy:
                with np.load(out / f"{key}-rust-copy.npz") as control:
                    verify(rust, control, tolerance=0)
                    if rows["rust-copy"]["shared_bytes"] != 0:
                        raise RuntimeError("Expected a private Rust snapshot")
            if key in EXACT and key != "linear":
                with np.load(out / "linear-cpp.npz") as ref:
                    verify(ref, cpp, tolerance=tolerance)
                    verify(ref, rust, tolerance=tolerance)
        results.append(rows)
        summary = dict(kernel=rows["cpp"]["kernel"], threads=threads, batch_size=batch_size,
                       parallel=parallel, include_copy=include_copy, round_number=round_number,
                       query_source=meta.get("query_source", "lab"),
                       fingerprint=meta["fingerprint"], tracks=meta["tracks"],
                       windows=meta["windows"], seed=meta["seed"], seconds=meta["seconds"],
                       snr_db=meta["snr_db"], methods=results, complete=len(results) == len(keys))
        (out / "engines.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out / "engines.md").write_text(report(summary), encoding="utf-8")
    return summary


if __name__ == "__main__":
    record, arrays = worker(Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]),
                            sys.argv[6], int(sys.argv[7]), int(sys.argv[8]) if len(sys.argv) > 8 else 1)
    np.savez(sys.argv[5], **arrays)
    print(json.dumps(record))
