"""Benchmark bounded-memory native search on nested fingerprint catalogs."""
import argparse
import json
import os
from math import perm
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
import psutil

from audioprox.catalog import Catalog
from audioprox.engines import MIB, verify
from audioprox.features import HOP, RATE
from audioprox.indexes import EXACT, INDEXES, NATIVE, ROUTED, native_module

ENGINES = ("cpp", "rust")


class Population:
    """Keep the real prefix. Mix four six-band trajectories for each distractor."""

    def __init__(self, trial, count, seed):
        meta = json.loads((trial / "trial.json").read_text())
        catalog = Catalog.load(trial / "catalog.npz")
        self.kind = catalog.kind
        self.width = meta["width"]
        if self.kind not in ("ses", "sfs") or self.kind != meta["fingerprint"]:
            raise ValueError("Expected an SES or SFS trial")
        self.base = np.stack(list(catalog.tracks.values()))
        n, frames, bands = self.base.shape
        self.windows = frames - self.width + 1
        if n != meta["tracks"] or bands != 24 or self.windows < 1 or not 1 <= count <= n - 4:
            raise ValueError("Expected equal-length tracks with four or more held-out donors")
        self.seed = seed
        order = np.random.default_rng(seed).permutation(n)
        self.ids, self.donors = order[:count], order[count:]
        with np.load(trial / "queries.npz", allow_pickle=False) as a:
            self.queries = np.concatenate([a[case][self.ids] for case in ("clean", "noisy")])
        if self.queries.shape != (2 * count, self.width, bands):
            raise ValueError("Inconsistent query dimensions")
        self.source = meta.get("query_source", "lab")

    def mixtures(self, total):
        # Rejection sampling keeps donor tuples distinct and prefix-stable.
        rng = np.random.default_rng([self.seed, 1])
        seen = set()
        needed = total - len(self.base)
        if needed < 0:
            raise ValueError("Sizes must contain the entire reference trial")
        if needed > perm(len(self.donors), 4):
            raise ValueError("Too few donors for this size")
        rows = []
        while len(rows) < needed:
            for row in rng.choice(self.donors, size=(4096, 4)).tolist():
                key = tuple(row)
                if len(set(row)) == 4 and key not in seen:
                    seen.add(key)
                    rows.append(row)
                    if len(rows) == needed:
                        break
        return np.array(rows, dtype=np.int32).reshape(-1, 4)

    def block(self, start, end, mixtures):
        n = len(self.base)
        data = np.empty((end - start, *self.base.shape[1:]), dtype=self.base.dtype)
        real = max(0, min(n, end) - start)
        data[:real] = self.base[start:start + real]
        if real < len(data):
            rows = mixtures[start + real - n:end - n]
            for j in range(4):
                bands = slice(6*j, 6*j+6)
                data[real:, :, bands] = self.base[rows[:, j], :, bands]
        return Catalog(self.kind, {f"{i:010d}": seq for i, seq in enumerate(data, start)})


def merge(best, results, k=5):
    """Track IDs are disjoint across shards. Retain the global k after each merge."""
    for j, hits in enumerate(results):
        best[j].extend((h.distance, int(h.track), h.seconds) for h in hits)
        best[j].sort()
        del best[j][k:]


def snapshot(best, ids):
    hits = np.asarray(best).reshape(2, len(ids), 5, 3)
    return dict(ids=ids, ranks=hits[..., 1].astype(np.int64), starts=hits[..., 2],
                distances=hits[..., 0])


def run(trial, out, engine, method, sizes, shard, count, seed, threads, candidates, *, mixtures=None):
    native_module(engine)
    pop = Population(trial, count, seed)
    if min(sizes) < max(5, len(pop.base)) or sorted(set(sizes)) != sizes:
        raise ValueError("Expected increasing sizes containing the entire trial")
    if shard < 5 or any(size % shard for size in sizes):
        raise ValueError("Each size must be a multiple of the shard size (>=5)")
    mix = pop.mixtures(sizes[-1]) if mixtures is None else mixtures
    if mix.shape != (sizes[-1] - len(pop.base), 4):
        raise ValueError("Incompatible donor table")
    proc = psutil.Process()
    best = [[] for _ in pop.queries]
    build = search = reduction = 0.
    evaluations = ready = 0
    reports = []
    for start in range(0, sizes[-1], shard):
        end = start + shard
        db = pop.block(start, end, mix)
        t = perf_counter()
        index = db.index(pop.width, method, engine=engine, threads=threads,
                         candidates=candidates if method in ("cascade", *ROUTED) else None)
        build += perf_counter() - t
        ready = max(ready, proc.memory_info().rss / MIB)
        if start == 0:
            index.search_batch(pop.queries[:threads], k=5)
        t = perf_counter()
        hits = index.search_batch(pop.queries, k=5)
        duration = perf_counter() - t
        evaluations += index.backend.evaluations
        t = perf_counter()
        merge(best, hits)
        reduce_s = perf_counter() - t
        reduction += reduce_s
        search += duration + reduce_s
        if end in sizes:
            data = snapshot(best, pop.ids)
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak /= MIB if sys.platform == "darwin" else 1024
            row = dict(kind=pop.kind, engine=engine, index=method, kernel=index.backend.engine.kernel,
                       threads=threads, tracks=end, real=len(pop.base), windows=pop.windows*end,
                       shard=shard, seed=seed, source=pop.source, queries=2*count,
                       candidates=candidates if method in ("cascade", *ROUTED) else None,
                       build_s=build, search_s=search, merge_s=reduction, qps=2*count/search,
                       ready_mib=ready, peak_mib=peak, distances=evaluations/(2*count),
                       top1=(data["ranks"][:, :, 0] == pop.ids).sum(axis=1).tolist())
            np.savez(out / f"{method}-{engine}-{end}.npz", **data)
            reports.append(row)
            print(json.dumps(row), flush=True)
        del index, db, hits
    (out / f"{method}-{engine}.json").write_text(json.dumps(reports, indent=2)+"\n")


class ClipFrames:
    """One non-overlapping SFS window per entry. Avoid a second 480 MB matrix."""

    def __init__(self, data):
        self.width = data.shape[1]
        self.frames = data.reshape(-1, data.shape[2])
        self.rows = data.reshape(len(data), -1)

    @property
    def shape(self):
        return self.rows.shape

    @property
    def starts(self):
        return np.arange(len(self.rows))*self.width

    def __getitem__(self, key):
        return self.rows[key]


def clip_locations(pop, offsets, total):
    """One aligned window per original track, then distinct source/offset pairs."""
    n = len(pop.base)
    first = np.minimum(np.rint(offsets * RATE / HOP).astype(int), pop.windows-1)
    if (first.shape != (n,) or total < n or total > n + len(pop.donors)*(pop.windows-1)
            or np.any(first < 0)):
        raise ValueError("Not enough unique windows or invalid offsets")
    rng = np.random.default_rng([pop.seed, 2])
    if total == n:
        return np.arange(n), first
    pool = rng.permutation(len(pop.donors)*(pop.windows-1))[:total-n]
    track = pop.donors[pool // (pop.windows-1)]
    offset = pool % (pop.windows-1)
    offset += offset >= first[track]
    return np.r_[np.arange(n), track], np.r_[first, offset]


def run_clips(trial, out, engine, method, sizes, count, seed, threads, candidates):
    """Control with a single global index of real five-second windows."""
    native_module(engine)
    pop = Population(trial, count, seed)
    with np.load(trial / "queries.npz") as archive:
        track, offset = clip_locations(pop, archive["offsets"], sizes[-1])
    queries = pop.queries.reshape(2*count, -1)
    records = []
    if sizes[0] < len(pop.base):
        raise ValueError("Each clip catalog must contain the full original trial")
    for size in sizes:
        entries = np.empty((size, pop.width, 24), dtype=pop.base.dtype)
        for a in range(0, size, 1024):
            b = min(size, a + 1024)
            entries[a:b] = pop.base[track[a:b, None], offset[a:b, None] + np.arange(pop.width)]
        opts = dict(candidates=candidates) if method in ("cascade", *ROUTED) else {}
        matrix = entries.reshape(size, -1) if pop.kind == "ses" else ClipFrames(entries)
        metric = "hamming" if pop.kind == "ses" else "euclidean"
        t = perf_counter()
        backend = INDEXES[method](matrix, np.arange(size), metric,
                                  engine=engine, threads=threads, **opts)
        build = perf_counter() - t
        backend.search_batch(queries[:threads], 5)
        times = []
        for _ in range(3):
            t = perf_counter()
            hits = backend.search_batch(queries, 5)
            times.append(perf_counter() - t)
        elapsed = float(np.median(times))
        best = [[(d, i, 0.) for d, i in row] for row in hits]
        data = snapshot(best, pop.ids)
        if pop.kind == "ses":
            data["distances"] /= queries.shape[1]
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak /= MIB if sys.platform == "darwin" else 1024
        row = dict(kind=pop.kind, engine=engine, index=method, kernel=backend.engine.kernel,
                   threads=threads, tracks=size, real=len(pop.base), windows=size,
                   shard=None, seed=seed, source=pop.source, queries=2*count,
                   candidates=opts.get("candidates"), build_s=build, search_s=elapsed,
                   seconds=times, qps=2*count/elapsed, peak_mib=peak,
                   distances=backend.evaluations/(2*count),
                   top1=(data["ranks"][:, :, 0] == pop.ids).sum(axis=1).tolist())
        np.savez(out / f"{method}-{engine}-{size}.npz", **data)
        records.append(row)
        print(json.dumps(row), flush=True)
        del backend, matrix, entries
    (out / f"{method}-{engine}.json").write_text(json.dumps(records, indent=2)+"\n")


def audit(folder, methods, sizes):
    """Validate per-query agreement before producing any comparison."""
    runs = {}
    for name in methods:
        for engine in ENGINES:
            rows = json.loads((folder / f"{name}-{engine}.json").read_text())
            if [r["tracks"] for r in rows] != sizes:
                raise ValueError("Missing or incompatible catalog sizes")
            for row in rows:
                if (row["index"], row["engine"]) != (name, engine):
                    raise ValueError("Mislabeled worker")
                runs[row["tracks"], name, engine] = row
    shared = ("kind", "source", "seed", "queries", "kernel", "threads", "real", "shard")
    first = runs[sizes[0], "linear", "cpp"]
    tol = 0 if first["kind"] == "ses" else 1e-12
    for size in sizes:
        base = runs[size, "linear", "cpp"]
        with np.load(folder / f"linear-cpp-{size}.npz") as exhaustive:
            count = first["queries"] // 2
            ids = np.random.default_rng(first["seed"]).permutation(first["real"])[:count]
            if not np.array_equal(exhaustive["ids"], ids):
                raise ValueError("Inconsistent query order")
            for name in methods:
                with np.load(folder / f"{name}-cpp-{size}.npz") as reference:
                    for engine in ENGINES:
                        row = runs[size, name, engine]
                        if (any(first[key] != row[key] for key in shared)
                                or row["windows"] != base["windows"]
                                or row["candidates"] != runs[sizes[0], name, "cpp"]["candidates"]):
                            raise ValueError("Mismatched workload")
                        if (row["search_s"] <= 0 or row["build_s"] < 0 or row["peak_mib"] <= 0
                                or not np.isclose(row["qps"], row["queries"]/row["search_s"])
                                or row["windows"]*sizes[0] != first["windows"]*size):
                            raise ValueError("Invalid timings or window count")
                        if name == "linear" and row["distances"] != row["windows"]:
                            raise ValueError("Incomplete exhaustive scan")
                        with np.load(folder / f"{name}-{engine}-{size}.npz") as current:
                            if (current["distances"].shape != (2, count, 5)
                                    or current["starts"].shape != (2, count, 5)
                                    or not np.isfinite(current["starts"]).all()):
                                raise ValueError("Invalid result shape or start times")
                            verify(reference, current, tolerance=tol)
                            if name in EXACT:
                                verify(exhaustive, current, tolerance=tol)
                            ranks = current["ranks"]
                            if (not np.array_equal(current["ids"], ids)
                                    or ranks.shape != (2, count, 5)
                                    or np.any((ranks < 0) | (ranks >= size))
                                    or np.any(np.diff(np.sort(ranks, axis=-1)) == 0)
                                    or (ranks[:, :, 0] == ids).sum(axis=1).tolist() != row["top1"]):
                                raise ValueError("Invalid top five")
                            matches = ranks[..., None] == exhaustive["ranks"][..., None, :]
                            row["recall5"] = float(matches.any(-1).mean())
                            row["cold_qps"] = row["queries"]/(row["build_s"] + row["search_s"])
                            row["speedup"] = row["qps"] / runs[size, "linear", engine]["qps"]
    return runs


def report(runs, methods, sizes):
    first = runs[sizes[0], "linear", "cpp"]
    lines = [f'## {first["kind"].upper()}',
             "", f'{first["real"]} pistas originales y el resto sintéticas. '
             f'Lote de {first["queries"]} consultas, particiones de {first["shard"]} pistas, '
             f'{first["threads"]} hilos, ruta {first["kernel"]}.']
    unit = "pistas"
    if first["shard"] is None:
        unit = "ventanas"
        lines[2] = (f'Índice global de ventanas reales de {first["real"]} pistas, '
                    f'{first["queries"]} consultas, {first["threads"]} hilos, ruta {first["kernel"]}.')
    if "cascade" in methods:
        budget = runs[sizes[0], "cascade", "cpp"]["candidates"]
        lines[2] += f" Cascada con hasta {budget} candidatas por índice."
    for size in sizes:
        lines += ["", f"### {size:,} {unit}", "",
                  "| Índice | Motor | Consultas/s | vs. lineal | Construcción (s) | "
                  "Con construcción (q/s) | Pico (MiB) | Distancias (%) | Recall@5 (%) | Aciertos limpio / ruido |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for method in methods:
            for engine in ENGINES:
                r = runs[size, method, engine]
                label = "C++" if engine == "cpp" else "Rust"
                lines.append(f'| {method} | {label} | {r["qps"]:.2f} | {r["speedup"]:.2f}× | '
                             f'{r["build_s"]:.3f} | {r["cold_qps"]:.2f} | {r["peak_mib"]:.1f} | '
                             f'{100*r["distances"]/r["windows"]:.2f} | {100*r["recall5"]:.2f} | '
                             f'{r["top1"][0]} / {r["top1"][1]} |')
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 100000])
    parser.add_argument("--shard", type=int, default=250)
    parser.add_argument("--count", type=int, default=16, help="Queries per condition (default 16)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=16)
    parser.add_argument("--indexes", choices=NATIVE, nargs="+", default=[m for m in NATIVE if m not in ROUTED])
    parser.add_argument("--clips", action="store_true", help="Index real windows globally instead")
    parser.add_argument("--audit", action="store_true", help="Only check and summarize saved runs")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.threads <= 64 or args.seed < 0 or args.candidates < 5:
        parser.error("Expected 1–64 threads, nonnegative seed and at least five candidates")
    if sorted(set(args.sizes)) != args.sizes:
        parser.error("Sizes must increase")
    if args.worker and (args.worker[0] not in ENGINES or args.worker[1] not in NATIVE):
        parser.error("Unsupported engine or index")
    if args.worker and args.clips:
        if args.sizes[0] < 5:
            parser.error("At least five entries required")
        run_clips(args.trial, args.output, *args.worker, args.sizes, args.count, args.seed,
                  args.threads, args.candidates)
        return
    if args.worker:
        run(args.trial, args.output, *args.worker, args.sizes, args.shard, args.count,
            args.seed, args.threads, args.candidates)
        return
    methods = list(dict.fromkeys(["linear", *args.indexes]))
    if not args.audit:
        args.output.mkdir(parents=True, exist_ok=False)
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
        for method in methods:
            for engine in ENGINES:
                subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker", engine, method],
                               check=True, env=env)
    runs = audit(args.output, methods, args.sizes)
    first = runs[args.sizes[0], "linear", "cpp"]
    if (first["shard"] is None) != args.clips:
        parser.error("Select --clips only when auditing real windows")
    meta = json.loads((args.trial / "trial.json").read_text())
    if (first["kind"] != meta["fingerprint"] or first["real"] != meta["tracks"]
            or first["source"] != meta.get("query_source", "lab")):
        parser.error("The selected trial does not match the measurements")
    (args.output / "scale.md").write_text(report(runs, methods, args.sizes), encoding="utf-8")


if __name__ == "__main__":
    main()
