"""Benchmark native audio indexes on the same nested populations and MiniShazam queries."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
import psutil

from audioprox.engines import MIB
from audioprox.features import RATE

if __package__:
    from .ann_chart import chart
    from .scale import ENGINES, Population, audit, merge, report, run, snapshot
else:
    from ann_chart import chart
    from scale import ENGINES, Population, audit, merge, report, run, snapshot

METHODS = ("linear", "segments", "ivfpq", "hnsw-native")
SIZES = [100_000, 1_000_000]


def routed(args, method, engine, mix):
    """Use the same built index for each budget. Alternate the order by shard."""
    pop = Population(args.trial, args.count, 42)
    if mix.shape != (args.sizes[-1] - len(pop.base), 4):
        raise ValueError("Unexpected mixture count")
    proc = psutil.Process()
    reports = {b: [] for b in args.budgets}
    best = {b: [[] for _ in pop.queries] for b in args.budgets}
    search, reduction, evaluations = Counter(), Counter(), Counter()
    build = ready = 0.
    for step, start in enumerate(range(0, args.sizes[-1], args.shard)):
        end = start + args.shard
        db = pop.block(start, end, mix)
        t = perf_counter()
        index = db.index(pop.width, method, engine=engine, threads=8)
        build += perf_counter() - t
        ready = max(ready, proc.memory_info().rss / MIB)
        for b in (args.budgets if step % 2 == 0 else reversed(args.budgets)):
            index.backend.budget = b
            if step == 0:
                index.search_batch(pop.queries[:8])
            t = perf_counter()
            hits = index.search_batch(pop.queries)
            duration = perf_counter() - t
            evaluations[b] += index.backend.evaluations
            t = perf_counter()
            merge(best[b], hits)
            elapsed = perf_counter() - t
            reduction[b] += elapsed
            search[b] += duration + elapsed
        if end in args.sizes:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak /= MIB if sys.platform == "darwin" else 1024
            for b in args.budgets:
                data = snapshot(best[b], pop.ids)
                name = f"{method}-{b}"
                row = dict(kind=pop.kind, engine=engine, index=name, kernel=index.backend.engine.kernel,
                           threads=8, tracks=end, real=len(pop.base), windows=pop.windows*end,
                           shard=args.shard, seed=42, source=pop.source, queries=len(pop.queries),
                           candidates=b, build_s=build, search_s=search[b], merge_s=reduction[b],
                           ready_mib=ready, peak_mib=peak, qps=len(pop.queries)/search[b],
                           distances=evaluations[b]/len(pop.queries),
                           top1=(data["ranks"][:, :, 0] == pop.ids).sum(axis=1).tolist())
                np.savez(args.output / f"{name}-{engine}-{end}.npz", **data)
                reports[b].append(row)
                print(json.dumps(row), flush=True)
        del index, db, hits
    for b, rows in reports.items():
        (args.output / f"{method}-{b}-{engine}.json").write_text(json.dumps(rows, indent=2)+"\n")


def worker(args):
    method, engine = args.worker
    if method not in METHODS or engine not in ENGINES:
        raise ValueError("Unknown worker")
    mix = np.load(args.output / "donors.npy", mmap_mode="r")
    if method == "linear":
        run(args.trial, args.output, engine, method, args.sizes, args.shard, args.count,
            42, 8, None, mixtures=mix)
    else:
        routed(args, method, engine, mix)


def check_hits(pop, mix, path):
    """Rescore every reported hit from the original frames, independent of native search."""
    with np.load(path) as result:
        ranks = result["ranks"].reshape(-1, 5)
        starts = result["starts"].reshape(-1, 5)
        distances = result["distances"].reshape(-1, 5)
    for q, ids, seconds, saved in zip(pop.queries, ranks, starts, distances, strict=True):
        for track, offset, distance in zip(ids, seconds, saved, strict=True):
            block = pop.block(int(track), int(track)+1, mix)
            frames = next(iter(block.tracks.values()))
            windows = np.lib.stride_tricks.sliding_window_view(frames, pop.width, axis=0).swapaxes(1, 2)
            if pop.kind == "ses":
                scores = (windows != q).mean(axis=(1, 2))
            else:
                scores = np.linalg.norm(windows-q, axis=(1, 2))
            i = int(np.argmin(scores))
            if (i * block.feature.hop / RATE != offset
                    or not np.isclose(scores[i], distance, atol=1e-12, rtol=1e-12)):
                raise ValueError("Invalid offset or distance")


def summarize(args):
    methods = ["linear", *(f"{m}-{b}" for m in METHODS[1:] for b in args.budgets)]
    runs = audit(args.output, methods, args.sizes)
    pop = Population(args.trial, args.count, 42)
    mix = np.load(args.output / "donors.npy", mmap_mode="r")
    if not np.array_equal(mix, pop.mixtures(args.sizes[-1])):
        raise ValueError("Unexpected donor population")
    for size in args.sizes:
        for method in methods:
            expected = None if method == "linear" else int(method.rsplit("-", 1)[1])
            for engine in ENGINES:
                row = runs[size, method, engine]
                if (row["kind"] != pop.kind or row["queries"] != len(pop.queries)
                        or row["source"] != pop.source or row["shard"] != args.shard
                        or row["threads"] != 8 or row["candidates"] != expected
                        or row["distances"] != (expected or args.shard)*pop.windows*(size//args.shard)):
                    raise ValueError("Inconsistent benchmark settings or verification count")
                check_hits(pop, mix, args.output / f"{method}-{engine}-{size}.npz")
    (args.output / "ann.md").write_text(report(runs, methods, args.sizes), encoding="utf-8")
    (args.output / "ann.svg").write_text(chart(runs, methods, args.sizes[-1]), encoding="utf-8")
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shard", type=int, default=5000)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--budgets", type=int, nargs="+", default=[64, 512])
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if (args.shard < 5 or sorted(set(args.sizes)) != args.sizes
            or any(n <= 0 or n % args.shard for n in args.sizes)
            or not 5 <= min(args.budgets) <= max(args.budgets) <= args.shard
            or len(set(args.budgets)) != len(args.budgets)):
        parser.error("Use increasing multiples of shard size and distinct budgets in [5, shard]")
    if args.worker:
        worker(args)
        return
    if not args.audit:
        pop = Population(args.trial, args.count, 42)
        if args.sizes[0] < len(pop.base):
            parser.error("Every size must contain the real tracks")
        args.output.mkdir(parents=True, exist_ok=False)
        np.save(args.output / "donors.npy", pop.mixtures(args.sizes[-1]))
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
        for method in METHODS:
            for engine in ENGINES:
                subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker", method, engine],
                               check=True, env=env)
    summarize(args)


if __name__ == "__main__":
    main()
