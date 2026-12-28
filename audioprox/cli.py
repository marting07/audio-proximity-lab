"""CLI for building catalogs, searching and comparing proximity indexes."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .benchmark import evaluate
from .catalog import Catalog, METHODS
from .compare import compare
from .features import FINGERPRINTS, read_wav
from .geometry import profile_trial, save_study
from .engines import replay
from .indexes import INDEXES, NATIVE, native_module


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(prog="audioprox")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="Index a directory of WAV files recursively")
    build.add_argument("folder", type=Path)
    build.add_argument("catalog", type=Path)
    build.add_argument("--fingerprint", choices=METHODS, default="ses")

    search = commands.add_parser("search", help="Locate a WAV excerpt")
    search.add_argument("catalog", type=Path)
    search.add_argument("query", type=Path)
    search.add_argument("--index", choices=[*INDEXES, "inverted"])
    search.add_argument("--candidates", type=positive, help="Track budget for cascade or native ANN (default 64)")
    search.add_argument("-k", type=positive, default=5)

    mapped = commands.add_parser("map-build", help="Persist global SES/SFS indexes for five-second queries")
    mapped.add_argument("catalog", type=Path)
    mapped.add_argument("output", type=Path)
    mapped.add_argument("--engine", choices=("cpp", "rust"), default="cpp")
    lookup = commands.add_parser("map-search", help="Reopen a mapped catalog for a five-second WAV")
    lookup.add_argument("folder", type=Path)
    lookup.add_argument("query", type=Path)
    lookup.add_argument("--engine", choices=("cpp", "rust"), default="cpp")
    lookup.add_argument("--built-by", choices=("cpp", "rust"))
    lookup.add_argument("--index", choices=("linear", "hnsw", "ivfpq", "binary-hnsw", "mih", "opq"),
                        default="linear")
    lookup.add_argument("--temporal", action="store_true", help="Vote for the best alignment offsets")
    lookup.add_argument("--finalists", type=positive, default=32, help="Full scans after temporal voting")
    lookup.add_argument("--threads", type=positive, default=8)
    lookup.add_argument("--candidates", type=positive, default=512)
    lookup.add_argument("-k", type=positive, default=5)

    bench = commands.add_parser("benchmark", help="Compare indexes on seeded random crops")
    bench.add_argument("folder", type=Path)
    bench.add_argument("--limit", type=positive, default=25)
    bench.add_argument("--seconds", type=float, default=5)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--aligned", action="store_true", help="Use the beginning of each track")
    bench.add_argument("--snr", type=float, help="Add white noise at this SNR in dB")
    bench.add_argument("--fingerprints", choices=METHODS, nargs="+", default=["ses", "sfs"])

    trial = commands.add_parser("compare", help="Paired clean/noisy trials in isolated processes")
    trial.add_argument("folder", type=Path)
    trial.add_argument("--output", type=Path, required=True, help="New local results directory")
    trial.add_argument("--limit", type=positive, default=999)
    trial.add_argument("--queries", type=positive, help="Query a seeded subset per condition")
    trial.add_argument("--seconds", type=float, default=5)
    trial.add_argument("--seed", type=int, default=42)
    trial.add_argument("--snr", type=float, default=15)
    trial.add_argument("--fingerprint", choices=FINGERPRINTS, default="ses")
    trial.add_argument("--indexes", choices=INDEXES, nargs="+", default=None)
    trial.add_argument("--budgets", type=positive, nargs="+", help="Track budgets for cascade and native ANN")

    for subcommand in (search, bench, trial):
        subcommand.add_argument("--engine", choices=("cpp", "rust"), default="cpp")

    engines = commands.add_parser("engines", help="Replay an existing comparison with C++ and Rust")
    engines.add_argument("folder", type=Path, help="Saved compare directory")
    engines.add_argument("--output", type=Path, required=True, help="New results directory")
    engines.add_argument("--indexes", choices=NATIVE, nargs="+", default=["linear", "cascade"])
    engines.add_argument("--budgets", type=positive, nargs="+")
    engines.add_argument("--batch-size", type=positive, default=1,
                         help="Time whole batches and report throughput (default individual queries)")
    engines.add_argument("--round", type=positive, default=1,
                         help="Rotate engine order between repeated measurements (starts at 1)")
    engines.add_argument("--include-copy", action="store_true",
                         help="Also measure Rust with an owned catalog, sequential runs only")
    engines.add_argument("--parallel", action="store_true", help="Run both engines at once, with shared load")
    engines.add_argument("--queries", type=positive, help="Seeded subset, default all")

    for target in (search, bench, trial, engines):
        target.add_argument("--threads", type=positive, default=1, help="Native workers per index (1-64)")
        target.add_argument("--kernel", choices=("auto", "portable", "neon"), default="auto")

    geometry = commands.add_parser("geometry", help="Study pairwise distances and PCA")
    geometry.add_argument("folder", type=Path)
    geometry.add_argument("--output", type=Path, required=True)
    geometry.add_argument("--limit", type=positive, default=999)
    geometry.add_argument("--seconds", type=float, default=5)
    geometry.add_argument("--seed", type=int, default=42)
    geometry.add_argument("--long-tes", type=positive, default=29)
    profile = commands.add_parser("profile", help="Window geometry from a saved comparison")
    profile.add_argument("folder", type=Path)
    profile.add_argument("--pairs", type=positive, default=100_000)
    profile.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        if getattr(args, "threads", 1) > 64:
            raise ValueError("Expected 1 to 64 threads")
        if getattr(args, "engine", None) == "rust":
            native_module("rust")
        if args.command == "map-build":
            from .persistent import from_catalog
            from_catalog(args.catalog, args.output, args.engine)
            print(json.dumps({"folder": str(args.output), "built_by": args.engine}))
        elif args.command == "map-search":
            from .persistent import search_wav
            hits = search_wav(args.folder, args.query, args.index, args.engine, args.built_by,
                              args.candidates, args.k, args.threads, args.temporal, args.finalists)
            print(json.dumps(hits, indent=2, ensure_ascii=False))
        elif args.command == "engines":
            replay(args.folder, args.output, args.indexes, args.budgets, args.queries,
                   parallel=args.parallel, include_copy=args.include_copy, round_number=args.round,
                   kernel=args.kernel, threads=args.threads, batch_size=args.batch_size)
        elif args.command == "build":
            catalog = Catalog.build(args.folder, args.fingerprint)
            catalog.save(args.catalog)
            print(json.dumps({"tracks": len(catalog.tracks), "fingerprint": catalog.kind}))
        elif args.command == "search":
            catalog = Catalog.load(args.catalog)
            query = catalog.feature.extract(read_wav(args.query))
            index = catalog.index(len(query), args.index, candidates=args.candidates, engine=args.engine,
                                  kernel=args.kernel, threads=args.threads)
            hits = index.search(query, args.k)
            print(json.dumps([asdict(hit) for hit in hits], indent=2, ensure_ascii=False))
        elif args.command == "profile":
            print(json.dumps(profile_trial(args.folder, args.pairs, args.seed), indent=2))
        elif args.command == "geometry":
            save_study(args.folder, args.output, args.limit, args.seconds, args.seed, args.long_tes)
        elif args.command == "compare":
            indexes = args.indexes or (NATIVE if args.engine == "rust" else list(INDEXES))
            compare(args.folder, args.output, args.fingerprint, args.limit, args.seconds,
                    args.seed, args.snr, indexes, args.queries, args.budgets, args.engine,
                    kernel=args.kernel, threads=args.threads)
        else:
            for row in evaluate(args.folder, list(dict.fromkeys(args.fingerprints)),
                                args.limit, args.seconds, args.seed, args.snr, args.aligned, args.engine,
                                kernel=args.kernel, threads=args.threads):
                print(json.dumps(row))
    except (ValueError, OSError, EOFError, OverflowError) as exc:
        parser.error(str(exc))
