"""CLI for building catalogs, searching and comparing proximity indexes."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .benchmark import evaluate
from .catalog import Catalog, METHODS
from .compare import compare
from .features import FINGERPRINTS, read_wav
from .indexes import INDEXES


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
    search.add_argument("-k", type=positive, default=5)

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
    trial.add_argument("--indexes", choices=INDEXES, nargs="+", default=list(INDEXES))

    args = parser.parse_args()
    try:
        if args.command == "build":
            catalog = Catalog.build(args.folder, args.fingerprint)
            catalog.save(args.catalog)
            print(json.dumps({"tracks": len(catalog.tracks), "fingerprint": catalog.kind}))
        elif args.command == "search":
            catalog = Catalog.load(args.catalog)
            query = catalog.feature.extract(read_wav(args.query))
            index = catalog.index(len(query), args.index)
            hits = index.search(query, args.k)
            print(json.dumps([asdict(hit) for hit in hits], indent=2, ensure_ascii=False))
        elif args.command == "compare":
            compare(args.folder, args.output, args.fingerprint, args.limit, args.seconds,
                    args.seed, args.snr, args.indexes, args.queries)
        else:
            for row in evaluate(args.folder, list(dict.fromkeys(args.fingerprints)),
                                args.limit, args.seconds, args.seed, args.snr, args.aligned):
                print(json.dumps(row))
    except (ValueError, OSError, EOFError, OverflowError) as exc:
        parser.error(str(exc))
