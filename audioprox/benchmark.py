"""Closed-set identification with the same clips for every search method."""

from statistics import median
from time import perf_counter

import numpy as np

from .catalog import Catalog, METHODS, wav_paths
from .features import RATE, read_wav
from .indexes import EXACT, INDEXES, NATIVE, single_options


def evaluate(root, kinds, limit, seconds, seed, snr, aligned=False, engine="cpp", *, kernel="auto", threads=1):
    if engine == "rust" and "peaks" in kinds:
        raise ValueError("Peak voting runs outside the native engines")
    methods = NATIVE if engine == "rust" else INDEXES
    paths = wav_paths(root)[:limit]
    rng = np.random.default_rng(seed)
    noise_rng = np.random.default_rng([seed, 1])
    samples = round(seconds * RATE)
    if samples <= 0:
        raise ValueError("Duration must be positive")
    tracks = {kind: {} for kind in kinds}
    queries = {kind: [] for kind in kinds}
    for path in paths:
        name = path.relative_to(root).as_posix()
        audio = read_wav(path)
        if len(audio) < samples:
            raise ValueError(f"Track shorter than the requested duration: {name}")
        start = 0 if aligned else rng.integers(len(audio) - samples + 1)
        clip = audio[start:start + samples]
        if snr is not None:
            noise = noise_rng.normal(size=samples)
            clip = clip + noise * np.linalg.norm(clip) / np.linalg.norm(noise) * 10 ** (-snr / 20)
        for kind in kinds:
            extract = METHODS[kind].extract
            tracks[kind][name] = extract(audio)
            queries[kind].append((name, start / RATE, extract(clip)))

    for kind in kinds:
        catalog = Catalog(kind, tracks[kind])
        width = len(queries[kind][0][2])
        reference = None
        for backend in (["inverted"] if kind == "peaks" else methods):
            t0 = perf_counter()
            index = catalog.index(width, backend, engine=engine, **single_options(backend, kernel, threads))
            build_time = perf_counter() - t0
            times, errors, results = [], [], []
            for name, offset, sequence in queries[kind]:
                t0 = perf_counter()
                hits = index.search(sequence, k=5)
                times.append(1000 * (perf_counter() - t0))
                results.append(hits)
                if hits and hits[0].track == name:
                    errors.append(abs(hits[0].seconds - offset))
            resolved = index.backend.engine.kernel if backend in NATIVE else None
            workers = index.backend.engine.threads if backend in NATIVE else None
            del index
            if reference is None:
                reference = results
            elif backend in EXACT and results != reference:
                raise RuntimeError(f"{kind}/{backend} disagrees with linear search")
            overlap = sum(len({h.track for h in a} & {h.track for h in b})
                          for a, b in zip(results, reference))
            total = sum(map(len, reference))
            yield {
                "engine": engine if backend in NATIVE else "external",
                "kernel": resolved, "threads": workers,
                "recall5": round(overlap / total, 5) if kind != "peaks" and total else None,
                "fingerprint": kind, "index": backend, "queries": len(paths),
                "top1": len(errors), "top5": sum(
                    any(hit.track == name for hit in hits)
                    for (name, _, _), hits in zip(queries[kind], results)
                ),
                "median_offset_error_s": round(median(errors), 4) if errors else None,
                "build_s": round(build_time, 4), "median_search_ms": round(median(times), 3),
            }
