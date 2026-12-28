"""Reproducible paired trials. Keep all derived data under the chosen local directory."""

import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from .catalog import Catalog, METHODS, wav_paths
from .features import RATE, read_wav
from .indexes import EXACT, INDEXES, NATIVE, ROUTED, single_options


def prepare(folder, out, kind="ses", limit=999, seconds=5, seed=42, snr=15):
    paths = wav_paths(folder)[:limit]
    if len(paths) != limit:
        raise ValueError(f"Expected {limit} WAV files, found {len(paths)}")
    samples = round(seconds * RATE)
    if samples < 1 or not np.isfinite(snr):
        raise ValueError("Invalid duration or SNR")
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    noise_rng = np.random.default_rng([seed, 1])
    extract = METHODS[kind].extract
    tracks, offsets, clean, noisy = {}, [], [], []
    start_time = perf_counter()
    for path in sorted(paths, key=lambda p: p.relative_to(folder).as_posix()):
        name = path.relative_to(folder).as_posix()
        audio = read_wav(path)
        if len(audio) < samples:
            raise ValueError(f"Track too short: {name}")
        start = rng.integers(len(audio) - samples + 1)
        clip = audio[start:start + samples]
        noise = noise_rng.normal(size=samples)
        noise *= np.linalg.norm(clip) / np.linalg.norm(noise) * 10 ** (-snr / 20)
        tracks[name] = extract(audio)
        offsets.append(start / RATE)
        clean.append(extract(clip))
        noisy.append(extract(clip + noise))
    catalog = Catalog(kind, tracks)
    catalog.save(out / "catalog.npz")
    np.savez(out / "queries.npz", clean=clean, noisy=noisy, offsets=offsets)
    meta = dict(fingerprint=kind, tracks=len(paths), seed=seed, seconds=seconds,
                snr_db=snr, prepare_s=round(perf_counter() - start_time, 3),
                width=len(clean[0]), dimensions=clean[0].size,
                windows=sum(len(seq) - len(clean[0]) + 1 for seq in tracks.values()))
    (out / "trial.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def measure(out, backend, count=None, engine="cpp", *, kernel="auto", threads=1):
    import resource

    meta = json.loads((out / "trial.json").read_text())
    catalog = Catalog.load(out / "catalog.npz")
    names = list(catalog.tracks)
    ids = np.arange(len(names))
    if count is not None:
        if not 1 <= count <= len(names):
            raise ValueError("Invalid query count")
        ids = np.random.default_rng(meta["seed"]).permutation(ids)[:count]
    with np.load(out / "queries.npz", allow_pickle=False) as f:
        queries = {key: f[key][ids] for key in ("clean", "noisy", "offsets")}

    t0 = perf_counter()
    method, candidates = split_key(backend)
    index = catalog.index(meta["width"], method, candidates=candidates, engine=engine,
                          **single_options(method, kernel, threads))
    build_s = perf_counter() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = peak / (1024 ** 2 if sys.platform == "darwin" else 1024)
    results = []
    for case in ("clean", "noisy"):
        times, errors, ranks, counts, hits5 = [], [], [], [], 0
        screen, verify, retained = [], [], 0
        for i, offset, seq in zip(ids, queries["offsets"], queries[case]):
            t0 = perf_counter()
            hits = index.search(seq, k=5)
            times.append((perf_counter() - t0) * 1000)
            if method == "cascade":
                screen.append(index.backend.screen_ms)
                verify.append(index.backend.verify_ms)
                retained += int(i) in index.backend.candidate_ids
            counts.append(index.backend.evaluations)
            ranks.append([[h.track, h.seconds, h.distance] for h in hits])
            hits5 += any(h.track == names[i] for h in hits)
            if hits[0].track == names[i]:
                errors.append(abs(hits[0].seconds - offset))
        baseline = out / f"linear-{case}.json"
        if backend == "linear":
            baseline.write_text(json.dumps(dict(ids=ids.tolist(), ranks=ranks)))
        ref = json.loads(baseline.read_text())
        if ref["ids"] != ids.tolist():
            raise ValueError("Query IDs differ from the exhaustive reference")
        expected = ref["ranks"]
        if backend in EXACT and ranks != expected:
            raise RuntimeError(f"Incorrect exact results for {backend}/{case}")
        overlap = sum(len({h[0] for h in a} & {h[0] for h in b})
                      for a, b in zip(ranks, expected))
        agreement = sum(a[0] == b[0] for a, b in zip(ranks, expected))
        audit = {}
        if method == "cascade":
            audit = dict(candidate_tracks=len(index.backend.candidate_ids),
                         source_retained=retained,
                         screen_windows=index.backend.window_count,
                         screen_p50_ms=round(float(np.median(screen)), 4),
                         verify_p50_ms=round(float(np.median(verify)), 4))
        results.append(dict(
            top1_agreement=agreement, **audit,
            kernel=index.backend.engine.kernel if method in NATIVE else None,
            threads=index.backend.engine.threads if method in NATIVE else None,
            engine=engine if method in NATIVE else "external", index=backend, case=case, queries=len(ids), top1=len(errors), top5=hits5,
            recall5=round(overlap / sum(map(len, expected)), 5),
            median_error_s=round(float(np.median(errors)), 4) if errors else None,
            build_s=round(build_s, 4), peak_mib=round(peak_mib, 1),
            p50_ms=round(float(np.median(times)), 4),
            p95_ms=round(float(np.percentile(times, 95)), 4),
            mean_evaluations=round(float(np.mean(counts)), 1) if None not in counts else None))
    return results


def run(out, backends, count=None, engine="cpp", *, kernel="auto", threads=1):
    # One process per backend to isolate allocations and high-water marks.
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    for name in backends:
        command = [sys.executable, "-m", "audioprox.compare", str(out), name, engine, kernel, str(threads)]
        if count is not None:
            command.append(str(count))
        try:
            rows = json.loads(subprocess.check_output(command, env=env, text=True))
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Failed trial for {name} (exit {exc.returncode})") from exc
        (out / f"{name}.json").write_text(json.dumps(rows, indent=2) + "\n")
        for row in rows:
            print(json.dumps(row), flush=True)


def report(out, backends):
    """Create an aggregate report that does not contain track names."""
    meta = json.loads((out / "trial.json").read_text())
    results = [r for key in backends for r in json.loads((out / f"{key}.json").read_text())]
    lines = [
        f"## {meta['fingerprint'].upper()} · {results[0].get('engine', 'cpp')}",
        "",
        f"{meta['tracks']} pistas · {meta['windows']} ventanas · {meta['dimensions']} dimensiones",
        "",
        f"{results[0]['queries']} consultas por condición de {meta['seconds']:g} s "
        f"con semilla {meta['seed']}. El ruido blanco se añadió a {meta['snr_db']:g} dB de SNR.",
        "",
    ]
    for case, heading in (("clean", "Limpias"), ("noisy", "Con ruido")):
        lines += [
            f"### {heading}", "",
            "| Índice | Top 1 | Top 5 | Recall@5 | p50 ms | p95 ms | Distancias | Construcción s | Pico MiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in results:
            if r["case"] != case:
                continue
            count = r["mean_evaluations"]
            distances = "n/d" if count is None else f"{count:.0f}"
            lines.append(
                f"| {r['index']} | {r['top1']} | {r['top5']} | {r['recall5']:.2%} "
                f"| {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | {distances} "
                f"| {r['build_s']:.3f} | {r['peak_mib']:.1f} |"
            )
        lines.append("")
    stages = [r for r in results if "source_retained" in r]
    if stages:
        lines += [
            "### Selección y verificación", "",
            "| Condición | Candidatas | Origen retenido | Top 1 idéntico | Selección p50 ms | Verificación p50 ms |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for r in stages:
            lines.append(
                f"| {r['case']} | {r['candidate_tracks']} | {r['source_retained']} "
                f"| {r['top1_agreement']} | {r['screen_p50_ms']:.3f} | {r['verify_p50_ms']:.3f} |"
            )
        lines += ["", "Las distancias de la segunda etapa cuentan solo verificaciones completas.",
                  "La selección recorre todas las ventanas con códigos reducidos.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(dict(trial=meta, results=results), indent=2) + "\n")


def split_key(key):
    if key in INDEXES:
        return key, None
    method, _, suffix = key.rpartition("-")
    if method not in ("cascade", *ROUTED) or not suffix.isdecimal() or int(suffix) < 1:
        raise ValueError("Invalid index or candidate count")
    return method, int(suffix)


def trial_keys(backends, budgets=None):
    if not set(backends) <= INDEXES.keys():
        raise ValueError("Invalid backend")
    keys = list(dict.fromkeys(["linear", *backends]))
    if budgets is not None:
        eligible = set(keys).intersection(("cascade", *ROUTED))
        if not eligible or not budgets or min(budgets) < 1:
            raise ValueError("Positive budgets require cascade or a native ANN index")
        expanded = []
        for name in keys:
            if name in eligible:
                expanded.extend(f"{name}-{b}" for b in dict.fromkeys(budgets))
            else:
                expanded.append(name)
        keys = expanded
    return keys


def compare(folder, out, kind, limit, seconds, seed, snr, backends, count=None, budgets=None, engine="cpp", *, kernel="auto", threads=1):
    if engine == "rust" and not set(backends) <= set(NATIVE):
        raise ValueError("Rust requires native indexes")
    if count is not None and not 1 <= count <= limit:
        raise ValueError("Query count must be between 1 and the catalog size")
    keys = trial_keys(backends, budgets)
    meta = prepare(folder, out, kind, limit, seconds, seed, snr)
    print(json.dumps(meta), flush=True)
    run(out, keys, count, engine, kernel=kernel, threads=threads)
    report(out, keys)


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1]), sys.argv[2],
                             int(sys.argv[6]) if len(sys.argv) > 6 else None, sys.argv[3],
                             kernel=sys.argv[4], threads=int(sys.argv[5]))))
