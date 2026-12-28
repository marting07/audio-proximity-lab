"""Benchmark global mapped indexes against the same full-length fingerprints."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

from audioprox import persistent
from audioprox.engines import MIB
from audioprox.features import HOP, RATE

if __package__:
    from .scale import Population
else:
    from scale import Population


def prepare(trial, folder, size):
    pop = Population(trial, 16, 42)
    mix = pop.mixtures(size)

    def blocks():
        for start in range(0, size, 4096):
            cat = pop.block(start, min(size, start+4096), mix)
            yield np.stack(list(cat.tracks.values()))

    persistent.prepare(folder, pop.kind, size, pop.base.shape[1], pop.width, blocks())
    np.save(folder/'donors.npy', mix)


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (MIB if sys.platform == 'darwin' else 1024)


def construct(folder, method, engine):
    persistent.native_module(engine)
    t = perf_counter()
    path = persistent.build(folder, method, engine)
    row = dict(method=method, engine=engine, build_s=perf_counter()-t,
               build_peak=peak(), index_mib=path.stat().st_size/MIB)
    (folder/f'{method}-{engine}-build.json').write_text(json.dumps(row))
    print(folder, row, flush=True)


METHODS = (('linear', 0), *((m, b) for b in (64, 512, 4096) for m in ('hnsw', 'ivfpq')))
ENGINES = ('cpp', 'rust')


def measure(trial, folder, method, engine, budget):
    # Don't load the reference catalog into the process whose RSS we measure.
    import psutil
    meta = json.loads((trial/'trial.json').read_text())
    ids = np.random.default_rng(42).permutation(meta['tracks'])[:16]
    with np.load(trial/'queries.npz') as z:
        q = np.concatenate([z[case][ids] for case in ('clean', 'noisy')])
    persistent.native_module(engine)
    proc = psutil.Process()
    t = perf_counter()
    ix = persistent.MappedIndex(folder, method, engine)
    elapsed = perf_counter()-t
    row = dict(kind=ix.kind, method=method, engine=engine, budget=budget, size=ix.count,
               open_ms=elapsed*1000, ready_mib=proc.memory_info().rss/MIB, queries=len(q))
    for phase in ('first', 'repeat'):
        t = perf_counter()
        hits = ix.search_batch(q, candidates=budget or ix.count)
        row[phase] = len(q)/(perf_counter()-t)
        row[phase+'_mib'] = peak()
        if phase == 'first':
            previous = hits
        elif hits != previous:
            raise ValueError("Repeated batch changed")
    hit = np.asarray(hits).reshape(2, len(ids), 5, 3)
    base = folder/f'{method}-{budget}-{engine}'
    ranks = hit[..., 1].astype(np.int64)
    row['top1'] = (ranks[:, :, 0] == ids).sum(axis=1).tolist()
    np.savez(base.with_suffix('.npz'), ids=ids, ranks=ranks,
             distances=hit[..., 0], starts=hit[..., 2]*HOP/RATE)
    base.with_suffix('.json').write_text(json.dumps(row))
    print(json.dumps(row), flush=True)


def settings(size):
    # Match the total candidate fraction of the earlier 64/5000 sharded study.
    fraction = round(size * 64 / 5000)
    if fraction in {budget for _, budget in METHODS}:
        return METHODS
    return METHODS + (('hnsw', fraction), ('ivfpq', fraction))


def benchmark(trial, folder):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               VECLIB_MAXIMUM_THREADS='1', MKL_NUM_THREADS='1')
    size = persistent._metadata(folder)['tracks']
    for j, (method, budget) in enumerate(settings(size)):
        for engine in ENGINES[::1 if j%2 == 0 else -1]:
            subprocess.run([sys.executable, __file__, trial, folder, '--worker',
                            method, engine, str(budget)], env=env, check=True)


def summarize(trial, output, sizes, prior=None):
    import filecmp
    from audioprox.engines import verify
    if __package__:
        from .ann_chart import chart
        from .ann_scale import check_hits
    else:
        from ann_chart import chart
        from ann_scale import check_hits
    pop = Population(trial, 16, 42)
    runs, lines = {}, [f'## {pop.kind.upper()}']
    for size in sizes:
        folder = output/str(size)
        mix = np.load(folder/'donors.npy', mmap_mode='r')
        if not np.array_equal(mix, pop.mixtures(size)):
            raise ValueError("Donor list changed")
        for method in ('hnsw', 'ivfpq'):
            if not filecmp.cmp(folder/f'{method}-cpp.npy', folder/f'{method}-rust.npy', shallow=False):
                raise ValueError("Builders produced different index files")
        title = f'{size:,}'.replace(',', ' ')
        lines += ['', f'### {pop.kind.upper()} · {title} entradas', '',
                  '| Índice | Motor | Apertura (ms) | Primer lote (q/s) | Segundo (q/s) | '
                  'Pico (MiB) | Aciertos limpio / ruido | Coincide top 1 | Recall@5 (%) |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        labels = []
        for method, budget in settings(size):
            key = method if not budget else f'{method}-{budget}'
            labels.append(key)
            for e in ENGINES:
                base = folder/f'{method}-{budget}-{e}'
                row = json.loads(base.with_suffix('.json').read_text())
                path = base.with_suffix('.npz')
                with np.load(path) as z:
                    hits = dict(z)
                ranks = hits['ranks']
                if (row['kind'] != pop.kind or row['size'] != size or row['method'] != method
                        or row['budget'] != budget or row['engine'] != e or row['queries'] != 32
                        or not np.array_equal(hits['ids'], pop.ids) or ranks.shape != (2, 16, 5)
                        or ranks.min() < 0 or ranks.max() >= size
                        or np.any(np.diff(np.sort(ranks, axis=-1), axis=-1) == 0)
                        or np.any(np.diff(hits['distances'], axis=-1) < 0)
                        or row['top1'] != (ranks[..., 0] == pop.ids).sum(axis=1).tolist()):
                    raise ValueError("Invalid global benchmark metadata or hits")
                if e == 'cpp':
                    previous = hits
                    if not budget:
                        reference = ranks
                else:
                    verify(previous, hits)
                if prior and not budget:
                    with np.load(prior/f'linear-{e}-{size}.npz') as saved:
                        verify(saved, hits)
                check_hits(pop, mix, path)
                agreement = int((ranks[..., 0] == reference[..., 0]).sum())
                recall = np.any(ranks[..., :, None] == reference[..., None, :], axis=-1).mean()
                row.update(recall5=recall, qps=row['repeat'], candidates=budget, peak_mib=row['repeat_mib'])
                runs[size, key, e] = row
                lang = 'C++' if e == 'cpp' else 'Rust'
                clean, noisy = row['top1']
                lines.append(f"| {key} | {lang} | {row['open_ms']:.2f} | {row['first']:.2f} | "
                             f"{row['repeat']:.2f} | {row['peak_mib']:.1f} | {clean} / {noisy} | "
                             f"{agreement} | {100*recall:.2f} |")
    (output/'global.md').write_text('\n'.join(lines)+'\n')
    (output/'global.svg').write_text(chart(runs, labels, max(sizes), global_index=True))
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--sizes', type=int, nargs='+', default=[100000, 1000000])
    parser.add_argument('--worker', nargs=3, help=argparse.SUPPRESS)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--prior', type=Path, help='Compare exhaustive results with ann_scale.py')
    args = parser.parse_args()
    if args.worker:
        method, engine, budget = args.worker
        measure(args.trial, args.output, method, engine, int(budget))
        return
    if min(args.sizes) < 4096 or args.sizes != sorted(set(args.sizes)):
        parser.error("Sizes must be increasing and at least 4096")
    if not args.audit:
        for size in args.sizes:
            folder = args.output/str(size)
            prepare(args.trial, folder, size)
            for engine in ENGINES:
                for method in ('hnsw', 'ivfpq'):
                    construct(folder, method, engine)
            benchmark(args.trial, folder)
    summarize(args.trial, args.output, args.sizes, args.prior)


if __name__ == '__main__':
    main()
