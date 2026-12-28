"""Persistent Hamming, MIH and OPQ with paired temporal verification."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from audioprox import persistent
from audioprox.engines import verify
from audioprox.features import HOP, RATE

if __package__:
    from .advanced_chart import chart
    from .ann_scale import check_hits
    from .global_scale import ENGINES, Population, construct, peak, prepare
else:
    from advanced_chart import chart
    from ann_scale import check_hits
    from global_scale import ENGINES, Population, construct, peak, prepare


def methods(kind):
    return ('binary-hnsw', 'mih') if kind == 'ses' else ('ivfpq', 'opq')


def settings(kind):
    yield 'linear', 0, 0
    for budget in (512, 4096):
        for j, method in enumerate(methods(kind)):
            for keep in ((0, 5, 32) if j == 0 else (32, 5, 0)):
                yield method, budget, keep


def stem(method, budget, keep, engine):
    suffix = {0: '', 5: '-vote', 32: '-vote32'}[keep]
    return f'{method}-{budget}{suffix}-{engine}'


def measure(trial, folder, output, method, budget, keep, engine):
    meta = json.loads((trial/'trial.json').read_text())
    ids = np.random.default_rng(42).permutation(meta['tracks'])[:16]
    with np.load(trial/'queries.npz') as z:
        q = np.ascontiguousarray(np.concatenate([z[case][ids] for case in ('clean', 'noisy')]))
    persistent.native_module(engine)
    start = perf_counter()
    ix = persistent.MappedIndex(folder, method, engine, threads=8)
    row = dict(kind=ix.kind, size=ix.count, engine=engine, method=method, budget=budget,
               temporal=bool(keep), finalists=keep, open_ms=(perf_counter()-start)*1000, threads=8)
    for phase in ('first', 'repeat'):
        start = perf_counter()
        selected = (ix._select(q, budget) if budget else np.empty((len(q), 0), np.int32))
        rows = q.reshape(len(q), -1)
        if ix.kind == 'ses':
            rows = np.packbits(rows, axis=1)
        middle = perf_counter()
        hits = ix.verify(rows, selected, 5, bool(keep), keep)
        end = perf_counter()
        row[phase] = len(q)/(end-start)
        row[phase+'_select_ms'] = (middle-start)*1000
        row[phase+'_verify_ms'] = (end-middle)*1000
        row[phase+'_mib'] = peak()
        if phase == 'first':
            previous = hits, selected
        elif previous[0] != hits or not np.array_equal(previous[1], selected):
            raise ValueError("Different retrieval after reusing the index")
    h = np.asarray(hits).reshape(2, len(ids), 5, 3)
    ranks = h[..., 1].astype(np.int64)
    row['top1'] = (ranks[..., 0] == ids).sum(axis=1).tolist()
    row['included'] = (np.any(selected == np.tile(ids, 2)[:, None], axis=1).sum().item()
                       if budget else len(q))
    base = output/stem(method, budget, keep, engine)
    np.savez(base.with_suffix('.npz'), ids=ids, ranks=ranks, starts=h[..., 2]*HOP/RATE,
             distances=h[..., 0], selected=selected)
    base.with_suffix('.json').write_text(json.dumps(row))
    print(json.dumps(row), flush=True)


def benchmark(trial, folder, output):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               VECLIB_MAXIMUM_THREADS='1', MKL_NUM_THREADS='1')
    kind = persistent._metadata(folder)['kind']
    output.mkdir(parents=True, exist_ok=False)
    for j, (method, budget, vote) in enumerate(settings(kind)):
        for e in ENGINES[::1 if j%2 == 0 else -1]:
            subprocess.run([sys.executable, __file__, trial, folder, output, '--worker',
                            method, str(budget), str(vote), e], env=env, check=True)


def distortion(folder, method, engine):
    """Decode a deterministic subset disjoint from the evenly spaced training set."""
    codes = np.load(folder/'anchors.npy', mmap_mode='r').reshape(-1, 24)
    words = np.load(folder/f'{method}-{engine}.npy', mmap_mode='r')
    prefix = 576 if method == 'opq' else 0
    rotation = words[:576].reshape(24, 24)/32768 if prefix else np.eye(24)
    if np.max(np.abs(rotation.T@rotation-np.eye(24))) > .001:
        raise ValueError("Invalid orthogonal rotation")
    k, b = words[prefix:prefix+2]
    a = prefix+2
    centers = words[a:a+k*24].reshape(k, 24)
    a += k*24
    books = words[a:a+b*24].reshape(6, b, 4)
    a += b*24
    offsets = words[a:a+k+1]
    training = np.arange(4096)*len(codes)//4096
    sample = np.setdiff1d(np.arange(1, len(codes), 128), training)
    found = []
    loss = 0.
    for cell, (start, end) in enumerate(zip(offsets, offsets[1:])):
        postings = words[start:end].reshape(-1, 2)
        rows = postings[postings[:, 0] % 128 == 1]
        rows = rows[~np.isin(rows[:, 0], training)]
        found.append(rows[:, 0])
        original = codes[rows[:, 0]].astype(float)-centers[cell]
        packed = (rows[:, 1, None] >> (4*np.arange(6))) & 15
        decoded = books[np.arange(6), packed].reshape(-1, 24) @ rotation
        loss += np.sum((original-decoded)**2)
    if not np.array_equal(np.sort(np.concatenate(found)), sample):
        raise ValueError("Missing or duplicate sampled posting")
    return loss/(len(sample)*24)


def summarize(trial, catalog, output, sizes):
    from filecmp import cmp
    pop = Population(trial, 16, 42)
    lines = [f'## {pop.kind.upper()}']
    stats = []
    for n in sizes:
        folder, results = catalog/str(n), output/str(n)
        mix = np.load(folder/'donors.npy', mmap_mode='r')
        if not np.array_equal(mix, pop.mixtures(n)):
            raise ValueError("Changed population")
        for m in methods(pop.kind):
            if not cmp(folder/f'{m}-cpp.npy', folder/f'{m}-rust.npy', shallow=False):
                raise ValueError("Incompatible index files")
        title = f'{n:,}'.replace(',', ' ')
        lines += ['', f'### {pop.kind.upper()} · {title} pistas', '']
        if pop.kind == 'sfs':
            pq, opq = [distortion(folder, m, 'cpp') for m in methods(pop.kind)]
            lines += [f'Error cuadrático medio por dimensión en anclas fuera del entrenamiento '
                      f'de {pq:.3f} para IVF-PQ y {opq:.3f} para IVF-PQ con OPQ.', '']
        lines += ['| Método | Motor | Finalistas | Primer lote (q/s) | Segundo (q/s) | Selección (ms) | '
                  'Verificación (ms) | Pico (MiB) | Incluida | Limpia / ruido | Recall@5 (%) |',
                  '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        selected = {}
        for method, budget, vote in settings(pop.kind):
            for e in ENGINES:
                base = results/stem(method, budget, vote, e)
                path = base.with_suffix('.npz')
                with np.load(path) as z:
                    hits = dict(z)
                row = json.loads(base.with_suffix('.json').read_text())
                ranks, ids = hits['ranks'], hits['selected']
                included = int(np.any(ids == np.tile(pop.ids, 2)[:, None], axis=1).sum()) if budget else 32
                if (row['kind'] != pop.kind or row['size'] != n or row['method'] != method
                        or row['engine'] != e or row['threads'] != 8 or row['temporal'] != bool(vote)
                        or row.get('finalists', 5 if row['temporal'] else 0) != vote
                        or row['budget'] != budget or not np.array_equal(hits['ids'], pop.ids)
                        or row['included'] != included or ids.shape != (32, budget)
                        or np.any(np.diff(ids, axis=1) <= 0) or np.any((ids < 0) | (ids >= n))
                        or ranks.shape != (2, 16, 5) or ranks.min() < 0 or ranks.max() >= n
                        or np.any(np.diff(np.sort(ranks, axis=-1), axis=-1) == 0)
                        or np.any(np.diff(hits['distances'], axis=-1) < 0)
                        or row['top1'] != (ranks[..., 0] == pop.ids).sum(axis=1).tolist()):
                    raise ValueError(f"Invalid result in {base.name}")
                if budget:
                    if not np.array_equal(ids, selected.setdefault((method, budget), ids)):
                        raise ValueError("Verification mode or language changed the shortlist")
                    for candidates, found in zip(ids, ranks.reshape(-1, 5), strict=True):
                        if not np.isin(found, candidates).all():
                            raise ValueError("Result outside shortlist")
                if e == 'cpp':
                    previous = hits
                    if not budget:
                        reference = ranks
                else:
                    verify(previous, hits)
                check_hits(pop, mix, path)
                count = int(np.any(ranks[..., :, None] == reference[..., None, :], axis=-1).sum())
                row['neighbors'] = count
                row['agreement'] = int((ranks[..., 0] == reference[..., 0]).sum())
                row['finalists'] = vote
                stats.append(row)
                name = {'linear': 'SIMD', 'binary-hnsw': 'HNSW binario', 'mih': 'MIH',
                        'ivfpq': 'IVF-PQ', 'opq': 'IVF-PQ + OPQ'}[method]
                label = f'{name} {budget}' if budget else name
                lang = 'C++' if e == 'cpp' else 'Rust'
                clean, noisy = row['top1']
                lines.append(f"| {label} | {lang} | {vote or 'Sin votos'} | {row['first']:.2f} | "
                             f"{row['repeat']:.2f} | {row['repeat_select_ms']:.2f} | "
                             f"{row['repeat_verify_ms']:.2f} | {row['repeat_mib']:.1f} | "
                             f"{included} | {clean} / {noisy} | {100*count/160:.2f} |")
    (output/'summary.svg').write_text(chart(stats, max(sizes)))
    (output/'summary.json').write_text(json.dumps(stats, indent=2)+'\n')
    (output/'summary.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('catalog', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--sizes', nargs='+', type=int, default=[100000, 1000000])
    parser.add_argument('--worker', nargs=4, help=argparse.SUPPRESS)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    if args.worker:
        method, budget, keep, e = args.worker
        measure(args.trial, args.catalog, args.output, method, int(budget), int(keep), e)
        return
    if min(args.sizes) < 4096 or args.sizes != sorted(set(args.sizes)):
        parser.error("Expected increasing sizes of at least 4096")
    if not args.audit:
        for n in args.sizes:
            folder = args.catalog/str(n)
            if not folder.exists():
                prepare(args.trial, folder, n)
            meta = persistent._metadata(folder)
            for m in methods(meta['kind']):
                for e in ENGINES:
                    if not (folder/f'{m}-{e}.npy').exists():
                        construct(folder, m, e)
            benchmark(args.trial, folder, args.output/str(n))
    summarize(args.trial, args.catalog, args.output, args.sizes)


if __name__ == '__main__':
    main()
