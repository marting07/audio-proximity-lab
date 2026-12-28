"""Persistent, fixed-length SES/SFS catalogs. All large arrays are mapped by NumPy."""
import json
from pathlib import Path

import numpy as np

from .indexes import native_module


def _windows(kind, width):
    if kind not in ("ses", "sfs") or width != (24 if kind == "ses" else 25):
        raise ValueError("Expected five-second SES or SFS windows")
    return width


def describe(kind, windows):
    """Preserve temporal order, using 24 bytes per anchor."""
    if kind == "ses":
        # Per-frame proportion of Bark bands with increasing entropy.
        x = windows.mean(axis=-1)
    else:
        # Pool adjacent band pairs separately before and after the midpoint.
        halves = (windows[..., :12, :], windows[..., 12:, :])
        x = np.concatenate([part.mean(axis=-2).reshape(*part.shape[:-2], 12, 2).mean(axis=-1)
                            for part in halves], axis=-1)
    return np.ascontiguousarray(np.rint(255 * np.clip(x, 0, 1)), dtype=np.uint8)


def prepare(folder, kind, count, frames, width, blocks):
    """Stream (tracks, frames, 24) batches in track ID order into a new directory."""
    width = _windows(kind, width)
    if count < 1 or frames < width:
        raise ValueError("Empty catalog or short tracks")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    positions = np.linspace(0, frames-width, min(7, frames-width+1), dtype=int)
    shape = (count, frames * (3 if kind == "ses" else 24))
    dtype = np.uint8 if kind == "ses" else np.float64
    data = np.lib.format.open_memmap(folder/'tracks.npy', 'w+', dtype, shape)
    codes = np.lib.format.open_memmap(folder/'anchors.npy', 'w+', np.uint8,
                                      (count, len(positions), 24))
    start = 0
    for batch in blocks:
        end = start + len(batch)
        if (batch.shape != (len(batch), frames, 24) or end > count
                or batch.dtype != (np.bool_ if kind == "ses" else np.float64)
                or not np.isfinite(batch).all()):
            raise ValueError("Invalid fingerprint block")
        rows = batch.reshape(len(batch), -1)
        data[start:end] = np.packbits(rows, axis=1) if kind == "ses" else rows
        for j, p in enumerate(positions):
            codes[start:end, j] = describe(kind, batch[:, p:p+width])
        start = end
    if start != count:
        raise ValueError("Incomplete catalog")
    data.flush()
    codes.flush()
    meta = dict(version=1, kind=kind, tracks=count, frames=frames, width=width, anchors=len(positions))
    (folder/'catalog.json').write_text(json.dumps(meta))


def _metadata(folder):
    meta = json.loads((folder/'catalog.json').read_text())
    width = _windows(meta['kind'], meta['width'])
    if (meta['version'] != 1 or not 1 <= meta['tracks'] <= 20_000_000
            or meta['frames'] < width or meta['anchors'] != min(7, meta['frames']-width+1)):
        raise ValueError("Incompatible mapped catalog")
    return meta


def _map(path, dtype, shape):
    a = np.load(path, mmap_mode='r', allow_pickle=False)
    if a.dtype != dtype or a.shape != shape or not a.flags.c_contiguous or not a.flags.aligned:
        raise ValueError(f"Invalid mapped array {path.name}")
    return a


def _anchors(folder, meta):
    return _map(folder/'anchors.npy', np.uint8,
                (meta['tracks'], meta['anchors'], 24)).reshape(-1, 24)


def build(folder, method, engine):
    """Write a new routing file. Either engine can subsequently open it."""
    from tempfile import NamedTemporaryFile
    import os
    folder = Path(folder)
    if method not in ('hnsw', 'ivfpq') or engine not in ('cpp', 'rust'):
        raise ValueError("Expected hnsw/ivfpq and cpp/rust")
    dest = folder/f'{method}-{engine}.npy'
    if dest.exists():
        raise FileExistsError(dest)
    codes = _anchors(folder, _metadata(folder))
    words = native_module(engine).mapped_build(codes, method)
    with NamedTemporaryFile(dir=folder) as tmp:
        np.save(tmp, words)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, dest)
    return dest


class MappedIndex:
    """Open read-only mappings. Results are (distance, track number, frame offset)."""

    def __init__(self, folder, method='linear', engine='cpp', *, built_by=None, threads=8):
        folder = Path(folder)
        meta = _metadata(folder)
        self.kind = meta['kind']
        self.count = meta['tracks']
        self.width = meta['width']
        self.anchors = meta['anchors']
        self.method = method
        self.threads = threads
        if engine not in ('cpp', 'rust') or not 1 <= threads <= 64:
            raise ValueError("Invalid engine or thread count")
        self.native = native_module(engine)
        binary = self.kind == 'ses'
        self.data = _map(folder/'tracks.npy', np.uint8 if binary else np.float64,
                         (self.count, meta['frames'] * (3 if binary else 24)))
        self.scan = self.native.mapped_ses if binary else self.native.mapped_sfs
        if method == 'linear':
            return
        owner = built_by or engine
        if method not in ('hnsw', 'ivfpq') or owner not in ('cpp', 'rust'):
            raise ValueError("Unknown persistent index")
        self.codes = _anchors(folder, meta)
        path = folder/f'{method}-{owner}.npy'
        self.words = np.load(path, mmap_mode='r', allow_pickle=False)
        w = self.words
        n = len(self.codes)
        if w.dtype != np.int32 or w.ndim != 1 or not w.flags.aligned:
            raise ValueError("Invalid routing table")
        if method == 'hnsw':
            if not (17*n+2 <= len(w) <= 81*n+2 and w[1] == n+2 and w[n+1] == len(w)):
                raise ValueError("Invalid graph size")
        elif len(w) != 3 + 25*min(n, 128) + 24*min(n, 16) + 2*n:
            raise ValueError("Invalid posting table size")

    def _select(self, queries, budget):
        codes = describe(self.kind, queries)
        # Compensate for anchor spacing. Neutral padding represents 50% rising bands.
        if self.kind == 'ses' and self.anchors > 1:
            offsets = [0, *(s for d in range(1, 12) for s in (d, -d))]
            padded = np.pad(codes, ((0, 0), (11, 11)), constant_values=128)
            codes = np.stack([padded[:, 11+s:35+s] for s in offsets], axis=1)
        views = codes.size // (len(queries)*24)
        depth = min(budget, 2*((budget+views-1)//views)) if views > 1 else budget
        while True:
            ranked = self.native.mapped_select(self.words, self.codes, codes.reshape(-1, 24),
                                                self.method, self.anchors, depth, self.threads)
            if views == 1:
                return np.sort(np.asarray(ranked, dtype=np.int32), axis=1)
            rows = np.asarray(ranked, dtype=np.int32).reshape(len(queries), views, depth)
            # Interleave by rank across shifts. Increase depth on heavy overlap.
            unique = [list(dict.fromkeys(r.T.ravel().tolist()))[:budget] for r in rows]
            if all(len(r) == budget for r in unique):
                return np.sort(np.asarray(unique, dtype=np.int32), axis=1)
            depth = min(budget, 2*depth)

    def search_batch(self, queries, *, candidates=512, k=5):
        q = np.asarray(queries)
        binary = self.kind == 'ses'
        if (q.ndim != 3 or not len(q) or q.shape[1:] != (self.width, 24)
                or q.dtype != (np.bool_ if binary else np.float64) or not np.isfinite(q).all()
                or not 1 <= k <= self.count or candidates < 1):
            raise ValueError("Invalid query or result count")
        budget = min(self.count, max(k, candidates))
        ids = np.empty((len(q), 0), dtype=np.int32)
        if self.method != 'linear':
            ids = self._select(q, budget)
        rows = np.ascontiguousarray(q).reshape(len(q), -1)
        if binary:
            rows = np.packbits(rows, axis=1)
        return self.scan(self.data, rows, ids, k, self.threads)


def from_catalog(source, folder, engine='cpp'):
    """Convert an existing equal-length Catalog and retain its ordered track names."""
    from .catalog import Catalog
    cat = Catalog.load(source)
    if cat.kind not in ('ses', 'sfs') or len({len(a) for a in cat.tracks.values()}) != 1:
        raise ValueError("Expected an equal-length SES or SFS catalog")
    arrays = list(cat.tracks.values())
    blocks = (np.stack(arrays[a:a+4096]) for a in range(0, len(arrays), 4096))
    prepare(folder, cat.kind, len(arrays), len(arrays[0]), 24 if cat.kind == 'ses' else 25, blocks)
    (Path(folder)/'names.json').write_text(json.dumps(list(cat.tracks)))
    for method in ('hnsw', 'ivfpq'):
        build(folder, method, engine)


def search_wav(folder, query, method, engine, built_by, candidates, k, threads):
    from .features import FINGERPRINTS, HOP, RATE, read_wav
    ix = MappedIndex(folder, method, engine, built_by=built_by, threads=threads)
    labels = Path(folder)/'names.json'
    names = json.loads(labels.read_text()) if labels.exists() else range(ix.count)
    if len(names) != ix.count:
        raise ValueError("Track names do not match catalog")
    q = FINGERPRINTS[ix.kind].extract(read_wav(query))
    hits = ix.search_batch(q[None], candidates=candidates, k=min(ix.count, k))[0]
    return [dict(track=names[t], distance=d, seconds=start*HOP/RATE) for d, t, start in hits]
