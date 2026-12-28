"""Shared adapter for packed Hamming and double-precision Euclidean search."""

from functools import partial
from operator import index
from time import perf_counter_ns

import numpy as np

from .approximate import HNSW, LSH


def native_module(engine):
    if engine == "cpp":
        from . import _native
        if not hasattr(_native.Binary, "search_batch"):
            raise ValueError("Update C++ extension with python -m pip install -e .")
        return _native
    if engine in ("rust", "rust-copy"):
        try:
            import audioprox_rust
        except ImportError as exc:
            raise ValueError("Rust extension unavailable. Run python -m pip install ./rust") from exc
        if not hasattr(audioprox_rust.Binary, "search_batch"):
            raise ValueError("Update Rust extension with python -m pip install ./rust")
        return audioprox_rust
    raise ValueError(f"Unknown engine: {engine}")


def packed(vectors):
    bits = np.packbits(vectors, axis=-1)
    extra = -bits.shape[-1] % 8
    if extra:
        padding = [(0, 0)] * bits.ndim
        padding[-1] = (0, extra)
        bits = np.pad(bits, padding)
    return bits.view(np.uint64)


class MetricIndex:
    def __init__(self, vectors, owners, metric, *, method, engine="cpp", kernel="auto", threads=1):
        native = native_module(engine)
        args = []
        if method in ("laesa", "perm"):
            # Sharing explicit references avoids different C++ and Rust shuffles.
            count = min(len(owners), 16 if method == "laesa" else 32)
            args = [np.random.default_rng(42).choice(len(owners), count, replace=False).tolist()]
        self.binary = metric == "hamming"
        matrix = packed(vectors) if self.binary else vectors.frames
        constructor = native.Binary if self.binary else native.Euclidean
        width = 1 if self.binary else vectors.width
        options = dict(kernel=kernel, threads=threads)
        if engine == "rust":
            # Both arrays are private products of packing/concatenation. Freeze
            # the uint8 backing store as well as its uint64 view for Hamming.
            if self.binary:
                matrix.base.setflags(write=False)
            matrix.setflags(write=False)
            options["shared"] = True
        self.engine = constructor(matrix, owners, method, width, *args, **options)
        if engine == "rust" and self.engine.shared_bytes != matrix.nbytes:
            raise RuntimeError("Rust failed to share the full NumPy catalog")

    def search(self, q, k):
        hits, self.evaluations = self.engine.search(packed(q) if self.binary else q, k)
        return hits

    def search_batch(self, queries, k):
        rows = packed(queries) if self.binary else queries
        results = self.engine.search_batch(rows, k)
        self.evaluations = sum(count for _, count in results)
        return [hits for hits, _ in results]


class Cascade(MetricIndex):
    """Select tracks by compact window scores, then scan all their exact offsets."""

    def __init__(self, vectors, owners, metric, *, candidates=64, engine="cpp", kernel="auto", threads=1):
        self.budget = index(candidates)
        if self.budget < 1:
            raise ValueError("Candidate count must be positive")
        super().__init__(vectors, owners, metric, method="linear", engine=engine,
                         kernel=kernel, threads=threads)
        self.window_count = len(owners)
        if self.binary:
            # Sample the same bit positions in the query and every database window.
            dim = vectors.shape[1]
            rng = np.random.default_rng(42)
            self.positions = np.sort(rng.choice(dim, min(dim, 384), replace=False))
            self.codes = np.empty((len(owners), (len(self.positions) + 63) // 64), np.uint64)
            for start in range(0, len(owners), 4096):
                block = vectors[start:start + 4096]
                self.codes[start:start + len(block)] = self.encode(block)
        else:
            # Temporal pooling preserves band identity and coarse temporal order.
            self.bands = vectors.frames.shape[1]
            self.edges = np.linspace(0, vectors.width, min(4, vectors.width) + 1, dtype=int)
            self.codes = np.empty((len(owners), self.bands * (len(self.edges) - 1)), np.uint8)
            for start in range(0, len(owners), 2048):
                block = vectors[start:start + 2048]
                self.codes[start:start + len(block)] = self.encode(block)

    def encode(self, vectors):
        if self.binary:
            return packed(np.ascontiguousarray(vectors[:, self.positions]))
        frames = vectors.reshape(len(vectors), -1, self.bands)
        means = np.concatenate([frames[:, a:b].mean(axis=1)
                                for a, b in zip(self.edges, self.edges[1:])], axis=1)
        return np.rint(np.clip(means, 0, 1) * 255).astype(np.uint8)

    def search(self, q, k):
        t0 = perf_counter_ns()
        code = self.encode(q[None, :])
        self.candidate_ids = self.engine.shortlist(self.codes, code, max(k, self.budget))
        t1 = perf_counter_ns()
        hits, self.evaluations = self.engine.verify(
            packed(q) if self.binary else q, k, self.candidate_ids
        )
        self.screen_ms = (t1 - t0) / 1e6
        self.verify_ms = (perf_counter_ns() - t1) / 1e6
        return hits

    def search_batch(self, queries, k):
        # Each stage already splits tracks. Avoid a second level of workers.
        results, count = [], 0
        for query in queries:
            results.append(self.search(query, k))
            count += self.evaluations
        self.evaluations = count
        return results


EXACT = ("linear", "kd", "vp", "bk", "mvp", "lc", "laesa")
APPROX = ("perm", "lsh", "hnsw", "cascade")
NATIVE = (*EXACT, "perm", "cascade")
INDEXES = {name: partial(MetricIndex, method=name) for name in (*EXACT, "perm")}
INDEXES.update(lsh=LSH, hnsw=HNSW, cascade=Cascade)


def single_options(method, kernel, threads):
    """A single tree/table traversal is serial. Use search_batch for those indexes."""
    if method not in NATIVE:
        return {}
    return dict(kernel=kernel, threads=threads if method in ("linear", "cascade") else 1)
