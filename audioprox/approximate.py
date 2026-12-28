"""Candidate generators with exact per-track reranking."""

import numpy as np


class Candidates:
    def __init__(self, vectors, owners, metric):
        self.owners = owners
        self.binary = metric == "hamming"
        self.vectors = np.packbits(vectors, axis=1) if self.binary else vectors

    def search(self, q, k):
        ids, visited = self.candidates(q, k)
        ids = np.unique(ids[ids >= 0])
        # A short candidate list must not silently reduce the requested k.
        if len(np.unique(self.owners[ids])) < k:
            ids = np.arange(len(self.owners))
        if self.binary:
            dist = np.bitwise_count(self.vectors[ids] ^ np.packbits(q)).sum(axis=1)
        else:
            dist = np.empty(len(ids))
            for start in range(0, len(ids), 4096):
                block = ids[start:start + 4096]
                dist[start:start + len(block)] = np.linalg.norm(self.vectors[block] - q, axis=1)
        self.evaluations = None if visited is None else visited + len(ids)
        # IDs are sorted, so a stable sort breaks ties by track and time.
        best = {}
        for j in np.argsort(dist, kind="stable"):
            i = int(ids[j])
            best.setdefault(self.owners[i], (float(dist[j]), i))
            if len(best) == k:
                break
        return list(best.values())


class LSH(Candidates):
    tables = 24

    def __init__(self, vectors, owners, metric):
        super().__init__(vectors, owners, metric)
        rng = np.random.default_rng(42)
        if self.binary:
            self.bits = rng.integers(vectors.shape[1], size=(self.tables, 10))
        else:
            # Euclidean p-stable LSH, with independent Gaussian projections.
            self.projections = rng.normal(size=(vectors.shape[1], self.tables * 8))
            self.shifts = rng.uniform(0, 6, size=self.tables * 8)
            self.weights = rng.integers(1, 2**60, size=8, dtype=np.int64)
        hashes = np.empty((len(vectors), self.tables), dtype=np.int64)
        for i in range(0, len(vectors), 4096):
            hashes[i:i + 4096] = self.hashes(vectors[i:i + 4096])
        self.buckets = []
        for codes in hashes.T:
            order = np.argsort(codes)
            self.buckets.append((codes[order], order))

    def hashes(self, x):
        if self.binary:
            return x[:, self.bits] @ (1 << np.arange(10))
        cells = np.floor((x @ self.projections + self.shifts) / 6).astype(np.int64)
        return cells.reshape(-1, self.tables, 8) @ self.weights

    def candidates(self, q, k):
        ids = []
        for code, (keys, order) in zip(self.hashes(q[None, :])[0], self.buckets):
            lo = keys.searchsorted(code)
            hi = keys.searchsorted(code, side="right")
            ids.append(order[lo:hi])
        return np.concatenate(ids), 0


class HNSW(Candidates):
    def __init__(self, vectors, owners, metric):
        import faiss

        super().__init__(vectors, owners, metric)
        self.faiss = faiss
        self.max_windows = int(np.bincount(owners).max())
        if self.binary:
            self.graph = faiss.IndexBinaryHNSW(self.vectors.shape[1] * 8, 16)
        else:
            # Flatness lies in [0, 1]. Only graph traversal uses byte codes.
            self.graph = faiss.IndexHNSWSQ(
                vectors.shape[1], faiss.ScalarQuantizer.QT_8bit_direct, 16
            )

        self.graph.hnsw.efConstruction = 100
        self.graph.hnsw.efSearch = 128
        if self.binary:
            self.graph.add(self.vectors)
        else:
            for i in range(0, len(vectors), 4096):
                self.graph.add(self.quantize(vectors[i:i + 4096]))

    @staticmethod
    def quantize(values):
        return np.rint(np.clip(values, 0, 1) * 255).astype(np.float32)

    def candidates(self, q, k):
        x = np.packbits(q) if self.binary else self.quantize(q)
        stats = self.faiss.cvar.hnsw_stats
        before = stats.ndis
        budget = min(128, len(self.owners))
        _, ids = self.graph.search(x[None, :], budget)
        # Overlapping hits can all belong to the same recording. Ask the
        # graph for enough distinct rows to cover k owners before falling back.
        if budget < len(self.owners) and len(np.unique(self.owners[ids[ids >= 0]])) < k:
            expanded = max(budget * 2, (k - 1) * self.max_windows + 1)
            _, extra = self.graph.search(x[None, :], min(len(self.owners), expanded))
            ids = np.concatenate((ids, extra), axis=1)
        # Some FAISS builds do not expose binary distance counts.
        return ids[0], (stats.ndis - before) or None
