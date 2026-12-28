"""Exact nearest-track search. Rows are ordered by track and then time."""

import numpy as np
from scipy.spatial import cKDTree


class Linear:
    def __init__(self, vectors, owners, metric):
        self.vectors = vectors
        self.owners = owners
        self.binary = metric == "hamming"
        self.rows = np.arange(len(vectors))

    def distances(self, rows, q):
        x = self.vectors[rows]
        if self.binary:
            return np.count_nonzero(x != q, axis=1)
        return np.linalg.norm(x - q, axis=1)

    def consider(self, row, distance, best):
        owner = self.owners[row]
        hit = (float(distance), int(row))
        if owner not in best or hit < best[owner]:
            best[owner] = hit

    def collect(self, rows, q, best):
        for start in range(0, len(rows), 1024):
            block = rows[start:start + 1024]
            for row, d in zip(block, self.distances(block, q)):
                self.consider(row, d, best)

    def search(self, q, k):
        best = {}
        self.collect(self.rows, q, best)
        return sorted(best.values())[:k]


class KDTree(Linear):
    def __init__(self, vectors, owners, metric):
        super().__init__(vectors, owners, metric)
        self.tree = cKDTree(vectors)

    def search(self, q, k):
        # L1 on unpacked bits is exactly the Hamming count.
        p = 1 if self.binary else 2
        size = min(len(self.rows), max(8, k))
        while True:
            distances, rows = self.tree.query(q, k=size, p=p)
            if size == len(self.rows):
                candidates = np.atleast_1d(rows)
                break
            if len(np.unique(self.owners[rows])) >= k:
                # Include ties at the boundary before breaking them by row ID.
                radius = distances[-1] * (1 + 1e-10) + 1e-12
                candidates = self.tree.query_ball_point(q, radius, p=p)
                break
            size = min(2 * size, len(self.rows))
        best = {}
        self.collect(candidates, q, best)
        return sorted(best.values())[:k]


class VPTree(Linear):
    def __init__(self, vectors, owners, metric):
        super().__init__(vectors, owners, metric)
        self.root = self.partition(self.rows)

    def partition(self, rows):
        if len(rows) <= 32:
            return rows
        pivot = rows[-1]
        d = self.distances(rows[:-1], self.vectors[pivot])
        mid = len(d) // 2
        order = np.argpartition(d, mid)
        inner = self.partition(rows[order[:mid]])
        outer = self.partition(rows[order[mid:]])
        return pivot, float(d[order[mid]]), inner, outer

    def search(self, q, k):
        best = {}

        def visit(node):
            if isinstance(node, np.ndarray):
                self.collect(node, q, best)
                return
            pivot, radius, inner, outer = node
            d = float(self.distances([pivot], q)[0])
            self.consider(pivot, d, best)
            near, far = (inner, outer) if d <= radius else (outer, inner)
            visit(near)
            # A far-side point cannot be closer than |d - radius|.
            # Use the kth distinct track, not the kth matching window.
            if len(best) < k or abs(d - radius) <= sorted(best.values())[k - 1][0] + 1e-10:
                visit(far)

        visit(self.root)
        return sorted(best.values())[:k]


INDEXES = {"linear": Linear, "kd": KDTree, "vp": VPTree}
