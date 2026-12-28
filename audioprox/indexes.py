"""Shared adapter for packed Hamming and double-precision Euclidean search."""

from functools import partial

import numpy as np

from . import _native
from .approximate import HNSW, LSH


def packed(vectors):
    bits = np.packbits(vectors, axis=-1)
    extra = -bits.shape[-1] % 8
    if extra:
        padding = [(0, 0)] * bits.ndim
        padding[-1] = (0, extra)
        bits = np.pad(bits, padding)
    return bits.view(np.uint64)


class MetricIndex:
    def __init__(self, vectors, owners, metric, *, method):
        self.binary = metric == "hamming"
        if self.binary:
            self.engine = _native.Binary(packed(vectors), owners, method, 1)
        else:
            self.engine = _native.Euclidean(vectors.frames, owners, method, vectors.width)

    def search(self, q, k):
        hits, self.evaluations = self.engine.search(packed(q) if self.binary else q, k)
        return hits


EXACT = ("linear", "kd", "vp", "bk", "mvp", "lc", "laesa")
APPROX = ("perm", "lsh", "hnsw")
INDEXES = {name: partial(MetricIndex, method=name) for name in (*EXACT, "perm")}
INDEXES.update(lsh=LSH, hnsw=HNSW)
