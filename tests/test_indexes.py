"""Independent window oracle, approximate contracts and trial reproducibility."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from audioprox.catalog import Catalog
from audioprox.compare import compare, prepare
from audioprox.features import RATE
from audioprox.indexes import APPROX, EXACT
from examples.demo import generate


def oracle(catalog, q, k):
    """Directly slice each track. Do not reuse native ranking or row mapping."""
    ranks = []
    for name, seq in catalog.tracks.items():
        if len(seq) < len(q):
            continue
        distances = []
        for start in range(len(seq) - len(q) + 1):
            window = seq[start:start + len(q)]
            if q.dtype == bool:
                distances.append(np.mean(window != q))
            else:
                distances.append(np.linalg.norm(window - q))
        t = int(np.argmin(distances))
        ranks.append((distances[t], name, t * catalog.feature.hop / RATE))
    return sorted(ranks)[:k]


class IndexContracts(unittest.TestCase):
    def test_against_numpy_with_multiple_clusters(self):
        rng = np.random.default_rng(123)
        for kind in ("tes", "ses", "sfs"):
            dims = 1 if kind == "tes" else 24

            def seq(n):
                x = rng.random((n, dims))
                return x if kind == "sfs" else x > 0.5

            tracks = {str(i): seq(n) for i, n in enumerate([2, 21, 810, 550, 750, 14])}
            tracks["duplicate"] = tracks["3"].copy()
            catalog = Catalog(kind, tracks)
            for q in (seq(11), tracks["3"][-11:].copy()):
                expected = oracle(catalog, q, 5)
                for backend in EXACT:
                    with self.subTest(kind=kind, backend=backend):
                        index = catalog.index(len(q), backend)
                        hits = index.search(q)
                        self.assertEqual([h.track for h in hits], [r[1] for r in expected])
                        self.assertEqual([h.seconds for h in hits], [r[2] for r in expected])
                        np.testing.assert_allclose([h.distance for h in hits],
                                                   [r[0] for r in expected], atol=1e-12)
                        self.assertTrue(0 < index.backend.evaluations <= len(index.owners))

    def test_approximate_returns_real_distinct_sorted_hits(self):
        rng = np.random.default_rng(55)
        for kind in ("ses", "sfs"):
            tracks = {str(i): rng.random((65, 24)) for i in range(12)}
            if kind == "ses":
                tracks = {name: x > 0.5 for name, x in tracks.items()}
            catalog = Catalog(kind, tracks)
            q = tracks["3"][17:23]
            for key in APPROX:
                idx = catalog.index(len(q), key)
                hits = idx.search(q, 5)
                self.assertEqual(len({hit.track for hit in hits}), 5)
                self.assertEqual([h.distance for h in hits], sorted(h.distance for h in hits))
                for hit in hits:
                    t = round(hit.seconds * RATE / catalog.feature.hop)
                    window = tracks[hit.track][t:t + len(q)]
                    d = np.mean(window != q) if kind == "ses" else np.linalg.norm(window - q)
                    self.assertAlmostEqual(hit.distance, d)

    def test_hnsw_expands_concentrated_candidates(self):
        tracks = {str(i): np.full((140, 24), i / 10) for i in range(6)}
        index = Catalog("sfs", tracks).index(1, "hnsw")
        hits = index.search(tracks["0"][:1], 5)
        self.assertEqual(len({h.track for h in hits}), 5)
        self.assertEqual(hits[0].track, "0")

    def test_invalid_queries(self):
        catalog = Catalog("ses", {"a": np.zeros((16, 24), bool)})
        index = catalog.index(5, "vp")
        with self.assertRaises(ValueError):
            index.search(np.zeros((5, 24)))
        with self.assertRaises(ValueError):
            index.search(np.zeros((5, 24), bool), 0)

    def test_cluster_pruning(self):
        tracks = {str(i): np.full((1100, 24), i / 10) for i in range(5)}
        index = Catalog("sfs", tracks).index(1, "lc")
        hit = index.search(tracks["4"][:1], 1)[0]
        self.assertEqual(hit.track, "4")
        self.assertLess(index.backend.evaluations, len(index.owners))


class PairedTrial(unittest.TestCase):
    def test_preparation_and_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            generate(root)
            folder = root / "tracks"
            with self.assertRaises(ValueError):
                prepare(folder, root / "missing", limit=7)
            dest = root / "run"
            with redirect_stdout(io.StringIO()):
                compare(folder, dest, "ses", 6, 5, 31, 15, ["mvp", "lsh"], 3)
            summary = json.loads((dest / "summary.json").read_text())
            self.assertEqual(len(summary["results"]), 6)
            self.assertTrue(all(r["queries"] == 3 for r in summary["results"]))
            self.assertTrue(all(r["recall5"] == 1 for r in summary["results"][:4]))
            self.assertNotIn(".wav", (dest / "report.md").read_text())
            with self.assertRaises(FileExistsError):
                prepare(folder, dest, limit=6)
            prepare(folder, root / "run2", limit=6, seed=31, snr=5)
            with (np.load(dest / "queries.npz") as a, np.load(root / "run2/queries.npz") as b):
                for field in ["clean", "offsets"]:
                    np.testing.assert_array_equal(a[field], b[field])
                self.assertFalse(np.array_equal(a["noisy"], b["noisy"]))
