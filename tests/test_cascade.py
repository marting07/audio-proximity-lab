from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from audioprox.catalog import Catalog
from audioprox.compare import compare, trial_keys
from audioprox.geometry import catalog_geometry, concentration, spectrum, study, token_distances
from examples.demo import generate


class GeometryTests(unittest.TestCase):
    def test_rho_and_ties(self):
        result = concentration([0, 1, 1])
        self.assertAlmostEqual(result["rho"], 1)
        self.assertAlmostEqual(result["fraction_zero"], 1/3)
        self.assertAlmostEqual(result["fraction_tied_nearest"], 1/3)
        self.assertIsNone(concentration([1, 1, 1])["rho"])

    def test_effective_rank(self):
        x = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
        self.assertEqual(spectrum(x)["participation"], 2)
        self.assertEqual(spectrum(x)["pca95"], 2)
        self.assertEqual(spectrum(np.zeros_like(x))["pca90"], 0)
        self.assertAlmostEqual(spectrum(np.tile(x[:, :1], (1, 7)))["participation"], 1)

    def test_blockwise_catalog_matches_dense_windows(self):
        rng = np.random.default_rng(4)
        a = rng.random((2100, 1)) > .3
        b = rng.random((1100, 1)) > .8
        cat = Catalog("tes", {"a": a, "b": b})
        dense = np.vstack([np.lib.stride_tricks.sliding_window_view(x[:, 0], 7)
                           for x in (a, b)])
        expected = spectrum(dense)
        result = catalog_geometry(cat, 7, pairs=200)
        self.assertEqual(result["windows"], len(dense))
        self.assertAlmostEqual(result["participation"], expected["participation"])
        self.assertEqual(result["pca95"], expected["pca95"])
        self.assertEqual(result, catalog_geometry(cat, 7, pairs=200))
        with self.assertRaises(ValueError):
            catalog_geometry(cat, 9999)

    def test_jaccard_collapses_duplicate_anchors(self):
        x = np.array([[1, 2, 3, 4], [7, 2, 3, 4]])
        y = np.array([[0, 2, 3, 4], [1, 4, 3, 4]])
        np.testing.assert_allclose(token_distances([x, y, y[1:]]), [.5, 1, .5])


class CascadeTests(unittest.TestCase):
    def test_full_budget_matches_exact_search(self):
        rng = np.random.default_rng(0)
        for kind in ("ses", "sfs", "tes"):
            def seq(n):
                x = rng.random((n, 1 if kind == "tes" else 24))
                return x if kind == "sfs" else x > 0.5

            tracks = {str(i): seq(23 + i) for i in range(12)}
            catalog = Catalog(kind, tracks)
            exact = catalog.index(25, "linear")
            cascade = catalog.index(25, "cascade", candidates=12)
            for q in (tracks["3"][-25:], seq(25)):
                self.assertEqual(cascade.search(q), exact.search(q))
                self.assertEqual(cascade.backend.evaluations, len(exact.owners))

    def test_shortlist_and_temporal_verification(self):
        rng = np.random.default_rng(11)
        seqs = {str(i): rng.random((43, 24)) > 0.5 for i in range(20)}
        catalog = Catalog("ses", seqs)
        idx = catalog.index(24, "cascade", candidates=3)
        q = seqs["6"][9:33].copy()
        hits = idx.search(q, k=2)
        # Independent coarse oracle with deterministic track tie breaks.
        mask = idx.backend.positions
        scores = {}
        for name, seq in seqs.items():
            scores[name] = min(np.count_nonzero(seq[i:i + 24].ravel()[mask] != q.ravel()[mask])
                               for i in range(20))
        expected = sorted(seqs, key=lambda name: (scores[name], name))[:3]
        chosen = [idx.names[i] for i in idx.backend.candidate_ids]
        self.assertCountEqual(chosen, expected)
        self.assertEqual(idx.backend.evaluations, 60)
        subset = Catalog("ses", {name: seqs[name] for name in expected})
        self.assertEqual(hits, subset.index(24).search(q, k=2))
        self.assertEqual(hits[0].distance, 0)

    def test_coarse_tie_rescans_entire_track(self):
        # Two windows have the same pooled code but different temporal order.
        q = np.tile([0.2, 0.8] * 4, (24, 1)).T
        seq = np.concatenate([1 - q, q])
        catalog = Catalog("sfs", {"a": seq, "b": np.zeros_like(seq)})
        idx = catalog.index(8, "cascade", candidates=1)
        hit = idx.search(q, 1)[0]
        self.assertEqual(hit.distance, 0)
        self.assertAlmostEqual(hit.seconds, 8 * catalog.feature.hop / 44100)

    def test_budget_rules(self):
        catalog = Catalog("tes", {k: np.zeros((10, 1), bool) for k in "abcd"})
        idx = catalog.index(3, "cascade", candidates=1)
        self.assertEqual([h.track for h in idx.search(np.zeros((3, 1), bool), 2)], ["a", "b"])
        with self.assertRaises(ValueError):
            catalog.index(3, "cascade", candidates=0)
        with self.assertRaises(ValueError):
            catalog.index(3, "linear", candidates=2)
        self.assertEqual(trial_keys(["cascade"], [1, 1, 5]), ["linear", "cascade-1", "cascade-5"])
        with self.assertRaises(ValueError):
            trial_keys(["linear"], [1])

    def test_paired_report(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            generate(root)
            stats = study(root / "tracks", 6, 5, 42, 10)
            self.assertEqual(stats["metrics"]["peaks"]["pairs"], 15)
            out = root / "results"
            with redirect_stdout(StringIO()):
                compare(root / "tracks", out, "ses", 6, 5, 42, 15, ["cascade"], budgets=[5, 6])
            rows = json.loads((out / "summary.json").read_text())["results"]
            self.assertEqual(len(rows), 6)
            for r in rows[-2:]:
                self.assertEqual(r["source_retained"], 6)
                self.assertEqual(r["top1_agreement"], 6)
                self.assertEqual(r["recall5"], 1)
