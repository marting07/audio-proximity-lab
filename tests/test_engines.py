"""End-to-end checks for the optional Rust package and paired replay."""

from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import random
import tempfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from audioprox.catalog import Catalog
from audioprox.compare import prepare
from audioprox.engines import replay, verify
from audioprox.indexes import NATIVE, native_module
from examples.demo import generate
from examples.minishazam import prepare_queries


class EngineSelection(unittest.TestCase):
    def test_default_cpp_and_explicit_rejection(self):
        cat = Catalog("tes", {"a": np.ones((4, 1), bool)})
        self.assertIsInstance(cat.index(1).backend.engine, native_module("cpp").Binary)
        for method in ("lsh", "hnsw"):
            with self.assertRaises(ValueError):
                cat.index(1, method, engine="rust")
        with self.assertRaises(ValueError):
            cat.index(1, engine="other")
        with patch.dict("sys.modules", {"audioprox_rust": None}):
            with self.assertRaisesRegex(ValueError, "Rust extension unavailable"):
                cat.index(1, "linear", engine="rust")

    def test_minishazam_uses_generator_and_original_order(self):
        from scipy.io import wavfile

        def make_clip(path, seconds, rng):
            sr, samples = wavfile.read(path)
            size = int(seconds * sr)
            start = rng.randint(0, len(samples) - size)
            target = Path(tempfile.tempdir) / "clip.wav"
            wavfile.write(target, sr, samples[start:start + size])
            return target

        with TemporaryDirectory() as temp:
            root = Path(temp)
            generate(root)
            trial = root / "trial"
            prepare(root / "tracks", trial, limit=6)
            prepared = root / "app"
            before = tempfile.tempdir
            prepare_queries(root / "tracks", trial, prepared, make_clip)
            self.assertEqual(before, tempfile.tempdir)
            rng = random.Random(42)
            with np.load(prepared / "queries.npz") as saved:
                expected = [rng.randint(0, 7 * 44100) / 44100 for _ in range(6)]
                np.testing.assert_array_equal(saved["offsets"], expected)
                self.assertEqual(saved["clean"].shape, saved["noisy"].shape)
            self.assertEqual((prepared / "catalog.npz").read_bytes(),
                             (trial / "catalog.npz").read_bytes())

    def test_verifier_detects_regressions(self):
        original = {key: np.arange(3, dtype=float) for key in ("ids", "ranks", "starts", "distances")}
        for field in original:
            other = dict(original)
            other[field] = other[field] + 1
            with self.assertRaisesRegex(RuntimeError, field):
                verify(original, other)
        other = dict(original, distances=original["distances"] + 1e-15)
        self.assertLess(verify(original, other), 1e-12)
        with self.assertRaisesRegex(RuntimeError, "distances"):
            verify(original, other, tolerance=0)


@unittest.skipUnless(find_spec("audioprox_rust"), "Install ./rust for cross-engine tests")
class EngineParity(unittest.TestCase):
    def test_all_methods_across_metrics_and_ties(self):
        rng = np.random.default_rng(361)
        for kind in ("ses", "sfs", "tes"):
            def seq(n):
                x = rng.random((n, 1 if kind == "tes" else 24))
                return x if kind == "sfs" else x > 0.5

            tracks = {str(i): seq(80 + 3 * i) for i in range(18)}
            tracks["copy"] = tracks["1"].copy()
            tracks["short"] = seq(7)
            cat = Catalog(kind, tracks)
            for width in (3, 24, 25):
                queries = [seq(width), tracks["1"][-width:], tracks["5"][:width]]
                if kind == "sfs":
                    queries[0] = queries[0].astype(np.float32)
                for method in NATIVE:
                    options = {"candidates": 6} if method == "cascade" else {}
                    cpp, rust = (cat.index(width, method, engine=e, **options)
                                 for e in ("cpp", "rust"))
                    for k, query in zip((1, 5, 30), queries):
                        with self.subTest(kind=kind, method=method, width=width, k=k):
                            a, b = cpp.search(query, k), rust.search(query, k)
                            self.assertEqual([(r.track, r.seconds) for r in a],
                                             [(r.track, r.seconds) for r in b])
                            np.testing.assert_allclose([r.distance for r in a],
                                                       [r.distance for r in b],
                                                       rtol=1e-12, atol=1e-12)
                            if method == "cascade":
                                self.assertCountEqual(cpp.backend.candidate_ids,
                                                      rust.backend.candidate_ids)
                            self.assertTrue(0 < rust.backend.evaluations <= len(rust.owners))

    def test_rejects_invalid_layout_and_owns_copy(self):
        rust = native_module("rust")
        x = np.ones((2, 1), dtype=np.uint64)
        with self.assertRaises(ValueError):
            rust.Binary(x, np.array([1, 1]), "linear", 1)
        index = rust.Binary(x, np.array([0, 1]), "linear", 1)
        x[:] = 0
        self.assertEqual(index.search(x[0], 1)[0], [(1.0, 0)])
        with self.assertRaises(ValueError):
            index.verify(x[0], 1, [2])
        with self.assertRaises(ValueError):
            index.shortlist(x, np.ones(2, dtype=np.uint64), 1)

    def test_replay_complete_and_aggregated(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            generate(root)
            trial = root / "trial"
            prepare(root / "tracks", trial, limit=6)
            with redirect_stdout(StringIO()):
                results = replay(trial, root / "out", ["cascade"], [5], 4)
            self.assertTrue(results["complete"])
            report = (root / "out" / "engines.md").read_text()
            self.assertIn("cascade-5 | Rust", report)
            self.assertIn("linear | C++", report)
            self.assertNotIn(".wav", report)
            self.assertNotIn(".wav", json.dumps(results))
            self.assertEqual(len(results["methods"]), 2)
            for row in results["methods"]:
                self.assertEqual(row["max_distance_error"], 0)
                for key in ("cpp", "rust"):
                    self.assertGreater(row[key]["peak_mib"], 0)
                    self.assertEqual(row[key]["queries_per_case"], 4)
                    self.assertEqual(row[key]["index"], row["cpp"]["index"])
