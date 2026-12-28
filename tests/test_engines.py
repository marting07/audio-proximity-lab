"""End-to-end checks for the optional Rust package and paired replay."""

from contextlib import redirect_stdout
import gc
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import random
import tempfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from audioprox.catalog import Catalog
from audioprox.compare import prepare
from audioprox.engines import replay, verify
from audioprox.indexes import NATIVE, native_module
from examples.demo import generate
from examples.memory_report import summarize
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
                            nbytes = (sum(len(x) for x in tracks.values() if len(x) >= width) * 24 * 8
                                      if kind == "sfs" else
                                      len(rust.owners) * ((width * query.shape[1] + 63) // 64) * 8)
                            self.assertEqual(rust.backend.engine.shared_bytes, nbytes)
                            self.assertTrue(0 < rust.backend.evaluations <= len(rust.owners))

    def test_numpy_buffer_lifetime_and_release(self):
        rust = native_module("rust")
        for constructor, dtype in ((rust.Binary, np.uint64), (rust.Euclidean, np.float64)):
            with self.subTest(dtype=dtype):
                matrix = np.array([[1], [2]], dtype=dtype)
                matrix.setflags(write=False)
                ref = weakref.ref(matrix)
                ix = constructor(matrix, np.arange(2), "linear", 1, shared=True)
                self.assertEqual(ix.shared_bytes, matrix.nbytes)
                del matrix
                gc.collect()
                self.assertIsNotNone(ref())
                query = np.array([2], dtype=dtype)
                self.assertEqual(ix.search(query, 1)[0], [(0.0, 1)])
                self.assertEqual(ix.verify(query, 1, [1])[0], [(0.0, 1)])
                del ix
                gc.collect()
                self.assertIsNone(ref())

    def test_shared_catalog_requires_read_only_aligned_c_array(self):
        rust = native_module("rust")
        matrix = np.array([[1], [2]], dtype=np.uint64)
        owners = np.arange(2)
        with self.assertRaisesRegex(ValueError, "read-only"):
            rust.Binary(matrix, owners, "linear", 1, shared=True)
        matrix.setflags(write=False)
        ix = rust.Binary(matrix, owners, "linear", 1, shared=True)
        with self.assertRaises(ValueError):
            matrix[0] = 3
        matrix.setflags(write=True)
        with self.assertRaisesRegex(ValueError, "read-only"):
            ix.search(np.zeros(1, dtype=np.uint64), 1)
        with self.assertRaisesRegex(ValueError, "read-only"):
            ix.verify(np.zeros(1, dtype=np.uint64), 1, [1])
        unaligned = np.ndarray((2, 1), np.uint64, bytearray(17), offset=1)
        for bad in (unaligned, matrix[::-1]):
            bad.setflags(write=False)
            with self.assertRaisesRegex(ValueError, "aligned C"):
                rust.Binary(bad, owners, "linear", 1, shared=True)

    def test_index_isolated_from_source_tracks(self):
        for kind in ("sfs", "ses"):
            track = np.ones((20, 24), dtype=float if kind == "sfs" else bool)
            cat = Catalog(kind, {"a": track})
            query = track[:4].copy()
            ix = cat.index(4, "cascade", engine="rust")
            self.assertTrue(track.flags.writeable)
            track[:] = 0
            del cat, track
            self.assertEqual(ix.search(query)[0].distance, 0.0)

    def test_rejects_invalid_layout_and_owns_copy(self):
        rust = native_module("rust")
        x = np.ones((2, 1), dtype=np.uint64)
        with self.assertRaises(ValueError):
            rust.Binary(x, np.array([1, 1]), "linear", 1)
        index = rust.Binary(x, np.array([0, 1]), "linear", 1)
        self.assertEqual(index.shared_bytes, 0)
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
                results = replay(trial, root / "out", ["cascade"], [5], 4,
                                 include_copy=True, round_number=2)
            self.assertTrue(results["complete"])
            self.assertEqual(results["round_number"], 2)
            with self.assertRaises(ValueError):
                replay(trial, root / "bad", ["linear"], parallel=True, include_copy=True)
            report = (root / "out" / "engines.md").read_text()
            aggregate = summarize([root / "out"])
            self.assertIn("cascade-5 | Rust compartido", aggregate)
            self.assertIn("linear | Rust con copia", aggregate)
            self.assertEqual({line.count("|") for line in aggregate.splitlines()
                              if line.startswith("|")}, {11})
            with self.assertRaisesRegex(ValueError, "Repeated round"):
                summarize([root / "out", root / "out"])
            self.assertIn("cascade-5 | Rust", report)
            self.assertIn("linear | C++", report)
            self.assertNotIn(".wav", report)
            self.assertNotIn(".wav", json.dumps(results))
            self.assertEqual(len(results["methods"]), 2)
            for row in results["methods"]:
                self.assertEqual(row["max_distance_error"], 0)
                self.assertGreater(row["rust"]["shared_bytes"], 0)
                self.assertEqual(row["rust-copy"]["shared_bytes"], 0)
                for key in ("cpp", "rust", "rust-copy"):
                    self.assertGreater(row[key]["peak_mib"], 0)
                    self.assertEqual(row[key]["queries_per_case"], 4)
                    self.assertEqual(row[key]["index"], row["cpp"]["index"])
