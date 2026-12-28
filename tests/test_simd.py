"""Portable vs SIMD parity, including tails, ties and parallel query batches."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from audioprox.catalog import Catalog
from audioprox.compare import prepare
from audioprox.engines import replay, verify
from audioprox.indexes import NATIVE, native_module
from examples.demo import generate

ENGINES = ("cpp", "rust") if find_spec("audioprox_rust") else ("cpp",)


class ExecutionTests(unittest.TestCase):
    def test_parallel_batch_against_portable_single_queries(self):
        rng = np.random.default_rng(386)
        for kind, width, bands in [("ses", 24, 24), ("sfs", 25, 24), ("tes", 5, 1)]:
            def seq(size):
                x = rng.random((size, bands))
                return x if kind == "sfs" else x > .5

            tracks = {str(i): seq(width + 37 + i) for i in range(11)}
            tracks["dup"] = tracks["0"].copy()
            catalog = Catalog(kind, tracks)
            batch = np.stack([tracks["0"][:width], seq(width), tracks["6"][-width:],
                              seq(width), tracks["0"][:width]])[::-1]
            for method in NATIVE:
                options = {"candidates": 4} if method == "cascade" else {}
                ref = catalog.index(width, method, kernel="portable", **options)
                expected = [ref.search(q, 3) for q in batch]
                for engine in ENGINES:
                    with self.subTest(kind=kind, engine=engine, method=method):
                        ix = catalog.index(width, method, engine=engine, threads=3, **options)
                        self.assertEqual(ix.backend.engine.threads, 3)
                        for results in (ix.search_batch(batch, 3), [ix.search(q, 3) for q in batch]):
                            for a, b in zip(expected, results, strict=True):
                                self.assertEqual([(r.track, r.seconds) for r in a],
                                                 [(r.track, r.seconds) for r in b])
                                np.testing.assert_allclose([r.distance for r in a],
                                                           [r.distance for r in b], atol=1e-12)
                        self.assertEqual(ix.search_batch(batch[:1], 12)[0], ix.search(batch[0], 12))

    def test_vector_tails_and_overflow_boundaries(self):
        rng = np.random.default_rng(17)
        for engine in ENGINES:
            native = native_module(engine)
            for n in [1, 2, 3, 6, 9, 31, 62, 63, 127]:
                x = np.full((3, n), np.iinfo(np.uint64).max, dtype=np.uint64)
                q = np.zeros(n, dtype=np.uint64)
                ix = native.Binary(x, np.arange(3), "linear", 1, threads=4)
                self.assertEqual(ix.search(q, 2)[0], [(64 * n, 0), (64 * n, 1)])
                self.assertEqual(ix.verify(q, 2, [2, 0])[0], [(64 * n, 0), (64 * n, 2)])
                self.assertEqual(sorted(ix.shortlist(x, q, 2)), [0, 1])
            for n in [1, 7, 8, 13, 16, 17, 96, 600, 603]:
                x = rng.random((7, n))
                q = rng.random(n)
                ix = native.Euclidean(x, np.arange(7), "linear", 1, threads=3)
                hits, count = ix.search(q, 7)
                self.assertEqual(count, 7)
                np.testing.assert_allclose([d for d, i in hits], np.sort(np.linalg.norm(x-q, axis=1)))
                codes = rng.integers(0, 256, (7, n), dtype=np.uint8)
                codes[0] = 255
                expected = np.argsort((codes.astype(np.int64) ** 2).sum(1), kind="stable")[:4]
                self.assertEqual(sorted(ix.shortlist(codes, np.zeros(n, np.uint8), 4)),
                                 sorted(expected))

    def test_invalid_settings_and_batch(self):
        cat = Catalog("sfs", {"a": np.ones((4, 24))})
        for options in ({"threads": 0}, {"threads": 65}, {"kernel": "bogus"}):
            with self.assertRaises(ValueError):
                cat.index(3, **options)
        with self.assertRaises(ValueError):
            cat.index(3, "hnsw", threads=2)
        for engine in ENGINES:
            ix = cat.index(3, engine=engine)
            for bad in (np.zeros((0, 3, 24)), np.zeros((1, 2, 24)), np.full((1, 3, 24), np.nan)):
                with self.assertRaises(ValueError):
                    ix.search_batch(bad)
            with self.assertRaises(ValueError):
                ix.backend.engine.search_batch(np.ones((1, 71)), 1)

    @unittest.skipUnless("rust" in ENGINES, "Requires ./rust")
    def test_replay_with_partial_final_batch(self):
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            generate(root)
            trial = root / "trial"
            prepare(root / "tracks", trial, limit=6)
            replay(trial, root / "one", ["vp"], kernel="portable")
            summary = replay(trial, root / "batch", ["vp"], threads=3, batch_size=4)
            self.assertEqual(summary["batch_size"], 4)
            for pair in summary["methods"]:
                for engine in ENGINES:
                    row = pair[engine]
                    self.assertGreater(row["qps"], 0)
                    file = f'{row["index"]}-{engine}.npz'
                    with np.load(root/"one"/file) as a, np.load(root/"batch"/file) as b:
                        self.assertEqual(b["ms"].shape, (2, 2))
                        self.assertEqual(verify(a, b), 0)
