"""Exercise the candidate stage, even when the default budget would scan all tracks."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from audioprox.catalog import Catalog
from audioprox.compare import split_key, trial_keys
from audioprox.indexes import ROUTED, native_module
from examples import ann_scale

ENGINES = ("cpp", "rust") if find_spec("audioprox_rust") else ("cpp",)


class RoutingTests(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(split_key("hnsw-native"), ("hnsw-native", None))
        self.assertEqual(split_key("hnsw-native-12"), ("hnsw-native", 12))
        self.assertEqual(trial_keys(["hnsw-native", "ivfpq"], [5, 10]),
                         ["linear", "hnsw-native-5", "hnsw-native-10", "ivfpq-5", "ivfpq-10"])
        for key in ("ivfpq-0", "segments-x", "linear-64"):
            with self.assertRaises(ValueError):
                split_key(key)

    def test_segment_votes_choose_best_window_per_track(self):
        # Raw distances favor lower row IDs. Voting should choose tracks 2 and 3.
        x = np.arange(10., dtype=np.float64).reshape(10, 1)
        owners = np.repeat(np.arange(5), 2)
        codes = np.ones((10, 24), np.uint8)
        codes[1, :10] = codes[0, :10] = 0
        codes[5, :17] = codes[6, :17] = codes[9, :17] = 0
        for engine in ENGINES:
            native = native_module(engine)
            ix = native.Euclidean(x, owners, "linear", 1, threads=3)
            router = ix.make_router(codes, owners, "segments")
            result = ix.routed_batch(x[:1], np.zeros((1, 24), np.uint8), router, 2, 2)
            self.assertEqual(result, [([(4., 4), (6., 6)], 4)])

    def test_hierarchy_and_residual_lists_find_separated_groups(self):
        # Far more codes than the HNSW search beam and the IVF training sample.
        codes = np.repeat(np.arange(0, 256, 8, dtype=np.uint8), 64)
        codes = np.repeat(codes[:, None], 24, axis=1)
        labels = np.arange(len(codes), dtype=np.int64)
        values = codes[:, :1].astype(np.float64)
        for engine in ENGINES:
            for method in ROUTED:
                ix = native_module(engine).Euclidean(values, labels, "linear", 1, threads=4)
                router = ix.make_router(codes, labels, method)
                ids = [0, 512, 1024, 1984]
                hits = ix.routed_batch(values[ids], codes[ids], router, 1, 16)
                for (neighbors, count), row in zip(hits, ids, strict=True):
                    self.assertEqual(count, 16)
                    self.assertEqual(neighbors[0][0], 0., (engine, method, row))

    def test_restricted_budget_parity_and_exhaustive_limit(self):
        rng = np.random.default_rng(123)
        for kind in ("ses", "sfs"):
            values = rng.random((117, 65, 24))
            if kind == "ses":
                values = values > .5
            cat = Catalog(kind, {str(i): v for i, v in enumerate(values)})
            queries = values[3:9, 17:41]
            exact = cat.index(24).search_batch(queries)
            for name in ROUTED:
                outputs = []
                for engine in ENGINES:
                    ix = cat.index(24, name, candidates=9, engine=engine, threads=3)
                    hits = ix.search_batch(queries)
                    self.assertEqual(ix.backend.evaluations, 6 * 9 * 42)
                    self.assertEqual(hits, [ix.search(q) for q in queries])
                    for row, truth in zip(hits, exact, strict=True):
                        self.assertEqual(len({h.track for h in row}), 5)
                        self.assertGreaterEqual(row[0].distance, truth[0].distance)
                    outputs.append(hits)
                    ix.backend.budget = len(values)
                    self.assertEqual(ix.search_batch(queries), exact)
                self.assertEqual(outputs[0], outputs[-1])

    def test_invalid_native_arguments(self):
        x = np.ones((3, 1), np.float64)
        codes = np.zeros((3, 24), np.uint8)
        owners = np.arange(3, dtype=np.int64)
        for engine in ENGINES:
            ix = native_module(engine).Euclidean(x, owners, "linear", 1)
            for labels in (owners[:2], np.array([0, 0, 2]), np.array([0, -1, 2])):
                with self.assertRaises(ValueError):
                    ix.make_router(codes, labels, "segments")
            with self.assertRaises(ValueError):
                ix.make_router(codes, owners, "unknown")
            router = ix.make_router(codes, owners, "ivfpq")
            with self.assertRaises(ValueError):
                ix.routed_batch(x, codes, router, 2, 1)
            with self.assertRaises(ValueError):
                ix.routed_batch(x, codes[:1], router, 1, 1)

    @unittest.skipUnless("rust" in ENGINES, "Requires ./rust")
    def test_paired_study_and_offset_audit(self):
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            trial = Path(temp)
            out = trial / "report"
            out.mkdir()
            data = np.random.default_rng(1).random((16, 12, 24))
            db = Catalog("sfs", {f"{i:02d}": row for i, row in enumerate(data)})
            db.save(trial / "catalog.npz")
            np.savez(trial / "queries.npz", clean=data[:, :7], noisy=data[:, 3:10])
            meta = dict(fingerprint="sfs", width=7, tracks=len(data))
            (trial / "trial.json").write_text(json.dumps(meta))
            args = SimpleNamespace(trial=trial, output=out, budgets=[5, 8], shard=8,
                                   count=3, sizes=[16, 32])
            pop = ann_scale.Population(trial, args.count, 42)
            np.save(out / "donors.npy", pop.mixtures(32))
            for name in ann_scale.METHODS:
                for engine in ENGINES:
                    args.worker = name, engine
                    ann_scale.worker(args)
            runs = ann_scale.summarize(args)
            for name in ROUTED:
                self.assertEqual(runs[32, f"{name}-8", "rust"]["recall5"], 1.)
            # Agreement between two engines would not catch a common offset bug.
            for engine in ENGINES:
                path = out / f"ivfpq-5-{engine}-16.npz"
                with np.load(path) as results:
                    arrays = dict(results)
                arrays["starts"][0, 0, 0] += 1.
                np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, "offset"):
                ann_scale.summarize(args)
