from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.io import wavfile

from audioprox.benchmark import evaluate
from audioprox.catalog import Catalog, METHODS
from audioprox.features import RATE, entropy, read_wav
from audioprox.indexes import EXACT, INDEXES
from audioprox.landmarks import Inverted
from examples.demo import generate


class FeaturesTest(unittest.TestCase):
    def test_shannon(self):
        rows = np.array([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 2, 3]])
        np.testing.assert_allclose(entropy(rows, 4), [0, np.log(2), np.log(4)])

    def test_pcm_stereo_resampling(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "stereo.wav"
            wavfile.write(path, 22050, np.tile(np.int16([16384, 0]), (22050, 1)))
            x = read_wav(path)
            self.assertEqual(len(x), RATE)
            self.assertAlmostEqual(x[100:-100].mean(), 0.25, places=5)

    def test_shapes_and_domain(self):
        x = np.random.default_rng(0).normal(size=5 * RATE)
        ses = METHODS["ses"].extract(x)
        sfs = METHODS["sfs"].extract(x)
        self.assertEqual(ses.shape, (24, 24))
        self.assertEqual(ses.dtype, bool)
        self.assertEqual(sfs.shape, (25, 24))
        self.assertTrue(np.all((0 <= sfs) & (sfs <= 1)))
        self.assertEqual(METHODS["tes"].extract(x).shape, (3, 1))

    def test_bad_audio(self):
        for method in METHODS.values():
            for x in (np.ones(5 * RATE), np.arange(32), np.full(5 * RATE, np.nan)):
                with self.assertRaises(ValueError):
                    method.extract(x)


class IndexTest(unittest.TestCase):
    def test_distinct_tracks_and_ties(self):
        catalog = Catalog("tes", {
            "z": np.zeros((100, 1), bool),
            "a": np.zeros((100, 1), bool),
            "b": np.ones((100, 1), bool),
        })
        for backend in INDEXES:
            index = catalog.index(3, backend)
            q = np.zeros((3, 1), bool)
            self.assertEqual(index.search(q, 1)[0].track, "a")
            hits = index.search(q, 10)
            self.assertEqual([r.track for r in hits], ["a", "z", "b"])
            self.assertEqual([r.distance for r in hits], [0, 0, 1])
            self.assertEqual([r.seconds for r in hits], [0, 0, 0])

    def test_no_window_crosses_tracks(self):
        catalog = Catalog("tes", {"a": np.zeros((4, 1), bool), "b": np.ones((4, 1), bool)})
        for backend in INDEXES:
            hits = catalog.index(2, backend).search(np.array([[False], [True]]))
            self.assertEqual([r.distance for r in hits], [0.5, 0.5])
            with self.assertRaises(ValueError):
                catalog.index(5, backend)

    def test_randomized_equivalence(self):
        rng = np.random.default_rng(7)
        for kind in ("ses", "sfs", "tes"):
            def random_seq(n):
                values = rng.random((n, METHODS[kind].dimensions))
                return values if kind == "sfs" else values > 0.5

            catalog = Catalog(kind, {str(i): random_seq(5 + i * 4) for i in range(16)})
            indexes = [catalog.index(8, key) for key in EXACT]
            for k in (1, 3, 20):
                for _ in range(8):
                    q = random_seq(8)
                    reference = indexes[0].search(q, k)
                    for index in indexes[1:]:
                        self.assertEqual(index.search(q, k), reference)

    def test_inverted_offset_voting(self):
        pairs = np.array([[1, 2, 3, 4], [3, 5, 6, 7]])
        index = Inverted({"x": pairs + [8, 0, 0, 0], "y": pairs[:1]})
        self.assertEqual([h.votes for h in index.search(pairs)], [2, 1])
        self.assertEqual(index.search(pairs + 100), [])


class IntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        generate(cls.root)

    def test_catalog_round_trip_and_identification(self):
        for kind in METHODS:
            path = self.root / f"{kind}.npz"
            original = Catalog.build(self.root / "tracks", kind)
            original.save(path)
            with self.assertRaises(FileExistsError):
                original.save(path)
            catalog = Catalog.load(path)
            for name, seq in original.tracks.items():
                np.testing.assert_array_equal(catalog.tracks[name], seq)
            query = "tracks/sweep-3.wav" if kind == "tes" else "query.wav"
            seq = catalog.feature.extract(read_wav(self.root / query))
            for backend in (["inverted"] if kind == "peaks" else INDEXES):
                hit = catalog.index(len(seq), backend).search(seq, 1)[0]
                self.assertEqual(hit.track, "sweep-3.wav")
                self.assertAlmostEqual(hit.seconds, 0 if kind == "tes" else 2.43, delta=0.1)

    def test_benchmark(self):
        rows = list(evaluate(self.root / "tracks", ["ses", "sfs"], 4, 5, 42, 15))
        self.assertEqual(len(rows), 2 * len(INDEXES))
        self.assertTrue(all(row["top5"] == 4 for row in rows))

    def test_unknown_version(self):
        path = self.root / "invalid.npz"
        np.savez(path, version=100, kind="sfs", names=["sweep"],
                 lengths=[1], values=np.zeros((1, 24)))
        with self.assertRaises(ValueError):
            Catalog.load(path)


if __name__ == "__main__":
    unittest.main()
