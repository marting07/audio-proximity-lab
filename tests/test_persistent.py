"""Independent reductions, cross-language reopen and damaged file handling."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from audioprox.persistent import MappedIndex, build, prepare

ENGINES = ('cpp', 'rust') if find_spec('audioprox_rust') else ('cpp',)


class MappedTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_both_builders_and_readers(self):
        for kind, width in [('ses', 24), ('sfs', 25)]:
            folder = self.root/kind
            x = np.random.default_rng(7).random((143, width+10, 24))
            if kind == 'ses':
                x = x > .5
            x[2] = x[1]
            q = x[1:4, 5:5+width]
            prepare(folder, kind, len(x), x.shape[1], width, [x[:10], x[10:]])
            expected = []
            for row in q:
                windows = np.lib.stride_tricks.sliding_window_view(x, width, axis=1).swapaxes(2, 3)
                if kind == 'ses':
                    scores = (windows != row).mean(axis=(2, 3))
                else:
                    scores = np.linalg.norm(windows-row, axis=(2, 3))
                expected.append(sorted((s.min(), i, s.argmin()) for i, s in enumerate(scores))[:5])
            for engine in ENGINES:
                ix = MappedIndex(folder, engine=engine, threads=3)
                self.assertIsInstance(ix.data, np.memmap)
                self.assertFalse(ix.data.flags.writeable)
                np.testing.assert_allclose(ix.search_batch(q), expected, atol=1e-12)
            for method in ('hnsw', 'ivfpq'):
                paths = [build(folder, method, e) for e in ENGINES]
                self.assertEqual(paths[0].read_bytes(), paths[-1].read_bytes())
                with self.assertRaises(FileExistsError):
                    build(folder, method, 'cpp')
                answers = []
                for writer in ENGINES:
                    for reader in ENGINES:
                        index = MappedIndex(folder, method, reader, built_by=writer, threads=2)
                        self.assertIsInstance(index.words, np.memmap)
                        self.assertFalse(index.words.flags.writeable)
                        restricted = index.search_batch(q, candidates=11)
                        answers.append(restricted)
                        for hits in restricted:
                            self.assertEqual(len(set(h[1] for h in hits)), 5)
                            self.assertEqual(sorted(hits), hits)
                        np.testing.assert_allclose(index.search_batch(q, candidates=len(x)), expected,
                                                   atol=1e-12)
                for result in answers:
                    np.testing.assert_allclose(result, answers[0], atol=1e-12)

    def test_corrupt_offsets(self):
        folder = self.root/'corrupt'
        x = np.zeros((6, 25, 24), dtype=np.float64)
        prepare(folder, 'sfs', 6, 25, 25, [x])
        for method in ('hnsw', 'ivfpq'):
            path = build(folder, method, 'cpp')
            words = np.load(path)
            if method == 'hnsw':
                words[0] = 99999
            else:
                words[2+24*12] = -1
            np.save(path, words)
            for e in ENGINES:
                index = MappedIndex(folder, method, e, built_by='cpp')
                with self.assertRaises(ValueError):
                    index.search_batch(x)

    def test_singleton_and_input_contract(self):
        folder = self.root/'tiny'
        x = np.ones((1, 24, 24), dtype=bool)
        prepare(folder, 'ses', 1, 24, 24, [x])
        for e in ENGINES:
            for method in ('ivfpq', 'hnsw'):
                build(folder, method, e)
                index = MappedIndex(folder, method, e)
                self.assertEqual(index.search_batch(x, k=1), [[(0., 0, 0)]])
                for invalid in (x[:0], x[:, :-1], x.astype(float)):
                    with self.assertRaises(ValueError):
                        index.search_batch(invalid, k=1)
        with self.assertRaises(FileExistsError):
            prepare(folder, 'ses', 1, 24, 24, [x])
        with self.assertRaises(ValueError):
            prepare(self.root/'bad', 'ses', 2, 24, 24, [x])
        with self.assertRaises(FileNotFoundError):
            MappedIndex(self.root/'bad')

    def test_pq_shortlist_matches_full_sort_of_probed_cells(self):
        # Independently decode the on-disk nibbles, including ties between anchors.
        folder = self.root/'pq'
        rng = np.random.default_rng(81)
        x = rng.random((500, 32, 24))
        prepare(folder, 'sfs', len(x), 32, 25, [x])
        build(folder, 'ivfpq', 'cpp')
        q = rng.integers(0, 256, (5, 24), dtype=np.uint8)
        ix = MappedIndex(folder, 'ivfpq')
        w = ix.words
        centers = w[2:2+128*24].reshape(128, 24)
        base = 2+128*24
        books = w[base:base+384].reshape(6, 16, 4)
        offsets = w[base+384:base+384+129]
        for limit in (1, 40):
            expected = []
            for query in q:
                pool = []
                order = np.argsort(((centers-query)**2).sum(axis=1), kind='stable')
                for j, c in enumerate(order):
                    for row, bits in w[offsets[c]:offsets[c+1]].reshape(-1, 2):
                        code = [(bits >> (4*d)) & 15 for d in range(6)]
                        anchor = centers[c] + books[np.arange(6), code].ravel()
                        pool.append((int(((anchor-query)**2).sum()), int(row)))
                    if j >= 3 and len(pool) >= limit*7:
                        break
                expected.append(list(dict.fromkeys(row//7 for _, row in sorted(pool)))[:limit])
            for e in ENGINES:
                reader = MappedIndex(folder, 'ivfpq', e, built_by='cpp')
                actual = reader.native.mapped_select(w, reader.codes, q, 'ivfpq', 7, limit, 3)
                self.assertEqual(actual, expected)

    def test_broken_storage_and_invalid_candidates(self):
        folder = self.root/'shape'
        x = np.zeros((6, 25, 24), dtype=np.float64)
        prepare(folder, 'sfs', 6, 25, 25, [x])
        for engine in ENGINES:
            ix = MappedIndex(folder, 'linear', engine)
            for invalid in (-1, 6):
                bad_ids = np.full((1, 1), invalid, dtype=np.int32)
                with self.assertRaises(ValueError):
                    ix.scan(ix.data, ix.data[:1], bad_ids, 1, 2)
            with self.assertRaises(ValueError):
                ix.search_batch(np.full_like(x, np.nan))
        (folder/'tracks.npy').rename(folder/'old.npy')
        np.save(folder/'tracks.npy', x.reshape(6, -1).astype(np.float32))
        with self.assertRaises(ValueError):
            MappedIndex(folder)
