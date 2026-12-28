"""Independent checks for Hamming routing, multi-probe MIH, OPQ and alignment."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from audioprox.advanced import binary_codes, positions
from audioprox.indexes import native_module
from audioprox.persistent import MappedIndex, build, prepare


ENGINES = ('cpp', 'rust') if find_spec('audioprox_rust') else ('cpp',)


def voted_reference(tracks, q, keep, binary):
    """Independent NumPy version of the fragment vote and exact rescan."""
    windows = np.lib.stride_tricks.sliding_window_view(tracks, len(q), axis=1).swapaxes(2, 3)
    if binary:
        mismatch = windows != q
        local = mismatch.reshape(len(tracks), windows.shape[1], 6, 96).sum(axis=-1)
        exact = mismatch.mean(axis=(2, 3))
    else:
        difference = windows-q
        local = np.rint(4096*np.linalg.norm(difference[:, :, 2::5], axis=3)).astype(np.int64)
        exact = np.linalg.norm(difference, axis=(2, 3))
    low = local.min(axis=1, keepdims=True)
    votes = (5*(local-low) <= 2*(local.mean(axis=1, keepdims=True)-low)+1e-9).sum(axis=2)
    order = np.lexsort((local.sum(axis=2), -votes))[:, :8]
    approx = np.take_along_axis(exact, order, axis=1).min(axis=1)
    ids = np.argsort(approx, kind='stable')[:keep]
    return sorted((exact[i].min(), i, exact[i].argmin()) for i in ids)


class AdvancedTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_binary_alignment_and_permutation(self):
        for frames in (24, 25, 40, 41, 42, 159, 160, 181):
            starts = positions(frames)
            self.assertTrue(all(any(0 <= s-i <= 16 for s in starts) for i in range(frames-23)))
        rng = np.random.default_rng(13)
        raw = rng.integers(0, 256, size=(50, 24), dtype=np.uint8)
        encoded = binary_codes(raw)
        self.assertEqual(encoded.shape, raw.shape)
        np.testing.assert_array_equal(np.unpackbits(encoded ^ encoded[0], axis=1).sum(axis=1),
                                      np.unpackbits(raw ^ raw[0], axis=1).sum(axis=1))

    def test_hamming_is_not_byte_l2_and_mih_probes_one_bit(self):
        q = np.zeros((1, 24), dtype=np.uint8)
        # ID 2 has no exact key but a one-bit mismatch in each of its twelve keys.
        # ID 0 is closer in byte L2 and ID 1 has many exact keys.
        codes = np.array([[3, 0]*12, [255]*2+[0]*22, [128, 0]*12, [255]*24], np.uint8)
        for e in ENGINES:
            native = native_module(e)
            for method in ('binary-hnsw', 'mih'):
                table = native.mapped_build(codes, method)
                self.assertEqual(native.mapped_select(table, codes, q, method, 1, 1, 1), [[2]])
                all_ids = native.mapped_select(table, codes, q, method, 1, 4, 1)
                self.assertEqual(all_ids, [[2, 1, 0, 3]])
                table[0] = -1
                with self.assertRaises(ValueError):
                    native.mapped_select(table, codes, q, method, 1, 1, 1)

    def test_opq_rotation_and_distances(self):
        rng = np.random.default_rng(51)
        codes = rng.integers(0, 256, size=(1700, 24), dtype=np.uint8)
        codes[:, 12:] = codes[:, :12]
        queries = codes[::200].copy()
        for e in ENGINES:
            native = native_module(e)
            w = native.mapped_build(codes, 'opq')
            rotation = w[:576].reshape(24, 24)/32768
            np.testing.assert_allclose(rotation.T@rotation, np.eye(24), atol=.001)
            self.assertGreater(np.max(np.abs(rotation-np.eye(24))), .01)
            centers = w[578:3650].reshape(128, 24)
            books = w[3650:4034].reshape(6, 16, 4)
            offsets = w[4034:4163]
            expected = []
            for q in queries:
                order = np.argsort(((centers-q)**2).sum(axis=1), kind='stable')
                pool = []
                for j, c in enumerate(order):
                    z = rotation @ (q-centers[c])
                    residual = np.sign(z)*np.floor(np.abs(z)+.5)
                    for i, packed in w[offsets[c]:offsets[c+1]].reshape(-1, 2):
                        indexes = (packed >> (4*np.arange(6))) & 15
                        decoded = books[np.arange(6), indexes].ravel()
                        pool.append((np.sum((residual-decoded)**2), int(i)))
                    if j >= 3 and len(pool) >= 8:
                        break
                expected.append([i for _, i in sorted(pool)[:8]])
            self.assertEqual(native.mapped_select(w, codes, queries, 'opq', 1, 8, 2), expected)
            w[0] = np.iinfo(np.int32).max
            with self.assertRaises(ValueError):
                native.mapped_select(w, codes, queries, 'opq', 1, 8, 2)

    def test_vote_against_independent_alignment(self):
        rng = np.random.default_rng(22)
        for binary in (False, True):
            width = 24 if binary else 25
            tracks = rng.random((45, width+53, 24))
            if binary:
                tracks = tracks > .5
            queries = [tracks[31, -width:], tracks[39, :width], tracks[10, 4:4+width][::-1]]
            expected = [voted_reference(tracks, q, 5, binary) for q in queries]
            self.assertEqual(expected[0][0][1:], (31, 53))
            rows = tracks.reshape(len(tracks), -1)
            qs = np.stack(queries).reshape(len(queries), -1)
            ids = np.tile(np.arange(45, dtype=np.int32), (len(queries), 1))
            if binary:
                rows, qs = (np.packbits(a, axis=1) for a in (rows, qs))
            for e in ENGINES:
                native = native_module(e)
                vote = native.temporal_ses if binary else native.temporal_sfs
                actual = vote(rows, qs, ids, 5, 3)
                np.testing.assert_allclose(actual, expected, atol=1e-12)
                with self.assertRaises(ValueError):
                    vote(rows, qs, ids[:, :0], 5, 3)

    def test_cross_reopen_and_exhaustive_limit(self):
        rng = np.random.default_rng(32)
        for kind, width, methods in (('ses', 24, ('mih', 'binary-hnsw')), ('sfs', 25, ('opq',))):
            folder = self.root/kind
            tracks = rng.random((71, 60, 24))
            if kind == 'ses':
                tracks = tracks > .5
            prepare(folder, kind, len(tracks), 60, width, [tracks])
            q = tracks[3:6, 14:14+width]
            linear = MappedIndex(folder)
            truth = linear.search_batch(q)
            with self.assertRaises(ValueError):
                linear.search_batch(q, temporal=True)
            with self.assertRaises(ValueError):
                build(folder, 'opq' if kind == 'ses' else 'mih', 'cpp')
            for method in methods:
                files = [build(folder, method, e) for e in ENGINES]
                self.assertEqual(files[0].read_bytes(), files[-1].read_bytes())
                restricted = []
                for e in ENGINES:
                    ix = MappedIndex(folder, method, e, built_by=ENGINES[-1], threads=3)
                    restricted.append(ix.search_batch(q, candidates=10, temporal=True, finalists=5))
                    for temporal in (True, False):
                        hits = ix.search_batch(q, candidates=71, temporal=temporal, finalists=71)
                        np.testing.assert_allclose(hits, truth, atol=1e-12)
                np.testing.assert_allclose(restricted[0], restricted[-1], atol=1e-12)
