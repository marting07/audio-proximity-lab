"""Guard the nested population, the global merge and the independent clip control."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
from io import StringIO
import unittest

import numpy as np

from audioprox.catalog import Catalog
from examples.scale import Population, audit, clip_locations, merge, report, run, run_clips


class ScaleTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def trial(self, kind):
        folder = self.root / kind
        folder.mkdir()
        data = np.random.default_rng(17).random((12, 9, 24))
        if kind == "ses":
            data = data > .5
        data[0] = data[11]  # identical tracks in different shards
        Catalog(kind, {f"{i:02d}": x for i, x in enumerate(data)}).save(folder / "catalog.npz")
        np.savez(folder / "queries.npz", clean=data[:, :4], noisy=data[:, 2:6], offsets=np.zeros(12))
        (folder / "trial.json").write_text(json.dumps(dict(fingerprint=kind, width=4, tracks=12)))
        return folder

    def test_distractors_preserve_prefix_and_exclude_targets(self):
        pop = Population(self.trial("ses"), 4, 15)
        mix = pop.mixtures(48)
        np.testing.assert_array_equal(mix[:12], pop.mixtures(24))
        self.assertEqual(len(np.unique(mix, axis=0)), 36)
        self.assertFalse(np.isin(mix, pop.ids).any())
        self.assertTrue(all(len(set(row)) == 4 for row in mix))
        db = pop.block(10, 15, mix)
        seq = list(db.tracks.values())
        np.testing.assert_array_equal(seq[:2], pop.base[10:])
        for j in range(4):
            bands = slice(j*6, (j+1)*6)
            np.testing.assert_array_equal(seq[2][:, bands], pop.base[mix[0,j], :, bands])
        with self.assertRaises(ValueError):
            pop.mixtures(11)

    def test_shard_merge_matches_unpartitioned_for_both_metrics(self):
        for kind in ("ses", "sfs"):
            pop = Population(self.trial(kind), 4, 42)
            mix = pop.mixtures(30)
            full = pop.block(0, 30, mix).index(4, "linear", kernel="portable")
            expected = [[] for _ in pop.queries]
            merge(expected, [full.search(q) for q in pop.queries])
            actual = [[] for _ in pop.queries]
            for a in range(0, 30, 6):
                part = pop.block(a, a+6, mix).index(4, "vp", kernel="portable", threads=2)
                merge(actual, part.search_batch(pop.queries))
            self.assertEqual(expected, actual)

    def test_real_clip_control_uses_unique_locations(self):
        pop = Population(self.trial("sfs"), 4, 7)
        track, offset = clip_locations(pop, np.arange(12)*.2, 50)
        self.assertEqual(len(set(zip(track, offset))), 50)
        self.assertFalse(np.isin(track[12:], pop.ids).any())
        self.assertTrue(np.all(offset < pop.windows))
        with self.assertRaises(ValueError):
            clip_locations(pop, np.zeros(12), 100)

    @unittest.skipUnless(find_spec("audioprox_rust"), "Requires ./rust")
    def test_both_studies_and_mismatched_settings(self):
        sizes = [12, 24]
        methods = ["linear", "kd", "cascade", "perm"]
        for kind in ("ses", "sfs"):
            folder = self.trial(kind)
            for clips in (True, False):
                out = folder / ("clips" if clips else "full")
                out.mkdir()
                for method in methods:
                    for engine in ("cpp", "rust"):
                        with redirect_stdout(StringIO()):
                            if clips:
                                run_clips(folder, out, engine, method, sizes, 4, 42, 2, 5)
                            else:
                                run(folder, out, engine, method, sizes, 6, 4, 42, 2, 5)
                rows = audit(out, methods, sizes)
                self.assertEqual(rows[24, "kd", "rust"]["recall5"], 1.)
                self.assertIn("ventanas" if clips else "sintéticas", report(rows, methods, sizes))
                target = out / "kd-rust.json"
                bad = json.loads(target.read_text())
                bad[-1]["seed"] += 1
                target.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    audit(out, methods, sizes)
