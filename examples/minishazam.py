"""Reuse the local MiniShazam evaluator's query generator on a saved catalog."""

import argparse
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
import tempfile

import numpy as np
from scipy.io import wavfile

from audioprox.catalog import Catalog, wav_paths
from audioprox.features import RATE, read_wav


class ClipRandom(random.Random):
    """Capture the offset while preserving the evaluator's random draws."""

    def randint(self, a, b):
        self.offset = super().randint(a, b)
        return self.offset


def prepare_queries(root, trial, out, make_clip):
    meta = json.loads((trial / "trial.json").read_text())
    catalog = Catalog.load(trial / "catalog.npz")
    names = sorted(p.relative_to(root).as_posix() for p in wav_paths(root))
    if names != list(catalog.tracks) or len(names) != meta["tracks"]:
        raise ValueError("Expected the complete sorted MiniShazam WAV collection")
    rng = ClipRandom(meta["seed"])
    noise_rng = np.random.default_rng([meta["seed"], 1])
    clean, noisy, offsets = [], [], []
    extract = catalog.feature.extract
    seconds = meta["seconds"]
    for name in names:
        path = root / name
        sr, samples = wavfile.read(path, mmap=True)
        if len(samples) < int(seconds * sr):
            raise ValueError("Recording shorter than the query")
        rng.offset = 0
        # The evaluator writes a transient PCM16 WAV. Keep cleanup scoped to it.
        with TemporaryDirectory() as tmp:
            previous = tempfile.tempdir
            try:
                tempfile.tempdir = tmp
                query = Path(make_clip(str(path), seconds, rng))
                clip = read_wav(query)
            finally:
                tempfile.tempdir = previous
        if len(clip) != round(seconds * RATE):
            raise ValueError("Unexpected query duration")
        offsets.append(rng.offset / sr)
        clean.append(extract(clip))
        noise = noise_rng.normal(size=len(clip))
        noise *= np.linalg.norm(clip) / np.linalg.norm(noise) * 10 ** (-meta["snr_db"] / 20)
        noisy.append(extract(clip + noise))
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(trial / "catalog.npz", out / "catalog.npz")
    np.savez(out / "queries.npz", clean=clean, noisy=noisy, offsets=offsets)
    meta.pop("prepare_s", None)
    meta["query_source"] = "minishazam"
    (out / "trial.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from evaluate_dataset import make_query_clip

    prepare_queries(args.wav, args.trial, args.output, make_query_clip)
