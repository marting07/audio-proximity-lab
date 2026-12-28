"""Create deterministic, nonmusical WAV test signals and a noisy query."""

from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import chirp

RATE = 44100


def generate(root):
    folder = root / "tracks"
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(1234)
    t = np.arange(RATE * 12) / RATE
    for i in range(6):
        carrier = chirp(t, 230 + i * 315, 12, 4200 - i * 200)
        envelope = np.interp(t, np.arange(0, 12.1, 0.1), rng.uniform(0.05, 1, 121))
        audio = (carrier + rng.normal(0, 0.08, len(t))) * envelope * 0.6
        wavfile.write(folder / f"sweep-{i}.wav", RATE, audio.astype("float32"))
        if i == 3:
            start = round(2.43 * RATE)
            clip = audio[start:start + 5 * RATE] + rng.normal(0, 0.002, 5 * RATE)
            with (root / "query.wav").open("xb") as out:
                wavfile.write(out, RATE, clip.astype("float32"))


if __name__ == "__main__":
    generate(Path("data/demo"))
