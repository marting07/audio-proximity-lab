"""Independent peak-pair baseline inspired by the MiniShazam workflow."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter

from .features import RATE, frames

HOP = 512
SIZE = 4096


@dataclass(frozen=True)
class VoteMatch:
    track: str
    seconds: float
    votes: int


def pairs(audio):
    chunks = frames(audio, SIZE, HOP)
    # Keep peaks between roughly 100 Hz and 5.5 kHz.
    spec = np.empty((len(chunks), 503), dtype=np.float32)
    window = np.hanning(SIZE)
    for start in range(0, len(chunks), 128):
        batch = chunks[start:start + 128]
        spec[start:start + len(batch)] = np.abs(np.fft.rfft(batch * window)[:, 10:513])
    local = maximum_filter(spec, size=(11, 13))
    peaks = np.argwhere((spec == local) & (spec > spec.max() * 0.01))
    tokens = []
    for i, (t, f) in enumerate(peaks):
        n = 0
        for u, g in peaks[i + 1:]:
            if u - t > 80 or n == 6:
                break
            if u - t >= 2:
                tokens.append((t, f, g, u - t))
                n += 1
    if not tokens:
        raise ValueError("Not enough peak pairs for a landmark fingerprint")
    return np.asarray(tokens, dtype=np.int32)


class Inverted:
    def __init__(self, tracks):
        self.postings = defaultdict(list)
        for name, seq in tracks.items():
            for t, f, g, dt in seq.tolist():
                self.postings[f, g, dt].append((name, t))

    def search(self, sequence, k=5):
        votes = Counter()
        for t, f, g, dt in sequence.tolist():
            for name, anchor in self.postings.get((f, g, dt), ()):
                if anchor >= t:
                    votes[name, anchor - t] += 1
        best = {}
        for (name, offset), count in votes.items():
            hit = (-count, offset)
            if name not in best or hit < best[name]:
                best[name] = hit
        ranking = sorted((neg, name, offset) for name, (neg, offset) in best.items())
        return [VoteMatch(name, offset * HOP / RATE, -neg) for neg, name, offset in ranking[:k]]
