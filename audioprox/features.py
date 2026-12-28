"""Frame sequences inspired by Camarena-Ibarrola and Chávez (2007)."""

from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.special import entr

RATE = 44100
FRAME = 16384
HOP = FRAME // 2
BARK_HZ = [
    0, 100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720,
    2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700, 9500, 12000, 15500,
]
EDGES = np.searchsorted(np.fft.rfftfreq(FRAME, 1 / RATE), BARK_HZ)


def read_wav(path: Path) -> np.ndarray:
    rate, raw = wavfile.read(path)
    if rate <= 0 or not raw.size:
        raise ValueError(f"Invalid or empty WAV: {path}")
    x = raw.astype(np.float64)
    if raw.dtype == np.uint8:
        x = (x - 128) / 128
    elif raw.dtype.kind == "i":
        x /= -float(np.iinfo(raw.dtype).min)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite audio: {path}")
    if rate != RATE:
        factor = gcd(rate, RATE)
        x = resample_poly(x, RATE // factor, rate // factor)
    return x


def frames(x, size, hop):
    if x.ndim != 1 or len(x) < size:
        raise ValueError(f"Need at least {size / RATE:.3f} s of mono audio")
    if not np.isfinite(x).all() or np.ptp(x) == 0:
        raise ValueError("Empty, constant or non-finite signal")
    return np.lib.stride_tricks.sliding_window_view(x, size)[::hop]


def entropy(bins, count):
    """One Shannon entropy per row, over a shared discrete alphabet."""
    offsets = np.arange(len(bins))[:, None] * count
    counts = np.bincount((bins + offsets).ravel(), minlength=len(bins) * count)
    return entr(counts.reshape(len(bins), count) / bins.shape[1]).sum(axis=1)


def component_entropy(part):
    bins = np.clip(np.rint(part * 8), -256, 256).astype(int)
    return entropy(bins + 256, 513)


def spectral(x, kind):
    chunks = frames(x, FRAME, HOP)
    window = np.hanning(FRAME)
    values = np.empty((len(chunks), 24))
    for start in range(0, len(chunks), 64):
        spectrum = np.fft.rfft(chunks[start:start + 64] * window)
        batch = values[start:start + len(spectrum)]
        for b, (lo, hi) in enumerate(zip(EDGES, EDGES[1:])):
            band = spectrum[:, lo:hi]
            if kind == "ses":
                # Fixed bin edges across frames, including a bin centered at zero.
                batch[:, b] = component_entropy(band.real) + component_entropy(band.imag)
            else:
                power = np.maximum(np.abs(band) ** 2, 1e-16)
                batch[:, b] = np.exp(np.log(power).mean(axis=1)) / power.mean(axis=1)
    if kind == "ses":
        if len(values) < 2:
            raise ValueError("SES needs at least two frames (0.558 s)")
        return np.diff(values, axis=0) > 0
    return values


def temporal(x):
    chunks = frames(x, 2 * RATE, RATE)
    if len(chunks) < 2:
        raise ValueError("TES needs at least 3 seconds")
    curve = []
    for row in chunks:
        bins = np.clip((row + 1) * 128, 0, 255).astype(int)
        curve.append(entropy(bins[None, :], 256)[0])
    return (np.diff(curve) > 0)[:, None]


@dataclass(frozen=True)
class Fingerprint:
    extract: Callable[[np.ndarray], np.ndarray]
    hop: int
    dimensions: int
    metric: str


FINGERPRINTS = {
    "ses": Fingerprint(lambda x: spectral(x, "ses"), HOP, 24, "hamming"),
    "sfs": Fingerprint(lambda x: spectral(x, "sfs"), HOP, 24, "euclidean"),
    "tes": Fingerprint(temporal, RATE, 1, "hamming"),
}
