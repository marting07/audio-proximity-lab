"""Persist frame sequences once and select the search index at query time."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import FINGERPRINTS, RATE, Fingerprint, read_wav
from .indexes import INDEXES
from .landmarks import HOP, Inverted, pairs

VERSION = 1
METHODS = {**FINGERPRINTS, "peaks": Fingerprint(pairs, HOP, 4, "votes")}


@dataclass(frozen=True)
class Match:
    track: str
    seconds: float
    distance: float


def wav_paths(directory: Path):
    paths = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() == ".wav")
    if not paths:
        raise ValueError(f"No WAV files in {directory}")
    return paths


class Catalog:
    def __init__(self, kind, tracks):
        self.kind = kind
        self.feature = METHODS[kind]
        self.tracks = dict(sorted(tracks.items()))
        if not self.tracks:
            raise ValueError("Empty catalog")
        for name, seq in self.tracks.items():
            if seq.ndim != 2 or not len(seq) or seq.shape[1] != self.feature.dimensions:
                raise ValueError(f"Invalid sequence shape for {name}")
            if not np.isfinite(seq).all():
                raise ValueError(f"Non-finite values in {name}")
            if self.feature.metric == "hamming" and seq.dtype != bool:
                raise ValueError("Expected binary fingerprint")

    @classmethod
    def build(cls, root, kind):
        tracks = {}
        for path in wav_paths(root):
            try:
                tracks[path.relative_to(root).as_posix()] = METHODS[kind].extract(read_wav(path))
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
        return cls(kind, tracks)

    def save(self, path):
        values = np.concatenate(list(self.tracks.values()))
        if self.feature.metric == "hamming":
            values = np.packbits(values, axis=None)
        with Path(path).open("xb") as out:
            np.savez_compressed(out, version=VERSION, kind=self.kind, names=list(self.tracks),
                                lengths=[len(seq) for seq in self.tracks.values()], values=values)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            if not {"kind", "version", "names", "lengths", "values"}.issubset(archive.files):
                raise ValueError("Incomplete catalog")
            kind = str(archive["kind"])
            if archive["version"].item() != VERSION or kind not in METHODS:
                raise ValueError("Unknown catalog version or fingerprint")
            names = archive["names"]
            if names.ndim != 1 or not len(names) or names.dtype.kind != "U":
                raise ValueError("Invalid track names")
            names = names.tolist()
            lengths = archive["lengths"]
            values = archive["values"]
        if (lengths.shape != (len(names),) or lengths.dtype.kind not in "iu"
                or np.any(lengths < 1) or len(set(names)) != len(names)):
            raise ValueError("Invalid track table")
        count = sum(map(int, lengths))
        spec = METHODS[kind]
        if spec.metric == "hamming":
            bits = count * spec.dimensions
            if values.shape != ((bits + 7) // 8,):
                raise ValueError("Invalid bit count")
            values = np.unpackbits(values, count=bits).reshape(count, -1).astype(bool)
        elif len(values) != count:
            raise ValueError("Invalid frame count")
        sequences = np.split(values, np.cumsum(lengths)[:-1])
        return cls(kind, dict(zip(names, sequences)))

    def index(self, width, backend=None):
        if self.kind == "peaks":
            if backend not in (None, "inverted"):
                raise ValueError("Peak pairs require the inverted index")
            return Inverted(self.tracks)
        backend = backend or "linear"
        if backend not in INDEXES:
            raise ValueError("Expected linear, kd or vp for frame sequences")
        return WindowSearch(self, width, backend)


class WindowSearch:
    def __init__(self, catalog, width, backend):
        if width < 1:
            raise ValueError("Empty query")
        self.feature = catalog.feature
        self.width = width
        self.names = []
        blocks = []
        for name, seq in catalog.tracks.items():
            if len(seq) < width:
                continue
            # Keep each track separate, even when clips share the same file name.
            windows = np.lib.stride_tricks.sliding_window_view(seq, width, axis=0)
            blocks.append(windows.swapaxes(1, 2).reshape(len(windows), -1))
            self.names.append(name)
        if not blocks:
            raise ValueError("Query is longer than every indexed track")
        lengths = list(map(len, blocks))
        self.starts = np.cumsum([0] + lengths[:-1])
        self.owners = np.repeat(np.arange(len(blocks)), lengths)
        self.backend = INDEXES[backend](np.concatenate(blocks), self.owners, self.feature.metric)

    def search(self, sequence, k=5):
        if k < 1 or sequence.shape != (self.width, self.feature.dimensions):
            raise ValueError("Invalid k or query dimensions")
        hits = self.backend.search(sequence.ravel(), min(k, len(self.names)))
        scale = sequence.size if self.feature.metric == "hamming" else 1
        result = []
        for distance, row in hits:
            owner = self.owners[row]
            start = int(row - self.starts[owner])
            result.append(Match(self.names[owner], start * self.feature.hop / RATE, distance / scale))
        return result
