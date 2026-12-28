"""Persist frame sequences once and select the search index at query time."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import FINGERPRINTS, RATE, Fingerprint, read_wav
from .indexes import INDEXES, NATIVE, ROUTED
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

    def index(self, width, backend=None, *, candidates=None, engine="cpp", kernel="auto", threads=1):
        if not isinstance(threads, int) or not 1 <= threads <= 64:
            raise ValueError("Expected 1 to 64 threads")
        if kernel not in ("auto", "portable", "neon"):
            raise ValueError("Unknown SIMD kernel")
        if (threads != 1 or kernel != "auto") and (self.kind == "peaks" or (backend or "linear") not in NATIVE):
            raise ValueError("Execution settings require a native index")
        if engine not in ("cpp", "rust", "rust-copy"):
            raise ValueError(f"Unknown engine: {engine}")
        if engine != "cpp" and (self.kind == "peaks" or (backend or "linear") not in NATIVE):
            raise ValueError("This index is external to both native engines")
        if candidates is not None and backend not in ("cascade", *ROUTED):
            raise ValueError("Expected cascade or a native routing index")
        if self.kind == "peaks":
            if backend not in (None, "inverted"):
                raise ValueError("Peak pairs require the inverted index")
            return Inverted(self.tracks)
        backend = backend or "linear"
        if backend not in INDEXES:
            raise ValueError(f"Unknown frame index: {backend}")
        return WindowSearch(self, width, backend, candidates, engine, kernel, threads)


class SharedWindows:
    """Expose a dense window matrix without copying overlapping float frames."""

    def __init__(self, sequences, owners, width):
        self.frames = np.ascontiguousarray(np.concatenate(sequences), dtype=np.float64)
        self.width = width
        self.starts = np.arange(len(owners)) + owners * (width - 1)
        self.shape = (len(owners), width * self.frames.shape[1])
        self.windows = np.lib.stride_tricks.sliding_window_view(
            self.frames.ravel(), self.shape[1]
        )[::self.frames.shape[1]]

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, rows):
        return self.windows[self.starts[rows]]


class WindowSearch:
    def __init__(self, catalog, width, backend, candidates=None, engine="cpp", kernel="auto", threads=1):
        if width < 1:
            raise ValueError("Empty query")
        self.feature = catalog.feature
        self.width = width
        self.names = []
        blocks = []
        for name, seq in catalog.tracks.items():
            if len(seq) < width:
                continue
            blocks.append(seq)
            self.names.append(name)
        if not blocks:
            raise ValueError("Query is longer than every indexed track")
        lengths = [len(seq) - width + 1 for seq in blocks]
        self.starts = np.cumsum([0] + lengths[:-1])
        self.owners = np.repeat(np.arange(len(blocks)), lengths)
        if self.feature.metric == "hamming":
            windows = [np.lib.stride_tricks.sliding_window_view(seq, width, axis=0)
                       for seq in blocks]
            matrix = np.concatenate([w.swapaxes(1, 2).reshape(len(w), -1) for w in windows])
        else:
            matrix = SharedWindows(blocks, self.owners, width)
        options = {} if candidates is None else {"candidates": candidates}
        if backend in NATIVE:
            options.update(engine=engine, kernel=kernel, threads=threads)
        if backend in ROUTED:
            options["bands"] = self.feature.dimensions
        self.backend = INDEXES[backend](matrix, self.owners, self.feature.metric, **options)

    def _validate(self, sequence, k):
        if self.feature.metric == "hamming" and sequence.dtype != bool:
            raise ValueError("Expected a binary query")
        if self.feature.metric != "hamming" and sequence.dtype != np.float64:
            sequence = np.asarray(sequence, dtype=np.float64)
        if not np.isfinite(sequence).all():
            raise ValueError("Query contains non-finite values")
        if k < 1 or sequence.shape[-2:] != (self.width, self.feature.dimensions):
            raise ValueError("Invalid k or query dimensions")
        return sequence

    def search(self, sequence, k=5):
        if sequence.ndim != 2:
            raise ValueError("Expected one query")
        sequence = self._validate(sequence, k)
        hits = self.backend.search(sequence.ravel(), min(k, len(self.names)))
        return self._matches(hits)

    def search_batch(self, sequences, k=5):
        """Process equally sized queries in input order on one native index."""
        if sequences.ndim != 3 or len(sequences) == 0 or not hasattr(self.backend, "search_batch"):
            raise ValueError("Expected a nonempty batch for a native index")
        sequences = self._validate(sequences, k)
        rows = np.ascontiguousarray(sequences).reshape(len(sequences), -1)
        results = self.backend.search_batch(rows, min(k, len(self.names)))
        return [self._matches(hits) for hits in results]

    def _matches(self, hits):
        scale = self.width * self.feature.dimensions if self.feature.metric == "hamming" else 1
        result = []
        for distance, row in hits:
            owner = self.owners[row]
            start = int(row - self.starts[owner])
            result.append(Match(self.names[owner], start * self.feature.hop / RATE, distance / scale))
        return result
