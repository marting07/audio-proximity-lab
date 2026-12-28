"""Metric concentration and linear effective rank on matched audio excerpts."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.sparse import csr_matrix

from .catalog import Catalog, METHODS, SharedWindows, wav_paths
from .features import RATE, read_wav


def moments(d):
    mu, sigma = float(d.mean()), float(d.std())
    return dict(pairs=len(d), mean=mu, std=sigma,
                rho=mu ** 2 / (2 * sigma ** 2) if sigma else None)


def concentration(distances):
    """Chávez et al. rho, using all distinct pairs of the empirical sample."""
    d = np.asarray(distances, dtype=float)
    if not d.size or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("Expected finite nonnegative pairwise distances")
    matrix = squareform(d)
    np.fill_diagonal(matrix, np.inf)
    nearest = np.min(matrix, axis=1)
    return dict(**moments(d),
                median_nearest=float(np.median(nearest)),
                fraction_zero=float(np.mean(d == 0)),
                fraction_tied_nearest=float(np.mean((matrix == nearest[:, None]).sum(axis=1) > 1)))


def spectrum(points):
    """Centered covariance, without rescaling coordinates or using labels."""
    centered = points.astype(np.float64) - points.mean(axis=0)
    gram = centered.T @ centered if centered.shape[1] <= len(points) else centered @ centered.T
    return effective_rank(gram, points.shape[1])


def effective_rank(gram, dimensions):
    eigen = np.maximum(np.linalg.eigvalsh(gram)[::-1], 0)
    result = dict(dimensions=dimensions, participation=None, pca90=0, pca95=0)
    if eigen.sum():
        weights = eigen / eigen.sum()
        result["participation"] = float(1 / (weights @ weights))
        for pct in (90, 95):
            result[f"pca{pct}"] = int(np.searchsorted(weights.cumsum(), pct / 100)) + 1
    return result


def token_distances(rows):
    """Jaccard on unique (frequency, frequency, lag) sets, without anchor times."""
    # Pair frequencies fit in 9 bits and the lag fits in 7 bits.
    keys = []
    for seq in rows:
        _, a, b, lag = seq.astype(np.int64).T
        keys.append(np.unique((a << 16) | (b << 7) | lag))
    lengths = np.array(list(map(len, keys)))
    _, ids = np.unique(np.concatenate(keys), return_inverse=True)
    matrix = csr_matrix((np.ones(len(ids), dtype=np.int32), ids, np.r_[0, lengths.cumsum()]))
    overlap = (matrix @ matrix.T).toarray()
    i, j = np.triu_indices(len(rows), 1)
    return 1 - overlap[i, j] / (lengths[i] + lengths[j] - overlap[i, j])


def characterize(kind, rows):
    if kind == "peaks":
        return dict(metric="jaccard", **concentration(token_distances(rows)))
    points = np.stack(rows).reshape(len(rows), -1)
    metric = METHODS[kind].metric
    return dict(metric=metric, **concentration(pdist(points, metric)), **spectrum(points))


def study(folder: Path, limit=999, seconds=5, seed=42, long_tes=29):
    paths = wav_paths(folder)[:limit]
    if len(paths) < 3 or len(paths) != limit:
        raise ValueError("Need at least three tracks and the requested number of files")
    rng = np.random.default_rng(seed)
    samples = round(seconds * RATE)
    if samples < 3 * RATE or long_tes < 3:
        raise ValueError("TES requires at least three seconds")
    rows = {key: [] for key in METHODS}
    extended = []
    for path in sorted(paths, key=lambda p: p.relative_to(folder).as_posix()):
        audio = read_wav(path)
        if len(audio) < max(samples, long_tes * RATE):
            raise ValueError(f"Track too short for requested durations: {path}")
        start = rng.integers(len(audio) - samples + 1)
        clip = audio[start:start + samples]
        for kind, method in METHODS.items():
            rows[kind].append(method.extract(clip))
        extended.append(METHODS["tes"].extract(audio[:long_tes * RATE]))
    metrics = {kind: characterize(kind, values) for kind, values in rows.items()}
    metrics["tes_aligned"] = characterize("tes", extended)
    return dict(tracks=limit, seed=seed, seconds=seconds, long_tes=long_tes, metrics=metrics)


def save_study(folder, output, limit, seconds, seed, long_tes):
    if output.exists():
        raise FileExistsError(output)
    result = study(folder, limit, seconds, seed, long_tes)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as dest:
        json.dump(result, dest, indent=2, allow_nan=False)
        dest.write("\n")
    print(json.dumps(result, indent=2))


def catalog_geometry(catalog, width, pairs=100_000, seed=42):
    """PCA over all indexed windows and distances on uniformly sampled pairs."""
    if catalog.kind == "peaks" or width < 1 or pairs < 1:
        raise ValueError("Expected frame sequences, positive width and pair count")
    tracks = [seq for seq in catalog.tracks.values() if len(seq) >= width]
    lengths = [len(seq) - width + 1 for seq in tracks]
    if sum(lengths) < 2:
        raise ValueError("Need at least two windows")
    owners = np.repeat(np.arange(len(tracks)), lengths)
    matrix = SharedWindows(tracks, owners, width)
    n, dim = matrix.shape
    # Accumulate the centered scatter matrix in blocks, avoiding n x n storage.
    center = np.zeros(dim)
    gram = np.zeros((dim, dim))
    for start in range(0, n, 2048):
        block = matrix[start:start + 2048]
        block_mean = block.mean(axis=0)
        delta = block_mean - center
        center += delta * (len(block) / (start + len(block)))
        block -= block_mean
        gram += block.T @ block
        gram += np.outer(delta, delta) * (start * len(block) / (start + len(block)))

    rng = np.random.default_rng(seed)
    distances = np.empty(pairs)
    for start in range(0, pairs, 2048):
        out = distances[start:start + 2048]
        i = rng.integers(n, size=len(out))
        j = rng.integers(n - 1, size=len(out))
        j += j >= i
        if catalog.feature.metric == "hamming":
            out[:] = np.mean(matrix[i] != matrix[j], axis=1)
        else:
            out[:] = np.linalg.norm(matrix[i] - matrix[j], axis=1)
    return dict(fingerprint=catalog.kind, width=width, tracks=len(tracks), windows=n,
                metric=catalog.feature.metric, seed=seed, **moments(distances),
                **effective_rank(gram, dim))


def profile_trial(folder, pairs, seed):
    meta = json.loads((folder / "trial.json").read_text())
    catalog = Catalog.load(folder / "catalog.npz")
    return catalog_geometry(catalog, meta["width"], pairs, seed)
