"""Compact anchor banks for the persistent binary indexes."""
from pathlib import Path
import os
from tempfile import NamedTemporaryFile

import numpy as np


def binary_codes(blocks):
    """Interleave 192 bits into twelve 16-bit keys without changing Hamming."""
    raw = np.unpackbits(blocks, axis=-1)
    keys = raw.reshape(*blocks.shape[:-1], 16, 12).swapaxes(-1, -2)
    return np.packbits(keys, axis=-1).reshape(*blocks.shape[:-1], 24)


def positions(frames):
    # One eight-frame anchor covers seventeen possible 24-frame query starts.
    return np.minimum(np.arange(0, frames-23, 17)+16, frames-24)


def binary_bank(folder, meta, *, create=False):
    from .persistent import _map
    folder = Path(folder)
    n, frames = meta['tracks'], meta['frames']
    starts = positions(frames)
    if meta['kind'] != 'ses' or len(starts) > 64 or n*len(starts) > 20_000_000:
        raise ValueError("Expected SES with up to 64 anchors per track and 20M in total")
    path = folder/'binary.npy'
    shape = (n, len(starts), 24)
    if create and not path.exists():
        data = _map(folder/'tracks.npy', np.uint8, (n, 3*frames))
        with NamedTemporaryFile(dir=folder) as tmp:
            dst = np.lib.format.open_memmap(tmp.name, 'w+', np.uint8, shape)
            offsets = starts[:, None]*3 + np.arange(24)
            for a in range(0, n, 8192):
                dst[a:a+8192] = binary_codes(data[a:a+8192, offsets])
            dst.flush()
            del dst
            try:
                os.link(tmp.name, path)
            except FileExistsError:
                pass  # A concurrent builder installed the same bank.
    return _map(path, np.uint8, shape).reshape(-1, 24)
