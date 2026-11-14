"""COIL-20 loading and the sparse-view train/test partition.

COIL-20 (processed): 20 objects on a turntable, 72 views each (5 degree steps),
128x128 grey-level images, already cropped and intensity-normalised.
"""
import re
from pathlib import Path

import numpy as np
from PIL import Image

N_OBJ, N_VIEW, DEG_PER_VIEW = 20, 72, 5


def load_coil20(root="data/coil-20-proc", size=32):
    """Return X of shape (20, 72, size*size), values in [0, 1].

    X[c, v] is object c seen at 5*v degrees. Images are down-sampled by block
    averaging (128 -> size) and vectorised row by row.
    """
    files = sorted(Path(root).glob("obj*__*.png"))
    if len(files) != N_OBJ * N_VIEW:
        raise FileNotFoundError(f"expected 1440 images in {root}, found {len(files)}; "
                                "run download_data.py first")
    X = np.zeros((N_OBJ, N_VIEW, size * size))
    for f in files:
        c, v = map(int, re.match(r"obj(\d+)__(\d+)", f.name).groups())
        img = Image.open(f).convert("L")
        if img.size != (size, size):
            img = img.resize((size, size), Image.BOX)
        X[c - 1, v] = np.asarray(img, dtype=float).ravel() / 255.0
    return X


def sparse_view_split(m, rng, protocol="even"):
    """Pick m training views per object; all remaining views are test views.

    protocol "even":   evenly spaced views, random start angle per object.
    protocol "random": m views drawn at random per object (conventional split).
    Returns train_views, an int array (20, m), sorted by angle for "random".
    """
    if protocol == "random":
        return np.stack([np.sort(rng.choice(N_VIEW, m, replace=False))
                         for _ in range(N_OBJ)])
    if N_VIEW % m:
        raise ValueError("m must divide 72")
    step = N_VIEW // m
    offsets = rng.integers(0, step, size=N_OBJ)
    return (offsets[:, None] + step * np.arange(m)[None, :]) % N_VIEW


def split_arrays(X, train_views):
    """Turn a split into (Xtr, ytr, Xte, yte, gap_te).

    gap_te is the angular distance in degrees from each test view to the nearest
    training view of the same object.
    """
    n_obj, n_view, _ = X.shape
    Xtr, ytr, Xte, yte, gap = [], [], [], [], []
    for c in range(n_obj):
        tv = train_views[c]
        test = np.setdiff1d(np.arange(n_view), tv)
        diff = np.abs(test[:, None] - tv[None, :])
        circ = np.minimum(diff, n_view - diff).min(axis=1)
        Xtr.append(X[c, tv]); ytr += [c] * len(tv)
        Xte.append(X[c, test]); yte += [c] * len(test)
        gap.append(circ * DEG_PER_VIEW)
    return (np.vstack(Xtr), np.array(ytr), np.vstack(Xte), np.array(yte),
            np.concatenate(gap))
