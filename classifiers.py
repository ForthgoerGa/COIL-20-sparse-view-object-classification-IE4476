"""Classifiers evaluated over a grid of nested dimensionalities.

Both functions take features whose first k columns form the k-dimensional
representation and return predictions for every k in `grid`, shape
(len(grid), n_test). A row of -1 means the classifier could not be built.
"""
import numpy as np
from scipy import linalg


def nn_curve(Ztr, ytr, Zte, grid):
    """Nearest-neighbour classifier, Euclidean distance."""
    D = np.zeros((len(Zte), len(Ztr)))
    out = np.full((len(grid), len(Zte)), -1)
    gi = 0
    for k in range(1, grid[-1] + 1):
        D += (Zte[:, k - 1, None] - Ztr[None, :, k - 1]) ** 2   # add one dimension
        if k == grid[gi]:
            out[gi] = ytr[D.argmin(axis=1)]
            gi += 1
    return out


def maha_curve(Ztr, ytr, Zte, grid):
    """Minimum Mahalanobis distance classifier.

    Distance to each class mean under the pooled within-class covariance, both
    estimated from the training features in the k-dimensional subspace.
    """
    classes = np.unique(ytr)
    M = np.stack([Ztr[ytr == c].mean(axis=0) for c in classes])
    R = Ztr - M[np.searchsorted(classes, ytr)]
    Sw = R.T @ R / len(Ztr)
    out = np.full((len(grid), len(Zte)), -1)
    for gi, k in enumerate(grid):
        try:
            L = linalg.cholesky(Sw[:k, :k], lower=True)
        except linalg.LinAlgError:
            continue                                            # singular covariance
        A = linalg.solve_triangular(L, Zte[:, :k].T, lower=True).T
        B = linalg.solve_triangular(L, M[:, :k].T, lower=True).T
        D = (A ** 2).sum(1)[:, None] - 2 * A @ B.T + (B ** 2).sum(1)[None, :]
        out[gi] = classes[D.argmin(axis=1)]
    return out
