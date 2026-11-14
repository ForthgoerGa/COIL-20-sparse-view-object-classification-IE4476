"""Linear subspace learning: PCA, LDA (Fisherface) and eigenfeature regularisation.

Every function is fitted on training data only. Features are ordered so that the
first k columns are the k-dimensional representation (nested subspaces).
"""
import numpy as np
from scipy import linalg


def scatter_matrices(Z, y):
    """Within-class and between-class scatter matrices (normalised by n)."""
    n, d = Z.shape
    mu = Z.mean(axis=0)
    Sw = np.zeros((d, d))
    Sb = np.zeros((d, d))
    for c in np.unique(y):
        Zc = Z[y == c]
        mc = Zc.mean(axis=0)
        Sw += (Zc - mc).T @ (Zc - mc)
        Sb += len(Zc) * np.outer(mc - mu, mc - mu)
    return Sw / n, Sb / n


def pca_fit(X):
    """PCA by SVD. Returns (mean, basis d x r, eigenvalues), descending.

    r = min(n-1, d) is the rank of the total scatter matrix.
    """
    mu = X.mean(axis=0)
    _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    r = min(len(X) - 1, X.shape[1])
    return mu, Vt[:r].T, s[:r] ** 2 / len(X)


def lda_fit(Z, y, p):
    """LDA on the first p PCA features Z[:, :p].

    Solves Sb w = lambda Sw w. Columns are scaled so that W' Sw W = I, i.e. the
    within-class scatter is whitened. Returns W (p x min(c-1, p)) or None if Sw
    is numerically singular.
    """
    Sw, Sb = scatter_matrices(Z[:, :p], y)
    try:
        w, V = linalg.eigh(Sb, Sw)
    except linalg.LinAlgError:
        return None
    k = min(len(np.unique(y)) - 1, p)
    return V[:, ::-1][:, :k]


def ere_fit(Z, y, mu_reg=1.0):
    """Eigenfeature regularisation and extraction (Jiang, Mandal and Kot, 2008).

    1. Eigen-decompose the within-class scatter Sw.
    2. Replace the unreliable part of its eigenspectrum by the model
       lambda_k = alpha / (k + beta), and the null space by a constant.
    3. Whiten the space with the regularised spectrum (nothing is discarded).
    4. Apply PCA to the whitened training data and keep the leading features.

    Z holds all PCA features of the centred training data (n-1 of them when
    n <= d). Working in this subspace gives exactly the same features as working
    in the full image space, because the regularised whitening maps the span of
    the training data onto itself, and it avoids a d x d eigen-decomposition.

    Returns (U, info): features are Z @ U, info holds the spectra for plotting.
    """
    n, d = len(Z), Z.shape[1]
    c = len(np.unique(y))
    Sw, _ = scatter_matrices(Z, y)
    lam, Phi = linalg.eigh(Sw)
    lam, Phi = np.clip(lam[::-1], 0, None), Phi[:, ::-1]

    rw = min(n - c, int(np.sum(lam > 1e-10 * lam[0])))      # rank of Sw
    med = np.median(lam[:rw])
    thr = med + mu_reg * (med - lam[rw - 1])
    m = max(2, int(np.sum(lam[:rw] >= thr)))                # end of reliable region
    l1, lm = lam[0], lam[m - 1]
    alpha = l1 * lm * (m - 1) / (l1 - lm)
    beta = (m * lm - l1) / (l1 - lm)

    k = np.arange(1, d + 1)
    lam_reg = alpha / (k + beta)                            # model, noise region
    lam_reg[:m - 1] = lam[:m - 1]                           # reliable region: keep
    lam_reg[rw:] = alpha / (rw + 1 + beta)                  # null space: constant

    Phi_w = Phi / np.sqrt(lam_reg)                          # regularised whitening
    Y = Z @ Phi_w                                           # zero mean, as Z is
    _, _, Vt = np.linalg.svd(Y, full_matrices=False)
    U = Phi_w @ Vt.T
    return U, {"lam": lam, "lam_reg": lam_reg, "m": m, "rw": rw}
