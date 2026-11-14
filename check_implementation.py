"""Sanity checks of the implementation against independent computations.

Run: python check_implementation.py   (needs scikit-learn for check 3)
"""
import numpy as np
from scipy import linalg

from classifiers import maha_curve, nn_curve
from coil20 import load_coil20, sparse_view_split, split_arrays
from subspace import ere_fit, lda_fit, pca_fit, scatter_matrices


def ere_full_space(X, y, mu_reg=1.0):
    """Literal ERE in the full d-dimensional image space (reference version)."""
    n, d = X.shape
    c = len(np.unique(y))
    mu = X.mean(axis=0)
    Sw, _ = scatter_matrices(X - mu, y)
    lam, Phi = linalg.eigh(Sw)
    lam, Phi = np.clip(lam[::-1], 0, None), Phi[:, ::-1]
    rw = min(n - c, int(np.sum(lam > 1e-10 * lam[0])))
    med = np.median(lam[:rw])
    m = max(2, int(np.sum(lam[:rw] >= med + mu_reg * (med - lam[rw - 1]))))
    l1, lm = lam[0], lam[m - 1]
    alpha, beta = l1 * lm * (m - 1) / (l1 - lm), (m * lm - l1) / (l1 - lm)
    lam_reg = alpha / (np.arange(1, d + 1) + beta)
    lam_reg[:m - 1] = lam[:m - 1]
    lam_reg[rw:] = alpha / (rw + 1 + beta)
    Phi_w = Phi / np.sqrt(lam_reg)
    Y = (X - mu) @ Phi_w
    _, _, Vt = np.linalg.svd(Y - Y.mean(axis=0), full_matrices=False)
    return mu, Phi_w @ Vt[:n - 1].T


if __name__ == "__main__":
    X = load_coil20(size=32)
    tv = sparse_view_split(6, np.random.default_rng(0))
    Xtr, ytr, Xte, yte, _ = split_arrays(X, tv)
    n, c = len(Xtr), 20
    mu, V, ev = pca_fit(Xtr)
    Ztr, Zte = (Xtr - mu) @ V, (Xte - mu) @ V

    # 1. NN on all n-1 principal components equals NN on raw pixels.
    D = ((Xte ** 2).sum(1)[:, None] - 2 * Xte @ Xtr.T + (Xtr ** 2).sum(1)[None])
    raw = ytr[D.argmin(1)]
    pca = nn_curve(Ztr, ytr, Zte, [n - 1])[0]
    print("1. PCA(n-1)+NN == raw-pixel NN:", np.array_equal(raw, pca),
          f"(acc {np.mean(raw == yte):.4f})")

    # 2. Subspace ERE equals full-space ERE (pairwise test-train distances).
    U, info = ere_fit(Ztr, ytr)
    mu2, U2 = ere_full_space(Xtr, ytr)
    #    Compared at k = 5 and k = n-1. In between, the whitened total scatter has a
    #    repeated eigenvalue 1 (directions of the reliable region that carry no
    #    between-class scatter), so the basis inside that block is not unique.
    for k in (5, n - 1):
        A1, B1 = (Zte @ U)[:, :k], (Ztr @ U)[:, :k]
        A2, B2 = ((Xte - mu2) @ U2)[:, :k], ((Xtr - mu2) @ U2)[:, :k]
        d1 = np.linalg.norm(A1[:, None] - B1[None], axis=2)
        d2 = np.linalg.norm(A2[:, None] - B2[None], axis=2)
        print(f"2. subspace ERE == full-space ERE at k={k}: max rel. distance error",
              f"{np.abs(d1 - d2).max() / d2.max():.2e}", "| m =", info["m"],
              "rw =", info["rw"])

    # 3. LDA and Mahalanobis classifier agree with scikit-learn.
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as SkLDA
    p = 40
    W = lda_fit(Ztr, ytr, p)
    ours = nn_curve(Ztr[:, :p] @ W, ytr, Zte[:, :p] @ W, [c - 1])[0]
    sk = SkLDA(solver="eigen").fit(Ztr[:, :p], ytr)
    T1, T2 = sk.transform(Ztr[:, :p]), sk.transform(Zte[:, :p])
    theirs = nn_curve(T1, ytr, T2, [c - 1])[0]
    print(f"3a. LDA+NN acc ours {np.mean(ours == yte):.4f} vs sklearn "
          f"{np.mean(theirs == yte):.4f}, agreement {np.mean(ours == theirs):.4f}")
    mah = maha_curve(Ztr, ytr, Zte, [p])[0]
    print(f"3b. min-Mahalanobis acc ours {np.mean(mah == yte):.4f} vs sklearn LDA "
          f"classifier (equal priors) {np.mean(sk.predict(Zte[:, :p]) == yte):.4f}, "
          f"agreement {np.mean(mah == sk.predict(Zte[:, :p])):.4f}")

    # 4. LDA whitens the within-class scatter: W' Sw W = I.
    Sw, _ = scatter_matrices(Ztr[:, :p], ytr)
    print("4. max |W'SwW - I| =", f"{np.abs(W.T @ Sw @ W - np.eye(W.shape[1])).max():.2e}")
