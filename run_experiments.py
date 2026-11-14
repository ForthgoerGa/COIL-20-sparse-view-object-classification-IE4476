"""Sparse-view object recognition on COIL-20: accuracy versus dimensionality.

For every number of training views m and every random trial:
  * train on m evenly spaced views per object, test on all unseen views;
  * select the dimensionality of each method by leave-one-view-out
    cross-validation inside the training set;
  * record test accuracy over the whole grid of dimensionalities.

Test data are used only to compute accuracy. Outputs go to results/runs/<time>/.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per worker process

import argparse
import json
import logging
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy

from classifiers import maha_curve, nn_curve
from coil20 import N_OBJ, load_coil20, sparse_view_split, split_arrays
from subspace import ere_fit, lda_fit, pca_fit

# Dimensionalities that are evaluated: every integer up to 100, then log-spaced.
G = np.unique(np.r_[np.arange(1, 101),
                    np.round(np.geomspace(100, 1024, 40)).astype(int)])
CV_CURVES = ("pca_nn", "pca_maha", "lda_p_nn", "ere_nn")
_X = {}


def grid_upto(K):
    return np.unique(np.r_[G[G <= K], K])


def lda_k_curve(Ztr, ytr, Zte, p):
    """Fisherface with p PCA dimensions; NN accuracy for 1..c-1 LDA features."""
    g = np.arange(1, len(np.unique(ytr)))
    preds = np.full((len(g), len(Zte)), -1)     # rows stay -1 where k > p
    W = lda_fit(Ztr, ytr, p)
    if W is not None:
        k = W.shape[1]
        preds[:k] = nn_curve(Ztr[:, :p] @ W, ytr, Zte[:, :p] @ W, g[:k])
    return g, preds


def evaluate(Xtr, ytr, Xte, p_star=None):
    """Fit every method on (Xtr, ytr); predict Xte for each dimensionality.

    Returns {curve name: (grid, predictions[len(grid), n_test])} and ERE info.
    """
    n, c = len(Xtr), len(np.unique(ytr))
    out = {}

    mu, V, _ = pca_fit(Xtr)
    Ztr, Zte = (Xtr - mu) @ V, (Xte - mu) @ V
    K = Ztr.shape[1]                           # min(n-1, d) principal components
    rw = min(n - c, K)                         # rank of the within-class scatter
    g = grid_upto(K)
    out["pca_nn"] = (g, nn_curve(Ztr, ytr, Zte, g))
    g = grid_upto(rw)
    out["pca_maha"] = (g, maha_curve(Ztr, ytr, Zte, g))

    out["lda_nn"] = lda_k_curve(Ztr, ytr, Zte, rw)         # standard Fisherface
    preds = np.full((len(g), len(Xte)), -1)                 # Fisherface versus p
    for i, p in enumerate(g):
        W = lda_fit(Ztr, ytr, p)
        if W is not None:
            k = W.shape[1]
            preds[i] = nn_curve(Ztr[:, :p] @ W, ytr, Zte[:, :p] @ W, [k])[0]
    out["lda_p_nn"] = (g, preds)
    if p_star is not None:
        out["lda_cv_nn"] = lda_k_curve(Ztr, ytr, Zte, p_star)

    U, info = ere_fit(Ztr, ytr)
    g = grid_upto(K)
    out["ere_nn"] = (g, nn_curve(Ztr @ U, ytr, Zte @ U, g))
    return out, info


def accuracy(pred, y):
    acc = (pred == y).mean(axis=1)
    acc[(pred < 0).all(axis=1)] = np.nan
    return acc


def cv_select(X, train_views, max_folds=12):
    """Choose dimensionalities by leave-one-view-out CV on the training views.

    Fold j holds out the j-th training view of every object. Returns the
    smallest dimensionality that reaches the best mean validation accuracy.
    """
    m = train_views.shape[1]
    folds = np.unique(np.linspace(0, m - 1, min(m, max_folds)).round().astype(int))
    obj = np.arange(N_OBJ)
    accs = {name: [] for name in CV_CURVES}
    for j in folds:
        keep = np.delete(np.arange(m), j)
        Xtr = X[obj[:, None], train_views[:, keep]].reshape(N_OBJ * (m - 1), -1)
        ytr = np.repeat(obj, m - 1)
        Xva = X[obj, train_views[:, j]]
        out, _ = evaluate(Xtr, ytr, Xva)
        for name in CV_CURVES:
            grid, pred = out[name]
            accs[name].append(accuracy(pred, obj))
    sel = {}
    for name in CV_CURVES:
        grid = out[name][0]
        mean = np.nan_to_num(np.mean(accs[name], axis=0), nan=-1.0)
        mean[~np.isin(grid, G)] = -1.0          # keep candidates on the shared grid
        sel[name] = int(grid[np.argmax(mean)])
    return sel


def by_gap(correct, gap):
    """Rows of (gap in degrees, number correct, number of test images)."""
    return np.array([[g, correct[gap == g].sum(), (gap == g).sum()]
                     for g in np.unique(gap)])


def pool_gaps(tables):
    """Sum the (correct, total) counts of several by_gap tables per gap value."""
    T = np.vstack(tables)
    return np.array([[g, *T[T[:, 0] == g, 1:].sum(axis=0)] for g in np.unique(T[:, 0])])


def run_trial(job):
    m, trial, seed, size, protocol = job
    if size not in _X:
        _X[size] = load_coil20(size=size)
    X = _X[size]
    rng = np.random.default_rng([seed, m, trial])
    tv = sparse_view_split(m, rng, protocol)
    Xtr, ytr, Xte, yte, gap = split_arrays(X, tv)

    sel = cv_select(X, tv)
    out, info = evaluate(Xtr, ytr, Xte, p_star=sel["lda_p_nn"])

    def at(name, k=None):                       # predictions at dimensionality k
        grid, pred = out[name]
        return pred[-1] if k is None else pred[np.searchsorted(grid, k)]

    ops = {                                      # fixed operating points
        "pixel_nn": at("pca_nn"),                # all n-1 PCs = raw-pixel NN
        "pca_nn_cv": at("pca_nn", sel["pca_nn"]),
        "pca_maha_cv": at("pca_maha", sel["pca_maha"]),
        "lda_std": at("lda_nn"),                 # p = n - c, k = c - 1
        "lda_cv": at("lda_p_nn", sel["lda_p_nn"]),   # p by CV, k = min(c-1, p)
        "ere_k19": at("ere_nn", N_OBJ - 1),
        "ere_cv": at("ere_nn", sel["ere_nn"]),
    }
    res = {
        "m": m, "trial": trial, "n_train": len(ytr), "n_test": len(yte),
        "sel": sel,
        "grid": {k: v[0] for k, v in out.items()},
        "acc": {k: accuracy(v[1], yte) for k, v in out.items()},
        "op_acc": {k: float((p == yte).mean()) if (p >= 0).any() else np.nan
                   for k, p in ops.items()},
        "op_gap": {k: by_gap(p == yte, gap) for k, p in ops.items()},
    }
    if trial == 0:
        res["spectrum"] = info
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", type=int, nargs="+", default=[3, 4, 6, 8, 12, 18, 24, 36])
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--size", type=int, default=32, help="image side after down-sampling")
    ap.add_argument("--seed", type=int, default=4476)
    ap.add_argument("--protocol", choices=["even", "random"], default="even",
                    help="how the m training views of each object are chosen")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else "")
    run_dir = Path("results/runs") / stamp
    run_dir.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    log = logging.info
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"],
                                    capture_output=True, text=True).stdout.strip())
    except OSError:
        commit, dirty = "unknown", False
    config = dict(vars(args), commit=commit, dirty=dirty, python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(),
                  dim=args.size ** 2, classes=N_OBJ)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    log("config %s", json.dumps(config))

    jobs = [(m, t, args.seed, args.size, args.protocol) for m in sorted(args.views, reverse=True)
            for t in range(args.trials)]
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(args.workers) as ex:
        for r in ex.map(run_trial, jobs):
            results.append(r)
            log("m=%2d trial=%2d n_train=%3d  pixelNN=%.4f  PCA-maha(cv k=%d)=%.4f  "
                "LDA(p=n-c)=%.4f  LDA(cv p=%d)=%.4f  ERE(cv k=%d)=%.4f  [%.0fs]",
                r["m"], r["trial"], r["n_train"], r["op_acc"]["pixel_nn"],
                r["sel"]["pca_maha"], r["op_acc"]["pca_maha_cv"], r["op_acc"]["lda_std"],
                r["sel"]["lda_p_nn"], r["op_acc"]["lda_cv"], r["sel"]["ere_nn"],
                r["op_acc"]["ere_cv"], time.time() - t0)

    arrays, summary = {}, {}
    for m in sorted(args.views):
        rs = sorted((r for r in results if r["m"] == m), key=lambda r: r["trial"])
        pre = f"m{m}/"
        s = {"n_train": rs[0]["n_train"], "n_test": rs[0]["n_test"], "op": {}, "sel": {},
             "curve_peak": {}}
        for name in rs[0]["acc"]:
            # lda_cv_nn always has c-1 points; the others share a grid across trials
            arrays[pre + "grid/" + name] = rs[0]["grid"][name]
            A = np.stack([r["acc"][name] for r in rs])
            arrays[pre + "acc/" + name] = A
            mean = np.array([np.nanmean(a) if np.isfinite(a).any() else -1.0 for a in A.T])
            i = int(np.argmax(mean))
            s["curve_peak"][name] = {"dim": int(rs[0]["grid"][name][i]),
                                     "mean": float(mean[i]),
                                     "std": float(np.nanstd(A[:, i]))}
        for name in rs[0]["op_acc"]:
            a = np.array([r["op_acc"][name] for r in rs])
            arrays[pre + "op_acc/" + name] = a
            arrays[pre + "gap/" + name] = pool_gaps([r["op_gap"][name] for r in rs])
            s["op"][name] = {"mean": float(np.nanmean(a)), "std": float(np.nanstd(a))}
        for name in CV_CURVES:
            a = np.array([r["sel"][name] for r in rs])
            arrays[pre + "sel/" + name] = a
            s["sel"][name] = {"median": float(np.median(a)), "min": int(a.min()),
                              "max": int(a.max())}
        sp = rs[0]["spectrum"]
        arrays[pre + "spectrum/lam"] = sp["lam"]
        arrays[pre + "spectrum/lam_reg"] = sp["lam_reg"]
        arrays[pre + "spectrum/m_rw"] = np.array([sp["m"], sp["rw"]])
        summary[f"m={m}"] = s
        log("SUMMARY m=%2d n_train=%3d  " + "  ".join(
            f"{k}={v['mean']:.4f}+-{v['std']:.4f}" for k, v in s["op"].items()),
            m, s["n_train"])

    np.savez_compressed(run_dir / "results.npz", **arrays)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    Path("results/latest.txt").write_text(str(run_dir).replace("\\", "/"))
    log("done in %.0fs -> %s", time.time() - t0, run_dir)


if __name__ == "__main__":
    main()
