"""Turn saved experiment runs into report figures (PNG + PDF) and tables.

Reads the newest run of each tag under results/runs/ (main, random, size16,
size64, size128) and writes to results/report_assets/.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from coil20 import DEG_PER_VIEW, N_OBJ, N_VIEW, load_coil20, sparse_view_split, split_arrays
from subspace import ere_fit, lda_fit, pca_fit

OUT = Path("results/report_assets")
INK, MUTED, GRIDC = "#0b0b0b", "#52514e", "#e4e3df"
# One fixed colour, line style and marker per method, used in every figure.
STYLE = {
    "pca_nn":    dict(label="PCA + NN", color="#2a78d6", ls="-", marker="o"),
    "pca_maha":  dict(label="PCA + Mahalanobis", color="#eb6834", ls="--", marker="s"),
    "lda_nn":    dict(label="PCA+LDA, p = n−c, + NN", color="#1baf7a", ls="-.", marker="^"),
    "lda_cv_nn": dict(label="PCA+LDA, p by CV, + NN", color="#eda100", ls="-", marker="D"),
    "ere_nn":    dict(label="ERE + NN", color="#e87ba4", ls=":", marker="v"),
}
OPS = {  # operating point -> (curve whose style it wears, label)
    "pixel_nn":    ("pca_nn", "Raw pixels + NN (no reduction)"),
    "pca_maha_cv": ("pca_maha", "PCA (k by CV) + Mahalanobis"),
    "lda_std":     ("lda_nn", "PCA+LDA, p = n−c, + NN"),
    "lda_cv":      ("lda_cv_nn", "PCA+LDA, p by CV, + NN"),
    "ere_cv":      ("ere_nn", "ERE (k by CV) + NN"),
}
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.5, "lines.markersize": 3.5, "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def find_run(tag):
    runs = sorted(r for r in Path("results/runs").glob(f"*_{tag}")
                  if (r / "results.npz").exists())      # skip unfinished runs
    return runs[-1] if runs else None


def load(tag):
    run = find_run(tag)
    if run is None:
        return None
    return {"npz": np.load(run / "results.npz"), "dir": run,
            "summary": json.loads((run / "summary.json").read_text()),
            "config": json.loads((run / "config.json").read_text())}


def save(fig, name):
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "figures" / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", name)


def mean_std(A):
    """Column-wise nan-mean and nan-std; columns without any value give nan."""
    ok = np.isfinite(A).any(axis=0)
    mean, std = np.full(A.shape[1], np.nan), np.full(A.shape[1], np.nan)
    mean[ok], std[ok] = np.nanmean(A[:, ok], axis=0), np.nanstd(A[:, ok], axis=0)
    return mean, std


def legend_below(fig, ax, ncol):
    """One legend for the whole figure, centred under the panels."""
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=ncol,
               handlelength=2.6, columnspacing=1.4)


def pct(ax):
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}")


# ----------------------------------------------------------------------------
def fig_dataset(X128):
    """The 20 objects, and the sparse-view protocol on one object."""
    fig = plt.figure(figsize=(7.0, 2.55))
    gs = fig.add_gridspec(3, 20, height_ratios=[1, 1, 1.35], hspace=0.06, wspace=0.05)
    for c in range(N_OBJ):
        ax = fig.add_subplot(gs[c // 10, (c % 10) * 2:(c % 10) * 2 + 2])
        ax.imshow(X128[c, 0].reshape(128, 128), cmap="gray", vmin=0, vmax=1)
        ax.set_axis_off()
    obj, m = 3, 4
    train = set((np.arange(m) * (N_VIEW // m)).tolist())
    views = np.arange(0, N_VIEW, 6)                     # every 30 degrees
    sub = gs[2, :].subgridspec(1, len(views), wspace=0.06)
    for i, v in enumerate(views):
        ax = fig.add_subplot(sub[0, i])
        ax.imshow(X128[obj, v].reshape(128, 128), cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        is_tr = int(v) in train
        for s in ax.spines.values():
            s.set_visible(True); s.set_linewidth(2.2 if is_tr else 0.6)
            s.set_edgecolor("#2a78d6" if is_tr else GRIDC)
        ax.set_xlabel(f"{v * DEG_PER_VIEW}°" + ("\ntrain" if is_tr else "\ntest"),
                      fontsize=6.5, color=INK if is_tr else MUTED, labelpad=2)
    save(fig, "fig1_dataset_protocol")


def fig_acc_vs_dim(R, ms=(4, 8, 18)):
    """Accuracy against the number of retained dimensions."""
    Z = R["npz"]
    fig, axes = plt.subplots(1, len(ms), figsize=(7.0, 2.55), sharey=True)
    for ax, m in zip(axes, ms):
        n = N_OBJ * m
        for name, st in STYLE.items():
            g, A = Z[f"m{m}/grid/{name}"], Z[f"m{m}/acc/{name}"]
            mean, std = mean_std(A)
            ok = np.isfinite(mean)
            ax.fill_between(g[ok], (mean - std)[ok], (mean + std)[ok], color=st["color"],
                            alpha=0.15, lw=0)
            ax.plot(g[ok], mean[ok], color=st["color"], ls=st["ls"], label=st["label"])
        ax.axvline(N_OBJ - 1, color=MUTED, lw=0.7, ls=(0, (1, 2)))
        ax.axvline(n - N_OBJ, color=MUTED, lw=0.7, ls=(0, (1, 2)))
        ax.text(N_OBJ - 1, 0.03, " c−1", fontsize=6.5, color=MUTED, ha="left")
        ax.text(n - N_OBJ, 0.03, "n−c ", fontsize=6.5, color=MUTED, ha="right")
        ax.set_xscale("log"); ax.set_xlim(1, n); ax.set_ylim(0, 1.005)
        ax.set_title(f"{m} training views (n = {n})")
        ax.set_xlabel("Number of dimensions kept")
        pct(ax)
    axes[0].set_ylabel("Test accuracy (%)")
    fig.tight_layout(w_pad=0.6)
    legend_below(fig, axes[0], 5)
    save(fig, "fig2_accuracy_vs_dimension")


def fig_lda_vs_p(R):
    """Fisherface accuracy against the intermediate PCA dimension p."""
    Z = R["npz"]
    ms = sorted(int(k.split("=")[1]) for k in R["summary"])
    cmap = plt.get_cmap("Blues")
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for i, m in enumerate(ms):
        col = cmap(0.3 + 0.7 * i / (len(ms) - 1))
        g, A = Z[f"m{m}/grid/lda_p_nn"], Z[f"m{m}/acc/lda_p_nn"]
        mean, _ = mean_std(A)
        ax.plot(g, mean, color=col, label=f"{m}")
        ax.plot(g[-1], mean[-1], "o", color=col, ms=4.5, mec="white", mew=0.8)
        p_cv = np.median(Z[f"m{m}/sel/lda_p_nn"])
        j = np.abs(g - p_cv).argmin()
        ax.plot(g[j], mean[j], "D", color="#eb6834", ms=4, mec="white", mew=0.7, zorder=5)
    ax.plot([], [], "o", color=MUTED, ms=4.5, label="p = n−c (standard)")
    ax.plot([], [], "D", color="#eb6834", ms=4, label="median p chosen by CV")
    ax.set_xscale("log"); ax.set_ylim(0, 1.005); pct(ax)
    ax.set_xlabel("PCA dimension p before LDA")
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(title="Training views per object", ncol=2, loc="lower left",
              title_fontsize=7, handlelength=1.8, columnspacing=1.0)
    fig.tight_layout()
    save(fig, "fig3_fisherface_vs_pca_dim")


def op_series(R, op):
    ms = sorted(int(k.split("=")[1]) for k in R["summary"])
    mean = np.array([R["summary"][f"m={m}"]["op"][op]["mean"] for m in ms])
    std = np.array([R["summary"][f"m={m}"]["op"][op]["std"] for m in ms])
    return np.array(ms), mean, std


def fig_acc_vs_views(R):
    """Accuracy at the training-selected operating points against the number of views."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1, 1]})
    for ax, zoom in zip(axes, (False, True)):
        for op, (curve, label) in OPS.items():
            if zoom and op == "lda_std":
                continue
            st = STYLE[curve]
            ms, mean, std = op_series(R, op)
            ax.errorbar(ms, mean, yerr=std, color=st["color"], ls=st["ls"], marker=st["marker"],
                        label=label, capsize=1.5, elinewidth=0.7)
        ax.set_xscale("log"); ax.set_xticks(ms); ax.set_xticklabels([str(m) for m in ms])
        ax.minorticks_off(); pct(ax)
        ax.set_xlabel("Training views per object  (angular spacing)")
        ax.set_xticklabels([f"{m}\n({360 // m}°)" for m in ms])
    axes[0].set_ylim(0.3, 1.005); axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("All methods")
    axes[1].set_ylim(0.78, 1.003); axes[1].set_title("Zoom (without p = n−c)")
    axes[1].set_yticks(np.arange(0.80, 1.001, 0.05))
    fig.tight_layout()
    legend_below(fig, axes[0], 3)
    save(fig, "fig4_accuracy_vs_training_views")


def fig_spectrum(R, ms=(4, 18)):
    """Eigenspectrum of the within-class scatter and its regularised model."""
    Z = R["npz"]
    fig, axes = plt.subplots(1, len(ms), figsize=(7.0, 2.4))
    for ax, m in zip(axes, ms):
        lam, reg = Z[f"m{m}/spectrum/lam"], Z[f"m{m}/spectrum/lam_reg"]
        mm, rw = Z[f"m{m}/spectrum/m_rw"]
        k = np.arange(1, len(lam) + 1)
        ax.plot(k[:rw], lam[:rw], color="#2a78d6", label="Eigenvalues of $S_w$ (training)")
        ax.plot(k, reg, color="#eb6834", ls="--", label="Regularised spectrum (ERE)")
        ax.axvline(mm, color=MUTED, lw=0.7, ls=(0, (1, 2)))
        ax.axvline(rw, color=MUTED, lw=0.7, ls=(0, (1, 2)))
        lo = lam[:rw].min() / 3
        ax.text(mm, lo, " m", fontsize=6.5, color=MUTED, va="bottom")
        ax.text(rw, lo, " rank", fontsize=6.5, color=MUTED, va="bottom")
        ax.set_yscale("log"); ax.set_ylim(lo, lam[0] * 2); ax.set_xlim(0, len(lam) + 1)
        ax.set_title(f"{m} training views per object (n = {N_OBJ * m})")
        ax.set_xlabel("Eigenvalue index k")
    axes[0].set_ylabel("Eigenvalue")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    save(fig, "fig5_within_class_eigenspectrum")


def fig_gap(R, ms=(3, 4, 8)):
    """Accuracy against the angle between a test view and the nearest training view."""
    Z = R["npz"]
    fig, axes = plt.subplots(1, len(ms), figsize=(7.0, 2.45), sharey=True)
    for ax, m in zip(axes, ms):
        for op, (curve, label) in OPS.items():
            if op == "lda_std":
                continue
            st = STYLE[curve]
            T = Z[f"m{m}/gap/{op}"]
            ax.plot(T[:, 0], T[:, 1] / T[:, 2], color=st["color"], ls=st["ls"],
                    marker=st["marker"], label=label)
        ax.set_title(f"{m} training views ({360 // m}° apart)")
        ax.set_xlabel("Angle to nearest training view (°)")
        ax.set_ylim(0.4, 1.005); pct(ax)
    axes[0].set_ylabel("Test accuracy (%)")
    fig.tight_layout(w_pad=0.6)
    legend_below(fig, axes[0], 4)
    save(fig, "fig6_accuracy_vs_view_gap")


def fig_bases(X, R, m=8, nb=6):
    """Mean image and the leading basis images of PCA, LDA and ERE."""
    size = int(np.sqrt(X.shape[2]))
    tv = sparse_view_split(m, np.random.default_rng([R["config"]["seed"], m, 0]))
    Xtr, ytr, _, _, _ = split_arrays(X, tv)
    mu, V, _ = pca_fit(Xtr)
    Ztr = (Xtr - mu) @ V
    p = int(np.median(R["npz"][f"m{m}/sel/lda_p_nn"]))
    rows = [("PCA", V[:, :nb]),
            (f"LDA (p = {p})", V[:, :p] @ lda_fit(Ztr, ytr, p)[:, :nb]),
            ("ERE", V @ ere_fit(Ztr, ytr)[0][:, :nb])]
    fig, axes = plt.subplots(3, nb + 1, figsize=(7.0, 3.1))
    for r, (name, B) in enumerate(rows):
        ax = axes[r, 0]
        ax.set_axis_off()
        if r == 0:
            ax.imshow(mu.reshape(size, size), cmap="gray"); ax.set_title("Mean", fontsize=7)
        for j in range(nb):
            ax = axes[r, j + 1]
            b = B[:, j].reshape(size, size)
            ax.imshow(b, cmap="RdBu_r", vmin=-np.abs(b).max(), vmax=np.abs(b).max())
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if j == 0:
                ax.set_ylabel(name, fontsize=7.5)
            if r == 0:
                ax.set_title(f"basis {j + 1}", fontsize=7)
    fig.tight_layout(w_pad=0.2, h_pad=0.3)
    save(fig, "fig7_basis_images")


def fig_resolution(runs, ms=(4, 8, 18)):
    """Ablation: accuracy against the original image dimensionality."""
    sizes = sorted(runs)
    fig, axes = plt.subplots(1, len(ms), figsize=(7.0, 2.45), sharey=True)
    for ax, m in zip(axes, ms):
        for op, (curve, label) in OPS.items():
            if op == "lda_std":
                continue
            st = STYLE[curve]
            mean = [runs[s]["summary"][f"m={m}"]["op"][op]["mean"] for s in sizes]
            std = [runs[s]["summary"][f"m={m}"]["op"][op]["std"] for s in sizes]
            ax.errorbar([s * s for s in sizes], mean, yerr=std, color=st["color"], ls=st["ls"],
                        marker=st["marker"], label=label, capsize=1.5, elinewidth=0.7)
        ax.set_xscale("log"); ax.set_xticks([s * s for s in sizes]); ax.minorticks_off()
        ax.set_xticklabels([f"{s * s}\n({s}×{s})" for s in sizes])
        ax.set_title(f"{m} training views per object")
        ax.set_xlabel("Image dimensionality d")
        pct(ax)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_ylim(0.7, 1.005)
    fig.tight_layout(w_pad=0.6)
    legend_below(fig, axes[0], 4)
    save(fig, "fig8_ablation_image_resolution")


def fig_protocol(R, Rr):
    """Ablation: evenly spaced training views against randomly chosen ones."""
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for op in ("pixel_nn", "lda_cv", "ere_cv"):
        st = STYLE[OPS[op][0]]
        for run, ls, mfc, tag in ((R, "-", st["color"], "even"), (Rr, "--", "white", "random")):
            ms, mean, std = op_series(run, op)
            ax.errorbar(ms, mean, yerr=std, color=st["color"], ls=ls, marker=st["marker"],
                        mfc=mfc, capsize=1.5, elinewidth=0.7, label=f"{OPS[op][1]} – {tag}")
    ax.set_xscale("log"); ax.set_xticks(ms); ax.set_xticklabels([str(m) for m in ms])
    ax.minorticks_off(); ax.set_ylim(0.6, 1.005); pct(ax)
    ax.set_xlabel("Training views per object")
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(loc="lower right", handlelength=2.8)
    fig.tight_layout()
    save(fig, "fig9_ablation_split_protocol")


def fig_symmetry(X, R, trials=20):
    """Why 3 views can beat 4: per-object accuracy against 180-degree self-similarity."""
    def per_object(m):
        acc = np.zeros((trials, N_OBJ))
        for t in range(trials):
            tv = sparse_view_split(m, np.random.default_rng([R["config"]["seed"], m, t]))
            Xtr, ytr, Xte, yte, _ = split_arrays(X, tv)
            D = (Xte ** 2).sum(1)[:, None] - 2 * Xte @ Xtr.T + (Xtr ** 2).sum(1)[None]
            pred = ytr[D.argmin(1)]
            acc[t] = [np.mean(pred[yte == c] == c) for c in range(N_OBJ)]
        return acc.mean(axis=0)

    def self_dist(shift):       # distance to the view `shift` steps away
        return np.linalg.norm(X - np.roll(X, shift, axis=1), axis=2).mean(axis=1)

    a3, a4 = per_object(3), per_object(4)
    rel180 = self_dist(36) / np.mean([self_dist(s) for s in range(1, N_VIEW)], axis=0)
    r = np.corrcoef(rel180, a3 - a4)[0, 1]
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.axhline(0, color=MUTED, lw=0.7)
    ax.scatter(rel180, a3 - a4, s=22, color="#2a78d6", edgecolor="white", linewidth=0.8,
               zorder=3)
    for c in range(N_OBJ):
        if abs(a3[c] - a4[c]) > 0.05:
            left = c + 1 in (4, 11)            # avoid label collisions
            ax.annotate(f"obj {c + 1}", (rel180[c], a3[c] - a4[c]),
                        xytext=(-4 if left else 4, 2), ha="right" if left else "left",
                        textcoords="offset points", fontsize=6.5, color=MUTED)
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:+.0f}")
    ax.set_xlabel("Distance between views 180° apart  (relative to the average\n"
                  "distance between two views of the object; low = symmetric)")
    ax.set_ylabel("Accuracy with 3 views minus 4 views\n(percentage points, raw pixels + NN)")
    ax.set_title(f"Per object, r = {r:.2f}")
    fig.tight_layout()
    save(fig, "fig10_symmetry_3_vs_4_views")
    return {"acc_m3": a3.tolist(), "acc_m4": a4.tolist(), "rel_dist_180": rel180.tolist(),
            "corr": float(r)}


# ----------------------------------------------------------------------------
def write_tables(R, extra):
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    S = R["summary"]
    ms = sorted(int(k.split("=")[1]) for k in S)
    ops = ["pixel_nn", "pca_nn_cv", "pca_maha_cv", "lda_std", "lda_cv", "ere_k19", "ere_cv"]
    names = {"pixel_nn": "Raw pixels + NN", "pca_nn_cv": "PCA (k by CV) + NN",
             "pca_maha_cv": "PCA (k by CV) + Mahalanobis", "lda_std": "PCA+LDA p=n-c + NN",
             "lda_cv": "PCA+LDA p by CV + NN", "ere_k19": "ERE k=19 + NN",
             "ere_cv": "ERE (k by CV) + NN"}
    md = ["## Table 1. Test accuracy (%) at operating points chosen from training data only",
          "", f"Mean ± std over {R['config']['trials']} random splits; "
          f"{R['config']['size']}x{R['config']['size']} images, d = {R['config']['dim']}.", "",
          "| Views m | n train | n test | " + " | ".join(names[o] for o in ops) + " |",
          "|---|---|---|" + "---|" * len(ops)]
    csv = ["m,n_train,n_test," + ",".join(f"{o}_mean,{o}_std" for o in ops)]
    for m in ms:
        s = S[f"m={m}"]
        best = max(s["op"][o]["mean"] for o in ops)
        cells = [("**%.2f** ± %.2f" if s["op"][o]["mean"] == best else "%.2f ± %.2f")
                 % (100 * s["op"][o]["mean"], 100 * s["op"][o]["std"]) for o in ops]
        md.append(f"| {m} | {s['n_train']} | {s['n_test']} | " + " | ".join(cells) + " |")
        csv.append(f"{m},{s['n_train']},{s['n_test']}," + ",".join(
            f"{s['op'][o]['mean']:.6f},{s['op'][o]['std']:.6f}" for o in ops))

    md += ["", "## Table 2. Dimensionality chosen by leave-one-view-out CV (median [min, max])",
           "", "| Views m | PCA+NN k | PCA+Mahalanobis k | PCA+LDA p | ERE k | n-c |",
           "|---|---|---|---|---|---|"]
    for m in ms:
        sel = S[f"m={m}"]["sel"]
        md.append(f"| {m} | " + " | ".join(
            f"{sel[c]['median']:.0f} [{sel[c]['min']}, {sel[c]['max']}]"
            for c in ("pca_nn", "pca_maha", "lda_p_nn", "ere_nn")) + f" | {N_OBJ * (m - 1)} |")

    curves = ["pca_nn", "pca_maha", "lda_nn", "lda_p_nn", "ere_nn"]
    md += ["", "## Table 3. Peak of each mean test-accuracy curve (descriptive only)", "",
           "The peak position is read off the test curve, so these numbers describe the "
           "curves in Fig. 2/3; they are not achievable results. Format: accuracy % @ dimension.",
           "", "| Views m | PCA+NN (k) | PCA+Mahalanobis (k) | PCA+LDA p=n-c (k) | "
           "PCA+LDA (p) | ERE+NN (k) |", "|---|---|---|---|---|---|"]
    for m in ms:
        pk = S[f"m={m}"]["curve_peak"]
        md.append(f"| {m} | " + " | ".join(
            f"{100 * pk[c]['mean']:.2f} @ {pk[c]['dim']}" for c in curves) + " |")

    for title, key, runs in extra:
        md += ["", title, ""]
        cols = sorted(runs)
        show = [o for o in ops if o != "ere_k19"]
        md += ["| Views m | Method | " + " | ".join(str(c) for c in cols) + " |",
               "|---|---|" + "---|" * len(cols)]
        for m in sorted(int(k.split("=")[1]) for k in runs[cols[0]]["summary"]):
            for o in show:
                md.append(f"| {m} | {names[o]} | " + " | ".join(
                    "%.2f ± %.2f" % (100 * runs[c]["summary"][f"m={m}"]["op"][o]["mean"],
                                         100 * runs[c]["summary"][f"m={m}"]["op"][o]["std"])
                    if f"m={m}" in runs[c]["summary"] else "-" for c in cols) + " |")
    (OUT / "tables" / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / "tables" / "table1_operating_points.csv").write_text("\n".join(csv) + "\n")
    print("wrote tables")


if __name__ == "__main__":
    R = load("main")
    X = load_coil20(size=R["config"]["size"])
    fig_dataset(load_coil20(size=128))
    fig_acc_vs_dim(R)
    fig_lda_vs_p(R)
    fig_acc_vs_views(R)
    fig_spectrum(R)
    fig_gap(R)
    fig_bases(X, R)
    sym = fig_symmetry(X, R)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "tables" / "symmetry_per_object.json").write_text(json.dumps(sym, indent=2))

    extra = []
    sizes = {R["config"]["size"]: R}
    for s in (16, 64, 128):
        if load(f"size{s}"):
            sizes[s] = load(f"size{s}")
    if len(sizes) > 1:
        fig_resolution(sizes)
        extra.append(("## Table 4. Ablation: image side length (accuracy %)", "size", sizes))
    Rr = load("random")
    if Rr:
        fig_protocol(R, Rr)
        extra.append(("## Table 5. Ablation: split protocol (accuracy %)", "protocol",
                      {"even": R, "random": Rr}))
    write_tables(R, extra)
