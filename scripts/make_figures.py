"""Figures for the results section, from the tables written by make_tables.py.

    python scripts/make_figures.py

Figure 1  drop for each source and target pair, one panel per model family (two class, equal size)
Figure 2  mean drop per model, two class next to three class (equal size)
Figure 3  error rate by the share of unseen words per text, one panel per pair (run section6_checks.py first)

Each is saved as PNG (300 dpi) and PDF in the figures folder.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from nepsent.config import paths

NAMES = ["nepcov", "nepsee", "nepelec"]
FAMILIES = [("classical", "Classical"), ("deep", "Deep (TextCNN, BiLSTM)"), ("transformer", "Transformers")]
MODELS = {"lr": "Logistic Regression", "svm": "Linear SVM", "mnb": "Multinomial NB", "cnb": "Complement NB",
          "dt": "Decision Tree", "rf": "Random Forest", "knn": "KNN", "xgb": "XGBoost",
          "textcnn": "TextCNN", "bilstm": "BiLSTM",
          "nepberta": "NepBERTa", "xlmr": "XLM-R", "muril": "MuRIL", "indicbert": "IndicBERTv2"}
BLUE, ORANGE, AQUA, RED, MID = "#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#f0efec"
INK, MUTED, GRID = "#2b2b29", "#6b6a63", "#e4e3de"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK, "text.color": INK})


def save(fig, out, name):
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_1(P, out):
    d = pd.read_csv(P["tables_dir"] / "drops_two_class_equal_by_family.csv")
    lim = np.ceil(d[[f for f, _ in FAMILIES]].abs().max().max() * 20) / 20
    cmap = LinearSegmentedColormap.from_list("drop", [BLUE, MID, RED])
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.1), constrained_layout=True)
    for ax, (fam, title) in zip(axes, FAMILIES):
        m = np.full((3, 3), np.nan)
        for _, r in d.iterrows():
            m[NAMES.index(r["source"]), NAMES.index(r["target"])] = r[fam]
        im = ax.imshow(m, cmap=cmap, norm=norm)
        for i in range(3):
            for j in range(3):
                if i == j:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#ffffff", ec=GRID))
                    ax.text(j, i, "own", ha="center", va="center", color=MUTED, fontsize=8)
                else:
                    v = m[i, j]
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                            color="#ffffff" if abs(v) > 0.8 * lim else INK)
        ax.set_xticks(range(3), NAMES)
        ax.set_yticks(range(3), NAMES if ax is axes[0] else [])
        ax.set_xticks(np.arange(-0.5, 3), minor=True)
        ax.set_yticks(np.arange(-0.5, 3), minor=True)
        ax.grid(which="minor", color="#ffffff", linewidth=2)
        ax.tick_params(which="both", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Target (test)")
    axes[0].set_ylabel("Source (train)")
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("Drop in macro-F1 (own minus target)")
    cb.outline.set_visible(False)
    save(fig, out, "fig1_drop_matrix_two_class")


def figure_2(P, out):
    two = pd.read_csv(P["tables_dir"] / "drops_two_class_equal_by_model.csv").set_index("model")
    three = pd.read_csv(P["tables_dir"] / "drops_three_class_equal_by_model.csv").set_index("model")
    order = [m for m in MODELS if m in two.index]
    rows, y, labels, fam_bounds = [], [], [], []
    pos = 0
    for fam, title in FAMILIES:
        ms = [m for m in order if two.loc[m, "family"] == fam]
        ms.sort(key=lambda m: two.loc[m, "mean_drop"])
        start = pos
        for m in ms:
            rows.append(m)
            y.append(pos)
            labels.append(MODELS[m])
            pos += 1
        fam_bounds.append((start, pos - 1, title))
        pos += 0.8
    y = np.array(y)
    a = two.loc[rows, "mean_drop"].values
    b = three.loc[rows, "mean_drop"].values

    fig, ax = plt.subplots(figsize=(6.2, 5.2), constrained_layout=True)
    ax.hlines(y, a, b, color=GRID, linewidth=2, zorder=1)
    ax.scatter(a, y, s=42, color=BLUE, marker="o", edgecolor="#ffffff", linewidth=1.5, zorder=3, label="Two class")
    ax.scatter(b, y, s=42, color=ORANGE, marker="s", edgecolor="#ffffff", linewidth=1.5, zorder=3, label="Three class")
    for lo, hi, title in fam_bounds:
        fa = two.loc[rows[int(np.searchsorted(y, lo)):int(np.searchsorted(y, hi)) + 1], "mean_drop"].mean()
        fb = three.loc[rows[int(np.searchsorted(y, lo)):int(np.searchsorted(y, hi)) + 1], "mean_drop"].mean()
        ax.text(0.357, (lo + hi) / 2, f"{title}\nmean {fa:.3f} / {fb:.3f}", va="center", ha="left",
                fontsize=8, color=MUTED)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.35)
    ax.set_xlabel("Mean drop in macro-F1 over six pairs (equal size)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    save(fig, out, "fig2_drop_per_model")


def figure_3(P, out, min_texts=30):
    d = pd.read_csv(P["tables_dir"] / "error_by_unseen_pairs.csv")
    bins = ["0-10%", "10-20%", "20-30%", "30-50%", "50%+"]
    ticks = ["0 to 10", "10 to 20", "20 to 30", "30 to 50", "50+"]
    lines = [("lr_error", "Logistic Regression", BLUE, "o"), ("bilstm_error", "BiLSTM", ORANGE, "s"),
             ("nepberta_error", "NepBERTa", AQUA, "^")]
    pairs = [(s, t) for s in NAMES for t in NAMES if s != t]
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.4), sharey=True, constrained_layout=True)
    for ax, (s, t) in zip(axes.ravel(), pairs):
        g = d[(d.source == s) & (d.target == t) & (d.texts >= min_texts)].set_index("unseen_bin").reindex(bins)
        x = np.arange(len(bins))
        for col, name, color, marker in lines:
            ax.plot(x, g[col], color=color, linewidth=2, marker=marker, markersize=6,
                    markeredgecolor="#ffffff", markeredgewidth=1.0, label=name)
        ax.set_title(f"{s} to {t}", fontsize=9.5)
        ax.set_xticks(x, ticks, fontsize=7.5)
        ax.set_ylim(0, 0.6)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="x", length=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("Error rate on the target")
    for ax in axes[1, :]:
        ax.set_xlabel("Unseen words in the text (%)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    save(fig, out, "fig3_error_by_unseen")


def main():
    P = paths()
    out = P["figures_dir"]
    out.mkdir(exist_ok=True)
    figure_1(P, out)
    figure_2(P, out)
    figure_3(P, out)
    print("saved to", out)


if __name__ == "__main__":
    main()
