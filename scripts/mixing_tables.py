"""Training on two datasets and testing on the third (Section 4.3), from the saved runs and predictions.

    python scripts/mixing_tables.py

For each mix (two source datasets) the target is the dataset left out. Each model's score on that target
is compared with the scores of the two single source models on the same target, and with the target's
own in-dataset score. Classical models use, for each mix and each single source, the feature set with the
higher validation score on that training data only (no target data in the choice).

Writes to results/tables/:
  mixing_{setting}_{size}_by_model.csv   per model and mix: mix score, single source scores, differences
  mixing_{setting}_{size}_by_family.csv  family means, with paired bootstrap intervals (test rows) for
                                         mix minus the mean of the two single sources, and mix minus the
                                         better single source
"""
import numpy as np
import pandas as pd

from make_tables import FAMILY, NAMES, PRED_DIR
from nepsent.config import experiment, paths
from nepsent.evaluate import labels_for

MIXES = {"nepsee+nepelec": "nepcov", "nepcov+nepsee": "nepelec", "nepcov+nepelec": "nepsee"}


def f1_fast(y, p, k):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0).mean()


def all_runs(P):
    parts = [pd.read_csv(f) for pattern in ["classical_runs*.csv", "deep_runs*.csv", "transformer_runs*.csv"]
             for f in sorted(P["tables_dir"].glob(pattern))]
    r = pd.concat(parts, ignore_index=True).drop_duplicates(["key", "target"])
    r["family"] = r["model"].map(FAMILY)
    return r


def pick_runs(r, setting, size, n_equal):
    """Runs for one setting and size; one feature set per model and source, chosen on that source's validation."""
    r = r[r["setting"] == setting]
    if size == "equal":
        r = r[(r["size"] == "equal") | ((r["size"] == "full") & (r["n_train"] <= n_equal))]
    else:
        r = r[r["size"] == "full"]
    own = r[r["in_dataset"]].groupby(["model", "source", "feature"])["val_macro_f1"].mean()
    best = own.groupby(level=[0, 1]).idxmax().map(lambda t: t[2])
    keep = [best.get((m, s)) == f for m, s, f in zip(r["model"], r["source"], r["feature"])]
    return r[keep]


def preds(P, r, model, source, target, codes):
    keys = sorted(r[(r["model"] == model) & (r["source"] == source)]["key"].unique())
    d = P["results_dir"] / "predictions" / PRED_DIR[FAMILY[model]]
    out, y = [], None
    for k in keys:
        q = pd.read_csv(d / (k.replace("|", "__") + ".csv.gz"))
        q = q[q["target"] == target]
        conv = lambda v: v.map(codes).values if v.dtype == object else v.values
        y = conv(q["y_true"])
        out.append(conv(q["y_pred"]))
    return y, np.stack(out) if out else None


def main():
    P = paths()
    n_equal = experiment()["equal_size_n"]
    runs = all_runs(P)
    rng = np.random.default_rng(0)
    for setting in ["two_class", "three_class"]:
        labs = labels_for(setting)
        codes = {lab: i for i, lab in enumerate(labs)}
        k = len(labs)
        for size in ["equal", "full"]:
            r = pick_runs(runs, setting, size, n_equal)
            rows, store = [], {}
            for mix, target in MIXES.items():
                a, b = mix.split("+")
                for m in [m for m in FAMILY if m in set(r[r["source"] == mix]["model"])]:
                    singles = [s for s in (a, b) if m in set(r[r["source"] == s]["model"])]
                    if len(singles) < 2 or m not in set(r[r["source"] == target]["model"]):
                        continue
                    y, pm = preds(P, r, m, mix, target, codes)
                    pa = preds(P, r, m, a, target, codes)[1]
                    pb = preds(P, r, m, b, target, codes)[1]
                    po = preds(P, r, m, target, target, codes)[1]
                    sc = lambda pp: np.mean([f1_fast(y, p, k) for p in pp])
                    row = {"family": FAMILY[m], "model": m, "mix": mix, "target": target, "seeds": len(pm),
                           "mix_f1": sc(pm), f"single_{a}": sc(pa), f"single_{b}": sc(pb), "target_own": sc(po)}
                    row["mean_single"] = (sc(pa) + sc(pb)) / 2
                    row["best_single"] = max(sc(pa), sc(pb))
                    row["mix_minus_mean_single"] = row["mix_f1"] - row["mean_single"]
                    row["mix_minus_best_single"] = row["mix_f1"] - row["best_single"]
                    row["gap_to_target_own"] = row["target_own"] - row["mix_f1"]
                    rows.append(row)
                    store[(m, mix)] = (y, pm, pa, pb)
            if not rows:
                continue
            by_model = pd.DataFrame(rows)
            by_model.round(4).to_csv(P["tables_dir"] / f"mixing_{setting}_{size}_by_model.csv", index=False)

            fam_rows = []
            for fam in ["classical", "deep", "transformer"]:
                ms = by_model[by_model["family"] == fam]
                if ms.empty:
                    continue
                for mix in list(MIXES) + ["all"]:
                    g = ms if mix == "all" else ms[ms["mix"] == mix]
                    if g.empty:
                        continue
                    diffs_mean, diffs_best = [], []
                    for _ in range(1000):
                        dm, db = [], []
                        idx_cache = {}
                        for _, row in g.iterrows():
                            y, pm, pa, pb = store[(row["model"], row["mix"])]
                            idx = idx_cache.setdefault(row["mix"], rng.integers(0, len(y), len(y)))
                            yy = y[idx]
                            s = lambda pp: np.mean([f1_fast(yy, p[idx], k) for p in pp])
                            fm, fa, fb = s(pm), s(pa), s(pb)
                            dm.append(fm - (fa + fb) / 2)
                            db.append(fm - max(fa, fb))
                        diffs_mean.append(np.mean(dm))
                        diffs_best.append(np.mean(db))
                    lo_m, hi_m = np.quantile(diffs_mean, [0.025, 0.975])
                    lo_b, hi_b = np.quantile(diffs_best, [0.025, 0.975])
                    fam_rows.append({"family": fam, "mix": mix, "target": MIXES.get(mix, "all"), "models": g["model"].nunique(),
                                     "mix_f1": g["mix_f1"].mean(), "mean_single": g["mean_single"].mean(),
                                     "best_single": g["best_single"].mean(), "target_own": g["target_own"].mean(),
                                     "mix_minus_mean_single": g["mix_minus_mean_single"].mean(), "lo_mean": lo_m, "hi_mean": hi_m,
                                     "mix_minus_best_single": g["mix_minus_best_single"].mean(), "lo_best": lo_b, "hi_best": hi_b})
            fam = pd.DataFrame(fam_rows)
            fam.round(4).to_csv(P["tables_dir"] / f"mixing_{setting}_{size}_by_family.csv", index=False)
            pd.set_option("display.width", 220)
            print(f"== {setting} {size}: {by_model['model'].nunique()} models, {len(by_model)} model and mix rows")
            print(fam.round(3).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
