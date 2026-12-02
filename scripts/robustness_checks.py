"""Checks on the main comparison asked for by the methods review, from saved predictions (no training).

    python scripts/robustness_checks.py                       # two class, equal size
    python scripts/robustness_checks.py --setting three_class

Writes to results/tables/:
  robust_{setting}_seed_spread.csv    standard deviation across the 3 seeds of each score and drop
  robust_{setting}_target_gap.csv     drop next to the target referenced gap F1(t->t) - F1(s->t)
  robust_{setting}_families.csv       family mean, median and best model drop, and paired bootstrap
                                      intervals for the differences between families
  robust_{setting}_near_duplicates.csv  in-dataset score and drop without test texts that have a near
                                      copy in the training split (run scripts/near_duplicates.py first)
"""
import argparse

import numpy as np
import pandas as pd

from make_tables import FAMILY, NAMES, load_runs, predictions, select
from nepsent.config import experiment, paths
from nepsent.evaluate import labels_for

NEAR = 0.8  # cosine of character n-gram TF-IDF; see scripts/near_duplicates.py


def f1_fast(y, p, k):
    """Macro-F1 from a confusion matrix; same result as nepsent.evaluate.macro_f1."""
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return f1.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="two_class", choices=["two_class", "three_class"])
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    P = paths()
    k = len(labels_for(args.setting))
    r, _ = select(load_runs(P), args.setting, "equal", experiment()["equal_size_n"])
    models = [m for m in FAMILY if m in set(r["model"])]

    # preds[model][source][target] = array (seeds, rows); y[target] = true labels
    preds, y = {}, {}
    codes = {lab: i for i, lab in enumerate(labels_for(args.setting))}
    for m in models:
        preds[m] = {}
        for s in NAMES:
            runs = predictions(P, r, m, s)
            if not runs:
                continue
            preds[m][s] = {}
            for t in NAMES:
                parts = [p[p["target"] == t] for p in runs]
                yt = parts[0]["y_true"].map(codes).values if parts[0]["y_true"].dtype == object else parts[0]["y_true"].values
                if t in y:
                    assert np.array_equal(y[t], yt), f"test rows differ for {t} ({m}, {s})"
                y[t] = yt
                preds[m][s][t] = np.stack([
                    (q["y_pred"].map(codes).values if q["y_pred"].dtype == object else q["y_pred"].values)
                    for q in parts])
    full = [m for m in models if len(preds[m]) == 3]
    pairs = [(s, t) for s in NAMES for t in NAMES if s != t]

    # 1. spread across seeds
    rows = []
    for m in models:
        for s in preds[m]:
            own = np.array([f1_fast(y[s], p, k) for p in preds[m][s][s]])
            for t in NAMES:
                x = np.array([f1_fast(y[t], p, k) for p in preds[m][s][t]])
                row = {"family": FAMILY[m], "model": m, "source": s, "target": t, "seeds": len(x),
                       "macro_f1": x.mean(), "f1_sd": x.std(ddof=1) if len(x) > 1 else np.nan}
                if t != s:
                    d = own - x  # drop per seed, same seed for both scores
                    row.update(drop=d.mean(), drop_sd=d.std(ddof=1) if len(d) > 1 else np.nan)
                rows.append(row)
    spread = pd.DataFrame(rows)
    spread.round(4).to_csv(P["tables_dir"] / f"robust_{args.setting}_seed_spread.csv", index=False)

    # 2. target referenced gap: the source model and the target's own model on the same test rows
    own_f1 = {(m, t): np.mean([f1_fast(y[t], p, k) for p in preds[m][t][t]]) for m in full for t in NAMES}
    gap = spread[(spread["source"] != spread["target"]) & spread["model"].isin(full)].copy()
    gap["target_own"] = [own_f1[(m, t)] for m, t in zip(gap["model"], gap["target"])]
    gap["target_gap"] = gap["target_own"] - gap["macro_f1"]
    gap = gap[["family", "model", "source", "target", "macro_f1", "drop", "target_own", "target_gap"]]
    gap.round(4).to_csv(P["tables_dir"] / f"robust_{args.setting}_target_gap.csv", index=False)

    # 3. families: mean, median and best model; paired bootstrap over the same test rows for every model
    rng = np.random.default_rng(0)
    fams = ["classical", "deep", "transformer"]
    contrasts = [("transformer", "classical"), ("deep", "classical"), ("transformer", "deep")]
    boot = {c: [] for c in contrasts}
    boot_gap = {c: [] for c in contrasts}
    for _ in range(args.n_boot):
        idx = {t: rng.integers(0, len(y[t]), len(y[t])) for t in NAMES}
        f1 = {(m, s, t): np.mean([f1_fast(y[t][idx[t]], p[idx[t]], k) for p in preds[m][s][t]])
              for m in full for s in NAMES for t in NAMES}
        drop = {m: np.mean([f1[(m, s, s)] - f1[(m, s, t)] for s, t in pairs]) for m in full}
        tgap = {m: np.mean([f1[(m, t, t)] - f1[(m, s, t)] for s, t in pairs]) for m in full}
        fam_drop = {f: np.mean([drop[m] for m in full if FAMILY[m] == f]) for f in fams}
        fam_gap = {f: np.mean([tgap[m] for m in full if FAMILY[m] == f]) for f in fams}
        for a, b in contrasts:
            boot[(a, b)].append(fam_drop[a] - fam_drop[b])
            boot_gap[(a, b)].append(fam_gap[a] - fam_gap[b])

    model_drop = gap.groupby("model")["drop"].mean()
    model_gap = gap.groupby("model")["target_gap"].mean()
    out = []
    for f in fams:
        ms = [m for m in full if FAMILY[m] == f]
        d = model_drop[ms]
        out.append({"row": f, "models": len(ms), "mean_drop": d.mean(), "median_drop": d.median(),
                    "best_model": d.idxmin(), "best_drop": d.min(), "mean_target_gap": model_gap[ms].mean()})
    for a, b in contrasts:
        lo, hi = np.quantile(boot[(a, b)], [0.025, 0.975])
        glo, ghi = np.quantile(boot_gap[(a, b)], [0.025, 0.975])
        out.append({"row": f"{a} minus {b}",
                    "mean_drop": np.mean([o["mean_drop"] for o in out if o["row"] == a]) -
                                 np.mean([o["mean_drop"] for o in out if o["row"] == b]),
                    "drop_lo": lo, "drop_hi": hi,
                    "mean_target_gap": np.mean([o["mean_target_gap"] for o in out if o["row"] == a]) -
                                       np.mean([o["mean_target_gap"] for o in out if o["row"] == b]),
                    "gap_lo": glo, "gap_hi": ghi})
    fam = pd.DataFrame(out)
    fam.round(4).to_csv(P["tables_dir"] / f"robust_{args.setting}_families.csv", index=False)

    # 4. in-dataset scores without test texts that have a near copy in the training split
    near = pd.read_csv(P["tables_dir"] / "near_duplicates_test_rows.csv")
    keep = set(near.loc[near["nearest_train"] < NEAR, "id"])
    nd = []
    for m in full:
        for s in NAMES:
            runs = predictions(P, r, m, s)
            own = [p[p["target"] == s] for p in runs]
            mask = own[0]["id"].isin(keep).values
            yt = y[s]
            f_all = np.mean([f1_fast(yt, p, k) for p in preds[m][s][s]])
            f_new = np.mean([f1_fast(yt[mask], p[mask], k) for p in preds[m][s][s]])
            cross_f1 = [spread[(spread.model == m) & (spread.source == s) & (spread.target == t)]["macro_f1"].iloc[0]
                        for t in NAMES if t != s]
            nd.append({"family": FAMILY[m], "model": m, "source": s, "test_rows": len(yt), "kept": int(mask.sum()),
                       "in_dataset": f_all, "in_dataset_no_near": f_new,
                       "mean_drop": f_all - np.mean(cross_f1), "mean_drop_no_near": f_new - np.mean(cross_f1)})
    nd = pd.DataFrame(nd)
    nd.round(4).to_csv(P["tables_dir"] / f"robust_{args.setting}_near_duplicates.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"In-dataset score without near copies (nearest training text cosine >= {NEAR}):")
    print(nd.groupby(["source", "family"])[["kept", "test_rows", "in_dataset", "in_dataset_no_near",
                                            "mean_drop", "mean_drop_no_near"]].mean().round(3).to_string())
    print(nd.groupby("family")[["mean_drop", "mean_drop_no_near"]].mean().round(3).to_string())
    print()
    cross = spread[spread["source"] != spread["target"]]
    print("Seed spread (median standard deviation over models and pairs):")
    print(cross.groupby("family")[["f1_sd", "drop_sd"]].median().round(4).to_string())
    print("\nLargest drop spreads:")
    print(cross.nlargest(5, "drop_sd")[["model", "source", "target", "drop", "drop_sd"]].round(3).to_string(index=False))
    print("\nTarget gap by family and pair:")
    print(gap.pivot_table(index=["source", "target"], columns="family", values="target_gap").round(3).to_string())
    print()
    print(fam.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
