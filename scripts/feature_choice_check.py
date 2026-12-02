"""Sensitivity of the classical results to how the feature set is chosen.

    python scripts/feature_choice_check.py

The tables pick one feature set (word or char) per classical model, by source validation macro-F1
averaged over the three datasets. For a pair s -> t that average includes t's validation split. Here
each model and source instead uses the feature set with the higher validation score on that source
only, and the family mean drop is recomputed from the saved run scores (means over seeds).
Writes results/tables/feature_choice_check.csv.
"""
import pandas as pd

from make_tables import NAMES, load_runs, select
from nepsent.config import experiment, paths


def drops(r):
    """Mean drop per model and pair from run rows (one feature set per model and source)."""
    f1 = r.groupby(["model", "source", "target"])["macro_f1"].mean()
    out = []
    for (m, s), g in f1.groupby(level=[0, 1]):
        g = g.droplevel([0, 1])
        for t in NAMES:
            if t != s and t in g and s in g:
                out.append({"model": m, "source": s, "target": t, "drop": g[s] - g[t]})
    return pd.DataFrame(out)


def main():
    P = paths()
    runs = load_runs(P)
    rows, changed = [], []
    for setting in ["two_class", "three_class"]:
        for size in ["equal", "full"]:
            r, pooled_pick = select(runs, setting, size, experiment()["equal_size_n"])
            r = r[r["family"] == "classical"]
            # all classical runs at this setting and size, both feature sets
            allr = runs[(runs["setting"] == setting) & (runs["family"] == "classical")]
            if size == "equal":
                allr = allr[(allr["size"] == "equal") |
                            ((allr["size"] == "full") & (allr["n_train"] <= experiment()["equal_size_n"]))]
            else:
                allr = allr[allr["size"] == "full"]
            val = allr[allr["in_dataset"]].groupby(["model", "source", "feature"])["val_macro_f1"].mean()
            own_pick = val.groupby(level=[0, 1]).idxmax().map(lambda t: t[2])
            keep = [own_pick.get((m, s)) == f for m, s, f in zip(allr["model"], allr["source"], allr["feature"])]
            per_source = allr[keep]
            for (m, s), f in own_pick.items():
                changed.append(f != pooled_pick.get(m))
            a, b = drops(r), drops(per_source)
            rows.append({"setting": setting, "size": size, "choice": "pooled over datasets (tables)",
                         "classical_mean_drop": a["drop"].mean(), "pairs": len(a)})
            rows.append({"setting": setting, "size": size, "choice": "per source only",
                         "classical_mean_drop": b["drop"].mean(), "pairs": len(b)})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(P["tables_dir"] / "feature_choice_check.csv", index=False)
    print(out.round(3).to_string(index=False))
    print(f"\nmodel and source cells where the per source choice differs from the pooled one: "
          f"{sum(changed)} of {len(changed)}")


if __name__ == "__main__":
    main()
