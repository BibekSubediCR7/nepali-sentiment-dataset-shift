"""Main comparison tables: every model's in-dataset score, cross-dataset scores and drop, with bootstrap CIs.

    python scripts/make_tables.py                      # two class, equal size
    python scripts/make_tables.py --size full
    python scripts/make_tables.py --setting three_class --size full

Equal size: 1,523 training rows for every source (NEPSEE's two class training split is that size).
Classical models use the feature kind with the better validation score.
"""
import argparse

import pandas as pd

from nepsent.config import experiment, paths
from nepsent.evaluate import bootstrap_ci, bootstrap_drop_ci, labels_for

NAMES = ["nepcov", "nepsee", "nepelec"]
FAMILY = {"lr": "classical", "svm": "classical", "mnb": "classical", "cnb": "classical", "dt": "classical",
          "rf": "classical", "knn": "classical", "xgb": "classical", "textcnn": "deep", "bilstm": "deep",
          "nepberta": "transformer", "xlmr": "transformer", "muril": "transformer", "indicbert": "transformer"}
PRED_DIR = {"classical": "classical", "deep": "deep", "transformer": "transformers"}


def load_runs(P):
    parts = []
    for pattern in ["classical_runs*.csv", "deep_runs*.csv", "transformer_runs*.csv"]:
        for f in sorted(P["tables_dir"].glob(pattern)):
            parts.append(pd.read_csv(f))
    r = pd.concat(parts, ignore_index=True).drop_duplicates(["key", "target"])
    r = r[~r["source"].str.contains("+", regex=False)]  # mixed sources have their own table
    r["family"] = r["model"].map(FAMILY)
    return r


def select(r, setting, size, n_equal):
    r = r[r["setting"] == setting]
    if size == "equal":
        # a full run counts as equal size when its training split is not larger (NEPSEE in two class)
        r = r[(r["size"] == "equal") | ((r["size"] == "full") & (r["n_train"] <= n_equal))]
    else:
        r = r[r["size"] == "full"]
    # classical: one feature kind per model, picked on validation
    val = r[r["in_dataset"]].groupby(["model", "feature"])["val_macro_f1"].mean()
    pick = val.groupby("model").idxmax().map(lambda t: t[1])
    return r[r["feature"] == r["model"].map(pick)], pick


def predictions(P, r, model, source):
    keys = r[(r["model"] == model) & (r["source"] == source)]["key"].unique()
    d = P["results_dir"] / "predictions" / PRED_DIR[FAMILY[model]]
    return [pd.read_csv(d / (k.replace("|", "__") + ".csv.gz")) for k in keys]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="two_class", choices=["two_class", "three_class"])
    ap.add_argument("--size", default="equal", choices=["equal", "full"])
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    P = paths()
    k = len(labels_for(args.setting))
    r, pick = select(load_runs(P), args.setting, args.size, experiment()["equal_size_n"])
    rows = []
    for model in [m for m in FAMILY if m in set(r["model"])]:
        for source in NAMES:
            preds = predictions(P, r, model, source)
            if not preds:
                continue
            own = [p[p["target"] == source] for p in preds]
            y_in, p_in = own[0]["y_true"].values, [o["y_pred"].values for o in own]
            f1, lo, hi, _ = bootstrap_ci(y_in, p_in, k, args.n_boot)
            base = {"family": FAMILY[model], "model": model, "feature": pick.get(model), "source": source,
                    "seeds": len(preds)}
            rows.append({**base, "target": source, "macro_f1": f1, "f1_lo": lo, "f1_hi": hi})
            for target in NAMES:
                if target == source:
                    continue
                oth = [p[p["target"] == target] for p in preds]
                y_x, p_x = oth[0]["y_true"].values, [o["y_pred"].values for o in oth]
                f1x, lox, hix, _ = bootstrap_ci(y_x, p_x, k, args.n_boot)
                d, dlo, dhi = bootstrap_drop_ci(y_in, p_in, y_x, p_x, k, args.n_boot)
                rows.append({**base, "target": target, "macro_f1": f1x, "f1_lo": lox, "f1_hi": hix,
                             "drop": d, "drop_lo": dlo, "drop_hi": dhi})
    out = pd.DataFrame(rows)
    name = f"{args.setting}_{args.size}"
    out.to_csv(P["tables_dir"] / f"drops_{name}.csv", index=False)

    cross = out[out["source"] != out["target"]]
    in_ds = out[out["source"] == out["target"]].groupby("model")["macro_f1"].mean()
    by_model = cross.groupby(["family", "model"]).agg(
        mean_drop=("drop", "mean"), min_drop=("drop", "min"), max_drop=("drop", "max"),
        ci_above_0=("drop_lo", lambda s: int((s > 0).sum())), pairs=("drop", "size"))
    by_model.insert(0, "in_dataset", by_model.index.get_level_values("model").map(in_ds))
    by_model.round(3).to_csv(P["tables_dir"] / f"drops_{name}_by_model.csv")
    # family means only over models that have all 6 pairs
    full_models = by_model[by_model["pairs"] == 6].index.get_level_values("model")
    by_pair = cross[cross["model"].isin(full_models)].pivot_table(
        index=["source", "target"], columns="family", values="drop", aggfunc="mean")
    by_pair.round(3).to_csv(P["tables_dir"] / f"drops_{name}_by_family.csv")
    pd.set_option("display.width", 200)
    print(by_model.round(3).to_string())
    print()
    print(by_pair.round(3).to_string())


if __name__ == "__main__":
    main()
