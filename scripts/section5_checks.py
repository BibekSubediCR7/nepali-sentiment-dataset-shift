"""Checks asked for by the second methods review (Section 5), from saved predictions (no training).

    python scripts/section5_checks.py

Writes to results/tables/:
  cross_scores_{setting}_equal.csv   macro-F1, accuracy and per class F1 for every model, source and target
  model_drop_seed_sd.csv            spread across seeds of each model's mean drop over the six pairs
  transformer_contrasts.csv         paired bootstrap: NepBERTa minus each other transformer, mean drop
  size_change.csv                   change in drop from equal to full size, paired bootstrap per pair
"""
import numpy as np
import pandas as pd

from make_tables import FAMILY, NAMES, load_runs, predictions, select
from nepsent.config import experiment, paths
from nepsent.evaluate import labels_for

PAIRS = [(s, t) for s in NAMES for t in NAMES if s != t]


def per_class_f1(y, p, k):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def f1(y, p, k):
    return per_class_f1(y, p, k).mean()


def load(P, setting, size):
    """preds[model][source][target] = array (seeds, rows); y[target] = labels as codes."""
    labs = labels_for(setting)
    codes = {lab: i for i, lab in enumerate(labs)}
    r, _ = select(load_runs(P), setting, size, experiment()["equal_size_n"])
    preds, y = {}, {}
    for m in [m for m in FAMILY if m in set(r["model"])]:
        for s in NAMES:
            runs = predictions(P, r, m, s)
            if not runs:
                continue
            preds.setdefault(m, {})[s] = {}
            for t in NAMES:
                parts = [q[q["target"] == t] for q in runs]
                conv = lambda v: v.map(codes).values if v.dtype == object else v.values
                y[t] = conv(parts[0]["y_true"])
                preds[m][s][t] = np.stack([conv(q["y_pred"]) for q in parts])
    return preds, y, labs


def mean_drop(f, m):
    return np.mean([f[(m, s, s)] - f[(m, s, t)] for s, t in PAIRS])


def boot_f1(preds, y, k, idx, models, pairs_needed):
    out = {}
    for m in models:
        for s, t in pairs_needed:
            for tt in {s, t}:
                if (m, s, tt) not in out:
                    out[(m, s, tt)] = np.mean([f1(y[tt][idx[tt]], p[idx[tt]], k) for p in preds[m][s][tt]])
    return out


def main():
    P = paths()
    T = P["tables_dir"]
    rng = np.random.default_rng(0)
    n_boot = 1000
    sd_rows, tr_rows = [], []

    for setting in ["two_class", "three_class"]:
        preds, y, labs = load(P, setting, "equal")
        k = len(labs)
        full = [m for m in preds if len(preds[m]) == 3]

        # 4. cross-dataset scores
        rows = []
        for m in full:
            for s in NAMES:
                for t in NAMES:
                    pc = np.mean([per_class_f1(y[t], p, k) for p in preds[m][s][t]], axis=0)
                    acc = np.mean([(p == y[t]).mean() for p in preds[m][s][t]])
                    row = {"family": FAMILY[m], "model": m, "source": s, "target": t,
                           "seeds": len(preds[m][s][t]), "macro_f1": pc.mean(), "accuracy": acc}
                    row.update({f"f1_{lab}": v for lab, v in zip(labs, pc)})
                    rows.append(row)
        pd.DataFrame(rows).round(4).to_csv(T / f"cross_scores_{setting}_equal.csv", index=False)

        # 1. seed spread of each model's six-pair mean drop (seed i of every source)
        for m in full:
            # a deterministic model trained on all of nepsee has one run; it is reused for every seed
            n = max(len(preds[m][s][s]) for s in NAMES)
            pick = lambda a, i: a[min(i, len(a) - 1)]
            per_seed = [np.mean([f1(y[s], pick(preds[m][s][s], i), k) - f1(y[t], pick(preds[m][s][t], i), k)
                                 for s, t in PAIRS]) for i in range(n)]
            sd_rows.append({"setting": setting, "family": FAMILY[m], "model": m, "seeds": n,
                            "mean_drop": np.mean(per_seed), "sd_across_seeds": np.std(per_seed, ddof=1),
                            "min_seed": np.min(per_seed), "max_seed": np.max(per_seed)})

        # 2. NepBERTa minus each other transformer, paired over the same resampled test rows
        trs = [m for m in ["nepberta", "xlmr", "muril", "indicbert"] if m in full]
        diffs = {o: [] for o in trs[1:]}
        for _ in range(n_boot):
            idx = {t: rng.integers(0, len(y[t]), len(y[t])) for t in NAMES}
            f = boot_f1(preds, y, k, idx, trs, PAIRS)
            d = {m: mean_drop(f, m) for m in trs}
            for o in trs[1:]:
                diffs[o].append(d["nepberta"] - d[o])
        point = {m: np.mean([np.mean([f1(y[s], p, k) for p in preds[m][s][s]]) -
                             np.mean([f1(y[t], p, k) for p in preds[m][s][t]]) for s, t in PAIRS]) for m in trs}
        for o in trs[1:]:
            lo, hi = np.quantile(diffs[o], [0.025, 0.975])
            tr_rows.append({"setting": setting, "contrast": f"nepberta minus {o}",
                            "diff": point["nepberta"] - point[o], "lo": lo, "hi": hi})

    pd.DataFrame(sd_rows).round(4).to_csv(T / "model_drop_seed_sd.csv", index=False)
    pd.DataFrame(tr_rows).round(4).to_csv(T / "transformer_contrasts.csv", index=False)

    # 3. change in drop from equal to full size, two class, pairs with a large source
    pe, y, labs = load(P, "two_class", "equal")
    pf, yf, _ = load(P, "two_class", "full")
    k = len(labs)
    for t in NAMES:
        assert np.array_equal(y[t], yf[t])
    groups = {"classical": [m for m in pf if FAMILY[m] == "classical" and len(pf[m]) == 3],
              "deep": [m for m in pf if FAMILY[m] == "deep" and len(pf[m]) == 3],
              "nepberta": ["nepberta"], "indicbert": ["indicbert"]}
    pairs = [(s, t) for s, t in PAIRS if s in ("nepcov", "nepelec")]
    boots = {(g, s, t): [] for g in groups for s, t in pairs}

    def change(pe_, pf_, idx, ms, s, t):
        def d(pp):
            return np.mean([np.mean([f1(y[s][idx[s]], p[idx[s]], k) for p in pp[m][s][s]]) -
                            np.mean([f1(y[t][idx[t]], p[idx[t]], k) for p in pp[m][s][t]]) for m in ms])
        return d(pf_) - d(pe_), d(pe_), d(pf_)

    ident = {t: np.arange(len(y[t])) for t in NAMES}
    for _ in range(n_boot):
        idx = {t: rng.integers(0, len(y[t]), len(y[t])) for t in NAMES}
        for g, ms in groups.items():
            for s, t in pairs:
                boots[(g, s, t)].append(change(pe, pf, idx, ms, s, t)[0])
    rows = []
    for g, ms in groups.items():
        for s, t in pairs:
            c, de, dfull = change(pe, pf, ident, ms, s, t)
            lo, hi = np.quantile(boots[(g, s, t)], [0.025, 0.975])
            rows.append({"group": g, "models": len(ms), "source": s, "target": t, "drop_equal": de,
                         "drop_full": dfull, "change": c, "lo": lo, "hi": hi})
    size = pd.DataFrame(rows)
    size.round(4).to_csv(T / "size_change.csv", index=False)

    pd.set_option("display.width", 200)
    print(pd.DataFrame(sd_rows).round(3).to_string(index=False))
    print()
    print(pd.DataFrame(tr_rows).round(3).to_string(index=False))
    print()
    print(size.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
