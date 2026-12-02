"""Checks asked for by the whole-paper review, from saved predictions (no training).

    python scripts/round9_checks.py

Writes to results/tables/:
  family_contrast_subsets.csv   paired bootstrap: transformer minus classical (and deep minus classical)
                                family drop, over all six pairs and over subsets of pairs
  nepberta_seed_paired.csv      NepBERTa minus each other transformer, mean drop, paired by seed
"""
import numpy as np
import pandas as pd

from make_tables import FAMILY, NAMES
from nepsent.config import paths
from section5_checks import PAIRS, f1, load

SUBSETS = {
    "all six pairs": PAIRS,
    "nepsee never a target": [(s, t) for s, t in PAIRS if t != "nepsee"],
    "tested on nepsee": [(s, t) for s, t in PAIRS if t == "nepsee"],
    "tested on nepelec": [(s, t) for s, t in PAIRS if t == "nepelec"],
    "tested on nepcov": [(s, t) for s, t in PAIRS if t == "nepcov"],
}


def family_drops(preds, y, k, idx, fams):
    """Mean drop of each family for each pair, with test rows resampled by idx."""
    cache = {}

    def score(m, s, t):
        if (m, s, t) not in cache:
            cache[(m, s, t)] = np.mean([f1(y[t][idx[t]], p[idx[t]], k) for p in preds[m][s][t]])
        return cache[(m, s, t)]

    return {(g, s, t): np.mean([score(m, s, s) - score(m, s, t) for m in ms])
            for g, ms in fams.items() for s, t in PAIRS}


def main():
    P = paths()
    T = P["tables_dir"]
    rng = np.random.default_rng(0)
    n_boot = 1000
    rows, seed_rows = [], []

    for setting in ["two_class", "three_class"]:
        preds, y, labs = load(P, setting, "equal")
        k = len(labs)
        full = [m for m in preds if len(preds[m]) == 3]
        fams = {g: [m for m in full if FAMILY[m] == g] for g in ["classical", "deep", "transformer"]}
        ident = {t: np.arange(len(y[t])) for t in NAMES}
        point = family_drops(preds, y, k, ident, fams)
        boots = []
        for _ in range(n_boot):
            idx = {t: rng.integers(0, len(y[t]), len(y[t])) for t in NAMES}
            boots.append(family_drops(preds, y, k, idx, fams))
        for name, pairs in SUBSETS.items():
            for a, b in [("transformer", "classical"), ("deep", "classical"), ("transformer", "deep")]:
                diff = lambda d: np.mean([d[(a, s, t)] - d[(b, s, t)] for s, t in pairs])
                lo, hi = np.quantile([diff(d) for d in boots], [0.025, 0.975])
                fam_mean = {g: np.mean([point[(g, s, t)] for s, t in pairs]) for g in (a, b)}
                rows.append({"setting": setting, "subset": name, "pairs": len(pairs),
                             "contrast": f"{a} minus {b}", "drop_a": fam_mean[a], "drop_b": fam_mean[b],
                             "diff": diff(point), "lo": lo, "hi": hi})

        # NepBERTa minus each other transformer, seed i against seed i
        trs = [m for m in ["nepberta", "xlmr", "muril", "indicbert"] if m in full]
        n = min(len(preds[m][s][s]) for m in trs for s in NAMES)
        per_seed = {m: [np.mean([f1(y[s], preds[m][s][s][i], k) - f1(y[t], preds[m][s][t][i], k)
                                 for s, t in PAIRS]) for i in range(n)] for m in trs}
        for o in trs[1:]:
            d = np.array(per_seed["nepberta"]) - np.array(per_seed[o])
            seed_rows.append({"setting": setting, "contrast": f"nepberta minus {o}", "seeds": n,
                              "mean_diff": d.mean(), "sd_diff": d.std(ddof=1),
                              "min_diff": d.min(), "max_diff": d.max()})

    out = pd.DataFrame(rows).round(4)
    out.to_csv(T / "family_contrast_subsets.csv", index=False)
    seed = pd.DataFrame(seed_rows).round(4)
    seed.to_csv(T / "nepberta_seed_paired.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    print()
    print(seed.to_string(index=False))


if __name__ == "__main__":
    main()
