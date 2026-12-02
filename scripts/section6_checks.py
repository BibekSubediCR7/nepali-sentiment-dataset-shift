"""Checks asked for by the third methods review (Section 6), from saved predictions and label sheets.

    python scripts/section6_checks.py

Writes to results/tables/:
  error_by_unseen_pairs.csv   error rate by share of unseen words, within each source and target pair
  label_check_readers.csv     per dataset: how often two readers give opposite polarity, against how often
                              a reader is opposite to the dataset label
  label_check_kappa.csv       Fleiss kappa for reader groups with bootstrap 95% intervals over tweets
  label_check_groups.csv      opposite rate of the reference label for several reader groups, with Wilson intervals
"""
from itertools import combinations

import numpy as np
import pandas as pd

from error_by_unseen import BINS, LABELS, MODELS, NAMES, load_preds
from nepsent.config import paths
from nepsent.splits import two_class

READERS = ["llm", "human1", "human2", "human3"]
CATS = ["negative", "neutral", "positive"]
OPP = {("positive", "negative"), ("negative", "positive")}


def fleiss(labels):
    """labels: array (items, readers) of category strings."""
    counts = np.stack([(labels == c).sum(1) for c in CATS], 1).astype(float)
    n = labels.shape[1]
    p_i = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    p_j = counts.sum(0) / counts.sum()
    pe = (p_j ** 2).sum()
    return (p_i.mean() - pe) / (1 - pe)


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def reference(df, readers, need):
    """Label chosen by at least `need` of the readers, else None."""
    out = []
    for _, r in df[readers].iterrows():
        vc = r.value_counts()
        out.append(vc.index[0] if vc.iloc[0] >= need else None)
    return pd.Series(out, index=df.index)


def unseen_pairs(P):
    three = {n: pd.read_csv(P["splits_dir"] / f"{n}.csv") for n in NAMES}
    two = {n: two_class(d) for n, d in three.items()}
    text = pd.concat([d[d.split == "test"][["id", "text"]] for d in three.values()]).set_index("id")["text"]
    vocab = {n: set(" ".join(two[n][two[n].split == "train"].text).split()) for n in NAMES}
    keys = ["source", "target", "id", "y_true"]
    both = None
    for m in MODELS:
        p = load_preds(P, m).rename(columns={"y_pred": f"{m}_pred"})
        both = p if both is None else both.merge(p, on=keys)
    both = both[both.source != both.target].copy()
    for m in MODELS:
        both[f"{m}_wrong"] = both[f"{m}_pred"] != both["y_true"]
    both["unseen"] = [np.mean([w not in vocab[s] for w in text[i].split()]) if text[i].split() else 0
                      for s, i in zip(both.source, both.id)]
    both["unseen_bin"] = pd.cut(both.unseen, BINS, labels=LABELS)
    g = both.groupby(["source", "target", "unseen_bin"], observed=True)
    out = pd.DataFrame({"texts": g.size(), **{f"{m}_error": g[f"{m}_wrong"].mean() for m in MODELS}}).reset_index()
    out.round(4).to_csv(P["tables_dir"] / "error_by_unseen_pairs.csv", index=False)
    share = pd.crosstab(both.unseen_bin, both.source, normalize="index")
    return out, share


def main():
    P = paths()
    T = P["tables_dir"]
    pairs, share = unseen_pairs(P)
    pd.set_option("display.width", 200)
    print("Share of each bin by source:\n", share.round(2), "\n")
    print(pairs.round(3).to_string(index=False), "\n")

    key = pd.read_csv(T / "rawcheck_key.csv")
    for r in READERS:
        sheet = pd.read_csv(T / f"rawcheck_{r}.csv", encoding="utf-8-sig")
        lab = sheet.set_index("row")["label"].str.strip().str.lower()
        key[r] = key[f"row_{r}"].map(lab)
    assert key[READERS].isin(CATS).all().all()

    # how often readers disagree on polarity with each other, and with the dataset label
    rows = []
    for ds in ["nepcov", "nepelec", "both"]:
        d = key if ds == "both" else key[key.dataset == ds]
        for a, b in combinations(READERS, 2):
            k = sum((x, y) in OPP for x, y in zip(d[a], d[b]))
            rows.append({"dataset": ds, "comparison": f"{a} vs {b}", "kind": "reader vs reader", "opposite": k,
                         "n": len(d), "rate": k / len(d)})
        for a in READERS:
            k = sum((x, y) in OPP for x, y in zip(d[a], d["label"]))
            rows.append({"dataset": ds, "comparison": f"{a} vs dataset", "kind": "reader vs dataset", "opposite": k,
                         "n": len(d), "rate": k / len(d)})
    flips = pd.DataFrame(rows)
    flips.round(4).to_csv(T / "label_check_readers.csv", index=False)
    print(flips.groupby(["dataset", "kind"])["rate"].agg(["min", "max"]).round(3), "\n")

    # Fleiss kappa with bootstrap intervals over tweets
    rng = np.random.default_rng(0)
    groups = {"planned three": ["llm", "human1", "human2"], "all four": READERS,
              "three humans": ["human1", "human2", "human3"], "without first author": ["llm", "human2", "human3"]}
    rows = []
    for name, rs in groups.items():
        for ds in ["both", "nepcov", "nepelec"]:
            d = key if ds == "both" else key[key.dataset == ds]
            x = d[rs].values
            boot = [fleiss(x[rng.integers(0, len(x), len(x))]) for _ in range(2000)]
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append({"group": name, "dataset": ds, "fleiss_kappa": fleiss(x), "lo": lo, "hi": hi})
    kap = pd.DataFrame(rows)
    kap.round(4).to_csv(T / "label_check_kappa.csv", index=False)
    print(kap.round(3).to_string(index=False), "\n")

    # opposite rate of the reference label by reader group
    rows = []
    for name, rs in groups.items():
        need = 3 if len(rs) == 4 else 2
        ref = reference(key, rs, need)
        for ds in ["nepcov", "nepelec"]:
            m = key.dataset == ds
            k = sum((x, y) in OPP for x, y in zip(ref[m], key.label[m]))
            lo, hi = wilson(k, m.sum())
            rows.append({"group": name, "dataset": ds, "opposite": k, "n": int(m.sum()), "rate": k / m.sum(),
                         "lo": lo, "hi": hi, "no_majority": int(ref[m].isna().sum()),
                         "neutral": int((ref[m] == "neutral").sum())})
    grp = pd.DataFrame(rows)
    grp.round(4).to_csv(T / "label_check_groups.csv", index=False)
    print(grp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
