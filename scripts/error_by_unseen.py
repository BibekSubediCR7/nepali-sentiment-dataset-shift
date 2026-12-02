"""Error rate by the share of a text's words unseen in the source training split (notebook 07, section 4).

    python scripts/error_by_unseen.py

One model per family (Logistic Regression on character features, BiLSTM, NepBERTa), two class, full size,
seeds combined by majority vote per text. Writes results/tables/error_by_unseen.csv for Figure 3.
"""
import numpy as np
import pandas as pd

from nepsent.config import paths
from nepsent.splits import two_class

NAMES = ["nepcov", "nepsee", "nepelec"]
MODELS = {"lr": ("classical", "char"), "bilstm": ("deep", "fasttext"), "nepberta": ("transformers", "subword")}
BINS = [-0.01, 0.1, 0.2, 0.3, 0.5, 1.0]
LABELS = ["0-10%", "10-20%", "20-30%", "30-50%", "50%+"]


def vote(s):
    # most common prediction over seeds; if all seeds differ, the first seed
    counts = s.value_counts()
    return counts.index[0] if counts.iloc[0] > 1 or len(s) == 1 else s.iloc[0]


def load_preds(P, model):
    family, feature = MODELS[model]
    out = []
    for source in NAMES:
        files = sorted((P["results_dir"] / "predictions" / family).glob(
            f"two_class__full__{source}__{feature}__{model}__*.csv.gz"))
        p = pd.concat([pd.read_csv(f).assign(seed=int(f.name.split("__")[-1].split(".")[0])) for f in files])
        p = p.sort_values("seed")
        v = p.groupby(["target", "id"], sort=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", vote)).reset_index()
        out.append(v.assign(source=source))
    return pd.concat(out, ignore_index=True)


def main():
    P = paths()
    three = {n: pd.read_csv(P["splits_dir"] / f"{n}.csv") for n in NAMES}
    two = {n: two_class(d) for n, d in three.items()}
    text = pd.concat([d[d.split == "test"][["id", "text"]] for d in three.values()]).set_index("id")["text"]
    vocab = {n: set(" ".join(two[n][two[n].split == "train"].text).split()) for n in NAMES}

    keys = ["source", "target", "id", "y_true"]
    both = None
    for m in MODELS:
        p = load_preds(P, m).rename(columns={"y_pred": f"{m}_pred"})
        both = p if both is None else both.merge(p, on=keys)
    for m in MODELS:
        both[f"{m}_wrong"] = both[f"{m}_pred"] != both["y_true"]
    both["unseen"] = [np.mean([w not in vocab[s] for w in text[i].split()]) if text[i].split() else 0
                      for s, i in zip(both.source, both.id)]
    both["kind"] = np.where(both.source == both.target, "in-dataset", "cross-dataset")
    both["unseen_bin"] = pd.cut(both.unseen, BINS, labels=LABELS)
    g = both.groupby(["kind", "unseen_bin"], observed=True)
    out = pd.DataFrame({"texts": g.size(), **{f"{m}_error": g[f"{m}_wrong"].mean() for m in MODELS}}).reset_index()
    out.round(4).to_csv(P["tables_dir"] / "error_by_unseen.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
