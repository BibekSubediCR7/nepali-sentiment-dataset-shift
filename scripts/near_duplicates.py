"""Near duplicates between the training and test splits of each dataset.

Exact copies of the cleaned text were removed when the datasets were built. This counts test texts
that are still very similar to a training text: cosine similarity of character 3 to 5 gram TF-IDF
vectors (within word boundaries), with the nearest training text. It also reports, per dataset, the
share of rows that were in duplicate groups with conflicting labels (from the build log).

    python scripts/near_duplicates.py
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from nepsent.config import paths

NAMES = ["nepcov", "nepsee", "nepelec"]
THRESHOLDS = [0.8, 0.9, 0.95]
# rows before deduplication and rows dropped for conflicting labels (results/logs/build_datasets_log.md)
CONFLICTS = {"nepcov": (33435, 16), "nepsee": (3189, 0), "nepelec": (88290, 1952)}


def nearest(X_test, X_train, chunk=500):
    best = np.zeros(X_test.shape[0])
    for i in range(0, X_test.shape[0], chunk):
        sims = X_test[i:i + chunk] @ X_train.T
        best[i:i + chunk] = sims.max(axis=1).toarray().ravel()
    return best


def main():
    P = paths()
    rows, sims = [], []
    for n in NAMES:
        df = pd.read_csv(P["splits_dir"] / f"{n}.csv")
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit(df["text"])
        train = vec.transform(df[df["split"] == "train"]["text"])
        for split in ["val", "test"]:
            part = df[df["split"] == split]
            sim = nearest(vec.transform(part["text"]), train)
            polar = (part["label"] != "neutral").values
            row = {"dataset": n, "split": split, "rows": len(part), "median_nearest": np.median(sim)}
            for th in THRESHOLDS:
                row[f"share_ge_{th}"] = (sim >= th).mean()
                row[f"share_ge_{th}_two_class"] = (sim[polar] >= th).mean()
            rows.append(row)
            if split == "test":
                sims.append(pd.DataFrame({"dataset": n, "id": part["id"].values, "label": part["label"].values,
                                          "nearest_train": sim}))
        before, dropped = CONFLICTS[n]
        rows[-1]["conflict_rows"] = dropped
        rows[-1]["conflict_share"] = dropped / before
    out = pd.DataFrame(rows)
    out.round(4).to_csv(P["tables_dir"] / "near_duplicates.csv", index=False)
    # per test row, in split order, so predictions can be matched by position
    pd.concat(sims).round(4).to_csv(P["tables_dir"] / "near_duplicates_test_rows.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
