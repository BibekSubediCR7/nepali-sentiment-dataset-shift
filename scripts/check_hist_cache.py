"""Check that capping XGBoost's histogram cache gives the same model.

Fits the same XGBoost twice, with and without max_cached_hist_node, and compares
the predicted probabilities on every test set. Default case: two class, full size,
nepcov+nepsee, character features, the setting chosen on validation (depth 10, so
the trees have far more nodes than the cache holds).

    python scripts/check_hist_cache.py --hist-cache 16
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from nepsent.classical import make_model
from nepsent.config import experiment
from nepsent.evaluate import encode
from nepsent.features import make_vectorizer
from nepsent.splits import source_splits

from run_classical import NAMES, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="two_class", choices=["two_class", "three_class"])
    ap.add_argument("--source", default="nepcov+nepsee")
    ap.add_argument("--feature", default="char", choices=["word", "char"])
    ap.add_argument("--params", default='{"learning_rate": 0.3, "max_depth": 10, "min_child_weight": 5}')
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--hist-cache", type=int, default=16)
    args = ap.parse_args()

    data = load(args.setting)
    parts, _ = source_splits(data, args.source, experiment()["split_seed"])
    train = pd.concat(parts)
    vec = make_vectorizer(args.feature)
    Xtr = vec.fit_transform(train["text"])
    ytr = encode(train["label"], args.setting)
    tests = {n: vec.transform(df[df["split"] == "test"]["text"]) for n, df in data.items()}
    params = json.loads(args.params)
    print(f"{args.setting} {args.source} {args.feature}: {Xtr.shape[0]} rows, {Xtr.shape[1]} features, {params}")

    probs = {}
    for cache in [None, args.hist_cache]:
        t = time.time()
        m = make_model("xgb", params, args.seed, hist_cache=cache).fit(Xtr, ytr)
        probs[cache] = {n: m.predict_proba(X) for n, X in tests.items()}
        print(f"hist_cache={cache}: fitted in {time.time() - t:.0f}s", flush=True)

    same = True
    for n in NAMES:
        a, b = probs[None][n], probs[args.hist_cache][n]
        diff = float(np.abs(a - b).max())
        labels_same = bool((a.argmax(1) == b.argmax(1)).all())
        same &= labels_same
        print(f"{n:8s} max probability difference {diff:.2e}, identical predicted labels: {labels_same}")
    print("RESULT:", "same predictions" if same else "predictions differ")


if __name__ == "__main__":
    main()
