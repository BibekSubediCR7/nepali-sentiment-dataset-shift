"""Classical models: tune on the source validation split, then test on every dataset.

    python scripts/run_classical.py
    python scripts/run_classical.py --setting three_class --sizes full
    python scripts/run_classical.py --models xgb --device cuda --tag _xgb
    python scripts/run_classical.py --models xgb --features char --hist-cache 16 --tag _big

full = whole training split; equal = equal_size_n rows sampled per seed.
Results are appended and finished runs are skipped, so a stopped run can resume.
"""
import argparse
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from nepsent.classical import MODEL_NAMES, STOCHASTIC, grid, make_model
from nepsent.config import experiment, paths
from nepsent.evaluate import encode, labels_for, macro_f1, scores
from nepsent.features import FEATURE_KINDS, make_vectorizer
from nepsent.results import append_csv
from nepsent.splits import MIXES, equal_size_mix, source_parts, source_splits, two_class

NAMES = ["nepcov", "nepsee", "nepelec"]
# no n_jobs of their own, so the grid is run in parallel instead
PARALLEL_GRID = {"lr", "svm", "mnb", "cnb", "dt"}


def load(setting):
    P = paths()
    data = {}
    for n in NAMES:
        df = pd.read_csv(P["splits_dir"] / f"{n}.csv")
        data[n] = two_class(df) if setting == "two_class" else df
    return data


def run_key(setting, size, source, feature, model, seed):
    return f"{setting}|{size}|{source}|{feature}|{model}|{seed}"


def fit_score(name, params, seed, Xtr, ytr, Xva, yva, k, device="cpu", hist_cache=None):
    t = time.time()
    m = make_model(name, params, seed, n_jobs=1 if name in PARALLEL_GRID else -1, device=device,
                   hist_cache=hist_cache)
    m.fit(Xtr, ytr)
    return macro_f1(yva, m.predict(Xva), k), time.time() - t


def tune(name, seed, Xtr, ytr, Xva, yva, k, n_jobs, device="cpu", hist_cache=None):
    settings = grid(name)
    if name in PARALLEL_GRID and n_jobs != 1:
        res = Parallel(n_jobs=n_jobs)(delayed(fit_score)(name, p, seed, Xtr, ytr, Xva, yva, k) for p in settings)
    else:
        res = [fit_score(name, p, seed, Xtr, ytr, Xva, yva, k, device, hist_cache) for p in settings]
    best = int(np.argmax([r[0] for r in res]))  # first best on ties
    log = [{"params": json.dumps(p), "val_macro_f1": r[0], "fit_seconds": r[1]} for p, r in zip(settings, res)]
    return settings[best], log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="two_class", choices=["two_class", "three_class"])
    ap.add_argument("--sizes", nargs="+", default=["full", "equal"], choices=["full", "equal"])
    ap.add_argument("--sources", nargs="+", default=NAMES, choices=NAMES + MIXES)
    ap.add_argument("--features", nargs="+", default=FEATURE_KINDS, choices=FEATURE_KINDS)
    ap.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    ap.add_argument("--n-jobs", type=int, default=4, help="parallel grid fits for single thread models")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="cuda = XGBoost on GPU")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    ap.add_argument("--hist-cache", type=int, default=None,
                    help="XGBoost max_cached_hist_node; lowers memory, same trees")
    args = ap.parse_args()

    P, EXP = paths(), experiment()
    seeds, N = EXP["seeds"], EXP["equal_size_n"]
    k = len(labels_for(args.setting))
    runs_path = P["tables_dir"] / f"classical_runs{args.tag}.csv"
    tune_path = P["logs_dir"] / f"classical_tuning{args.tag}.csv"
    pred_dir = P["results_dir"] / "predictions" / "classical"
    pred_dir.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(runs_path)["key"]) if runs_path.exists() else set()

    data = load(args.setting)
    tests = {n: df[df["split"] == "test"] for n, df in data.items()}
    y_test = {n: encode(t["label"], args.setting) for n, t in tests.items()}

    for source in args.sources:
        parts, val = source_splits(data, source, EXP["split_seed"])
        train_full = pd.concat(parts)
        y_val = encode(val["label"], args.setting)
        for size in args.sizes:
            if size == "equal" and len(train_full) <= N:
                print(f"[skip] {source} equal: training split already has {len(train_full)} <= {N} rows (same as full)")
                continue

            def train_rows(seed):
                return train_full if size == "full" else equal_size_mix(parts, N, seed)

            for feature in args.features:
                cache = {}  # seed -> (vec, Xtr, ytr, Xva, X_tests)

                def featurize(seed):
                    key = None if size == "full" else seed
                    if key not in cache:
                        tr = train_rows(seed)
                        vec = make_vectorizer(feature)
                        Xtr = vec.fit_transform(tr["text"])
                        cache[key] = (vec, Xtr, encode(tr["label"], args.setting), vec.transform(val["text"]),
                                      {n: vec.transform(t["text"]) for n, t in tests.items()})
                    return cache[key]

                for model in args.models:
                    run_seeds = seeds if (size == "equal" or model in STOCHASTIC) else seeds[:1]
                    keys = [run_key(args.setting, size, source, feature, model, s) for s in run_seeds]
                    if all(kk in done for kk in keys):
                        continue
                    t0 = time.time()
                    _, Xtr, ytr, Xva, _ = featurize(seeds[0])
                    best, log = tune(model, seeds[0], Xtr, ytr, Xva, y_val, k, args.n_jobs, args.device, args.hist_cache)
                    for row in log:
                        row.update(setting=args.setting, size=size, source=source, feature=feature, model=model,
                                   n_train=Xtr.shape[0], n_features=Xtr.shape[1])
                    append_csv(tune_path, log)

                    rows = []
                    for seed, kk in zip(run_seeds, keys):
                        if kk in done:
                            continue
                        _, Xtr, ytr, Xva, Xte = featurize(seed)
                        t = time.time()
                        m = make_model(model, best, seed, device=args.device, hist_cache=args.hist_cache)
                        m.fit(Xtr, ytr)
                        fit_s = time.time() - t
                        val_f1 = macro_f1(y_val, m.predict(Xva), k)
                        preds = []
                        for target in NAMES:
                            yp = m.predict(Xte[target])
                            rows.append({"key": kk, "setting": args.setting, "size": size, "source": source,
                                         "target": target, "in_dataset": target in source_parts(source), "feature": feature,
                                         "model": model, "seed": seed, "params": json.dumps(best),
                                         "val_macro_f1": val_f1, **scores(y_test[target], yp, args.setting),
                                         "n_train": Xtr.shape[0], "n_features": Xtr.shape[1],
                                         "fit_seconds": round(fit_s, 2), "device": args.device,
                                         "hist_cache": args.hist_cache,
                                         "time": datetime.now().isoformat(timespec="seconds")})
                            preds.append(pd.DataFrame({"target": target, "id": tests[target]["id"].values,
                                                       "y_true": y_test[target], "y_pred": yp}))
                        fname = kk.replace("|", "__") + ".csv.gz"
                        pd.concat(preds).to_csv(pred_dir / fname, index=False, compression="gzip")
                        done.add(kk)
                    append_csv(runs_path, rows)
                    own = [r["macro_f1"] for r in rows if r["in_dataset"]]
                    print(f"{args.setting} {size:5s} {source:7s} {feature:4s} {model:4s} best={best} "
                          f"val={max(l['val_macro_f1'] for l in log):.3f} test_in={np.mean(own) if own else float('nan'):.3f} "
                          f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
