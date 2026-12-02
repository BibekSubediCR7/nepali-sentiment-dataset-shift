"""Train TextCNN and BiLSTM: tune on the source validation split (12 settings), then test on every dataset.

    python scripts/run_deep.py --model textcnn --sources nepsee --sizes full
    python scripts/run_deep.py --model bilstm --sizes full equal

Settings are tuned with the first seed; the other seeds reuse the best one.
Results are appended and finished runs are skipped.
"""
import argparse
import json
from datetime import datetime

import pandas as pd
import torch

from nepsent.config import experiment, paths
from nepsent.deep import build_vocab, encode_texts, grid, load_vectors, predict, settings, train
from nepsent.evaluate import encode, labels_for, scores
from nepsent.results import append_csv
from nepsent.splits import MIXES, equal_size_mix, source_parts, source_splits, two_class

NAMES = ["nepcov", "nepsee", "nepelec"]


def run_key(setting, size, source, model, seed):
    return f"{setting}|{size}|{source}|fasttext|{model}|{seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["textcnn", "bilstm"])
    ap.add_argument("--setting", default="two_class", choices=["two_class", "three_class"])
    ap.add_argument("--sizes", nargs="+", default=["equal"], choices=["full", "equal"])
    ap.add_argument("--sources", nargs="+", default=NAMES, choices=NAMES + MIXES)
    ap.add_argument("--vectors", default=None, help="local .vec(.gz) file instead of downloading")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    args = ap.parse_args()

    P, EXP, cfg = paths(), experiment(), settings()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds, N, k = EXP["seeds"], EXP["equal_size_n"], len(labels_for(args.setting))
    runs_path = P["tables_dir"] / f"deep_runs{args.tag}.csv"
    tune_path = P["logs_dir"] / f"deep_tuning{args.tag}.csv"
    pred_dir = P["results_dir"] / "predictions" / "deep"
    pred_dir.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(runs_path)["key"]) if runs_path.exists() else set()

    data = {}
    for n in NAMES:
        df = pd.read_csv(P["splits_dir"] / f"{n}.csv")
        data[n] = two_class(df) if args.setting == "two_class" else df
    tests = {n: d[d["split"] == "test"] for n, d in data.items()}
    ft_words, ft_vectors = load_vectors(args.vectors)

    for source in args.sources:
        parts, val = source_splits(data, source, EXP["split_seed"])
        train_full = pd.concat(parts)
        y_val = encode(val["label"], args.setting)
        for size in args.sizes:
            if size == "equal" and len(train_full) <= N:
                print(f"[skip] {source} equal: same as full ({len(train_full)} rows)")
                continue
            keys = [run_key(args.setting, size, source, args.model, s) for s in seeds]
            if all(kk in done for kk in keys):
                continue

            def prepare(seed):
                tr = train_full if size == "full" else equal_size_mix(parts, N, seed)
                index, emb, n_extra = build_vocab(tr["text"], ft_words, ft_vectors, seed)
                enc = lambda texts: encode_texts(texts, index, cfg["max_words"])
                return tr, emb, enc, n_extra

            def finish(model, seed, params, val_f1, epoch, hist, secs, tr, enc, n_extra):
                kk = run_key(args.setting, size, source, args.model, seed)
                rows, preds = [], []
                for target in NAMES:
                    yt = encode(tests[target]["label"], args.setting)
                    yp = predict(model, enc(tests[target]["text"]), device)
                    rows.append({"key": kk, "setting": args.setting, "size": size, "source": source,
                                 "target": target, "in_dataset": target in source_parts(source), "feature": "fasttext",
                                 "model": args.model, "seed": seed, "params": json.dumps({**params, "epoch": epoch}),
                                 "val_macro_f1": val_f1, **scores(yt, yp, args.setting), "n_train": len(tr),
                                 "train_words_without_vector": n_extra, "val_by_epoch": json.dumps(hist),
                                 "fit_seconds": round(secs, 1), "device": device,
                                 "time": datetime.now().isoformat(timespec="seconds")})
                    preds.append(pd.DataFrame({"target": target, "id": tests[target]["id"].values,
                                               "y_true": yt, "y_pred": yp}))
                pd.concat(preds).to_csv(pred_dir / (kk.replace("|", "__") + ".csv.gz"), index=False, compression="gzip")
                append_csv(runs_path, rows)
                done.add(kk)
                own = [r["macro_f1"] for r in rows if r["in_dataset"]][0]
                print(f"{args.setting} {size} {source} {args.model} seed={seed} {params} epoch={epoch} "
                      f"val={val_f1:.3f} test_in={own:.3f} ({secs:.0f}s)", flush=True)

            tuned = pd.read_csv(tune_path) if tune_path.exists() else None
            if tuned is not None:
                tuned = tuned[(tuned["setting"] == args.setting) & (tuned["size"] == size) &
                              (tuned["source"] == source) & (tuned["model"] == args.model)].drop_duplicates("params")
            if tuned is not None and len(tuned) == cfg["budget"] and keys[0] in done:
                best_params = json.loads(tuned.sort_values("val_macro_f1", ascending=False, kind="stable").iloc[0]["params"])
            else:
                tr, emb, enc, n_extra = prepare(seeds[0])
                tr_ids, va_ids = enc(tr["text"]), enc(val["text"])
                y_tr = encode(tr["label"], args.setting)
                log, best = [], None
                for params in grid():
                    model, f1, epoch, hist, secs = train(args.model, emb, tr_ids, y_tr, va_ids, y_val, k,
                                                         params, seeds[0], device)
                    log.append({"setting": args.setting, "size": size, "source": source, "model": args.model,
                                "params": json.dumps(params), "best_epoch": epoch, "val_macro_f1": f1,
                                "val_by_epoch": json.dumps(hist), "fit_seconds": round(secs, 1)})
                    if best is None or f1 > best[1]:
                        best = (model, f1, epoch, hist, secs, params)  # ties keep the first setting
                    del model
                append_csv(tune_path, log)
                model, f1, epoch, hist, secs, best_params = best
                best = None
                finish(model, seeds[0], best_params, f1, epoch, hist, secs, tr, enc, n_extra)
                del model
            for seed in seeds[1:]:
                if run_key(args.setting, size, source, args.model, seed) in done:
                    continue
                tr, emb, enc, n_extra = prepare(seed)
                model, f1, epoch, hist, secs = train(args.model, emb, enc(tr["text"]), encode(tr["label"], args.setting),
                                                     enc(val["text"]), y_val, k, best_params, seed, device)
                finish(model, seed, best_params, f1, epoch, hist, secs, tr, enc, n_extra)
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
