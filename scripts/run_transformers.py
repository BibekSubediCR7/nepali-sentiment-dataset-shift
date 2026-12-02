"""Fine-tune transformers: tune the learning rate on the source validation split, then test on every dataset.

    python scripts/run_transformers.py --model xlmr --sources nepsee --sizes full
    python scripts/run_transformers.py --model xlmr --timing      # one short run to check speed and memory

The learning rate is picked with the first seed; the other seeds reuse it.
Results are appended and finished runs are skipped.
"""
import argparse
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from nepsent.config import experiment, paths
from nepsent.evaluate import encode, labels_for, scores
from nepsent.results import append_csv
from nepsent.splits import MIXES, equal_size_mix, source_parts, source_splits, two_class
from nepsent.transformers_ft import fine_tune, load_tokenizer, make_loader, predict, settings

NAMES = ["nepcov", "nepsee", "nepelec"]


def run_key(setting, size, source, model, seed):
    return f"{setting}|{size}|{source}|subword|{model}|{seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(settings()["models"]))
    ap.add_argument("--setting", default="two_class", choices=["two_class", "three_class"])
    ap.add_argument("--sizes", nargs="+", default=["equal"], choices=["full", "equal"])
    ap.add_argument("--sources", nargs="+", default=NAMES, choices=NAMES + MIXES)
    ap.add_argument("--timing", action="store_true", help="200 steps on nepcov, nothing saved")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    args = ap.parse_args()

    P, EXP, cfg = paths(), experiment(), settings()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds, N, k = EXP["seeds"], EXP["equal_size_n"], len(labels_for(args.setting))
    runs_path = P["tables_dir"] / f"transformer_runs{args.tag}.csv"
    tune_path = P["logs_dir"] / f"transformer_tuning{args.tag}.csv"
    pred_dir = P["results_dir"] / "predictions" / "transformers"
    pred_dir.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(runs_path)["key"]) if runs_path.exists() else set()

    data = {}
    for n in NAMES:
        df = pd.read_csv(P["splits_dir"] / f"{n}.csv")
        data[n] = two_class(df) if args.setting == "two_class" else df
    tests = {n: d[d["split"] == "test"] for n, d in data.items()}
    tok = load_tokenizer(args.model)
    test_loaders = {n: make_loader(tok, t["text"], None, cfg["eval_batch_size"], cfg["max_len"]) for n, t in tests.items()}

    if args.timing:
        tr = data["nepcov"][data["nepcov"]["split"] == "train"]
        va = data["nepcov"][data["nepcov"]["split"] == "val"]
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        _, f1, _, _, secs = fine_tune(args.model, tok, tr["text"], encode(tr["label"], args.setting),
                                      va["text"], encode(va["label"], args.setting), k,
                                      cfg["learning_rates"][0], seeds[0], device, max_steps=200)
        mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0
        steps_epoch = int(np.ceil(len(tr) / cfg["batch_size"]))
        print(f"{args.model} on {device}: 200 steps + 1 validation pass in {secs:.0f}s, peak GPU memory {mem:.1f} GB, "
              f"val macro-F1 {f1:.3f}")
        print(f"rough time per full size nepcov epoch ({steps_epoch} steps): {secs / 200 * steps_epoch / 60:.1f} min")
        return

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

            def rows_for(seed):
                return train_full if size == "full" else equal_size_mix(parts, N, seed)

            def finish(model, seed, lr, val_f1, epoch, history, secs, n_train):
                kk = run_key(args.setting, size, source, args.model, seed)
                rows, preds = [], []
                for target in NAMES:
                    yt = encode(tests[target]["label"], args.setting)
                    yp = predict(model, test_loaders[target], device)
                    rows.append({"key": kk, "setting": args.setting, "size": size, "source": source,
                                 "target": target, "in_dataset": target in source_parts(source), "feature": "subword",
                                 "model": args.model, "seed": seed, "params": json.dumps({"lr": lr, "epoch": epoch}),
                                 "val_macro_f1": val_f1, **scores(yt, yp, args.setting), "n_train": n_train,
                                 "val_by_epoch": json.dumps(history), "fit_seconds": round(secs, 1), "device": device,
                                 "time": datetime.now().isoformat(timespec="seconds")})
                    preds.append(pd.DataFrame({"target": target, "id": tests[target]["id"].values,
                                               "y_true": yt, "y_pred": yp}))
                pd.concat(preds).to_csv(pred_dir / (kk.replace("|", "__") + ".csv.gz"), index=False, compression="gzip")
                append_csv(runs_path, rows)
                done.add(kk)
                own = [r["macro_f1"] for r in rows if r["in_dataset"]][0]
                print(f"{args.setting} {size} {source} {args.model} seed={seed} lr={lr} epoch={epoch} "
                      f"val={val_f1:.3f} test_in={own:.3f} ({secs / 60:.1f} min)", flush=True)

            # tune the learning rate with the first seed (or reuse an earlier tuning run)
            tuned = pd.read_csv(tune_path) if tune_path.exists() else None
            if tuned is not None:
                tuned = tuned[(tuned["setting"] == args.setting) & (tuned["size"] == size) &
                              (tuned["source"] == source) & (tuned["model"] == args.model)].drop_duplicates("lr")
            if tuned is not None and len(tuned) == len(cfg["learning_rates"]) and keys[0] in done:
                lr = float(tuned.sort_values("val_macro_f1", ascending=False, kind="stable").iloc[0]["lr"])
            else:
                tr = rows_for(seeds[0])
                y_tr = encode(tr["label"], args.setting)
                log, best = [], None
                for lr_try in cfg["learning_rates"]:
                    model, f1, epoch, hist, secs = fine_tune(args.model, tok, tr["text"], y_tr, val["text"], y_val,
                                                              k, lr_try, seeds[0], device)
                    log.append({"setting": args.setting, "size": size, "source": source, "model": args.model,
                                "lr": lr_try, "best_epoch": epoch, "val_macro_f1": f1,
                                "val_by_epoch": json.dumps(hist), "fit_seconds": round(secs, 1)})
                    if best is None or f1 > best[1]:
                        best = (model, f1, epoch, hist, secs, lr_try)  # ties keep the first lr
                    del model
                    if device == "cuda":
                        torch.cuda.empty_cache()
                append_csv(tune_path, log)
                model, f1, epoch, hist, secs, lr = best
                best = None
                finish(model, seeds[0], lr, f1, epoch, hist, secs, len(tr))
                del model
            for seed in seeds[1:]:
                if run_key(args.setting, size, source, args.model, seed) in done:
                    continue
                tr = rows_for(seed)
                model, f1, epoch, hist, secs = fine_tune(args.model, tok, tr["text"], encode(tr["label"], args.setting),
                                                          val["text"], y_val, k, lr, seed, device)
                finish(model, seed, lr, f1, epoch, hist, secs, len(tr))
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
