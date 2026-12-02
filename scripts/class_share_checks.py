"""How each model's predicted classes compare with the target's true classes, from saved predictions.

    python scripts/class_share_checks.py

Equal size, three seeds per model, both settings. Writes to results/tables/:
  class_shares_{setting}.csv   per model, source and target: true and predicted share of each class,
                               recall, precision and F1 of each class (means over seeds)
"""
import numpy as np
import pandas as pd

from section5_checks import load
from make_tables import FAMILY, NAMES
from nepsent.config import paths


def main():
    P = paths()
    for setting in ["two_class", "three_class"]:
        preds, y, labs = load(P, setting, "equal")
        k = len(labs)
        rows = []
        for m in preds:
            if len(preds[m]) < 3:
                continue
            for s in NAMES:
                for t in NAMES:
                    yt = y[t]
                    per_seed = []
                    for p in preds[m][s][t]:
                        r = {}
                        for i, lab in enumerate(labs):
                            tp = ((p == i) & (yt == i)).sum()
                            r[f"true_{lab}"] = (yt == i).mean()
                            r[f"pred_{lab}"] = (p == i).mean()
                            r[f"recall_{lab}"] = tp / max((yt == i).sum(), 1)
                            r[f"precision_{lab}"] = tp / (p == i).sum() if (p == i).sum() else np.nan
                            pr, rc = r[f"precision_{lab}"], r[f"recall_{lab}"]
                            r[f"f1_{lab}"] = 0.0 if not pr or np.isnan(pr) or pr + rc == 0 else 2 * pr * rc / (pr + rc)
                        r["share_error"] = 0.5 * sum(abs(r[f"pred_{lab}"] - r[f"true_{lab}"]) for lab in labs)
                        per_seed.append(r)
                    mean = pd.DataFrame(per_seed).mean()
                    rows.append({"family": FAMILY[m], "model": m, "source": s, "target": t,
                                 "seeds": len(per_seed), **mean.to_dict()})
        out = pd.DataFrame(rows)
        out.round(4).to_csv(P["tables_dir"] / f"class_shares_{setting}.csv", index=False)
        cross = out[out.source != out.target]
        pd.set_option("display.width", 220)
        print(f"== {setting}: mean over the six pairs")
        cols = ["share_error"] + [c for c in out.columns if c.startswith(("recall_", "f1_"))]
        if setting == "three_class":
            cols += ["pred_neutral"]
        print(cross.groupby(["family", "model"])[cols].mean().round(3).to_string(), "\n")


if __name__ == "__main__":
    main()
