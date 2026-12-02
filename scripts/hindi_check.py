"""Count tweets that look Hindi, by Hindi function words that Nepali does not use.

A tweet is flagged when its cleaned text has at least two different marker words.
Writes results/tables/hindi_check.csv and prints a few flagged tweets per dataset.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nepsent.config import paths as load_paths  # noqa: E402

# Hindi words with a different Nepali form (Nepali in brackets).
MARKERS = {
    "है": "छ", "हैं": "छन्", "नहीं": "छैन", "था": "थियो", "थे": "थिए",
    "क्या": "के", "और": "र", "भी": "पनि", "यह": "यो", "वह": "त्यो",
    "मैं": "म", "हम": "हामी",
}
MIN_DISTINCT = 2

paths = load_paths()
rows = []
for name in ["nepcov", "nepsee", "nepelec"]:
    df = pd.read_csv(ROOT / paths["splits_dir"] / f"{name}.csv", encoding="utf-8")
    hits = df["text"].fillna("").str.split().apply(lambda t: len(set(t) & MARKERS.keys()))
    one = int((hits >= 1).sum())
    flagged = hits >= MIN_DISTINCT
    rows.append({"dataset": name, "rows": len(df), "any_marker": one,
                 "flagged": int(flagged.sum()), "share": round(flagged.mean(), 4)})
    print(f"\n{name}: {int(flagged.sum())} of {len(df)} flagged ({flagged.mean():.2%}); "
          f"{one} with at least one marker")
    for t in df.loc[flagged, "text"].head(5):
        print("  -", t[:120])

out = pd.DataFrame(rows)
out.to_csv(ROOT / paths["tables_dir"] / "hindi_check.csv", index=False)
print("\n", out.to_string(index=False))
