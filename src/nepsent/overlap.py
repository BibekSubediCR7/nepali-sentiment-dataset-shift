"""Texts shared between datasets.

exact: same cleaned text in two datasets.
contained: a NEPSEE sentence (NEPSEE splits tweets into sentences) found inside
a tweet of another dataset, on whole words. Only sentences with at least
MIN_CONTAINED_TOKENS words count; shorter ones are greetings like
'हार्दिक बधाई तथा शुभकामना' that match many unrelated tweets.

The shared row is dropped from one side only, never from NEPSEE.
"""
from itertools import combinations

import pandas as pd

DROP_PRIORITY = ["nepelec", "nepcov", "nepsee"]   # earlier = dropped first

# 7+ word matches hit 1-2 tweets each (real copies); 3-6 word matches hit up to 93
MIN_CONTAINED_TOKENS = 7


def _drop_side(a: str, b: str) -> str:
    return min((a, b), key=DROP_PRIORITY.index)


def exact_overlap(datasets: dict) -> pd.DataFrame:
    """Rows whose cleaned text is identical in two datasets."""
    rows = []
    for a, b in combinations(datasets, 2):
        da, db = datasets[a], datasets[b]
        shared = set(da["text"]) & set(db["text"])
        for t in shared:
            ids_a = da.loc[da["text"] == t, "id"].tolist()
            ids_b = db.loc[db["text"] == t, "id"].tolist()
            for ia in ids_a:
                for ib in ids_b:
                    rows.append({"kind": "exact", "dataset_a": a, "id_a": ia,
                                 "dataset_b": b, "id_b": ib, "text": t})
    return pd.DataFrame(rows)


def contained_overlap(short: pd.DataFrame, short_name: str, long: pd.DataFrame, long_name: str,
                      min_tokens: int = MIN_CONTAINED_TOKENS) -> pd.DataFrame:
    """Rows of `long` that contain a whole text of `short`."""
    # quick check on one joined string first, then find the rows
    padded = " " + long["text"] + " "
    big = "\n".join(padded)
    rows = []
    for sid, s in zip(short["id"], short["text"]):
        needle = f" {s} "
        if needle not in big:
            continue
        hits = long.loc[padded.str.contains(needle, regex=False), ["id", "text"]]
        for lid, lt in zip(hits["id"], hits["text"]):
            kind = "exact" if lt == s else "contained"
            if kind == "contained" and len(s.split()) < min_tokens:
                continue
            rows.append({"kind": kind, "dataset_a": short_name, "id_a": sid,
                         "dataset_b": long_name, "id_b": lid, "text": s, "long_text": lt})
    return pd.DataFrame(rows)


def find_overlap(datasets: dict) -> pd.DataFrame:
    """All overlaps between datasets, one row per pair of matching rows."""
    parts = [exact_overlap(datasets)]
    if "nepsee" in datasets:
        for other in datasets:
            if other != "nepsee":
                parts.append(contained_overlap(datasets["nepsee"], "nepsee", datasets[other], other))
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=["kind", "dataset_a", "id_a", "dataset_b", "id_b",
                                     "text", "drop_from", "drop_id"])
    out = pd.concat(parts, ignore_index=True)
    out = out.drop_duplicates(["dataset_a", "id_a", "dataset_b", "id_b"])
    out["drop_from"] = [_drop_side(a, b) for a, b in zip(out["dataset_a"], out["dataset_b"])]
    out["drop_id"] = [ia if d == a else ib for d, a, ia, ib in
                      zip(out["drop_from"], out["dataset_a"], out["id_a"], out["id_b"])]
    return out.reset_index(drop=True)


def remove_overlap(datasets: dict, overlap: pd.DataFrame) -> dict:
    """Return copies of the datasets without the rows marked in `overlap`."""
    out = {}
    for name, df in datasets.items():
        drop = set(overlap.loc[overlap["drop_from"] == name, "drop_id"]) if len(overlap) else set()
        out[name] = df[~df["id"].isin(drop)].copy()
    return out
