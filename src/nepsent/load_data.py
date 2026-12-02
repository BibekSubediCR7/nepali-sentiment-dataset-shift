"""Loaders for the raw files. Each returns id, date, text_raw, raw_label, label.
Nothing is dropped here (build_datasets.py does that)."""
from pathlib import Path

import pandas as pd

from nepsent.cleaning import map_labels


def load_nepcov(path: Path) -> pd.DataFrame:
    # raw `Tweet`, not `Tokanize_tweet`. ~40 rows have broken quoting and get a NaN label.
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = pd.DataFrame({
        "id": "nepcov_" + df["Unnamed: 0"].str.strip(),
        "date": df["Datetime"],
        "text_raw": df["Tweet"],
        "raw_label": df["Label"],
    })
    out["label"] = map_labels("nepcov", out["raw_label"].str.strip())
    return out


def load_nepsee(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"tweet_id": str, "item_id": str})
    out = pd.DataFrame({
        "id": "nepsee_" + df["item_id"].astype(str),
        "tweet_id": df["tweet_id"],
        "date": pd.to_datetime(df["created_at"], format="%a %b %d %H:%M:%S %z %Y", utc=True).astype(str),
        "text_raw": df["sentence_text"],
        "raw_label": df["label3"],
        "split": df["split"].replace({"dev": "val"}),
    })
    out["label"] = map_labels("nepsee", out["raw_label"])
    return out


# personal columns (usernames, bios, locations) are not read
NEPELEC_TWEET_COLS = ["id", "tweet_created_at", "lang", "retweet_count",
                      "retweeted", "is_quote_status", "in_reply", "kwd"]


def load_nepelec(label_dir: Path, tweets_path: Path) -> pd.DataFrame:
    """Merge the 10 label files and join tweet details by id.

    Excel stored the ids as floats, so they are rounded (multiples of 256). Both
    files are rounded the same way, so the join is still exact.
    """
    files = sorted(Path(label_dir).glob("*.xlsx"))
    parts = []
    for f in files:
        b = pd.read_excel(f, dtype={"id": str})
        b["batch_file"] = f.name
        # batch 1 has an unnamed column with notes like '2??' (author unsure)
        note_cols = [c for c in b.columns if str(c).startswith("Unnamed")]
        b["author_note"] = b[note_cols[0]] if note_cols else pd.NA
        parts.append(b[["id", "text", "label", "author_note", "batch_file"]])
    lab = pd.concat(parts, ignore_index=True)

    tw = pd.read_excel(tweets_path, dtype={"id": str}, usecols=NEPELEC_TWEET_COLS)
    df = lab.merge(tw, on="id", how="left", validate="one_to_one")

    out = pd.DataFrame({
        "id": "nepelec_" + df["id"],
        "tweet_id_rounded": df["id"],
        "date": df["tweet_created_at"],
        "text_raw": df["text"],
        "raw_label": df["label"],
        "author_note": df["author_note"],
        "lang": df["lang"],
        "is_quote": df["is_quote_status"],
        "is_reply": df["in_reply"].notna(),
        "retweet_count": df["retweet_count"],
        "keyword": df["kwd"],
        "batch_file": df["batch_file"],
    })
    out["label"] = map_labels("nepelec", out["raw_label"])
    return out
