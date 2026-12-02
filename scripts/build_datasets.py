"""Build data/interim/<name>.csv for each dataset and log the counts.

Drops invalid labels (and nepelec label 3 / doubted rows), retweets, rows empty
after cleaning, and duplicates on cleaned text (all copies if their labels
disagree). Overlap between datasets is handled in notebook 02.
"""
import pandas as pd

from nepsent.cleaning import clean_text, is_retweet
from nepsent.config import paths
from nepsent.load_data import load_nepcov, load_nepelec, load_nepsee

LABELS = ["negative", "neutral", "positive"]


def counts(df: pd.DataFrame) -> dict:
    c = df["label"].value_counts()
    return {"rows": len(df), **{l: int(c.get(l, 0)) for l in LABELS}}


def build(name: str, df: pd.DataFrame, log: list):
    steps = [("loaded", counts(df))]

    # 2. invalid labels
    bad = df["label"].isna()
    if name == "nepelec":
        log.append(f"- raw label values: {df['raw_label'].value_counts(dropna=False).to_dict()}")
        note = df["author_note"].notna()
        log.append(f"- rows with an author note (label doubted by the author): {int(note.sum())} "
                   f"{df.loc[note, ['raw_label', 'author_note']].values.tolist()}")
        bad = bad | note
    log.append(f"- rows dropped for a missing or invalid label: {int(bad.sum())}")
    df = df[~bad].copy()
    steps.append(("valid label", counts(df)))

    # 3. retweets
    rt = df["text_raw"].map(is_retweet)
    log.append(f"- retweets ('RT @' at the start): {int(rt.sum())}")
    df = df[~rt].copy()
    steps.append(("no retweets", counts(df)))

    # 4. clean text
    df["text"] = df["text_raw"].map(clean_text)
    empty = df["text"].eq("")
    log.append(f"- rows empty after cleaning: {int(empty.sum())}")
    df = df[~empty].copy()
    steps.append(("non empty text", counts(df)))

    # 5. duplicates on cleaned text
    raw_dups = int(df["text_raw"].duplicated().sum())
    clean_dups = int(df["text"].duplicated().sum())
    conflict = df.groupby("text")["label"].transform("nunique") > 1
    log.append(f"- exact duplicates on raw text: {raw_dups}; on cleaned text: {clean_dups} "
               f"(the extra ones differ only by links, mentions, digits or Latin text)")
    log.append(f"- rows in duplicate groups with conflicting labels (all dropped): {int(conflict.sum())}")
    if "split" in df:
        dup_rows = df[df["text"].duplicated(keep=False)]
        cross = int(dup_rows.groupby("text")["split"].nunique().gt(1).sum())
        log.append(f"- duplicate texts that sit in more than one official split: {cross}")
    df = df[~conflict].drop_duplicates("text", keep="first").copy()
    steps.append(("deduplicated", counts(df)))

    log += ["", "| step | rows | negative | neutral | positive |", "|---|---|---|---|---|"]
    for s, c in steps:
        log.append(f"| {s} | {c['rows']} | {c['negative']} | {c['neutral']} | {c['positive']} |")
    log.append("")
    df["n_tokens"] = df["text"].str.split().str.len()
    return df, steps


def main():
    p = paths()
    p["interim_dir"].mkdir(parents=True, exist_ok=True)
    log = ["# Dataset build log", ""]
    rows = []
    loaders = {
        "nepcov": lambda: load_nepcov(p["raw"]["nepcov"]),
        "nepsee": lambda: load_nepsee(p["raw"]["nepsee"]),
        "nepelec": lambda: load_nepelec(p["raw"]["nepelec_labels"], p["raw"]["nepelec_tweets"]),
    }
    for name, load in loaders.items():
        log.append(f"## {name}")
        df, steps = build(name, load(), log)
        df.to_csv(p["interim_dir"] / f"{name}.csv", index=False, encoding="utf-8")
        for s, c in steps:
            rows.append({"dataset": name, "step": s, **c})
        final = steps[-1][1]
        log += [f"Two class size (negative + positive): {final['negative'] + final['positive']}", ""]
        print(f"{name}: {final}")
    (p["logs_dir"] / "build_datasets_log.md").write_text("\n".join(log), encoding="utf-8")
    pd.DataFrame(rows).to_csv(p["tables_dir"] / "dataset_counts.csv", index=False)
    print("log written to", p["logs_dir"] / "build_datasets_log.md")


if __name__ == "__main__":
    main()
