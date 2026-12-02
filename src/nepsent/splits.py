"""Capping, splits and equal-size samples.

Splits are made on the three class data; two class = same split minus neutral.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

LABELS = ["negative", "neutral", "positive"]
TWO_CLASS = ["negative", "positive"]


def two_class(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only positive and negative rows."""
    return df[df["label"].isin(TWO_CLASS)].copy()


def cap_stratified(df: pd.DataFrame, n_two_class: int, seed: int) -> pd.DataFrame:
    """Downsample to n_two_class positive+negative rows, same fraction for every class."""
    pos = int((df["label"] == "positive").sum())
    neg = int((df["label"] == "negative").sum())
    if pos + neg <= n_two_class:
        return df.copy()
    frac = n_two_class / (pos + neg)
    n_pos = round(pos * frac)
    sizes = {"positive": n_pos, "negative": n_two_class - n_pos,
             "neutral": round(int((df["label"] == "neutral").sum()) * frac)}
    parts = [df[df["label"] == lab].sample(n=n, random_state=seed) for lab, n in sizes.items() if n > 0]
    return pd.concat(parts).sort_index()


def assign_splits(df: pd.DataFrame, seed: int, val: float = 0.1, test: float = 0.1) -> pd.DataFrame:
    """80/10/10 stratified split in a `split` column."""
    df = df.copy()
    rest, te = train_test_split(df.index, test_size=test, stratify=df["label"], random_state=seed)
    tr, va = train_test_split(rest, test_size=val / (1 - test), stratify=df.loc[rest, "label"], random_state=seed)
    df["split"] = "train"
    df.loc[va, "split"] = "val"
    df.loc[te, "split"] = "test"
    return df


def make_splits(name: str, df: pd.DataFrame, seed: int) -> pd.DataFrame:
    # NEPSEE comes with official splits
    if name == "nepsee":
        assert set(df["split"]) <= {"train", "val", "test"}
        return df.copy()
    return assign_splits(df, seed)


def equal_size_sample(train: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Stratified sample of n training rows."""
    if len(train) <= n:
        return train.copy()
    sample, _ = train_test_split(train, train_size=n, stratify=train["label"], random_state=seed)
    return sample


# mixing: train on two datasets, test on the third
MIXES = ["nepsee+nepelec", "nepcov+nepsee", "nepcov+nepelec"]


def source_parts(source: str) -> list:
    return source.split("+")


def source_splits(data: dict, source: str, seed: int):
    """Training parts and validation rows of a source.

    A mix joins its datasets. Each validation split is cut to the size of the
    smallest one, so the larger dataset does not decide the tuning alone.
    """
    parts = source_parts(source)
    train = [data[p][data[p]["split"] == "train"] for p in parts]
    val = [data[p][data[p]["split"] == "val"] for p in parts]
    if len(parts) > 1:
        n = min(len(v) for v in val)
        val = [equal_size_sample(v, n, seed) for v in val]
    return train, pd.concat(val)


def equal_size_mix(parts: list, n: int, seed: int) -> pd.DataFrame:
    """n training rows split evenly over the parts; one part gives the same rows as equal_size_sample."""
    sizes = [n // len(parts) + (i < n % len(parts)) for i in range(len(parts))]
    return pd.concat([equal_size_sample(p, k, seed) for p, k in zip(parts, sizes)])
