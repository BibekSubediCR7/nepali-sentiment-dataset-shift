"""Leakage checks: first on toy data, then on the real split files."""
import pandas as pd
import pytest

from nepsent.config import experiment, paths
from nepsent.overlap import find_overlap, remove_overlap
from nepsent.splits import assign_splits, cap_stratified, equal_size_sample, two_class

NAMES = ["nepcov", "nepsee", "nepelec"]


def _toy(n_pos=600, n_neg=300, n_neu=100):
    labels = ["positive"] * n_pos + ["negative"] * n_neg + ["neutral"] * n_neu
    return pd.DataFrame({"id": [f"t{i}" for i in range(len(labels))],
                         "text": [f"शब्द {i}" for i in range(len(labels))],
                         "label": labels})


def test_assign_splits_disjoint_and_stratified():
    df = assign_splits(_toy(), seed=1)
    assert df["split"].value_counts().to_dict() == {"train": 800, "val": 100, "test": 100}
    for sp, part in df.groupby("split"):
        share = (part["label"] == "positive").mean()
        assert abs(share - 0.6) < 0.02, sp


def test_assign_splits_is_reproducible():
    a = assign_splits(_toy(), seed=7)["split"]
    b = assign_splits(_toy(), seed=7)["split"]
    assert a.equals(b)


def test_cap_keeps_class_balance_and_exact_size():
    capped = cap_stratified(_toy(), n_two_class=450, seed=1)
    assert len(two_class(capped)) == 450
    assert (capped["label"] == "positive").sum() == 300
    assert (capped["label"] == "neutral").sum() == 50


def test_cap_does_nothing_when_small():
    df = _toy()
    assert len(cap_stratified(df, n_two_class=10_000, seed=1)) == len(df)


def test_equal_size_sample():
    s = equal_size_sample(two_class(_toy()), n=90, seed=3)
    assert len(s) == 90 and (s["label"] == "positive").sum() == 60


def test_overlap_found_and_removed():
    a = pd.DataFrame({"id": ["s1", "s2"], "text": ["क ख ग घ ङ च छ", "छोटो वाक्य"], "label": ["positive"] * 2})
    b = pd.DataFrame({"id": ["e1", "e2", "e3", "e4"],
                      "text": ["अरु क ख ग घ ङ च छ अरु", "छोटो वाक्य", "अर्को छोटो वाक्य", "केही होइन"],
                      "label": ["positive"] * 4})
    data = {"nepsee": a, "nepelec": b}
    ov = find_overlap(data)
    # e1 contains a 7 word sentence; e2 is an exact copy; e3 has a short sentence inside (not counted)
    assert set(ov["drop_id"]) == {"e1", "e2"}
    assert set(ov["drop_from"]) == {"nepelec"}
    clean = remove_overlap(data, ov)
    assert clean["nepelec"]["id"].tolist() == ["e3", "e4"]
    assert len(clean["nepsee"]) == 2


SPLITS_DIR = paths()["splits_dir"]
have_splits = all((SPLITS_DIR / f"{n}.csv").exists() for n in NAMES)
real = pytest.mark.skipif(not have_splits, reason="data/splits not built")
have_text = have_splits and "text" in pd.read_csv(SPLITS_DIR / "nepsee.csv", nrows=1).columns
real_text = pytest.mark.skipif(not have_text, reason="splits without text: rebuild from the raw files")


@pytest.fixture(scope="module")
def splits():
    return {n: pd.read_csv(SPLITS_DIR / f"{n}.csv") for n in NAMES}


@real
def test_ids_unique(splits):
    for n, df in splits.items():
        assert df["id"].is_unique, n


@real_text
def test_no_text_in_two_splits_within_dataset(splits):
    for n, df in splits.items():
        assert df["text"].is_unique, f"{n}: a cleaned text appears more than once"


@real_text
def test_no_overlap_across_datasets(splits):
    ov = find_overlap(splits)
    assert len(ov) == 0, ov.head()


@real
def test_split_values(splits):
    for n, df in splits.items():
        assert set(df["split"]) == {"train", "val", "test"}, n
        assert df["label"].isin(["negative", "neutral", "positive"]).all(), n


@real
def test_stratified_splits(splits):
    for n in ["nepcov", "nepelec"]:
        df = splits[n]
        overall = df["label"].value_counts(normalize=True)
        for sp, part in df.groupby("split"):
            share = part["label"].value_counts(normalize=True)
            assert (share - overall).abs().max() < 0.01, (n, sp)


@real
def test_sizes_match_experiment_yaml(splits):
    exp = experiment()
    assert len(two_class(splits["nepelec"])) == exp["nepelec_cap_n"]
    assert len(two_class(splits["nepcov"])) == exp["nepelec_cap_n"]
    nepsee_train = splits["nepsee"][splits["nepsee"]["split"] == "train"]
    assert len(two_class(nepsee_train)) == exp["equal_size_n"]
