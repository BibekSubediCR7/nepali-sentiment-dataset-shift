"""TF-IDF features. Fit on the source training split only."""
from sklearn.feature_extraction.text import TfidfVectorizer

from nepsent.config import load_yaml

FEATURE_KINDS = ["word", "char"]


def feature_params(kind: str) -> dict:
    p = dict(load_yaml("search_grids")["features"][kind])
    p["ngram_range"] = tuple(p["ngram_range"])
    return p


def make_vectorizer(kind: str) -> TfidfVectorizer:
    # word: 1-2 grams, char: 2-5 grams (char_wb)
    return TfidfVectorizer(norm="l2", **feature_params(kind))
