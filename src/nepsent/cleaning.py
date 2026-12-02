"""Text cleaning and label mapping (same for all datasets)."""
import re
import unicodedata

import pandas as pd

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\S+")
HASHTAG_RE = re.compile(r"#\S+")
ZERO_WIDTH_RE = re.compile(r"[​‌‍﻿]")    # ZWSP, ZWNJ, ZWJ, BOM
DEVANAGARI_DIGITS_PUNCT_RE = re.compile(r"[।॥०-९]")  # danda, double danda, digits 0 to 9
NON_DEVANAGARI_RE = re.compile(r"[^ऀ-ॿ\s]")          # Latin letters, ASCII digits, emoji, punctuation
SPACES_RE = re.compile(r"\s+")


def clean_text(text) -> str:
    """Keep Devanagari letters only: drop URLs, mentions, hashtags, Latin text,
    digits and punctuation. Matras and virama are kept."""
    if not isinstance(text, str):
        return ""
    t = unicodedata.normalize("NFC", text)
    t = URL_RE.sub(" ", t)
    t = MENTION_RE.sub(" ", t)
    t = HASHTAG_RE.sub(" ", t)
    t = ZERO_WIDTH_RE.sub("", t)  # delete, not space, so words with ZWJ/ZWNJ stay whole
    t = DEVANAGARI_DIGITS_PUNCT_RE.sub(" ", t)
    t = NON_DEVANAGARI_RE.sub(" ", t)
    return SPACES_RE.sub(" ", t).strip()


def is_retweet(raw_text) -> bool:
    """True for old style retweets that start with 'RT @'."""
    return isinstance(raw_text, str) and raw_text.lstrip().startswith("RT @")


LABEL_MAPS = {
    "nepcov": {"-1": "negative", "0": "neutral", "1": "positive"},
    "nepelec": {2: "negative", 0: "neutral", 1: "positive"},   # 3 = not about politics, dropped
    "nepsee": {"negative": "negative", "neutral": "neutral", "positive": "positive"},
}


def map_labels(dataset: str, labels: pd.Series) -> pd.Series:
    """Raw labels to negative/neutral/positive; anything else becomes NaN."""
    return labels.map(LABEL_MAPS[dataset])
