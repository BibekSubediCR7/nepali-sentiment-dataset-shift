"""Measures of how different two datasets are."""
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline


def word_counts(texts) -> Counter:
    c = Counter()
    for t in texts:
        c.update(t.split())
    return c


def unseen_rate(source_texts, target_texts) -> float:
    """Share of target tokens (running words) that never occur in the source texts."""
    vocab = set(word_counts(source_texts))
    tgt = word_counts(target_texts)
    total = sum(tgt.values())
    return sum(n for w, n in tgt.items() if w not in vocab) / total


def vocab_jaccard(a_texts, b_texts, min_count: int = 2) -> float:
    """Overlap of the two vocabularies (words seen at least min_count times)."""
    a = {w for w, n in word_counts(a_texts).items() if n >= min_count}
    b = {w for w, n in word_counts(b_texts).items() if n >= min_count}
    return len(a & b) / len(a | b)


def js_divergence(a_texts, b_texts, alpha: float = 0.5) -> float:
    """Jensen-Shannon divergence (base 2, 0 to 1) between the word distributions."""
    ca, cb = word_counts(a_texts), word_counts(b_texts)
    vocab = sorted(set(ca) | set(cb))
    p = np.array([ca[w] for w in vocab], float) + alpha
    q = np.array([cb[w] for w in vocab], float) + alpha
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def domain_classifier(a_texts, b_texts, n: int = 1500, seed: int = 0, analyzer: str = "char_wb"):
    """How well a classifier tells the two datasets apart.

    Samples n texts from each, 5-fold cross validation with TF-IDF + logistic regression.
    Returns (AUC, accuracy, proxy A-distance = 2 * (1 - 2 * error)).
    """
    rng = np.random.default_rng(seed)
    a = list(rng.choice(list(a_texts), size=min(n, len(a_texts)), replace=False))
    b = list(rng.choice(list(b_texts), size=min(n, len(b_texts)), replace=False))
    m = min(len(a), len(b))
    x, y = a[:m] + b[:m], np.array([0] * m + [1] * m)
    if analyzer == "word":
        vec = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    else:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True)
    clf = make_pipeline(vec, LogisticRegression(C=1.0, max_iter=2000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    prob = cross_val_predict(clf, x, y, cv=cv, method="predict_proba")[:, 1]
    acc = float(np.mean((prob > 0.5) == y))
    return float(roc_auc_score(y, prob)), acc, 2 * (1 - 2 * (1 - acc))
