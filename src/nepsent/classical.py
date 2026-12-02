"""Classical models and their grids."""
from itertools import product

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from nepsent.config import load_yaml

MODEL_NAMES = ["lr", "svm", "mnb", "cnb", "dt", "rf", "knn", "xgb"]
STOCHASTIC = {"dt", "rf", "xgb"}  # the rest give the same model for any seed


def grid(name: str) -> list:
    cfg = load_yaml("search_grids")
    g = cfg["models"][name]
    keys = list(g)
    settings = [dict(zip(keys, vals)) for vals in product(*(g[k] for k in keys))]
    assert len(settings) <= cfg["budget"], f"{name}: {len(settings)} settings > budget"
    return settings


def make_model(name: str, params: dict, seed: int, n_jobs: int = -1, device: str = "cpu", hist_cache=None):
    p = dict(params)
    if name == "lr":
        return LogisticRegression(max_iter=3000, random_state=seed, **p)
    if name == "svm":
        return LinearSVC(max_iter=5000, random_state=seed, **p)
    if name == "mnb":
        return MultinomialNB(**p)
    if name == "cnb":
        return ComplementNB(**p)
    if name == "dt":
        return DecisionTreeClassifier(random_state=seed, **p)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=n_jobs, **p)
    if name == "knn":
        return KNeighborsClassifier(metric="cosine", algorithm="brute", n_jobs=n_jobs, **p)
    if name == "xgb":
        if hist_cache:
            # memory only: fewer node histograms kept, the trees are the same
            p["max_cached_hist_node"] = hist_cache
        return XGBClassifier(n_estimators=300, tree_method="hist", device=device, random_state=seed,
                             n_jobs=n_jobs, **p)
    raise ValueError(name)
