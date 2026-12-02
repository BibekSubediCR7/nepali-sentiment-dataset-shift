"""Check the fast metrics against scikit-learn."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from nepsent.classical import MODEL_NAMES, grid
from nepsent.evaluate import bootstrap_ci, bootstrap_drop_ci, macro_f1, scores


def test_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    for k in (2, 3):
        y, p = rng.integers(0, k, 500), rng.integers(0, k, 500)
        assert abs(macro_f1(y, p, k) - f1_score(y, p, average="macro")) < 1e-12


def test_scores_two_class():
    y, p = np.array([0, 0, 1, 1, 1]), np.array([0, 1, 1, 1, 0])
    s = scores(y, p, "two_class")
    assert abs(s["accuracy"] - accuracy_score(y, p)) < 1e-12
    assert abs(s["f1_positive"] - f1_score(y, p, pos_label=1)) < 1e-12


def test_missing_class_gives_zero_f1_not_error():
    assert macro_f1(np.array([0, 0, 1]), np.array([0, 0, 0]), 3) >= 0


def test_bootstrap_ci_contains_point():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    preds = [np.where(rng.random(400) < 0.8, y, 1 - y) for _ in range(3)]
    point, lo, hi, _ = bootstrap_ci(y, preds, 2, n_boot=300)
    assert lo <= point <= hi
    d, dlo, dhi = bootstrap_drop_ci(y, preds, y, [1 - p for p in preds], 2, n_boot=300)
    assert dlo <= d <= dhi and d > 0


def test_every_model_has_same_budget():
    sizes = {m: len(grid(m)) for m in MODEL_NAMES}
    assert set(sizes.values()) == {12}, sizes
