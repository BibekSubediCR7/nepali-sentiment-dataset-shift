"""Macro-F1 and bootstrap CIs (numpy, fast enough for 1000 resamples)."""
import numpy as np

LABELS_3 = ["negative", "neutral", "positive"]
LABELS_2 = ["negative", "positive"]


def labels_for(setting: str) -> list:
    return LABELS_2 if setting == "two_class" else LABELS_3


def encode(labels, setting: str) -> np.ndarray:
    idx = {l: i for i, l in enumerate(labels_for(setting))}
    return np.array([idx[l] for l in labels], dtype=np.int64)


def _confusion(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)


def per_class_f1(y_true, y_pred, k: int) -> np.ndarray:
    cm = _confusion(np.asarray(y_true), np.asarray(y_pred), k)
    tp = np.diag(cm).astype(float)
    pred = cm.sum(axis=0)
    true = cm.sum(axis=1)
    denom = pred + true
    return np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)


def macro_f1(y_true, y_pred, k: int) -> float:
    return float(per_class_f1(y_true, y_pred, k).mean())


def scores(y_true, y_pred, setting: str) -> dict:
    """macro_f1, accuracy and one F1 per class."""
    labs = labels_for(setting)
    f1 = per_class_f1(y_true, y_pred, len(labs))
    out = {"macro_f1": float(f1.mean()), "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))}
    out.update({f"f1_{l}": float(v) for l, v in zip(labs, f1)})
    return out


def bootstrap_ci(y_true, preds: list, k: int, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Macro-F1 averaged over seeds (one prediction array per seed), with a
    percentile CI. Returns (point, low, high, resampled values)."""
    y = np.asarray(y_true)
    P = [np.asarray(p) for p in preds]
    point = float(np.mean([macro_f1(y, p, k) for p in P]))
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        vals[b] = np.mean([macro_f1(y[i], p[i], k) for p in P])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi), vals


def bootstrap_drop_ci(in_true, in_preds, cross_true, cross_preds, k: int, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """In-dataset minus cross-dataset macro-F1. The two test sets are resampled
    independently. Returns (drop, low, high)."""
    p_in, _, _, v_in = bootstrap_ci(in_true, in_preds, k, n_boot, seed)
    p_x, _, _, v_x = bootstrap_ci(cross_true, cross_preds, k, n_boot, seed + 1)
    d = v_in - v_x
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return p_in - p_x, float(lo), float(hi)
