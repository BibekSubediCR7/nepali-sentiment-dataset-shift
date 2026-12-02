import numpy as np

from nepsent.shift_metrics import domain_classifier, js_divergence, unseen_rate, vocab_jaccard


def test_unseen_rate():
    assert unseen_rate(["क ख", "ग"], ["क ख ग"]) == 0
    assert unseen_rate(["क"], ["क ख ख घ"]) == 0.75


def test_jaccard():
    assert vocab_jaccard(["क ख"], ["क ख"], min_count=1) == 1
    assert vocab_jaccard(["क ख"], ["ग घ"], min_count=1) == 0


def test_js_divergence_range():
    same = js_divergence(["क ख ग"] * 5, ["क ख ग"] * 5)
    diff = js_divergence(["क ख ग"] * 5, ["घ ङ च"] * 5)
    assert abs(same) < 1e-12 and 0.5 < diff <= 1


def test_domain_classifier_separates_different_text():
    rng = np.random.default_rng(0)
    a = [" ".join(rng.choice(["राम्रो", "काम", "भयो"], 6)) for _ in range(200)]
    b = [" ".join(rng.choice(["नराम्रो", "खबर", "आयो"], 6)) for _ in range(200)]
    auc, acc, pad = domain_classifier(a, b, n=200)
    assert auc > 0.95 and acc > 0.9 and pad > 1.5
    auc_same, _, _ = domain_classifier(a, a[::-1], n=200)
    assert auc_same < 0.7
