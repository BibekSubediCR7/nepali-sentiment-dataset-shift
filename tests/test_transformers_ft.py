"""Quick checks of the fine-tuning code with a tiny random model (CPU, a few seconds)."""
import numpy as np
import pytest

pytest.importorskip("transformers")
ft = pytest.importorskip("nepsent.transformers_ft")

TINY = "hf-internal-testing/tiny-random-BertForSequenceClassification"


@pytest.fixture
def tiny(monkeypatch):
    cfg = {"models": {"tiny": TINY}, "learning_rates": [1e-3], "epochs": 2, "batch_size": 8,
           "eval_batch_size": 16, "max_len": 32, "weight_decay": 0.0, "warmup_ratio": 0.1}
    monkeypatch.setattr(ft, "settings", lambda: cfg)
    try:
        return ft.load_tokenizer("tiny")
    except OSError:
        pytest.skip("no internet")


def test_fine_tune_runs_and_keeps_best_epoch(tiny):
    texts = ["राम्रो काम भयो", "नराम्रो खबर आयो"] * 20
    y = np.array([1, 0] * 20)
    model, f1, epoch, hist, _ = ft.fine_tune("tiny", tiny, texts, y, texts, y, 2, 1e-3, 13, device="cpu")
    assert len(hist) == 2 and epoch in (1, 2)
    assert f1 == max(hist) or abs(f1 - max(hist)) < 1e-4
    preds = ft.predict(model, ft.make_loader(tiny, texts, None, 16, 32), "cpu")
    assert preds.shape == (40,)


def test_same_seed_same_result(tiny):
    texts = ["राम्रो काम भयो", "नराम्रो खबर आयो", "ठिकै छ"] * 10
    y = np.array([1, 0, 1] * 10)
    a = ft.fine_tune("tiny", tiny, texts, y, texts, y, 2, 1e-3, 7, device="cpu")[3]
    b = ft.fine_tune("tiny", tiny, texts, y, texts, y, 2, 1e-3, 7, device="cpu")[3]
    assert a == b


def test_nepberta_tokenizer_keeps_vowel_signs():
    try:
        tok = ft.load_tokenizer("nepberta")
    except OSError:
        pytest.skip("no internet")
    assert tok.tokenize("मृत्यु संख्या") == ["मृत्यु", "संख्या"]
