"""Quick checks of TextCNN and BiLSTM on toy data and toy vectors (CPU)."""
import numpy as np
import pytest

deep = pytest.importorskip("nepsent.deep")

WORDS = ["राम्रो", "काम", "भयो", "नराम्रो", "खबर", "आयो"]


@pytest.fixture
def toy(monkeypatch):
    cfg = dict(deep.settings(), epochs=3, patience=2, batch_size=8)
    monkeypatch.setattr(deep, "settings", lambda: cfg)
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(4, 20)).astype(np.float32)
    texts = ["राम्रो काम भयो", "नराम्रो खबर आयो", "राम्रो खबर", "नयाँ शब्द"] * 10
    y = np.array([1, 0, 1, 0] * 10)
    index, emb, n_extra = deep.build_vocab(texts, WORDS[:4], vecs)
    ids = deep.encode_texts(texts, index, 64)
    return emb, ids, y, n_extra


def test_vocab_keeps_vectors_and_adds_train_words(toy):
    emb, ids, _, n_extra = toy
    assert n_extra == 4  # खबर, आयो, नयाँ, शब्द have no vector
    assert emb.shape == (2 + 4 + n_extra, 20)
    assert np.all(emb[0] == 0)


@pytest.mark.parametrize("name", ["textcnn", "bilstm"])
def test_train_and_predict(toy, name):
    emb, ids, y, _ = toy
    params = {"lr": 1e-2, "dropout": 0.3, "freeze_embeddings": False}
    model, f1, epoch, hist, _ = deep.train(name, emb, ids, y, ids, y, 2, params, 13, device="cpu")
    assert 1 <= epoch <= 3 and f1 == max(hist)
    assert deep.predict(model, ids, "cpu").shape == (40,)


def test_one_word_text_works(toy):
    emb, _, _, _ = toy
    for name in ["textcnn", "bilstm"]:
        m = deep.make_model(name, emb, 2, {"dropout": 0.0, "freeze_embeddings": True})
        assert deep.predict(m, [[1]], "cpu").shape == (1,)


def test_grid_budget():
    assert len(deep.grid()) == 12
