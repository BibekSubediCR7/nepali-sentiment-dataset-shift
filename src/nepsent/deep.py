"""TextCNN and BiLSTM on pretrained fastText word vectors."""
import copy
import gzip
import random
import time
import urllib.request
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from nepsent.config import ROOT, load_yaml
from nepsent.evaluate import macro_f1

PAD, UNK = 0, 1


def settings() -> dict:
    return load_yaml("deep")


def grid() -> list:
    cfg = settings()
    g = cfg["grid"]
    out = [dict(zip(g, v)) for v in product(*g.values())]
    assert len(out) == cfg["budget"], len(out)
    return out


def load_vectors(path=None):
    """Top `max_vectors` words of the fastText .vec file -> (words, float32 matrix). Cached as .npz."""
    cfg = settings()
    if path is None:
        d = ROOT / cfg["vectors_dir"]
        d.mkdir(parents=True, exist_ok=True)
        path = d / Path(cfg["vectors_url"]).name
        if not path.exists():
            urllib.request.urlretrieve(cfg["vectors_url"], path)
    path = Path(path)
    cache = path.with_name(path.name.split(".vec")[0] + f".top{cfg['max_vectors']}.npz")
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return list(z["words"]), z["vectors"]
    opener = gzip.open if path.suffix == ".gz" else open
    words, vecs = [], []
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        next(f)  # header: count dim
        for line in f:
            parts = line.rstrip().split(" ")
            words.append(parts[0])
            vecs.append(np.asarray(parts[1:], dtype=np.float32))
            if len(words) >= cfg["max_vectors"]:
                break
    vectors = np.stack(vecs)
    np.savez(cache, words=np.array(words), vectors=vectors)
    return words, vectors


def build_vocab(train_texts, ft_words, ft_vectors, seed=0):
    """fastText words plus the source training words; index 0 = pad, 1 = unknown."""
    index = {w: i + 2 for i, w in enumerate(ft_words)}
    extra = [w for w in Counter(w for t in train_texts for w in t.split()) if w not in index]
    for w in extra:
        index[w] = len(index) + 2
    dim = ft_vectors.shape[1]
    rng = np.random.default_rng(seed)
    scale = float(ft_vectors.std())
    emb = np.concatenate([np.zeros((1, dim)), rng.normal(0, scale, (1, dim)), ft_vectors,
                          rng.normal(0, scale, (len(extra), dim))]).astype(np.float32)
    return index, emb, len(extra)


def encode_texts(texts, index, max_words):
    ids = [[index.get(w, UNK) for w in t.split()[:max_words]] or [UNK] for t in texts]
    return ids


class TextCNN(nn.Module):
    def __init__(self, emb, k, dropout, freeze, kernel_sizes=(3, 4, 5), filters=100):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.from_numpy(emb), freeze=freeze, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(emb.shape[1], filters, ks, padding=ks - 1) for ks in kernel_sizes)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(filters * len(kernel_sizes), k)

    def forward(self, ids, lengths):
        x = self.drop(self.emb(ids)).transpose(1, 2)
        h = [torch.relu(c(x)).max(dim=2).values for c in self.convs]
        return self.out(self.drop(torch.cat(h, dim=1)))


class BiLSTM(nn.Module):
    def __init__(self, emb, k, dropout, freeze, hidden=128):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.from_numpy(emb), freeze=freeze, padding_idx=PAD)
        self.lstm = nn.LSTM(emb.shape[1], hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, k)

    def forward(self, ids, lengths):
        x = self.drop(self.emb(ids))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=ids.shape[1])
        mask = (torch.arange(ids.shape[1], device=ids.device)[None, :] < lengths[:, None]).unsqueeze(-1)
        h = h.masked_fill(~mask, float("-inf")).max(dim=1).values  # max over time, padding ignored
        return self.out(self.drop(h))


def make_model(name, emb, k, params):
    cfg = settings()
    if name == "textcnn":
        return TextCNN(emb, k, params["dropout"], params["freeze_embeddings"], **cfg["textcnn"])
    if name == "bilstm":
        return BiLSTM(emb, k, params["dropout"], params["freeze_embeddings"], **cfg["bilstm"])
    raise ValueError(name)


def batches(ids, labels=None, batch_size=64, shuffle=False, rng=None):
    order = np.arange(len(ids))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        sel = order[i:i + batch_size]
        lens = torch.tensor([len(ids[j]) for j in sel])
        x = torch.full((len(sel), int(lens.max())), PAD, dtype=torch.long)
        for r, j in enumerate(sel):
            x[r, :len(ids[j])] = torch.tensor(ids[j])
        yield x, lens, (torch.as_tensor(labels[sel]) if labels is not None else None)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, ids, device, batch_size=512):
    model.eval()
    out = []
    for x, lens, _ in batches(ids, batch_size=batch_size):
        out.append(model(x.to(device), lens.to(device)).argmax(-1).cpu().numpy())
    return np.concatenate(out)


def train(name, emb, train_ids, y_train, val_ids, y_val, k, params, seed, device="cuda"):
    """Train with early stopping on validation macro-F1.

    Returns (model with the best weights, best val macro-F1, best epoch, val F1 per epoch, seconds).
    """
    cfg = settings()
    set_seed(seed)
    model = make_model(name, emb, k, params).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=params["lr"])
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    y_train = np.asarray(y_train)
    t0, history, best, since = time.time(), [], (-1.0, 0, None), 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for x, lens, y in batches(train_ids, y_train, cfg["batch_size"], shuffle=True, rng=rng):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x.to(device), lens.to(device)), y.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        f1 = macro_f1(y_val, predict(model, val_ids, device), k)
        history.append(round(f1, 4))
        if f1 > best[0]:
            best, since = (f1, epoch, copy.deepcopy(model.state_dict())), 0
        else:
            since += 1
            if since >= cfg["patience"]:
                break
    model.load_state_dict(best[2])
    return model, best[0], best[1], history, time.time() - t0
