"""Transformer fine-tuning for sentence classification."""
import copy
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, BertConfig,
                          BertForSequenceClassification, BertTokenizerFast,
                          get_linear_schedule_with_warmup)

from nepsent.config import load_yaml
from nepsent.evaluate import macro_f1


def settings() -> dict:
    return load_yaml("transformers")


def hub_id(name: str) -> str:
    return settings()["models"][name]


def load_tokenizer(name: str):
    if name == "nepberta":
        from huggingface_hub import hf_hub_download
        vocab = hf_hub_download(hub_id(name), "vocab.txt")
        # the default lower casing strips Devanagari vowel signs (मृत्यु -> मत)
        return BertTokenizerFast(vocab, do_lower_case=False, strip_accents=False)
    return AutoTokenizer.from_pretrained(hub_id(name))


def nepberta_state_dict() -> dict:
    """PyTorch BERT weights from the official NepBERTa tf_model.h5 (no TensorFlow needed)."""
    import h5py
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(hub_id("nepberta"), "tf_model.h5")
    prefix = "bert/tf_bert_for_masked_lm_1/bert/"
    out = {}
    with h5py.File(path, "r") as f:
        def visit(n, obj):
            if not isinstance(obj, h5py.Dataset) or not n.startswith(prefix):
                return
            k = n[len(prefix):].replace(":0", "").replace("layer_._", "layer.").replace("/", ".")
            w = torch.from_numpy(obj[()])
            if k.endswith(".kernel"):
                k, w = k[:-7] + ".weight", w.T.contiguous()  # TF stores (in, out)
            k = k.replace(".gamma", ".weight").replace(".beta", ".bias").replace("embeddings.embeddings", "embeddings.weight")
            out["bert." + k] = w
        f.visititems(visit)
    return out


def load_model(name: str, num_labels: int):
    if name == "nepberta":
        from huggingface_hub import hf_hub_download
        config = BertConfig.from_json_file(hf_hub_download(hub_id(name), "config.json"))
        config.num_labels = num_labels
        model = BertForSequenceClassification(config)
        missing, unexpected = model.load_state_dict(nepberta_state_dict(), strict=False)
        # only the new classifier and the pooler (not in the checkpoint) start untrained
        assert not unexpected and all(k.startswith(("classifier", "bert.pooler")) for k in missing), missing
        return model
    return AutoModelForSequenceClassification.from_pretrained(hub_id(name), num_labels=num_labels,
                                                              ignore_mismatched_sizes=True)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(tok, texts, labels=None, batch_size=32, max_len=128, shuffle=False, seed=0):
    enc = tok(list(texts), truncation=True, max_length=max_len)
    items = [{"input_ids": ids, "attention_mask": m} for ids, m in zip(enc["input_ids"], enc["attention_mask"])]
    if labels is not None:
        for it, y in zip(items, labels):
            it["labels"] = int(y)

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            ids[i, :len(b["input_ids"])] = torch.tensor(b["input_ids"])
            mask[i, :len(b["attention_mask"])] = 1
        out = {"input_ids": ids, "attention_mask": mask}
        if "labels" in batch[0]:
            out["labels"] = torch.tensor([b["labels"] for b in batch])
        return out

    g = torch.Generator().manual_seed(seed)
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=g)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds = []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items() if k != "labels"}
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(**b).logits
        preds.append(logits.argmax(-1).cpu().numpy())
    return np.concatenate(preds)


def fine_tune(name, tok, train_texts, y_train, val_texts, y_val, k, lr, seed, device="cuda", max_steps=None):
    """Train for up to `epochs` epochs with early stopping; keep the epoch with the best validation macro-F1.

    Returns (model with the best weights, best val macro-F1, best epoch, val F1 per epoch, seconds).
    """
    cfg = settings()
    set_seed(seed)
    model = load_model(name, k).to(device)
    train = make_loader(tok, train_texts, y_train, cfg["batch_size"], cfg["max_len"], shuffle=True, seed=seed)
    val = make_loader(tok, val_texts, None, cfg["eval_batch_size"], cfg["max_len"])
    total = cfg["epochs"] * len(train) if max_steps is None else max_steps
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * total), total)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    t0, step, history, since = time.time(), 0, [], 0
    best = (-1.0, 0, None)
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for b in train:
            b = {kk: v.to(device) for kk, v in b.items()}
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                loss = model(**b).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if max_steps is not None and step >= max_steps:
                break
        f1 = macro_f1(y_val, predict(model, val, device), k)
        history.append(round(f1, 4))
        if f1 > best[0]:
            best, since = (f1, epoch, {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}), 0
        else:
            since += 1
        stop = since >= cfg.get("patience", cfg["epochs"]) and epoch >= cfg.get("min_epochs", 1)
        if stop or (max_steps is not None and step >= max_steps):
            break
    model.load_state_dict(best[2])
    return model, best[0], best[1], history, time.time() - t0
