# texception_model_only.py — Texception 复现（纯模型，统一 0.5 阈值）
# 实验 2 口径：只收 URL，原网络结构/优化器/训练 epochs；
# 统一 0.5 阈值（不做 val 阈值调优），统一随机种子 42。
import os, re, random, argparse, math, json
from collections import Counter
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============ Tokeniser & Vocab ============
REGEX_SPLIT = re.compile(r"[.?/\-_=%&@+;]")


def tokenize(url: str):
    return [t for t in re.split(REGEX_SPLIT, url.lower()) if t]


def build_char_vocab(urls):
    chars = Counter("".join(urls.tolist()))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for ch in chars:
        vocab[ch] = len(vocab)
    return vocab


def build_word_vocab(urls, min_freq=2):
    counter = Counter()
    for u in urls:
        counter.update(tokenize(u))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for w, c in counter.items():
        if c >= min_freq:
            vocab[w] = len(vocab)
    return vocab


# ============ Dataset ============
class URLDataset(Dataset):
    def __init__(self, df, char2idx, word2idx, max_chars=400, max_words=30):
        self.df = df.reset_index(drop=True)
        self.char2idx = char2idx
        self.word2idx = word2idx
        self.MC = max_chars
        self.MW = max_words

    def __len__(self):
        return len(self.df)

    def encode_chars(self, url):
        ids = [self.char2idx.get(c, 1) for c in url[:self.MC]]
        ids += [0] * (self.MC - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def encode_words(self, url):
        toks = tokenize(url)[:self.MW]
        ids = [self.word2idx.get(t, 1) for t in toks]
        ids += [0] * (self.MW - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        y = 1 if row.flag in ("p", "d") else 0
        return (self.encode_chars(row.url),
                self.encode_words(row.url),
                torch.tensor([y], dtype=torch.float))


# ============ Texception ============
class TexceptionBlock(nn.Module):
    def __init__(self, in_ch, out_ch, filt):
        super().__init__()
        self.brs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, k, padding=k // 2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(),
                nn.MaxPool1d(2)
            ) for k in filt
        ])

    def forward(self, x):
        return torch.cat([b(x) for b in self.brs], 1)


class TexceptionMini(nn.Module):
    def __init__(self, c_vocab, w_vocab, c_dim=32, w_dim=32,
                 c_filters=[2, 3, 4, 5], w_filters=[1, 3, 5],
                 max_chars=400, max_words=30):
        super().__init__()
        self.c_emb = nn.Embedding(c_vocab, c_dim, padding_idx=0)
        self.w_emb = nn.Embedding(w_vocab, w_dim, padding_idx=0)
        self.c_block = TexceptionBlock(c_dim, 32, c_filters)
        self.w_block = TexceptionBlock(w_dim, 32, w_filters)
        self.c_pool = nn.AdaptiveMaxPool1d(16)
        self.w_pool = nn.AdaptiveMaxPool1d(8)
        fc_in = 32 * len(c_filters) * 16 + 32 * len(w_filters) * 8
        self.fc = nn.Sequential(
            nn.Linear(fc_in, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, c, w):
        xc = self.c_pool(self.c_block(self.c_emb(c).permute(0, 2, 1))).flatten(1)
        xw = self.w_pool(self.w_block(self.w_emb(w).permute(0, 2, 1))).flatten(1)
        return self.fc(torch.cat([xc, xw], 1)).squeeze(1)


# ============ Train / Eval ============
def run_epoch(model, loader, criterion, optimizer, device, train=True):
    if train:
        model.train()
    else:
        model.eval()
    total, running = 0., 0.
    probs, labels = [], []
    for c, w, y in loader:
        c, w, y = c.to(device), w.to(device), y.to(device).squeeze(1)
        if train:
            optimizer.zero_grad()
        logits = model(c, w)
        loss = criterion(logits, y)
        if train:
            loss.backward()
            optimizer.step()
        running += loss.item() * y.size(0)
        total += y.size(0)
        probs.append(torch.sigmoid(logits).detach().cpu())
        labels.append(y.detach().cpu())
    probs = torch.cat(probs)
    labels = torch.cat(labels)
    loss = running / total
    auc = roc_auc_score(labels, probs) if labels.unique().numel() == 2 else 0.5
    pr_auc = average_precision_score(labels, probs)
    return loss, auc, pr_auc, labels.numpy(), probs.numpy()


def metrics_at_threshold(labels, probs, thr):
    pred = (probs >= thr).astype(int)
    acc = accuracy_score(labels, pred)
    prec = precision_score(labels, pred, zero_division=0)
    rec = recall_score(labels, pred)
    f1 = f1_score(labels, pred)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return acc, prec, rec, f1, tn, fp, fn, tp


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Texception] device={device}  seed={SEED}")

    tr_df = pd.read_csv(args.train_csv)
    te_df = pd.read_csv(args.test_csv)
    tr_df, va_df = train_test_split(tr_df, test_size=0.10,
                                    random_state=SEED, stratify=tr_df["flag"])
    print(f"[Texception] train={len(tr_df)} val={len(va_df)} test={len(te_df)}")

    char2idx = build_char_vocab(tr_df["url"])
    word2idx = build_word_vocab(tr_df["url"], min_freq=2)
    print(f"Char vocab={len(char2idx)}, Word vocab={len(word2idx)}")

    B = args.batch
    tr_ld = DataLoader(URLDataset(tr_df, char2idx, word2idx), B,
                       shuffle=True, num_workers=0)
    va_ld = DataLoader(URLDataset(va_df, char2idx, word2idx), B,
                       shuffle=False, num_workers=0)
    te_ld = DataLoader(URLDataset(te_df, char2idx, word2idx), B,
                       shuffle=False, num_workers=0)

    y_tr = (tr_df.flag.isin(["p", "d"])).astype(int)
    pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / y_tr.sum()],
                         dtype=torch.float)

    model = TexceptionMini(len(char2idx), len(word2idx)).to(device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w.to(device))
    opt = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, 'min', factor=0.5, patience=2)

    best_val, patience, limit = math.inf, 0, 5
    for ep in range(1, args.epochs + 1):
        tr_l, tr_auc, tr_pr, *_ = run_epoch(model, tr_ld, crit, opt, device, True)
        va_l, va_auc, va_pr, *_ = run_epoch(model, va_ld, crit, opt, device, False)
        sched.step(va_l)
        print(f"Ep{ep:02d} | train {tr_l:.3f} AUC {tr_auc:.3f} | "
              f"val {va_l:.3f} AUC {va_auc:.3f}")
        if va_l < best_val:
            best_val, patience = va_l, 0
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best.pt"))
        else:
            patience += 1
            if patience >= limit:
                print("Early stop.")
                break

    model.load_state_dict(torch.load(os.path.join(args.out_dir, "best.pt")))

    # 统一 0.5 阈值，不做 val 阈值调优
    te_l, te_auc, te_pr, te_labels, te_probs = run_epoch(
        model, te_ld, crit, opt, device, False)
    acc, prec, rec, f1, tn, fp, fn, tp = metrics_at_threshold(
        te_labels, te_probs, 0.5)

    print("\n===== FINAL (model-only, thr=0.5) =====")
    print(f"AUC {te_auc:.4f}  PR-AUC {te_pr:.4f}")
    print(f"Acc {acc:.4f}  Prec {prec:.4f}  Rec {rec:.4f}  F1 {f1:.4f}")
    print(f"TP {tp}  TN {tn}  FP {fp}  FN {fn}")

    os.makedirs(args.out_dir, exist_ok=True)
    metrics = {
        "model": "Texception", "threshold": 0.5, "seed": SEED,
        "n": int(len(te_labels)), "accuracy": float(acc),
        "precision": float(prec), "recall": float(rec), "f1": float(f1),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "auc": float(te_auc), "pr_auc": float(te_pr),
        "pos_weight": float(pos_w.item()),
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame({"url": te_df["url"].tolist(),
                  "true": te_labels.astype(int),
                  "prob": te_probs}).to_csv(
        os.path.join(args.out_dir, "predictions.csv"), index=False)
    print("saved:", os.path.join(args.out_dir, "metrics.json"),
          os.path.join(args.out_dir, "predictions.csv"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", default="url_train.csv")
    ap.add_argument("--test_csv", default="url_test.csv")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--out_dir", default=".")
    main(ap.parse_args())
