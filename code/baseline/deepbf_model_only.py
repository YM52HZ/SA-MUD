#!/usr/bin/env python3
# deepbf_model_only.py — deepBF 复现（纯模型，禁用布隆过滤器）
# 实验 2 口径：All filters, caches, post-processing disabled；
# 仅 evoCNN 输出，统一 0.5 阈值（argmax），统一随机种子 42。
import argparse, random, json, os
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

SEED = 42

# ============ URL 编码 ============
ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789-._:/?=&%#"
stoi = {ch: i + 1 for i, ch in enumerate(ALPHABET)}
UNK = len(stoi) + 1
MAXLEN = 79  # 按论文：原始 79 维，再 pad 到 81→9×9


def url_vec(url: str):
    idx = [stoi.get(ch, UNK) for ch in url.lower()]
    idx = (idx + [0] * MAXLEN)[:MAXLEN]
    return np.array(idx, dtype=np.float32) / (UNK + 1)


def to_img(vec: np.ndarray):
    if vec.size < 81:
        vec = np.concatenate([vec, np.zeros(81 - vec.size, dtype=vec.dtype)])
    return vec.reshape(9, 9)[None]


class URLDataset(Dataset):
    def __init__(self, urls, labels):
        self.urls, self.labels = urls, labels

    def __len__(self):
        return len(self.urls)

    def __getitem__(self, idx):
        x = torch.tensor(to_img(url_vec(self.urls[idx])), dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


# ============ CNN（带安全池化）============
class CNN(nn.Module):
    def __init__(self, cfg, fc_dim: int = 128):
        super().__init__()
        layers, in_c, size = [], 1, 9
        for out_c, k in cfg:
            pad = k // 2
            layers.extend([nn.Conv2d(in_c, out_c, k, padding=pad), nn.ReLU()])
            if size >= 2:
                layers.append(nn.MaxPool2d(2))
                size //= 2
            in_c = out_c
        self.conv = nn.Sequential(*layers)
        with torch.no_grad():
            flat_dim = self.conv(torch.zeros(1, 1, 9, 9)).view(1, -1).shape[1]
        self.fc = nn.Sequential(nn.Linear(flat_dim, fc_dim),
                                nn.ReLU(),
                                nn.Linear(fc_dim, 2))

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ============ GA 辅助函数 ============
def rand_arch(max_layers: int = 5):
    depth = random.randint(1, max_layers)
    return [(random.choice([32, 64, 128]), random.choice([3, 5]))
            for _ in range(depth)]


def fitness(arch, train_loader, val_loader, device, epochs: int = 2):
    model = CNN(arch).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            p = model(xb.to(device)).argmax(1).cpu()
            preds.extend(p.numpy())
            gts.extend(yb.numpy())
    return accuracy_score(gts, preds)


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    print(f"[deepBF] device={device}  seed={SEED}")

    tr = pd.read_csv(args.train)
    te = pd.read_csv(args.test)
    f2l = {'n': 0, 'p': 1, 'd': 1}
    tr['label'] = tr['flag'].str.lower().map(f2l).fillna(0).astype(int)
    te['label'] = te['flag'].str.lower().map(f2l).fillna(0).astype(int)
    urls_tr, y_tr = tr['url'].tolist(), tr['label'].tolist()
    urls_te, y_te = te['url'].tolist(), te['label'].tolist()
    print(f"[deepBF] train={len(urls_tr)} test={len(urls_te)} "
          f"pos_tr={sum(y_tr)} pos_te={sum(y_te)}")

    u_train, u_val, y_train, y_val = train_test_split(
        urls_tr, y_tr, test_size=0.25, random_state=SEED, stratify=y_tr)

    train_loader = DataLoader(URLDataset(u_train, y_train),
                              batch_size=100, shuffle=True)
    val_loader = DataLoader(URLDataset(u_val, y_val), batch_size=100)

    # GA 搜索架构
    population = [rand_arch() for _ in range(50)]
    best_arch = None
    for gen in range(50):
        scored = [(fitness(arch, train_loader, val_loader, device), arch)
                  for arch in population]
        scored.sort(key=lambda x: x[0], reverse=True)
        best_acc, best_arch = scored[0]
        print(f'GA Gen {gen + 1:02d}  best_val_acc={best_acc:.4f}')
        parents = [arch for _, arch in scored[:25]]
        next_pop = parents[:]
        while len(next_pop) < 50:
            a, b = random.sample(parents, 2)
            cut = random.randint(0, min(len(a), len(b)))
            child = a[:cut] + b[cut:]
            if random.random() < 0.3 and child:
                idx = random.randrange(len(child))
                child[idx] = (random.choice([32, 64, 128]),
                              random.choice([3, 5]))
            next_pop.append(child)
        population = next_pop

    print('Chosen architecture:', best_arch)

    # 全量训练（训练集 = 完整 train 划分）
    full_train_loader = DataLoader(URLDataset(urls_tr, y_tr),
                                   batch_size=100, shuffle=True)
    model = CNN(best_arch).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    for ep in range(1, 11):
        model.train()
        for xb, yb in full_train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        print(f'Epoch {ep:02d} finished.')

    # 纯模型测试（0.5 阈值 = argmax），逐样本落盘
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for url, gt in zip(urls_te, y_te):
            x = torch.tensor(to_img(url_vec(url)),
                             dtype=torch.float32)[None].to(device)
            pred = int(model(x).argmax(1).cpu())
            preds.append(pred)
            gts.append(gt)

    acc = accuracy_score(gts, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        gts, preds, average='binary', pos_label=1, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(gts, preds, labels=[0, 1]).ravel()

    print('\n===== FINAL (model-only) =====')
    print(f'Acc {acc:.4f}  Prec {prec:.4f}  Rec {rec:.4f}  F1 {f1:.4f}')
    print(f'TP {tp}  TN {tn}  FP {fp}  FN {fn}')

    os.makedirs(args.out_dir, exist_ok=True)
    metrics = {
        "model": "deepBF", "threshold": 0.5, "seed": SEED,
        "n": int(len(gts)), "accuracy": float(acc), "precision": float(prec),
        "recall": float(rec), "f1": float(f1),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "architecture": best_arch,
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame({"url": urls_te, "true": gts, "pred": preds}) \
        .to_csv(os.path.join(args.out_dir, "predictions.csv"), index=False)
    print("saved:", os.path.join(args.out_dir, "metrics.json"),
          os.path.join(args.out_dir, "predictions.csv"))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='url_train.csv')
    ap.add_argument('--test', default='url_test.csv')
    ap.add_argument('--out_dir', default='.')
    main(ap.parse_args())
