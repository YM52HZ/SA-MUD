# -*- coding: utf-8 -*-
"""few-shot 构造：SBERT + k-means 从样本中选代表，生成 few-shot prompt。
用法: python build_fewshot.py --exp data/phreshphish/pilot --k 4 --out fewshot_prompt.txt
mode 固定 balanced（每类 k//2 个），与论文一致。
"""
import os
import argparse
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
from sentence_transformers import SentenceTransformer

SBERT_PATH = r"D:\models\paraphrase-multilingual-MiniLM-L12-v2"


def load_dataset(exp_dir):
    idx = pd.read_csv(os.path.join(exp_dir, 'index.csv'), dtype={'id': str})
    text_dir = os.path.join(exp_dir, 'text')
    records = []
    for _, r in idx.iterrows():
        p = os.path.join(text_dir, r['id'] + '.txt')
        snippet = ''
        if os.path.exists(p):
            with open(p, 'r', encoding='utf-8', errors='ignore') as f:
                snippet = f.read()
        records.append({'id': r['id'], 'url': r['url'], 'label': r['label'], 'snippet': snippet})
    return pd.DataFrame(records)


def _row_to_text(row):
    url = str(row.get('url', '')).strip()
    snip = str(row.get('snippet', '')).strip()
    return f"URL: {url} || Snippet: {snip[:1000]}"


def _select_by_kmeans(df_class, n_target, model, random_state=42):
    if df_class.shape[0] == 0:
        return df_class.iloc[[]]
    texts = df_class.apply(_row_to_text, axis=1).tolist()
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    n_clusters = min(n_target, len(texts))
    if n_clusters == 1:
        return df_class.iloc[[0]]
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    km.fit(emb)
    closest_idx, _ = pairwise_distances_argmin_min(km.cluster_centers_, emb)
    unique_idx, seen = [], set()
    for i in closest_idx:
        if int(i) not in seen:
            unique_idx.append(int(i))
            seen.add(int(i))
    return df_class.iloc[unique_idx]


def build_fewshot_prompt(dataset, k, model, random_state=42):
    mal = dataset[dataset['label'] == 'phish'].reset_index(drop=True)
    ben = dataset[dataset['label'] == 'benign'].reset_index(drop=True)
    reps_mal = _select_by_kmeans(mal, k // 2, model, random_state)
    reps_ben = _select_by_kmeans(ben, k // 2, model, random_state)
    exemplars = pd.concat([reps_mal, reps_ben], ignore_index=True)
    exemplars = exemplars.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    prompt = "Several sample questions and answers will be provided to you below:\n\n"
    for _, row in exemplars.iterrows():
        snip = row['snippet'][:2000].replace('\n', ' ')
        q = (f"Q: The URL is {row['url']}. The website content keywords are: {snip}.\n"
             "Is this a malicious website or a benign website? Answer options: malicious benign\n")
        a = "A: " + ("malicious" if row['label'] == 'phish' else "benign") + "\n\n"
        prompt += q + a
    return prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', type=str, required=True)
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--out', type=str, default='fewshot_prompt.txt')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    dataset = load_dataset(args.exp)
    print('加载 %d 条样本 (phish %d / benign %d)' % (len(dataset), (dataset['label']=='phish').sum(), (dataset['label']=='benign').sum()))
    model = SentenceTransformer(SBERT_PATH)
    prompt = build_fewshot_prompt(dataset, args.k, model, args.seed)
    out_path = os.path.join(args.exp, args.out)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(prompt)
    print('few-shot prompt 已保存 -> %s (k=%d, 每类 %d 个)' % (out_path, args.k, args.k // 2))


if __name__ == '__main__':
    main()
