# -*- coding: utf-8 -*-
"""LLM-A 分类：用 gpt-5 对样本做 malicious/benign 判定，输出逐样本预测 + 指标。
用法:
  python llm_a_classify.py --exp data/phreshphish/pilot --fewshot fewshot_prompt.txt   # few-shot
  python llm_a_classify.py --exp data/phreshphish/pilot                               # zero-shot
"""

# TODO: Supply LLM-A non-example instructions for the chosen model and dataset.
# English reference samples are provided separately in prompt_examples/.
LLM_A_INSTRUCTIONS = ""
LLM_A_USER_INSTRUCTIONS = ""

import os
import re
import csv
import argparse
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

API_URL = r"https://api.holdai.top/v1/chat/completions"
API_KEY = __import__("os").environ.get("API_KEY", "")
MODEL_NAME = "gpt-5-chat-latest"

BASIC_PROMPT = LLM_A_INSTRUCTIONS


def load_samples(exp_dir):
    idx = pd.read_csv(os.path.join(exp_dir, 'index.csv'), dtype={'id': str})
    text_dir = os.path.join(exp_dir, 'text')
    samples = []
    for _, r in idx.iterrows():
        p = os.path.join(text_dir, r['id'] + '.txt')
        snip = ''
        if os.path.exists(p):
            with open(p, 'r', encoding='utf-8', errors='ignore') as f:
                snip = f.read()
        samples.append({'id': r['id'], 'url': r['url'], 'label': r['label'], 'snippet': snip})
    return samples


def parse_label(text):
    m = re.search(r"\b(malicious|benign)\b", text.lower())
    return m.group(1) if m else 'benign'


def call_model(session, sample, system_prompt):
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    user = (f"""以下是待分析的网页样本：\nURL: {sample['url']}\nHTML内容:\n{sample['snippet']}\n""" + LLM_A_USER_INSTRUCTIONS)
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user}
        ],
        "temperature": 0.0,
        "max_tokens": 16
    }
    try:
        r = session.post(API_URL, headers=headers, json=payload, timeout=300)
        r.raise_for_status()
        return parse_label(r.json()["choices"][0]["message"]["content"])
    except Exception as e:
        print("调用出错 %s: %s" % (sample['id'], e), flush=True)
        return 'benign'


def compute_metrics(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 'malicious' and p == 'malicious')
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 'benign' and p == 'benign')
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 'benign' and p == 'malicious')
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 'malicious' and p == 'benign')
    total = len(y_true)
    acc = (tp + tn) / total if total else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    prec = tp / (tp + fp) if (tp + fp) else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    return {'accuracy': acc, 'recall': rec, 'precision': prec, 'f1': f1, 'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', type=str, required=True)
    ap.add_argument('--fewshot', type=str, default='', help='few-shot prompt 文件路径，留空即 zero-shot')
    ap.add_argument('--workers', type=int, default=10)
    args = ap.parse_args()

    samples = load_samples(args.exp)
    fewshot = ''
    if args.fewshot:
        with open(args.fewshot, encoding='utf-8', errors='ignore') as f:
            fewshot = f.read()
    system_prompt = BASIC_PROMPT + "\n\n" + fewshot

    session = requests.Session()
    y_true, y_pred, rows = [], [], []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(call_model, session, s, system_prompt): s for s in samples}
        for fut in as_completed(futs):
            s = futs[fut]
            true = 'malicious' if s['label'] == 'phish' else 'benign'
            pred = fut.result()
            y_true.append(true)
            y_pred.append(pred)
            rows.append({'id': s['id'], 'url': s['url'], 'true': true, 'pred': pred})

    m = compute_metrics(y_true, y_pred)
    print('样本数=%d | Acc=%.4f | Recall=%.4f | Precision=%.4f | F1=%.4f' % (len(samples), m['accuracy'], m['recall'], m['precision'], m['f1']))
    print('TP=%d TN=%d FP=%d FN=%d' % (m['tp'], m['tn'], m['fp'], m['fn']))

    out = os.path.join(args.exp, 'predictions.csv')
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'url', 'true', 'pred'])
        for r in rows:
            w.writerow([r['id'], r['url'], r['true'], r['pred']])
    print('预测已保存 -> %s' % out)


if __name__ == '__main__':
    main()
