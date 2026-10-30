# -*- coding: utf-8 -*-
"""最优 k 搜索：对指定 k 列表，在 val 集上跑 LLM-A 分类，评估指标。
- few-shot 示例从 train 选（每类 k//2，SBERT+k-means），与论文一致
- gpt-5 失败/超时重试 3 次，超 3 次放弃；放弃的样本不进统计（分子分母都剔除）
用法: python k_search.py --exp data/phreshphish/balanced --k_list 4,6,8,10 --split val --workers 20
"""

# TODO: Supply LLM-A non-example instructions for the chosen model and dataset.
# English reference samples are provided separately in prompt_examples/.
LLM_A_INSTRUCTIONS = ""
LLM_A_USER_INSTRUCTIONS = ""

import os
import re
import csv
import time
import threading
import argparse
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
from sentence_transformers import SentenceTransformer

API_URL = os.environ.get('SAMUD_API_URL', 'https://api.holdai.top/v1/chat/completions')
API_KEY = __import__("os").environ.get("API_KEY", "")
MODEL_NAME = os.environ.get('SAMUD_MODEL_NAME', 'gpt-5-chat-latest')
API_KEY = os.environ.get('SAMUD_API_KEY', API_KEY)
MAX_COMPLETION_TOKENS = int(os.environ.get('SAMUD_MAX_COMPLETION_TOKENS', '0'))
REASONING_EFFORT = os.environ.get('SAMUD_REASONING_EFFORT', '')
REQUEST_LOG_TAG = os.environ.get('SAMUD_REQUEST_LOG_TAG', '')
SBERT_PATH = r"D:\models\paraphrase-multilingual-MiniLM-L12-v2"
MAX_RETRIES = 3  # 失败重试 3 次，超 3 次放弃

BASIC_PROMPT = LLM_A_INSTRUCTIONS


def load_dataset(exp_dir, split):
    idx = pd.read_csv(os.path.join(exp_dir, 'index.csv'), dtype={'id': str})
    idx = idx[idx['split'] == split].reset_index(drop=True)
    text_dir = os.path.join(exp_dir, 'text')
    records = []
    for _, r in idx.iterrows():
        p = os.path.join(text_dir, r['id'] + '.txt')
        snip = ''
        if os.path.exists(p):
            with open(p, 'r', encoding='utf-8', errors='ignore') as f:
                snip = f.read()
        records.append({'id': r['id'], 'url': r['url'], 'label': r['label'], 'snippet': snip})
    return pd.DataFrame(records)


def _row_to_text(row):
    return f"URL: {row.get('url','')} || Snippet: {str(row.get('snippet',''))[:1000]}"


def _select_by_kmeans(df_class, n_target, model, random_state=42):
    if df_class.shape[0] == 0:
        return df_class.iloc[[]]
    texts = df_class.apply(_row_to_text, axis=1).tolist()
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    n_clusters = min(n_target, len(texts))
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    km.fit(emb)
    closest_idx, _ = pairwise_distances_argmin_min(km.cluster_centers_, emb)
    unique_idx, seen = [], set()
    for i in closest_idx:
        if int(i) not in seen:
            unique_idx.append(int(i))
            seen.add(int(i))
    return df_class.iloc[unique_idx]


def build_fewshot(train_df, k, model, random_state=42):
    if k <= 0:
        return ""
    mal = train_df[train_df['label'] == 'phish'].reset_index(drop=True)
    ben = train_df[train_df['label'] == 'benign'].reset_index(drop=True)
    reps_mal = _select_by_kmeans(mal, k // 2, model, random_state)
    reps_ben = _select_by_kmeans(ben, k // 2, model, random_state)
    exemplars = pd.concat([reps_mal, reps_ben], ignore_index=True)
    exemplars = exemplars.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    prompt = "Several sample questions and answers will be provided to you below:\n\n"
    for _, row in exemplars.iterrows():
        snip = str(row['snippet'])[:2000].replace('\n', ' ')
        q = (f"Q: The URL is {row['url']}. The website content keywords are: {snip}.\n"
             "Is this a malicious website or a benign website? Answer options: malicious benign\n")
        a = "A: " + ("malicious" if row['label'] == 'phish' else "benign") + "\n\n"
        prompt += q + a
    return prompt


def parse_label(text):
    m = re.search(r"\b(malicious|benign)\b", text.lower())
    return m.group(1) if m else None


def call_with_retry(session, sample, system_prompt, on_attempt=None):
    """调用 gpt-5，失败重试 MAX_RETRIES 次，超 3 次返回 None（放弃）。"""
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
    if MAX_COMPLETION_TOKENS:
        payload.pop('max_tokens')
        payload.pop('temperature')
        payload['max_completion_tokens'] = MAX_COMPLETION_TOKENS
        if REASONING_EFFORT:
            payload['reasoning_effort'] = REASONING_EFFORT
    for attempt in range(MAX_RETRIES + 1):  # 初次 + 3 次重试 = 最多 4 次尝试
        started = time.monotonic()
        details = {'id': sample['id'], 'attempt': attempt + 1, 'http_status': '',
                   'model': '', 'prompt_tokens': '', 'completion_tokens': '',
                   'finish_reason': '', 'refusal': False, 'outcome': '',
                   'exception_type': '', 'endpoint': API_URL, 'requested_model': MODEL_NAME,
                   'reasoning_tokens': '', 'error_code': ''}
        pred = None
        try:
            r = session.post(API_URL, headers=headers, json=payload, timeout=300)
            details['http_status'] = r.status_code
            if not r.ok:
                try:
                    error = r.json().get('error') or {}
                    if isinstance(error, dict):
                        details['error_code'] = error.get('code', '')
                except (ValueError, AttributeError):
                    pass
            r.raise_for_status()
            data = r.json()
            choice = data['choices'][0]
            message = choice['message']
            content = message.get('content') or ''
            usage = data.get('usage') or {}
            details.update(model=data.get('model', ''),
                           prompt_tokens=usage.get('prompt_tokens', ''),
                           completion_tokens=usage.get('completion_tokens', ''),
                           reasoning_tokens=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens', ''),
                           finish_reason=choice.get('finish_reason', ''),
                           refusal=bool(message.get('refusal')))
            pred = parse_label(content)
            details['outcome'] = ('success' if pred else 'refusal' if details['refusal']
                                  else 'empty_content' if not content else 'unparsed_content')
            # 返回空/解析不出 → 视为失败，重试
        except Exception as exc:
            details['exception_type'] = type(exc).__name__
            details['outcome'] = 'http_error' if details['http_status'] else 'request_error'
        details['elapsed_seconds'] = round(time.monotonic() - started, 3)
        if on_attempt:
            on_attempt(details)
        if pred:
            return pred
        if attempt < MAX_RETRIES:
            time.sleep(2 * (attempt + 1))
    return None  # 失败超过 3 次，放弃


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


def run_k(exp_dir, k, sbert, split='val', workers=20, seed=42, direct=False):
    train = load_dataset(exp_dir, 'train')
    val = load_dataset(exp_dir, split)
    fewshot = build_fewshot(train, k, sbert, seed)
    system_prompt = BASIC_PROMPT + "\n\n" + fewshot

    preds_file = os.path.join(exp_dir, f'preds_{split}_k{k}.csv')
    if not os.path.exists(preds_file):
        with open(preds_file, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(['id', 'url', 'true', 'pred'])

    # 断点续跑：读入已完成的样本
    done = {}
    if os.path.exists(preds_file):
        df = pd.read_csv(preds_file, dtype={'id': str})
        done = dict(zip(df['id'], df['pred']))

    val_records = val.to_dict('records')
    todo = [s for s in val_records if s['id'] not in done]
    total = len(val_records)
    completed = len(done)
    print(f"[k={k}] 总 {total} 条，已完成 {completed} 条，待跑 {len(todo)} 条", flush=True)

    lock = threading.Lock()

    suffix = f'_{REQUEST_LOG_TAG}' if REQUEST_LOG_TAG else ''
    attempts_file = os.path.join(exp_dir, f'requests_{split}_k{k}{suffix}.csv')
    attempt_fields = ['id', 'attempt', 'elapsed_seconds', 'http_status', 'model',
                      'prompt_tokens', 'completion_tokens', 'finish_reason', 'refusal',
                      'outcome', 'exception_type', 'endpoint', 'requested_model',
                      'reasoning_tokens', 'error_code']
    if os.path.exists(attempts_file):
        with open(attempts_file, newline='', encoding='utf-8-sig') as f:
            attempt_fields = next(csv.reader(f))
    if not os.path.exists(attempts_file):
        with open(attempts_file, 'w', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=attempt_fields).writeheader()

    def record_attempt(details):
        with lock:
            with open(attempts_file, 'a', newline='', encoding='utf-8') as f:
                csv.DictWriter(f, fieldnames=attempt_fields, extrasaction='ignore').writerow(details)
            if details['outcome'] != 'success' or details['elapsed_seconds'] >= 60:
                print(f"[k={k}] 请求 {details['id']} 第{details['attempt']}次 "
                      f"{details['elapsed_seconds']:.1f}s HTTP={details['http_status']} "
                      f"结果={details['outcome']} 输出token={details['completion_tokens']} "
                      f"结束原因={details['finish_reason']} 异常={details['exception_type']} "
                      f"错误码={details['error_code']}", flush=True)

    def record(s, pred):
        nonlocal completed
        true = 'malicious' if s['label'] == 'phish' else 'benign'
        pred_val = pred if pred else 'dropped'
        with lock:
            with open(preds_file, 'a', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow([s['id'], s['url'], true, pred_val])
            completed += 1
            print(f"[k={k}] {completed}/{total}（还剩 {total - completed}）", flush=True)

    session = requests.Session()
    session.trust_env = not direct
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(call_with_retry, session, s, system_prompt, record_attempt): s for s in todo}
        for fut in as_completed(futs):
            s = futs[fut]
            pred = fut.result()
            record(s, pred)

    # 从 preds 文件算指标（排除 dropped）
    df = pd.read_csv(preds_file, dtype={'id': str})
    dropped = int((df['pred'] == 'dropped').sum())
    ok = df[df['pred'] != 'dropped']
    y_true = ok['true'].tolist()
    y_pred = ok['pred'].tolist()
    m = compute_metrics(y_true, y_pred)
    print(f"[k={k}] 完成 | 评估={len(ok)} 放弃={dropped} | Acc={m['accuracy']:.4f} Rec={m['recall']:.4f} "
          f"Prec={m['precision']:.4f} F1={m['f1']:.4f}", flush=True)
    return {'k': k, 'evaluated': len(ok), 'dropped': dropped, **m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', type=str, required=True)
    ap.add_argument('--k_list', type=str, required=True, help='逗号分隔，如 4,6,8,10')
    ap.add_argument('--split', type=str, default='val')
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--direct', action='store_true', help='直接连接 API_URL，不使用本机环境代理')
    args = ap.parse_args()

    ks = [int(x) for x in args.k_list.split(',') if x.strip()]
    sbert = SentenceTransformer(SBERT_PATH)

    out_csv = os.path.join(args.exp, f'k_search_{args.split}.csv')
    # 读入已有结果，避免覆盖；跳过已跑过的 k
    results = []
    existing_ks = set()
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        for _, row in prev.iterrows():
            results.append({'k': int(row['k']), 'evaluated': int(row['evaluated']), 'dropped': int(row['dropped']),
                            'accuracy': float(row['accuracy']), 'recall': float(row['recall']),
                            'precision': float(row['precision']), 'f1': float(row['f1']),
                            'tp': int(row['tp']), 'tn': int(row['tn']), 'fp': int(row['fp']), 'fn': int(row['fn'])})
            existing_ks.add(int(row['k']))

    def _write():
        with open(out_csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['k', 'evaluated', 'dropped', 'accuracy', 'recall', 'precision', 'f1', 'tp', 'tn', 'fp', 'fn'])
            for x in sorted(results, key=lambda r: r['k']):
                w.writerow([x['k'], x['evaluated'], x['dropped'], f"{x['accuracy']:.6f}", f"{x['recall']:.6f}",
                            f"{x['precision']:.6f}", f"{x['f1']:.6f}", x['tp'], x['tn'], x['fp'], x['fn']])

    for k in ks:
        if k in existing_ks:
            print(f"[跳过] k={k} 已有结果", flush=True)
            continue
        r = run_k(args.exp, k, sbert, args.split, args.workers, args.seed, args.direct)
        results.append(r)
        _write()
    print(f"结果已保存 -> {out_csv}")


if __name__ == '__main__':
    main()
