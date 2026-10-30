# -*- coding: utf-8 -*-
"""One fixed random example set per k; reuse existing clustering results."""
import argparse
import csv
import datetime
import hashlib
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

import k_search as experiment


METRICS = ['evaluated', 'dropped', 'accuracy', 'recall', 'precision', 'f1',
           'tp', 'tn', 'fp', 'fn']
ATTEMPT_FIELDS = ['time', 'id', 'attempt', 'elapsed_seconds', 'http_status', 'model',
                  'prompt_tokens', 'completion_tokens', 'finish_reason', 'refusal',
                  'outcome', 'exception_type', 'endpoint', 'requested_model',
                  'reasoning_tokens', 'error_code']


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def save_json(path, value):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            # Windows readers can briefly hold the destination during replace.
            time.sleep(0.05)


def write_csv(path, fields, rows):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def select_random_examples(train, k, seed=42):
    if k <= 0 or k % 2:
        raise ValueError('k must be a positive even integer')
    selections = []
    for label in ['phish', 'benign']:
        group = train[train['label'] == label].reset_index(drop=True)
        if len(group) < k // 2:
            raise ValueError(f'Insufficient train examples for {label}')
        selections.append(group.sample(n=k // 2, replace=False, random_state=seed))
    return pd.concat(selections, ignore_index=True).sample(
        frac=1.0, random_state=seed).reset_index(drop=True)


def format_examples(examples):
    prompt = 'Several sample questions and answers will be provided to you below:\n\n'
    for _, row in examples.iterrows():
        snippet = str(row['snippet'])[:2000].replace('\n', ' ')
        prompt += (f"Q: The URL is {row['url']}. The website content keywords are: {snippet}.\n"
                   'Is this a malicious website or a benign website? Answer options: malicious benign\n')
        prompt += 'A: ' + ('malicious' if row['label'] == 'phish' else 'benign') + '\n\n'
    return prompt


def prepare(exp_dir, out_dir, ks, seed):
    train = experiment.load_dataset(str(exp_dir), 'train')
    val = experiment.load_dataset(str(exp_dir), 'val')
    if len(val) != 400 or set(train['id']) & set(val['id']):
        raise ValueError('Unexpected validation size or train/val overlap')
    settings = {'method': 'random_once_then_fixed', 'split': 'val', 'seed': seed,
                'ks': ks, 'endpoint': experiment.API_URL, 'model': experiment.MODEL_NAME,
                'max_completion_tokens': experiment.MAX_COMPLETION_TOKENS,
                'reasoning_effort': experiment.REASONING_EFFORT,
                'max_retries': experiment.MAX_RETRIES,
                'train_ids_hash': hashlib.sha256('\n'.join(train['id']).encode()).hexdigest(),
                'val_ids_hash': hashlib.sha256('\n'.join(val['id']).encode()).hexdigest()}
    manifest = out_dir / 'configuration.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != settings:
            raise ValueError('Existing ablation configuration differs; refusing to mix results')
    else:
        save_json(manifest, settings)
    prompts = {}
    for k in ks:
        selected = select_random_examples(train, k, seed)
        assert len(selected) == k and selected['id'].nunique() == k
        assert selected['label'].value_counts().to_dict() == {'phish': k // 2, 'benign': k // 2}
        assert set(selected['id']) <= set(train['id'])
        fewshot = format_examples(selected)
        system_prompt = experiment.BASIC_PROMPT.format(fewshot_examples=fewshot)
        prompts[k] = system_prompt
        prompt_path = out_dir / f'prompt_k{k}.txt'
        if prompt_path.exists() and prompt_path.read_text(encoding='utf-8') != system_prompt:
            raise ValueError('Saved prompt changed; refusing to resume')
        prompt_path.write_text(system_prompt, encoding='utf-8')
        selected[['id', 'label', 'url']].to_csv(out_dir / f'exemplars_k{k}.csv', index=False)
    baseline = pd.read_csv(exp_dir / 'k_search_val.csv')
    baseline = baseline[baseline['k'].isin(ks)].copy()
    if set(baseline['k']) != set(ks):
        raise ValueError('Missing existing clustering baseline')
    baseline_path = out_dir / 'cluster_baseline.csv'
    if not baseline_path.exists():
        baseline.to_csv(baseline_path, index=False)
    print(f'Prepared k={ks}; examples drawn once from train and saved; val={len(val)}', flush=True)
    return val, prompts


def run_one(val, prompt, out_dir, k, workers):
    prediction_path = out_dir / f'preds_val_k{k}.csv'
    if not prediction_path.exists():
        write_csv(prediction_path, ['id', 'url', 'true', 'pred'], [])
    with prediction_path.open(encoding='utf-8-sig') as handle:
        previous = list(csv.DictReader(handle))
    ids = [row['id'] for row in previous]
    if len(ids) != len(set(ids)) or not set(ids) <= set(val['id']):
        raise ValueError('Invalid checkpoint sample IDs')
    if any(row['pred'] not in ['malicious', 'benign', 'dropped'] for row in previous):
        raise ValueError('Invalid checkpoint predictions')
    completed = len(previous)
    todo = [row for row in val.to_dict('records') if row['id'] not in set(ids)]
    attempt_path = out_dir / f'requests_val_k{k}.csv'
    if not attempt_path.exists():
        write_csv(attempt_path, ATTEMPT_FIELDS, [])
    lock = threading.Lock()
    local = threading.local()
    sessions = []
    status_path = out_dir / 'status.json'

    def status(state='running'):
        save_json(status_path, {'status': state, 'k': k, 'completed': completed,
                                'total': len(val), 'updated_at': now()})

    def attempt(details):
        details = {'time': now(), **details}
        with lock:
            with attempt_path.open('a', encoding='utf-8', newline='') as handle:
                csv.DictWriter(handle, fieldnames=ATTEMPT_FIELDS).writerow(details)
            if details['outcome'] != 'success' or details['elapsed_seconds'] >= 60:
                print(f"[random k={k}] {details['id']} attempt={details['attempt']} "
                      f"{details['elapsed_seconds']}s HTTP={details['http_status']} "
                      f"outcome={details['outcome']} error={details['error_code']}", flush=True)

    def classify(sample):
        if not hasattr(local, 'session'):
            local.session = requests.Session()
            local.session.trust_env = False
            with lock:
                sessions.append(local.session)
        # Prompt is already frozen; retries never resample examples.
        return experiment.call_with_retry(local.session, sample, prompt, attempt)

    status()
    print(f'[random k={k}] completed={completed}/{len(val)}, remaining={len(todo)}', flush=True)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(classify, sample): sample for sample in todo}
            for future in as_completed(futures):
                sample = futures[future]
                prediction = future.result() or 'dropped'
                true = 'malicious' if sample['label'] == 'phish' else 'benign'
                with prediction_path.open('a', encoding='utf-8', newline='') as handle:
                    csv.writer(handle).writerow([sample['id'], sample['url'], true, prediction])
                completed += 1
                status()
                print(f'[random k={k}] {completed}/{len(val)}', flush=True)
    finally:
        for session in sessions:
            session.close()
    frame = pd.read_csv(prediction_path, dtype={'id': str})
    if len(frame) != len(val) or frame['id'].nunique() != len(val):
        raise ValueError('Incomplete prediction file')
    valid = frame[frame['pred'] != 'dropped']
    metrics = experiment.compute_metrics(valid['true'].tolist(), valid['pred'].tolist())
    result = {'k': k, 'evaluated': len(valid), 'dropped': len(frame) - len(valid), **metrics}
    save_json(out_dir / f'metrics_val_k{k}.json', result)
    status('configuration_complete')
    print(f"[random k={k}] complete | evaluated={len(valid)} dropped={result['dropped']} "
          f"Acc={metrics['accuracy']:.6f} Recall={metrics['recall']:.6f} "
          f"Precision={metrics['precision']:.6f} F1={metrics['f1']:.6f}", flush=True)
    return result


def update_comparison(out_dir, ks):
    rows = []
    for row in pd.read_csv(out_dir / 'cluster_baseline.csv').to_dict('records'):
        rows.append({'method': 'cluster_existing', 'k': int(row['k']),
                     **{field: row[field] for field in METRICS}})
    random_rows = []
    for k in ks:
        path = out_dir / f'metrics_val_k{k}.json'
        if path.exists():
            row = json.loads(path.read_text(encoding='utf-8'))
            random_rows.append(row)
            rows.append({'method': 'random_once_fixed', **row})
    write_csv(out_dir / 'random_metrics_val.csv', ['k'] + METRICS, random_rows)
    write_csv(out_dir / 'comparison_val.csv', ['method', 'k'] + METRICS,
              sorted(rows, key=lambda row: (row['k'], row['method'])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--k-list', default='10,12,14')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    ks = [int(value) for value in args.k_list.split(',')]
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    val, prompts = prepare(Path(args.exp), out_dir, ks, args.seed)
    update_comparison(out_dir, ks)
    if args.prepare_only:
        return
    try:
        for k in ks:
            if (out_dir / f'metrics_val_k{k}.json').exists():
                print(f'[random k={k}] saved result exists; skipped', flush=True)
                continue
            run_one(val, prompts[k], out_dir, k, args.workers)
            update_comparison(out_dir, ks)
        save_json(out_dir / 'status.json', {'status': 'complete', 'ks': ks, 'updated_at': now()})
        print('Random-selection ablation complete; existing clustering results unchanged.', flush=True)
    except Exception as exc:
        save_json(out_dir / 'status.json', {'status': 'failed', 'exception_type': type(exc).__name__,
                                          'updated_at': now()})
        raise


if __name__ == '__main__':
    main()
