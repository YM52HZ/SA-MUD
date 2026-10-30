"""Check retained results without model calls, training, or new statistical simulations."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / 'experiment_records'


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def label(value):
    value = str(value).strip().lower()
    if value in {'1', 'malicious', 'phish', 'phishing'}:
        return 1
    if value in {'0', 'benign', 'legitimate'}:
        return 0
    return None


def confusion(data):
    counts = dict(tp=0, tn=0, fp=0, fn=0)
    for row in data:
        true, pred = label(row['true']), label(row['pred'])
        if true is not None and pred is not None:
            counts[{(1, 1): 'tp', (0, 0): 'tn', (0, 1): 'fp', (1, 0): 'fn'}[true, pred]] += 1
    return counts


def main():
    exp2 = RECORDS / 'experiment_2'
    summary = rows(exp2 / 'metrics_summary.csv')
    for row in summary:
        data = rows(exp2 / row['predictions_file'])
        assert len(data) == int(row['evaluated'])
        assert len({x['id'] for x in data}) == len(data)
        counts = confusion(data)
        assert counts == {key: int(row[key]) for key in counts}
        tp, tn, fp, fn = [counts[k] for k in ['tp', 'tn', 'fp', 'fn']]
        values = {'accuracy_pct': 100 * (tp + tn) / len(data),
                  'precision_pct': 100 * tp / (tp + fp) if tp + fp else 0,
                  'recall_pct': 100 * tp / (tp + fn) if tp + fn else 0,
                  'f1_pct': 200 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0}
        assert all(abs(value - float(row[key])) < .011 for key, value in values.items())
    holm = sorted(rows(exp2 / 'statistics/holm_results.csv'), key=lambda row: float(row['p_raw']))
    adjusted = 0
    for i, row in enumerate(holm):
        adjusted = min(1, max(adjusted, (len(holm) - i) * float(row['p_raw'])))
        assert abs(adjusted - float(row['p_holm'])) < 1e-10
    validation_files = 0
    missing_validation = {}
    exp1 = RECORDS / 'experiment_1'
    for subset in ['balanced', 'imbalanced']:
        data_root = ROOT / 'data/phreshphish' / subset
        val_ids = set((data_root / 'split_val.txt').read_text(encoding='utf-8-sig').splitlines())
        for path in (exp1 / subset).rglob('preds_val_k*.csv'):
            data = rows(path)
            assert {row['id'] for row in data} <= val_ids
            assert len({row['id'] for row in data}) == len(data)
            validation_files += 1
        table = rows(exp1 / subset / 'k_search_val.csv')
        assert max(table, key=lambda row: float(row['f1']))['k'] == '12'
        missing_validation[subset] = [int(row['k']) for row in table
                                      if not (exp1 / subset / 'cluster' / f"preds_val_k{row['k']}.csv").exists()]
    cache = RECORDS / 'experiment_3/cache'
    cache_conditions = {}
    for phase in ['live', 'feedback_replay', 'feedback_stress_6000']:
        conditions = rows(cache / phase / 'summary.csv')
        for row in conditions:
            events = rows(cache / phase / row['config_id'] / 'events.csv')
            assert len(events) == int(row['queries'])
            assert confusion(events) == {key: int(row[key]) for key in ['tp', 'tn', 'fp', 'fn']}
            assert sum(int(event['logical_calls']) for event in events) == int(row['logical_calls'])
        cache_conditions[phase] = len(conditions)
    print(json.dumps({'status': 'passed', 'classification_groups': len(summary), 'holm_family_tests': len(holm),
                      'validation_prediction_files': validation_files, 'cache_conditions': cache_conditions,
                      'missing_per_sample_validation_records': missing_validation,
                      'model_calls': 0, 'training_runs': 0, 'new_independent_runs_created': False}))


if __name__ == '__main__':
    main()
