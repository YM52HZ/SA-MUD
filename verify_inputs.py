"""Validate the supplied dataset inputs without model calls or performance evaluation."""
from pathlib import Path
import csv
import json
import re

ROOT = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def main():
    source_urls = set()
    source_ids = set()
    source_count = 0
    example_count = 0
    for subset in ['balanced', 'imbalanced']:
        base = ROOT / 'data/phreshphish' / subset
        index = rows(base / 'index.csv')
        ids = {r['id'] for r in index}
        assert len(ids) == len(index)
        assert not source_ids & ids
        source_ids.update(ids)
        partitions = {name: set((base / f'split_{name}.txt').read_text(encoding='utf-8-sig').splitlines())
                      for name in ['train', 'val', 'test']}
        assert set.union(*partitions.values()) == ids
        urls = {name: {r['url'] for r in index if r['id'] in part} for name, part in partitions.items()}
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            assert not partitions[a] & partitions[b]
            assert not urls[a] & urls[b]
        for row in index:
            assert row['id'] in partitions[row['split']]
            assert (base / 'text' / (row['id'] + '.txt')).read_text(encoding='utf-8-sig').strip()
        keywords = rows(base / 'keywords.csv')
        assert {r['id'] for r in keywords} == ids
        annotated = {r['id']: r for r in index}
        for row in keywords:
            assert all(row[k] == annotated[row['id']][k] for k in ['url', 'label', 'split'])
        text = (ROOT / 'fewshot_examples' / f'{subset}.txt').read_text(encoding='utf-8')
        extracted = re.findall(r'(?m)^Q:\s*The URL is\s+(.*?)\s+The website content (?:keywords are:|is\b)', text)
        known = {r['url'] for r in index}
        examples = [u[:-1] if u not in known and u.endswith('.') and u[:-1] in known else u for u in extracted]
        assert examples and set(examples) <= urls['train']
        assert not set(examples) & (urls['val'] | urls['test'])
        answers = re.findall(r'(?m)^A:\s*(malicious|benign|\(A\) Yes|\(B\) No)[ \t]*$', text)
        assert len(answers) == len(examples)
        labels = {r['url']: r['label'] for r in index}
        for url, answer in zip(examples, answers):
            assert (answer in {'malicious', '(A) Yes'}) == (labels[url] == 'phish')
        source_urls.update(known)
        source_count += len(index)
        example_count += len(examples)
    target = rows(ROOT / 'data/compphish/target_index.csv')
    inputs = [json.loads(line) for line in (ROOT / 'data/compphish/inputs.jsonl').read_text(encoding='utf-8').splitlines() if line]
    assert len({r['id'] for r in inputs}) == len(inputs)
    assert {r['id'] for r in inputs} == {r['id'] for r in target}
    expected = {r['id']: r for r in target}
    for row in inputs:
        assert set(row) == {'id', 'url', 'label', 'subset', 'content'}
        assert all(row[k] == expected[row['id']][k] for k in ['url', 'label', 'subset'])
        assert row['content'].strip()
    assert not source_urls & {r['url'] for r in target}
    print(json.dumps({'status': 'passed', 'source_inputs': source_count, 'target_inputs': len(inputs),
                      'training_question_answer_examples': example_count,
                      'partition_and_target_url_checks': 'passed', 'model_calls': 0,
                      'performance_evaluation_performed': False}))


if __name__ == '__main__':
    main()
