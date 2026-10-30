# -*- coding: utf-8 -*-
"""从 PhreshPhish 完整 parquet 抽取实验样本，导出 html 文件 + index.csv。

用法:
  python prepare_data.py --n_phish 20 --n_benign 20 --out data/phreshphish/pilot
  python prepare_data.py --balanced 1000 1000 --imbalanced 320 1680 --out data/phreshphish/exp   # 正式
"""
import os
import sys
import argparse
import duckdb
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PARQUET_DIR = os.path.join(BASE, 'data', 'phreshphish', 'train')

SIZES = {
    'train-000.parquet': 49639686, 'train-001.parquet': 322018201, 'train-002.parquet': 354725131,
    'train-003.parquet': 433568855, 'train-004.parquet': 403296550, 'train-005.parquet': 463326261,
    'train-006.parquet': 421664373, 'train-007.parquet': 470883056, 'train-008.parquet': 489853296,
    'train-009.parquet': 459330640, 'train-010.parquet': 496786679, 'train-011.parquet': 489298015,
    'train-012.parquet': 539858399, 'train-013.parquet': 516513156, 'train-014.parquet': 528280696,
    'train-015.parquet': 491305707, 'train-016.parquet': 481450112, 'train-017.parquet': 553260365,
    'train-018.parquet': 512599049, 'train-019.parquet': 531769758, 'train-020.parquet': 516696945,
    'train-021.parquet': 542055394, 'train-022.parquet': 519913293, 'train-023.parquet': 512579781,
    'train-024.parquet': 490380787, 'train-025.parquet': 522028796, 'train-026.parquet': 507351379,
    'train-027.parquet': 518847095, 'train-028.parquet': 519883269, 'train-029.parquet': 521537139,
    'train-030.parquet': 517131354,
}

HTML_MAX = 200_000  # >200KB 的 html 直接剔除
LO, HI = '2025-03-01', '2026-01-01'  # post-cutoff 窗口


def complete_files():
    files = []
    for f in sorted(os.listdir(PARQUET_DIR)):
        p = os.path.join(PARQUET_DIR, f)
        if f in SIZES and os.path.getsize(p) == SIZES[f]:
            files.append(p.replace('\\', '/'))
    return files


def load_pool():
    """逐文件读取 post-cutoff 且 html<=200KB 的 (sha256, url, label, date, file) 池，避免 OOM。"""
    con = duckdb.connect()
    con.execute("SET threads=2")
    con.execute("SET memory_limit='4GB'")
    frames = []
    for f in complete_files():
        df = con.execute("""
            SELECT sha256, url, label, date, '%s' AS file
            FROM read_parquet('%s')
            WHERE date >= DATE '%s' AND date < DATE '%s' AND length(html) <= %d
        """ % (f, f, LO, HI, HTML_MAX)).fetchdf()
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def sample_and_export(df, n_phish, n_benign, out_dir, seed):
    phish = df[df['label'] == 'phish'].sample(n=n_phish, random_state=seed, replace=False)
    benign = df[df['label'] == 'benign'].sample(n=n_benign, random_state=seed, replace=False)
    sel = pd.concat([phish, benign]).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    sel['id'] = sel['sha256'].str[:16]

    html_dir = os.path.join(out_dir, 'html')
    os.makedirs(html_dir, exist_ok=True)

    con = duckdb.connect()
    con.execute("SET threads=2")
    con.execute("SET memory_limit='4GB'")
    records = []
    for f, grp in sel.groupby('file'):
        shas = "','".join(grp['sha256'].tolist())
        htmls = con.execute("""
            SELECT sha256, html FROM read_parquet('%s')
            WHERE sha256 IN ('%s')
        """ % (f, shas)).fetchall()
        html_map = {h[0]: (h[1] or '') for h in htmls}
        for _, row in grp.iterrows():
            html_text = html_map.get(row['sha256'], '')
            fn = row['id'] + '.html'
            with open(os.path.join(html_dir, fn), 'w', encoding='utf-8') as fh:
                fh.write(html_text)
            records.append({'id': row['id'], 'sha256': row['sha256'], 'label': row['label'],
                            'url': row['url'], 'date': str(row['date']), 'html_file': fn,
                            'html_len': len(html_text)})

    idx = pd.DataFrame(records)
    idx.to_csv(os.path.join(out_dir, 'index.csv'), index=False, encoding='utf-8')
    print('已导出 %d 条样本 -> %s' % (len(idx), out_dir))
    print('  phish=%d, benign=%d' % (len(phish), len(benign)))
    print('  html 长度: min=%d, max=%d, 均值=%d' % (idx['html_len'].min(), idx['html_len'].max(), idx['html_len'].mean()))
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_phish', type=int, default=20)
    ap.add_argument('--n_benign', type=int, default=20)
    ap.add_argument('--out', type=str, default=os.path.join(BASE, 'data', 'phreshphish', 'pilot'))
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    df = load_pool()
    print('样本池: %d 条 (phish %d / benign %d)' % (len(df), (df['label'] == 'phish').sum(), (df['label'] == 'benign').sum()))
    sample_and_export(df, args.n_phish, args.n_benign, args.out, args.seed)


if __name__ == '__main__':
    main()
