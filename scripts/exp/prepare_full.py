# -*- coding: utf-8 -*-
"""正式数据准备：从样本池抽 balanced + imbalanced 两个数据集，分层切 60/20/20，导出 html+index+split。
用法: python prepare_full.py --balanced_phish 1000 --balanced_benign 1000 --imbalanced_phish 320 --imbalanced_benign 1680
"""
import os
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
HTML_MAX = 200_000
LO, HI = '2025-03-01', '2026-01-01'


def complete_files():
    files = []
    for f in sorted(os.listdir(PARQUET_DIR)):
        p = os.path.join(PARQUET_DIR, f)
        if f in SIZES and os.path.getsize(p) == SIZES[f]:
            files.append(p.replace('\\', '/'))
    return files


def load_pool():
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


def stratified_split(df, seed):
    """按 label 分层切 60/20/20。"""
    parts = []
    for _, grp in df.groupby('label'):
        grp = grp.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        n = len(grp)
        n_tr = int(n * 0.6)
        n_va = int(n * 0.2)
        grp['split'] = 'train'
        grp.loc[n_tr:n_tr + n_va - 1, 'split'] = 'val'
        grp.loc[n_tr + n_va:, 'split'] = 'test'
        parts.append(grp)
    return pd.concat(parts, ignore_index=True)


def export_dataset(sel, out_dir, name):
    html_dir = os.path.join(out_dir, 'html')
    os.makedirs(html_dir, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET threads=2")
    con.execute("SET memory_limit='4GB'")
    records = []
    for f, grp in sel.groupby('file'):
        shas = "','".join(grp['sha256'].tolist())
        htmls = con.execute("SELECT sha256, html FROM read_parquet('%s') WHERE sha256 IN ('%s')" % (f, shas)).fetchall()
        html_map = {h[0]: (h[1] or '') for h in htmls}
        for _, row in grp.iterrows():
            html_text = html_map.get(row['sha256'], '')
            fn = row['id'] + '.html'
            with open(os.path.join(html_dir, fn), 'w', encoding='utf-8') as fh:
                fh.write(html_text)
            records.append({'id': row['id'], 'sha256': row['sha256'], 'label': row['label'],
                            'url': row['url'], 'date': str(row['date']), 'html_file': fn,
                            'html_len': len(html_text), 'split': row['split']})
    idx = pd.DataFrame(records)
    idx.to_csv(os.path.join(out_dir, 'index.csv'), index=False, encoding='utf-8')
    # 写 split 文件
    for sp in ['train', 'val', 'test']:
        with open(os.path.join(out_dir, f'split_{sp}.txt'), 'w') as f:
            for i in idx[idx['split'] == sp]['id']:
                f.write(i + '\n')
    print('[%s] %d 条 (phish %d / benign %d) | train/val/test = %d/%d/%d' % (
        name, len(idx), (idx['label'] == 'phish').sum(), (idx['label'] == 'benign').sum(),
        (idx['split'] == 'train').sum(), (idx['split'] == 'val').sum(), (idx['split'] == 'test').sum()))
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--balanced_phish', type=int, default=1000)
    ap.add_argument('--balanced_benign', type=int, default=1000)
    ap.add_argument('--imbalanced_phish', type=int, default=320)
    ap.add_argument('--imbalanced_benign', type=int, default=1680)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    pool = load_pool()
    print('样本池: %d 条 (phish %d / benign %d)' % (len(pool), (pool['label'] == 'phish').sum(), (pool['label'] == 'benign').sum()))

    # 先抽 balanced，再抽 imbalanced（不重叠）
    b_phish = pool[pool['label'] == 'phish'].sample(n=args.balanced_phish, random_state=args.seed, replace=False)
    b_benign = pool[pool['label'] == 'benign'].sample(n=args.balanced_benign, random_state=args.seed, replace=False)
    used = set(b_phish.index) | set(b_benign.index)
    rest = pool.drop(index=list(used))
    i_phish = rest[rest['label'] == 'phish'].sample(n=args.imbalanced_phish, random_state=args.seed, replace=False)
    i_benign = rest[rest['label'] == 'benign'].sample(n=args.imbalanced_benign, random_state=args.seed, replace=False)

    bal = pd.concat([b_phish, b_benign]).reset_index(drop=True)
    imb = pd.concat([i_phish, i_benign]).reset_index(drop=True)
    bal['id'] = bal['sha256'].str[:16]
    imb['id'] = imb['sha256'].str[:16]

    bal = stratified_split(bal, args.seed)
    imb = stratified_split(imb, args.seed)

    bal_dir = os.path.join(BASE, 'data', 'phreshphish', 'balanced')
    imb_dir = os.path.join(BASE, 'data', 'phreshphish', 'imbalanced')
    export_dataset(bal, bal_dir, 'balanced')
    export_dataset(imb, imb_dir, 'imbalanced')


if __name__ == '__main__':
    main()
