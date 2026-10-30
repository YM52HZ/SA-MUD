#!/usr/bin/env python3
# 生成 deepBF / Texception 复现所需的 url,flag 格式 CSV
# 输入：data/phreshphish/{balanced,imbalanced}/index.csv + split_{train,test}.txt
# 输出：data/phreshphish/{balanced,imbalanced}/baseline_{train,test}.csv（列 flag,url）
import os
import pandas as pd

from pathlib import Path
BASE = str(Path(__file__).resolve().parents[2] / "data/phreshphish")
LABEL2FLAG = {"benign": "n", "phish": "p"}


def main():
    for ds in ["balanced", "imbalanced"]:
        ddir = os.path.join(BASE, ds)
        idx = pd.read_csv(os.path.join(ddir, "index.csv"))
        for sp in ["train", "test"]:
            # 以 split 文件为权威 id 集合
            ids_file = set(
                open(os.path.join(ddir, f"split_{sp}.txt"),
                     encoding="utf8").read().splitlines())
            sub = idx[idx["id"].isin(ids_file)].copy()
            # 校验与 split 列一致（防 index.csv 的 split 列与 txt 不同步）
            ids_col = set(idx[idx["split"] == sp]["id"])
            assert ids_file == ids_col, f"{ds}/{sp} id 集合不一致"
            assert len(sub) == len(ids_file), f"{ds}/{sp} 行数不符"
            # 按 split 文件顺序排列，保证样本顺序一致
            order = {sid: i for i, sid in enumerate(ids_file)}
            sub = sub.assign(_o=sub["id"].map(order)).sort_values("_o")
            out = pd.DataFrame({
                "flag": sub["label"].map(LABEL2FLAG),
                "url": sub["url"],
            })
            outp = os.path.join(ddir, f"baseline_{sp}.csv")
            out.to_csv(outp, index=False)
            dist = sub["label"].value_counts().to_dict()
            print(f"[{ds}/{sp}] n={len(out)}  label={dist}  ->  {outp}")


if __name__ == "__main__":
    main()
