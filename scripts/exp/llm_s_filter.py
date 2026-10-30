# -*- coding: utf-8 -*-
"""LLM-S 初筛（改进版）：gpt-3.5-turbo 提取可疑片段，含重试 + 后处理清理 + 降级。
输入: <exp_dir>/index.csv + <exp_dir>/html/<id>.html
输出: <exp_dir>/text/<id>.txt
用法: python llm_s_filter.py --exp data/phreshphish/pilot --workers 10
"""
import os
import re
import time
import argparse
import requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

API_URL = r"https://api.holdai.top/v1/chat/completions"
API_KEY = __import__("os").environ.get("API_KEY", "")
MODEL = "gpt-3.5-turbo"  # 可被 --model 覆盖；gpt-3.5 通道高峰拥挤时换 gpt-4o-mini

FILTER_PROMPT = """
你是一名网页HTML信息提取助手。

你的任务是：
在以下HTML代码中，提取网页的重要结构和内容信息，供后续分析使用。

「需要保留的内容」：
1. 包含外部域名或IP的标签或属性：
   - <script> 中的外链或跳转代码（尤其包含 location.href、window.location 等）。
   - <img>、<iframe>、<object>、<embed>、<form> 等引用外部资源。
2. 与脚本逻辑相关的变量和数据源：
   - 隐藏字段 <input type="hidden"> 及与跳转相关的值。
3. 页面标题及明显的品牌信息：
   - <title> 标签。
   - 包含品牌名称的文字或标签。
4. 提示用户支付、登录、输入信息的表单或按钮。
5. 含有事件属性（onclick、onload、onerror等）的元素。

「合法信息」：
1. 金融/物流/政府/支付机构域名。
2. ICP备案信息、运营主体信息。
3. HTTPS 安全锁、证书信息。
4. 隐私政策、服务条款链接。

「需要剔除的内容」：
- 纯样式（<style>）和装饰性布局。
- 与主要内容无关的广告和注释。
- 无功能的文本装饰和大量模板代码。

输出要求：
- 直接输出保留部分的HTML标签和内容，不要用代码块包裹，不要加任何标题、说明或总结。
- 保持标签原始结构和缩进。
- 不做任何判定。
- 请不要总结或解释。
"""


def chunk_text(text, size=36 * 1024):
    return [text[i:i + size] for i in range(0, len(text), size)]


def clean_fragment(text):
    """清理 gpt 输出里的非片段内容。"""
    if not text:
        return ''
    t = text
    # 去掉 markdown 代码块标记
    t = re.sub(r'```(html|HTML|xml|XML)?', '', t)
    # 去掉错误标记行
    t = re.sub(r'\[第\s*\d+\s*块出错[^\]]*\]', '', t)
    # 去掉 gpt 拒绝文本
    for s in ['抱歉，我无法处理该请求。', '抱歉，我无法处理该请求', '抱歉，我无法满足该请求']:
        t = t.replace(s, '')
    # 去掉常见小标题
    for h in ['关键信息提取', '关键信息', '提取的关键信息', '保留的关键信息', '保留信息']:
        t = t.replace(h, '')
    return t.strip()


def call_chunk(session, headers, chunk, i, n_chunks):
    user_msg = (
        f"这是网页HTML的第 {i}/{n_chunks} 部分，请严格按规则提取关键信息。\n\n"
        f"===HTML START===\n{chunk}\n===HTML END===\n"
        f"仅返回符合筛选条件的HTML标签和内容，不要解释或总结。"
    )
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": FILTER_PROMPT.strip()},
            {"role": "user", "content": user_msg}
        ],
        "temperature": 0,
        "max_tokens": 4000
    }
    last_err = None
    for attempt in range(3):
        try:
            r = session.post(API_URL, headers=headers, json=payload, timeout=300)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"] or ''
            cleaned = clean_fragment(content)
            if cleaned:  # 有有效内容就返回
                return cleaned
            # 空内容或全被清理（如纯"抱歉"），视为失败，降级用原始块
            return chunk[:8000]
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    # 3 次都失败，降级返回原始块的前 8000 字符
    return chunk[:8000]


def process_one(row, html_dir, text_dir, headers, session):
    sid = row['id']
    html_path = os.path.join(html_dir, row['html_file'])
    out_path = os.path.join(text_dir, sid + '.txt')

    if not os.path.exists(html_path):
        return f"缺失 {sid}"

    with open(html_path, 'r', encoding='utf-8', errors='ignore') as f:
        html = f.read()

    chunks = chunk_text(html)
    results = []
    for i, ch in enumerate(chunks, 1):
        results.append(call_chunk(session, headers, ch, i, len(chunks)))

    merged = "\n".join(results)
    merged = clean_fragment(merged)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(merged)
    return f"完成 {sid} ({len(chunks)} 块 -> {len(merged)} 字符)"


def is_degraded(sid, html_dir, text_dir):
    """判断某样本的片段是否是降级产物（= 原始 html 的连续前缀，未经 gpt 提取）。"""
    hp = os.path.join(html_dir, sid + '.html')
    tp = os.path.join(text_dir, sid + '.txt')
    if not os.path.exists(hp) or not os.path.exists(tp):
        return False
    try:
        html = open(hp, encoding='utf-8', errors='ignore').read()
        text = open(tp, encoding='utf-8', errors='ignore').read().strip()
    except Exception:
        return False
    return len(text) >= 100 and text == html[:len(text)]


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', type=str, required=True)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--only_degraded', action='store_true', help='只重跑降级样本')
    ap.add_argument('--model', type=str, default=MODEL, help='初筛模型名（默认 gpt-3.5-turbo）')
    args = ap.parse_args()
    MODEL = args.model

    html_dir = os.path.join(args.exp, 'html')
    text_dir = os.path.join(args.exp, 'text')
    os.makedirs(text_dir, exist_ok=True)

    idx = pd.read_csv(os.path.join(args.exp, 'index.csv'), dtype={'id': str})
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

    if args.only_degraded:
        todo = [r for _, r in idx.iterrows() if is_degraded(r['id'], html_dir, text_dir)]
    else:
        todo = []
        for _, r in idx.iterrows():
            out = os.path.join(text_dir, r['id'] + '.txt')
            if not os.path.exists(out) or os.path.getsize(out) == 0:
                todo.append(r)
    print(f"待处理 {len(todo)} / {len(idx)} 条样本（并发 {args.workers}）...", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        # 每个线程独立 session（避免 requests 会话并发问题）
        from threading import local
        tls = local()
        def get_session():
            if not hasattr(tls, 's'):
                tls.s = requests.Session()
            return tls.s
        futs = {ex.submit(process_one, r, html_dir, text_dir, headers, get_session()): r
                for r in todo}
        for fut in as_completed(futs):
            print(fut.result(), flush=True)
    print("初筛完成。")


if __name__ == '__main__':
    main()
