# -*- coding: utf-8 -*-
"""Li & Gong Prompt-URL adapted to GPT-5 and existing train/val/test splits."""

# TODO: Supply LLM-A non-example instructions for the chosen model and dataset.
# English reference samples are provided separately in prompt_examples/.
LLM_A_INSTRUCTIONS = ""
LLM_A_USER_INSTRUCTIONS = ""

import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path

import jieba
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

import k_search as samud
from random_ablation import now, save_json, write_csv


TASK = ("")
QUESTION_END = ""
PREPROCESS = {
    'source': 'original_html', 'parser': 'lxml', 'remove_tags': ['script', 'style'],
    'text': 'BeautifulSoup.get_text(separator=" ", strip=True), normalize whitespace',
    'tokenizer': 'ASCII alphanumeric sequences; jieba precise mode for CJK runs; lowercase',
    'stop_words': None, 'tfidf_fit_split': 'train', 'max_keywords': 128,
    'keyword_order': 'descending positive TF-IDF weight, lexicographic ties',
    'tfidf': {'norm': 'l2', 'use_idf': True, 'smooth_idf': True,
              'sublinear_tf': False, 'min_df': 1, 'max_df': 1.0},
    'paper_unspecified': ['HTML cleaning rules', 'tokenizer', 'stopwords', 'IDF fitting corpus',
                          'keyword ordering', 'Sentence-BERT checkpoint', 'kmeans seed'],
}


def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tokenize(text):
    tokens = []
    for part in re.findall(r'[A-Za-z0-9]+|[\u3400-\u9fff]+', text.lower()):
        tokens.extend(jieba.lcut(part, cut_all=False) if re.search(r'[\u3400-\u9fff]', part) else [part])
    return [token.strip() for token in tokens if token.strip()]


def question(row):
    return f"The URL is {row['url']}. The website content is {row['keywords']}. {QUESTION_END}"


def validate_index(exp_dir):
    index = pd.read_csv(exp_dir / 'index.csv', dtype={'id': str}, keep_default_na=False)
    if len(index) != 2000 or index['id'].nunique() != 2000:
        raise ValueError('Expected 2000 unique dataset IDs')
    if set(index['label']) != {'phish', 'benign'}:
        raise ValueError('Unexpected label set')
    for split, size in [('train', 1200), ('val', 400), ('test', 400)]:
        ids = set(index.loc[index['split'] == split, 'id'])
        saved = set((exp_dir / f'split_{split}.txt').read_text(encoding='utf-8').splitlines())
        if len(ids) != size or ids != saved:
            raise ValueError(f'Invalid split: {split}')
    return index


def prepare(exp_dir, out_dir, model):
    out_dir.mkdir(parents=True, exist_ok=True)
    index = validate_index(exp_dir)
    settings = {
        'method': 'Li_Gong_Prompt_URL', 'preprocess': PREPROCESS,
        'index_sha256': file_digest(exp_dir / 'index.csv'),
        'html_source': str((exp_dir / 'html').resolve()),
        'model': samud.MODEL_NAME, 'endpoint': samud.API_URL,
        'max_completion_tokens': samud.MAX_COMPLETION_TOKENS,
        'reasoning_effort': samud.REASONING_EFFORT, 'max_retries': samud.MAX_RETRIES,
        'sbert_path': samud.SBERT_PATH, 'pooling': 'mean_tokens',
        'sbert_max_seq_length': model.max_seq_length,
        'embedding_normalization': True, 'seed': 42, 'kmeans_n_init': 10,
        'candidate_ks': list(range(0, 17, 2)),
        'selection_metric': 'F1 on valid val predictions',
        'tie_break': 'smallest k',
        'stop': 'two consecutive larger k strictly below running best F1; ties reset counter',
        'refusal_policy': 'initial attempt plus three retries, then dropped excluded from metrics',
        'paper_changes': [f'{samud.MODEL_NAME} instead of original GPT-3.5/ChatGPT',
                          'PhreshPhish source data',
                          'existing 60/20/20 split, examples from train',
                          'dropped excluded rather than refusal mapped to benign'],
    }
    config = out_dir / 'configuration.json'
    if config.exists() and json.loads(config.read_text(encoding='utf-8')) != settings:
        raise ValueError('Baseline configuration changed; refusing to mix results')
    save_json(config, settings)
    cache = out_dir / 'keywords.csv'
    if cache.exists():
        frame = pd.read_csv(cache, dtype={'id': str}, keep_default_na=False)
        if frame['id'].tolist() != index['id'].tolist():
            raise ValueError('Keyword cache IDs mismatch')
        if (frame['keyword_count'] > 128).any():
            raise ValueError('Keyword limit exceeded')
    else:
        texts, metadata = [], []
        started = time.monotonic()
        for i, row in enumerate(index.to_dict('records')):
            html_path = exp_dir / 'html' / row['html_file']
            html = html_path.read_text(encoding='utf-8', errors='replace')
            page_started = time.monotonic()
            soup = BeautifulSoup(html, 'lxml')
            for tag in soup(['script', 'style']):
                tag.decompose()
            visible = re.sub(r'\s+', ' ', soup.get_text(separator=' ', strip=True)).strip()
            texts.append(visible)
            metadata.append({'html_sha256': file_digest(html_path),
                             'html_chars': len(html), 'text_chars': len(visible),
                             'html_extract_seconds': round(time.monotonic()-page_started, 6)})
            if (i+1) % 200 == 0:
                print(f'[prepare {exp_dir.name}] HTML {i+1}/2000', flush=True)
        tfidf = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False)
        train_mask = (index['split'] == 'train').to_numpy()
        train_texts = [text for text, is_train in zip(texts, train_mask) if is_train]
        tfidf.fit(train_texts)
        matrix = tfidf.transform(texts)
        names = tfidf.get_feature_names_out()
        records = []
        for i, row in enumerate(index.to_dict('records')):
            sparse = matrix.getrow(i)
            ranked = sorted(zip(sparse.indices, sparse.data), key=lambda item: (-item[1], names[item[0]]))[:128]
            keywords = [str(names[j]) for j, weight in ranked if weight > 0]
            records.append({**row, **metadata[i], 'keywords': ' '.join(keywords),
                            'keyword_count': len(keywords),
                            'extraction_status': 'ok' if keywords else 'empty_keywords'})
        frame = pd.DataFrame(records)
        frame.to_csv(cache, index=False)
        write_csv(out_dir/'tfidf_vocabulary.csv', ['index','token','idf'],
                  [{'index':i,'token':str(token),'idf':float(tfidf.idf_[i])} for i,token in enumerate(names)])
        save_json(out_dir/'preprocessing_metrics.json', {
            'rows':len(frame), 'fit_rows':int(train_mask.sum()), 'vocabulary_size':len(names),
            'empty_keywords':int((frame['keyword_count']==0).sum()),
            'total_seconds':round(time.monotonic()-started, 3),
            'html_extract_seconds':float(frame['html_extract_seconds'].sum()),
        })
    train = frame[frame['split']=='train'].reset_index(drop=True)
    embeddings_path = out_dir/'train_question_embeddings.npy'
    questions = [question(row) for row in train.to_dict('records')]
    save_json(out_dir/'embedding_input.json', {'ids':train['id'].tolist(),
                                             'questions_sha256':digest('\n'.join(questions))})
    if embeddings_path.exists():
        embeddings = np.load(embeddings_path)
    else:
        started=time.monotonic()
        embeddings = model.encode(questions, normalize_embeddings=True, show_progress_bar=False,
                                  batch_size=32)
        np.save(embeddings_path, embeddings)
        save_json(out_dir/'embedding_metrics.json', {'rows':len(train),
                   'seconds':round(time.monotonic()-started,3),'dimension':int(embeddings.shape[1])})
    if embeddings.shape[0] != len(train):
        raise ValueError('Embedding cache shape mismatch')
    return frame, train, embeddings


def build_prompt(train, embeddings, k, out_dir):
    if k % 2 or not 0 <= k <= 16:
        raise ValueError('Invalid k')
    picks = []
    if k:
        for label in ['phish','benign']:
            indices = np.flatnonzero((train['label']==label).to_numpy())
            vectors = embeddings[indices]
            km = KMeans(n_clusters=k//2, n_init=10, random_state=42).fit(vectors)
            for cluster in range(k//2):
                members = np.flatnonzero(km.labels_==cluster)
                if not len(members):
                    raise ValueError('Empty cluster')
                distances=np.linalg.norm(vectors[members]-km.cluster_centers_[cluster], axis=1)
                local=int(members[int(np.argmin(distances))])
                row=train.iloc[int(indices[local])].to_dict()
                picks.append({**row,'cluster':cluster,'centroid_distance':float(distances.min())})
        selected=pd.DataFrame(picks).sample(frac=1.0, random_state=42).reset_index(drop=True)
        if len(selected)!=k or selected['id'].nunique()!=k:
            raise ValueError('Invalid selected examples')
        if selected['label'].value_counts().to_dict()!={'phish':k//2,'benign':k//2}:
            raise ValueError('Example class balance mismatch')
        records=selected.to_dict('records')
    else:
        records=[]
    demonstrations=''.join(f"Q: {question(row)}\nA: {'(A) Yes' if row['label']=='phish' else '(B) No'}\n\n"
                           for row in records)
    prompt = TASK+'\n\n'+demonstrations
    path=out_dir/f'prompt_k{k}.txt'
    if path.exists() and path.read_text(encoding='utf-8')!=prompt:
        raise ValueError('Frozen prompt differs')
    path.write_text(prompt,encoding='utf-8')
    write_csv(out_dir/f'exemplars_k{k}.csv', ['id','label','url','keywords','cluster','centroid_distance'],
              [{field:row[field] for field in ['id','label','url','keywords','cluster','centroid_distance']}
               for row in records])
    return prompt


def parse_answer(content):
    value=content.strip().strip('`').strip()
    value=re.sub(r'^(?:answer|a)\s*:\s*', '', value, flags=re.I)
    match=re.match(r'^\(?([AB])\)?(?:[.\s:]|$)', value, flags=re.I)
    if match:
        return 'malicious' if match.group(1).upper()=='A' else 'benign'
    match=re.match(r'^(Yes|No)\b',value,flags=re.I)
    if match:
        return 'malicious' if match.group(1).lower()=='yes' else 'benign'
    return None


def call_with_retry(session, sample, prefix, on_attempt):
    payload={'model':samud.MODEL_NAME,
             'messages':[{'role':'user','content':prefix+f"Q: {question(sample)}\nA:"}],
             'max_completion_tokens':samud.MAX_COMPLETION_TOKENS,
             'reasoning_effort':samud.REASONING_EFFORT}
    headers={'Authorization':f'Bearer {samud.API_KEY}', 'Content-Type':'application/json'}
    for attempt in range(samud.MAX_RETRIES+1):
        started=time.monotonic()
        details={'id':sample['id'],'attempt':attempt+1,'http_status':'','model':'',
                 'prompt_tokens':'','completion_tokens':'','finish_reason':'','refusal':False,
                 'outcome':'','exception_type':'','endpoint':samud.API_URL,
                 'requested_model':samud.MODEL_NAME,'reasoning_tokens':'','error_code':'','output':''}
        pred=None
        try:
            response=session.post(samud.API_URL,headers=headers,json=payload,timeout=300)
            details['http_status']=response.status_code
            if not response.ok:
                try:
                    error=response.json().get('error') or {}
                    if isinstance(error,dict):
                        details['error_code']=error.get('code','')
                except (ValueError,AttributeError):
                    pass
            response.raise_for_status()
            data=response.json(); choice=data['choices'][0]; message=choice['message']
            content=message.get('content') or ''; usage=data.get('usage') or {}
            details.update(model=data.get('model',''),prompt_tokens=usage.get('prompt_tokens',''),
                           completion_tokens=usage.get('completion_tokens',''),
                           reasoning_tokens=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens',''),
                           finish_reason=choice.get('finish_reason',''),refusal=bool(message.get('refusal')),
                           output=content)
            pred=None if details['refusal'] else parse_answer(content)
            details['outcome']='success' if pred else 'refusal' if details['refusal'] else 'empty_content' if not content else 'unparsed_content'
        except Exception as exc:
            details['exception_type']=type(exc).__name__
            details['outcome']='http_error' if details['http_status'] else 'request_error'
        details['elapsed_seconds']=round(time.monotonic()-started,3)
        on_attempt(details)
        if pred:
            return pred
        if attempt<samud.MAX_RETRIES:
            time.sleep(2*(attempt+1))
    return None


def stopping_state(results):
    best=None; below=0
    for row in sorted(results,key=lambda x:x['k']):
        if best is None or row['f1']>best['f1']:
            best=row; below=0
        elif row['f1']<best['f1']:
            below+=1
        else:
            below=0
        if below>=2:
            return best,True,below
    return best,False,below


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--exp',type=Path,required=True)
    args=parser.parse_args()
    from sentence_transformers import SentenceTransformer
    prepare(args.exp,args.exp/'baseline_li_gong_gpt5',SentenceTransformer(samud.SBERT_PATH))
