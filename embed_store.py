import json
import os
from datetime import datetime

import chromadb
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoTokenizer

from doc_loader import doc_files

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models', 'models', 'BAAI--bge-small-zh-v1.5', 'snapshots', 'master')
CHROMA_DIR = os.path.join(BASE_DIR, 'chroma_db')
MANIFEST_PATH = os.path.join(CHROMA_DIR, 'manifest.json')
COLLECTION_NAME = 'xiaoyiyuan_docs'
EMBED_VERSION = 'bge-small-zh-v1.5/doc-title-v1'
MODEL_NAME = 'BAAI/bge-small-zh-v1.5 (512 维)'
QUERY_INSTRUCTION = '为这个句子生成表示以用于检索相关文章：'

# 口语词 -> 文档里常用的书面词，查询时追加在后面
SYNONYMS = {
    '在哪儿': '地址 位置',
    '在哪': '地址 位置',
    '哪里': '地址 位置',
    '几楼': '楼层 位置',
    '几层': '楼层 位置',
    '多少钱': '费用 元',
    '多久': '时间 小时 天',
    '几点': '时间',
    '怎么办': '处理',
    '肚子疼': '腹痛',
    '胸口疼': '胸痛',
    '半夜': '夜间',
    '夜里': '夜间 急诊',
    '看病': '门诊 急诊 挂号',
    '探望': '探视',
    '探病': '探视',
    '陪床': '陪护',
    '饿着肚子': '空腹',
    '一年': '学年',
    '最多': '封顶',
    '交钱': '缴费',
    '化验': '检验',
    '发烧': '发热',
    '小孩': '儿童',
    '打针': '输液',
}

_tokenizer = None
_model = None
_keyword_cache = {}


def load_model():
    global _tokenizer, _model
    if _model is None:
        if not os.path.isdir(MODEL_DIR):
            raise FileNotFoundError('本地向量模型不存在: %s' % MODEL_DIR)
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        _model = AutoModel.from_pretrained(MODEL_DIR)
        _model.eval()
    return _tokenizer, _model


@torch.no_grad()
def encode(texts, is_query=False, use_instruction=True, batch_size=16):
    tokenizer, model = load_model()
    if is_query and use_instruction:
        texts = [QUERY_INSTRUCTION + t for t in texts]
    outputs = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                          max_length=512, return_tensors='pt')
        hidden = model(**batch).last_hidden_state
        mask = batch['attention_mask'].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        outputs.append(pooled.cpu().numpy())
    return np.vstack(outputs).astype(np.float32)


def doc_title_of(chunk):
    return chunk['title'].split(' ')[0]


def chunk_embed_text(chunk, with_doc_title=True):
    # 给块加上所属文档名，让“校医院”“医保”这类词带上文档语境
    if with_doc_title:
        return '《%s》%s' % (doc_title_of(chunk), chunk['text'])
    return chunk['text']


def expand_query(query):
    extra = [words for key, words in SYNONYMS.items() if key in query]
    return query + (' ' + ' '.join(extra) if extra else '')


def _docs_fingerprint():
    parts = []
    for path in sorted(doc_files()):
        parts.append('%s:%.0f' % (os.path.basename(path), os.path.getmtime(path)))
    return '|'.join(parts)


def _read_manifest():
    if not os.path.exists(MANIFEST_PATH):
        return None
    try:
        with open(MANIFEST_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def _is_fresh(manifest, n_chunks):
    if not manifest or not os.path.isdir(CHROMA_DIR):
        return False
    return (manifest.get('embed_version') == EMBED_VERSION
            and manifest.get('count') == n_chunks
            and manifest.get('docs_fingerprint') == _docs_fingerprint())


def build_collection(chunks, with_doc_title=True, verbose=True):
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        COLLECTION_NAME, metadata={'hnsw:space': 'cosine'})
    embeddings = encode([chunk_embed_text(c, with_doc_title) for c in chunks])
    batch = 20
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        collection.add(
            ids=[c['id'] for c in part],
            embeddings=embeddings[i:i + batch].tolist(),
            documents=[c['text'] for c in part],
            metadatas=[{'source': c['source'], 'format': c['format'],
                        'title': c['title'], 'section': c['section'],
                        'key': c['key']} for c in part],
        )
    manifest = {
        'built_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'embed_version': EMBED_VERSION,
        'model': MODEL_NAME,
        'count': len(chunks),
        'dim': int(embeddings.shape[1]),
        'docs_fingerprint': _docs_fingerprint(),
        'with_doc_title': bool(with_doc_title),
    }
    with open(MANIFEST_PATH, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    if verbose:
        print('   已写入 ChromaDB: %s（collection=%s）' % (CHROMA_DIR, COLLECTION_NAME))
    return collection, manifest


def get_collection(chunks, rebuild=False, with_doc_title=True, verbose=True):
    manifest = _read_manifest()
    if rebuild or not _is_fresh(manifest, len(chunks)):
        collection, manifest = build_collection(chunks, with_doc_title, verbose=verbose)
        return collection, True, manifest
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(COLLECTION_NAME)
    return collection, False, manifest


def collection_size():
    total = 0
    if os.path.isdir(CHROMA_DIR):
        for root, _, files in os.walk(CHROMA_DIR):
            for name in files:
                total += os.path.getsize(os.path.join(root, name))
    return total


def _keyword_index(chunks):
    key = tuple(c['id'] for c in chunks)
    if key not in _keyword_cache:
        vec = TfidfVectorizer(analyzer='char', ngram_range=(1, 2))
        mat = vec.fit_transform([c['text'] for c in chunks])
        _keyword_cache[key] = (vec, mat)
    return _keyword_cache[key]


def _row_to_item(row, emb_score, kw_score=None):
    meta = row['metadata']
    item = {
        'id': row['id'], 'text': row['document'],
        'source': meta['source'], 'format': meta['format'],
        'title': meta['title'], 'section': meta['section'],
        'key': meta['key'], 'score': emb_score,
    }
    if kw_score is not None:
        item['kw'] = kw_score
    return item


def search(collection, query, chunks=None, k=3, hybrid=False, alpha=0.5,
           use_instruction=True, expand=True):
    query_emb = encode([query], is_query=True, use_instruction=use_instruction)[0].tolist()
    total = collection.count()
    if not hybrid:
        res = collection.query(query_embeddings=[query_emb], n_results=min(k, total),
                               include=['documents', 'metadatas', 'distances'])
        rows = []
        for i in range(len(res['ids'][0])):
            row = {'id': res['ids'][0][i], 'document': res['documents'][0][i],
                   'metadata': res['metadatas'][0][i]}
            rows.append(_row_to_item(row, 1.0 - float(res['distances'][0][i])))
        return rows

    # 混合检索：ChromaDB 取候选 + 关键词分数融合（关键词只作重排信号，不进向量库）
    cand_n = min(max(k * 8, 20), total)
    res = collection.query(query_embeddings=[query_emb], n_results=cand_n,
                           include=['documents', 'metadatas', 'distances'])
    vec, mat = _keyword_index(chunks)
    q_text = expand_query(query) if expand else query
    kw = cosine_similarity(vec.transform([q_text]), mat)[0]
    key_to_pos = {c['key']: i for i, c in enumerate(chunks)}
    rows = []
    for i in range(len(res['ids'][0])):
        meta = res['metadatas'][0][i]
        emb_score = 1.0 - float(res['distances'][0][i])
        kw_score = float(kw[key_to_pos[meta['key']]]) if meta['key'] in key_to_pos else 0.0
        score = alpha * emb_score + (1 - alpha) * kw_score
        row = {'id': res['ids'][0][i], 'document': res['documents'][0][i],
               'metadata': meta}
        rows.append(_row_to_item(row, emb_score, kw_score) | {'score': score})
    rows.sort(key=lambda x: x['score'], reverse=True)
    return rows[:k]
