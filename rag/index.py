# -*- coding: utf-8 -*-
"""ChromaDB 索引构建与混合检索。

集合：elderly_care_docs（512 维，cosine 距离）
检索：向量 Top-8 召回 → 关键词覆盖率打分 → 0.5/0.5 融合重排 → 同文档去重 → 阈值闸门 → Top-3
"""
import json
import os
import time
from datetime import datetime

import chromadb
import jieba

from . import config as C
from . import embedder
from .loader import fingerprint, load_chunks

# 口语说法 -> 书面概念（短语级，命中后不再按字切词），用于关键词得分
PHRASE_CONCEPTS = [
    ('解不出来', ('便秘', '排便')),
    ('喘不上气', ('呼吸困难', '气短')), ('喘不上来气', ('呼吸困难', '气短')),
    ('上不来气', ('呼吸困难', '气短')), ('喘不过气', ('呼吸困难', '气短')),
    ('胸口疼', ('胸痛', '心绞痛')), ('胸口痛', ('胸痛', '心绞痛')), ('心口疼', ('胸痛', '心绞痛')),
    ('胸口闷', ('胸闷', '胸痛')),
    ('睡不着', ('失眠', '睡眠')), ('睡不好', ('失眠', '睡眠')),
    ('脚肿', ('水肿', '脚肿')), ('腿肿', ('水肿',)),
    ('发烧', ('发热',)),
    ('屁股', ('臀部', '骶尾部', '坐骨')),
    ('压红', ('压红', '发红', '压疮')),
    ('揉', ('按摩',)),
    ('老呛', ('呛咳', '吞咽')), ('总呛', ('呛咳', '吞咽')), ('呛到', ('呛咳', '吞咽')),
    ('老醒', ('夜醒', '易醒')), ('吃盐', ('食盐', '盐')),
    ('往外跑', ('外出', '走失', '防走失', '出门')), ('想往外跑', ('外出', '走失', '防走失', '出门')),
    ('活着没意思', ('自杀', '活够了', '不想活', '不想拖累')), ('没意思', ('抑郁', '情绪低落', '自杀')),
    ('不想活', ('自杀', '120')), ('不睡觉', ('夜间不睡', '不睡', '入睡', '失眠')),
    ('拉不出来', ('便秘', '排便', '膳食纤维', '饮水')),
    ('好咽', ('吞咽', '食物性状', '糊状')), ('难咽', ('吞咽', '食物性状', '糊状')),
    ('走丢', ('走失', '110')), ('走失', ('走失', '110')),
    ('不认人', ('认错人', '失智')), ('糊涂', ('意识模糊', '失智')),
    ('记性', ('记忆', '失智')),
    ('血压高', ('高血压',)), ('血糖高', ('糖尿病', '血糖')), ('血糖低', ('低血糖',)),
    ('磨破', ('伤口', '破溃', '足部')), ('泡脚', ('泡脚', '洗脚')),
    ('摔跤', ('跌倒',)), ('摔倒', ('跌倒',)), ('滑倒', ('跌倒',)),
    ('好几种药', ('多重用药',)), ('几种药', ('多重用药',)),
    ('没力气', ('乏力',)), ('没劲', ('乏力',)),
    ('吃不下', ('食欲不振', '食欲')),
    ('噎住', ('噎食', '气道梗阻')), ('噎着', ('噎食', '气道梗阻')), ('卡住', ('噎食', '气道梗阻')),
    ('烫到', ('烫伤',)), ('拉肚子', ('腹泻',)),
    ('家庭医生', ('家庭医生', '签约')), ('签约', ('签约', '家庭医生')),
    ('服务', ('服务', '健康咨询', '随访', '转诊')),
    ('防走失', ('防走失', '走失', '手环', '卡片')),
]
PHRASE_CONCEPTS.sort(key=lambda x: -len(x[0]))
PHRASE_CONCEPTS = [(p, tuple(a)) for p, a in PHRASE_CONCEPTS]

# 词级同义词（书面词之间的等价替换）
WORD_CONCEPTS = {
    '降压药': ('降压药', '降压'),
    '降糖药': ('降糖药', '血糖'),
    '糖尿病': ('糖尿病', '血糖'), '高血压': ('高血压', '血压'),
    '晚上': ('夜间', '晚上', '睡前'), '夜里': ('夜间', '夜间急诊'),
    '卧床': ('卧床', '长期卧床'), '翻身': ('翻身', '体位'),
    '压疮': ('压疮', '压红', '受压'),
    '噎食': ('噎食', '气道梗阻'), '脑卒中': ('脑卒中', '中风', '口角歪斜'),
    '慢阻肺': ('慢阻肺', '呼吸'), '拍背': ('拍背', '叩背'),
    '足部': ('足部', '双脚', '脚部'), '检查': ('检查', '查看', '观察'),
    '就医': ('就医', '就诊', '医院'), '医院': ('医院', '就医'),
    '停药': ('停药', '停药换药'), '漏服': ('漏服', '忘记服药'),
    '起床': ('起床', '起身'), '跌倒': ('跌倒', '摔倒'),
    '饮食': ('饮食', '膳食'), '便秘': ('便秘', '排便'),
    '家属': ('家属', '照护者'), '照护': ('照护', '护理'),
    '胸口': ('胸骨后', '心前区', '胸痛', '胸口'),
}

STOPWORDS = set("""
的 了 吗 呢 啊 呀 吧 和 与 及 在 是 有 要 会 能 可以 怎么 怎么办 怎样 什么 哪些 哪种 多少 多久 多长 几 几点 几楼
老人 老年人 老年 爷爷 奶奶 家里 我家 一下 一个 这个 那个 这 那 他 她 我 你 我们 他们 请 问 请问 说 该 应该 需要 要不要 能不能
是不是 有没有 如果 但是 因为 所以 然后 还是 或者 以及 比较 很 太 都 也 就 还 又 已经 一直 总是 经常 有时 现在 今天 昨天
时候 后面 前面 上面 下面 一点 一些 出来 起来 下来 下去 上来 上去 过来 过去 马上 立刻 赶紧 必须 平时 一般 一次 一身 一块 一身
老头 老伴 老伴儿 最近 总说 让我 帮我 我想 我该 该做 不该 怎么弄 咋回事 回事 办法 渠道 有哪些 哪些 能不能 是不是
吃饭 睡觉 喝水 走路 坐着 躺着 站着 看着 说道 说 做 弄 搞 给 让 把 被 对 向 从 到 往 用 拿
后能 享受 厉害 难受 憋 一身 打 情况 该做 不该做 做才好 才好 好咽 老醒 吃盐 不能 不要 不会 不可以 咋办 不睡觉
""".split())

KEEP_SINGLE = set('盐糖药脚尿便摔呛噎烫肿晕疼痛喘痰咳烧瘫紫揉拉停汗' + '120')

_jieba_ready = False


def _jieba_init():
    global _jieba_ready
    if not _jieba_ready:
        jieba.setLogLevel(20)
        _jieba_ready = True


def query_concepts(query):
    """把问题拆成若干概念，每个概念是同义词元组；只要任一同义词出现在块中即算覆盖。"""
    q = query
    concepts, seen = [], set()
    for phrase, alts in PHRASE_CONCEPTS:
        if phrase in q:
            if alts[0] not in seen:
                concepts.append(alts)
                seen.add(alts[0])
            q = q.replace(phrase, ' ')
    _jieba_init()
    for tok in jieba.lcut(q):
        tok = tok.strip()
        if not tok or tok in STOPWORDS:
            continue
        if len(tok) == 1 and tok not in KEEP_SINGLE:
            continue
        alts = WORD_CONCEPTS.get(tok, (tok,))
        if alts[0] in seen:
            continue
        seen.add(alts[0])
        concepts.append(alts)
    return concepts


def keyword_score(query, doc_text):
    """关键词得分 = 问题概念在块正文中被覆盖的比例（不把块头 [文档名#小节名] 计入）。"""
    concepts = query_concepts(query)
    if not concepts:
        return 0.0
    body = doc_text.split('] ', 1)[1] if doc_text.startswith('[') and '] ' in doc_text else doc_text
    hit = sum(1 for alts in concepts if any(a in body for a in alts))
    return hit / float(len(concepts))


# ---------------- 索引构建 ----------------

def _write_collection(client, name, chunks):
    try:
        client.delete_collection(name)
    except Exception:
        pass
    collection = client.create_collection(name, metadata={'hnsw:space': 'cosine'})
    embeddings = embedder.encode([c['text'] for c in chunks])
    batch = 32
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        collection.add(
            ids=[c['id'] for c in part],
            embeddings=embeddings[i:i + batch].tolist(),
            documents=[c['text'] for c in part],
            metadatas=[{'doc': c['doc'], 'section': c['section'], 'seq': c['seq'],
                        'key': c['key'], 'source': c['source'], 'format': c['format']} for c in part],
        )
    return collection, embeddings


def build_index(force=True, verbose=True, knowledge_dir=None):
    """解析 knowledge → 编码 → 写入 ChromaDB（文档库 + FAQ 库）→ 写 manifest。"""
    t0 = time.time()
    chunks, stats = load_chunks(knowledge_dir)
    doc_chunks = [c for c in chunks if c['kind'] == 'doc']
    faq_chunks = [c for c in chunks if c['kind'] == 'faq']
    fp = fingerprint(knowledge_dir)

    os.makedirs(C.DATA_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=C.CHROMA_DIR)
    doc_col, doc_emb = _write_collection(client, C.COLLECTION_NAME, doc_chunks)
    faq_col, faq_emb = _write_collection(client, C.FAQ_COLLECTION_NAME, faq_chunks)
    manifest = {
        'built_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'collection': C.COLLECTION_NAME,
        'faq_collection': C.FAQ_COLLECTION_NAME,
        'embed_model': C.EMBED_MODEL_NAME,
        'dim': int(doc_emb.shape[1]),
        'chunks': len(doc_chunks),
        'faq_chunks': len(faq_chunks),
        'docs': stats['docs'],
        'faq': stats['faq'],
        'formats': stats['formats'],
        'care_chars': stats['care_chars'],
        'faq_chars': stats['faq_chars'],
        'fingerprint': fp,
        'failures': stats['failures'],
    }
    with open(C.MANIFEST_PATH, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    manifest['elapsed'] = time.time() - t0
    if verbose:
        print('护理文档 %d 篇（%s）→ 文档库 %d 块；FAQ %d 条 → FAQ 库 %d 块；编码 %d 维，耗时 %.1f 秒' % (
            stats['docs'], '、'.join('%s %d 篇' % (k, v) for k, v in sorted(stats['formats'].items())),
            len(doc_chunks), stats['faq'], len(faq_chunks), doc_emb.shape[1], manifest['elapsed']))
        print('已写入 ChromaDB: %s（collection=%s / %s）' % (C.CHROMA_DIR, C.COLLECTION_NAME, C.FAQ_COLLECTION_NAME))
    return doc_col, manifest


def load_index():
    """按 manifest 加载已有索引；没有或指纹不一致时抛错，提示重建。"""
    if not os.path.exists(C.MANIFEST_PATH):
        raise RuntimeError('索引不存在，请先执行: python -m rag.build_index')
    manifest = json.load(open(C.MANIFEST_PATH, encoding='utf-8'))
    if manifest.get('fingerprint') != fingerprint():
        raise RuntimeError('knowledge 目录内容已变化，请执行: python -m rag.build_index --force')
    client = chromadb.PersistentClient(path=C.CHROMA_DIR)
    return client.get_collection(C.COLLECTION_NAME), manifest


def load_faq_index():
    """加载 FAQ 库（100 条问答对，M3 查询工具使用）。"""
    manifest = json.load(open(C.MANIFEST_PATH, encoding='utf-8'))
    client = chromadb.PersistentClient(path=C.CHROMA_DIR)
    return client.get_collection(C.FAQ_COLLECTION_NAME), manifest


def get_collection(rebuild=False):
    """供应用调用：索引不存在或指纹变化时自动重建。"""
    if not rebuild and os.path.exists(C.MANIFEST_PATH):
        manifest = json.load(open(C.MANIFEST_PATH, encoding='utf-8'))
        if manifest.get('fingerprint') == fingerprint():
            client = chromadb.PersistentClient(path=C.CHROMA_DIR)
            try:
                return client.get_collection(C.COLLECTION_NAME), manifest, False
            except Exception:
                pass
    doc_col, manifest = build_index(verbose=False)
    return doc_col, manifest, True


# ---------------- 检索 ----------------

def search(query, collection=None, k=C.TOP_K, hybrid=True, gate=True):
    """混合检索。

    返回 {'hits': [...], 'low_confidence': bool, 'top_vec': float, 'top_fused': float, 'gate': str}
    每条 hit: {id, text, doc, section, vec, kw, score}
    gate 关闭时 low_confidence 恒为 False，仅返回打分与排序，用于阈值标定与评测。
    """
    if collection is None:
        collection, _ = load_index()
    qv = embedder.encode([query], is_query=True)[0].tolist()
    total = collection.count()
    n = min(max(C.CANDIDATE_N, k), total)
    res = collection.query(query_embeddings=[qv], n_results=n,
                           include=['documents', 'metadatas', 'distances'])
    rows = []
    for i in range(len(res['ids'][0])):
        meta = res['metadatas'][0][i]
        text = res['documents'][0][i]
        vec = 1.0 - float(res['distances'][0][i])
        kw = keyword_score(query, text) if hybrid else 0.0
        score = vec if not hybrid else C.ALPHA * vec + (1 - C.ALPHA) * kw
        rows.append({'id': res['ids'][0][i], 'text': text, 'doc': meta['doc'],
                     'section': meta['section'], 'vec': round(vec, 4),
                     'kw': round(kw, 4), 'score': round(score, 4)})
    rows.sort(key=lambda x: x['score'], reverse=True)

    # 同文档最多保留 MAX_PER_DOC 块，再取前 k 块
    picked, per_doc = [], {}
    for r in rows:
        if per_doc.get(r['doc'], 0) >= C.MAX_PER_DOC:
            continue
        picked.append(r)
        per_doc[r['doc']] = per_doc.get(r['doc'], 0) + 1
        if len(picked) >= k:
            break

    top_vec = rows[0]['vec'] if rows else 0.0
    top_fused = rows[0]['score'] if rows else 0.0
    reason = ''
    if gate:
        if not picked or top_vec < C.VEC_THRESHOLD:
            reason = 'vec'
        elif top_fused < C.FUSED_THRESHOLD:
            reason = 'fused'
    if reason:
        return {'hits': [], 'low_confidence': True, 'top_vec': top_vec,
                'top_fused': top_fused, 'gate': reason}
    return {'hits': picked, 'low_confidence': False, 'top_vec': top_vec,
            'top_fused': top_fused, 'gate': ''}


if __name__ == '__main__':
    import sys
    q = ' '.join(sys.argv[1:]) or '老人吃饭呛到怎么办'
    out = search(q)
    print('问题:', q)
    print('Top1 向量得分 %.4f，融合得分 %.4f，闸门: %s' % (out['top_vec'], out['top_fused'], out['gate'] or '通过'))
    for i, h in enumerate(out['hits'], 1):
        print('  [%d] %s  (vec=%.4f kw=%.4f fused=%.4f)' % (i, h['id'], h['vec'], h['kw'], h['score']))
        print('      %s' % h['text'][:80])
