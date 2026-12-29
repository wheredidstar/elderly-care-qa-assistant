import numpy as np

from doc_loader import load_chunks
import embed_store as S
import rag_eval as R

KS = (1, 3, 5)
MAIN_K = 3


def build_key_map(chunks):
    key_to_ids = {}
    for c in chunks:
        key_to_ids.setdefault(c['key'], set()).add(c['id'])
    return key_to_ids


def eval_ranked(ranked_ids, key_to_ids):
    n = len(R.EVAL_SET)
    hit = {k: 0 for k in KS}
    recall = {k: 0.0 for k in KS}
    mrr = 0.0
    details = []
    for qi, (ids, (query, rel_keys, kind)) in enumerate(zip(ranked_ids, R.EVAL_SET), 1):
        rel = set()
        for rk in rel_keys:
            if rk not in key_to_ids:
                raise KeyError('评估集里的小节不存在: %s' % rk)
            rel |= key_to_ids[rk]
        h = {k: any(i in rel for i in ids[:k]) for k in KS}
        r = {k: len(set(ids[:k]) & rel) / len(rel) for k in KS}
        first = next((p for p, i in enumerate(ids[:MAIN_K], 1) if i in rel), 0)
        for k in KS:
            hit[k] += h[k]
            recall[k] += r[k]
        if first:
            mrr += 1.0 / first
        details.append({
            'no': qi, 'query': query, 'kind': kind, 'rel_keys': rel_keys,
            'rel_n': len(rel), 'hit': h, 'recall': r, 'rank': first,
        })
    return {
        'hit': {k: hit[k] / n for k in KS},
        'recall': {k: recall[k] / n for k in KS},
        'mrr': mrr / n, 'details': details, 'n': n,
    }


def rank_from_scores(mat, ids):
    ranked = []
    for row in mat:
        order = np.argsort(row)[::-1][:max(KS)]
        ranked.append([ids[j] for j in order])
    return ranked


def print_problems(res, title):
    print('\n%s' % title)
    rows = [d for d in res['details'] if not d['hit'][MAIN_K] or d['recall'][MAIN_K] < 1]
    if not rows:
        print('  无，全部命中且召回完整')
        return
    for d in rows:
        print('  #%02d [%s] %s' % (d['no'], d['kind'], d['query']))
        print('      Hit@3=%s  Recall@3=%.2f  rank=%s  相关块=%d  相关节=%s' % (
            '是' if d['hit'][MAIN_K] else '否', d['recall'][MAIN_K],
            d['rank'] if d['rank'] else '-', d['rel_n'], '、'.join(d['rel_keys'])))


def main():
    print('=' * 86)
    n_base = sum(1 for x in R.EVAL_SET if x[2] == '基础')
    n_multi = sum(1 for x in R.EVAL_SET if x[2] == '多节')
    print('评估集: %d 条（基础 %d / 改写 %d / 多节 %d），主指标 K=%d' % (
        len(R.EVAL_SET), n_base, len(R.EVAL_SET) - n_base - n_multi, n_multi, MAIN_K))
    print('Hit@K    = Top-K 里只要有一块属于相关小节，这道题就算命中；命中题数 / 总题数')
    print('Recall@K = Top-K 命中的相关块数 / 这道题全部相关块数，按题平均')
    print('MRR      = 第一个相关块在 Top-3 里排名的倒数，没找到记 0，按题平均')
    print('=' * 86)

    chunks = load_chunks()
    ids = [c['id'] for c in chunks]
    key_to_ids = build_key_map(chunks)
    queries = [q for q, _, _ in R.EVAL_SET]

    # A：上一版 TF-IDF 基线
    tfidf_res = R.evaluate(R.BASE_CFG)

    # B/C/D：直接算 embedding 余弦相似度矩阵做消融
    c_plain = S.encode([c['text'] for c in chunks])
    c_doc = S.encode([S.chunk_embed_text(c) for c in chunks])
    q_plain = S.encode(queries, is_query=True, use_instruction=False)
    q_instr = S.encode(queries, is_query=True, use_instruction=True)

    res_b = eval_ranked(rank_from_scores(q_plain @ c_plain.T, ids), key_to_ids)
    res_c = eval_ranked(rank_from_scores(q_instr @ c_plain.T, ids), key_to_ids)
    res_d = eval_ranked(rank_from_scores(q_instr @ c_doc.T, ids), key_to_ids)

    # E：生产配置（ChromaDB 存的 doc-title embedding）+ 关键词混合重排
    collection, built, manifest = S.get_collection(chunks, verbose=False)
    ranked_e = []
    for q in queries:
        hits = S.search(collection, q, chunks, k=max(KS), hybrid=True)
        ranked_e.append([h['id'] for h in hits])
    res_e = eval_ranked(ranked_e, key_to_ids)

    rows = [
        ('A TF-IDF 基线（上一版）', tfidf_res),
        ('B Embedding 基线（原问题）', res_b),
        ('C Embedding + 检索指令', res_c),
        ('D Embedding + 文档名 + 指令', res_d),
        ('E 混合重排（0.5向量+0.5词）', res_e),
    ]
    print('%-30s %6s  %8s  %8s  %8s  %10s  %6s' % (
        '方案', '块数', 'Hit@1', 'Hit@3', 'Hit@5', 'Recall@3', 'MRR'))
    print('-' * 86)
    for name, res in rows:
        print('%-30s %6d  %7.1f%%  %7.1f%%  %7.1f%%  %9.1f%%  %6.3f' % (
            name, len(chunks),
            res['hit'][1] * 100, res['hit'][3] * 100, res['hit'][5] * 100,
            res['recall'][3] * 100, res['mrr']))
    print('-' * 86)

    print('选中的方案: E 混合重排（ChromaDB 向量 + 关键词重排，alpha=0.5）')
    print_problems(res_b, 'Embedding 基线 B 未满分题目:')
    print_problems(res_e, '定稿 E 未满分题目:')

    fixed = [d['no'] for d, e in zip(res_b['details'], res_e['details'])
             if (not d['hit'][MAIN_K] or d['recall'][MAIN_K] < 1)
             and (e['hit'][MAIN_K] and e['recall'][MAIN_K] == 1)]
    broke = [d['no'] for d, e in zip(res_b['details'], res_e['details'])
             if (d['hit'][MAIN_K] and d['recall'][MAIN_K] == 1)
             and (not e['hit'][MAIN_K] or e['recall'][MAIN_K] < 1)]
    print('\nE 相对 B: 修正 %d 题 %s，退步 %d 题 %s' % (
        len(fixed), fixed or '', len(broke), broke or ''))
    print('=' * 86)


if __name__ == '__main__':
    main()
