# -*- coding: utf-8 -*-
"""M2 知识库与检索评测：30 题检索、回答可用率、10 条超纲拒答与 0.53 阈值标定。

用法：python -m rag.evaluate
输出：eval/M2_评测结果.json，同时在控制台打印汇总表与逐题明细。
"""
import json
import os
import re
import sys
from collections import defaultdict

from . import config as C
from . import index as I
from .loader import load_chunks


def norm_scores(query, collection, k=C.TOP_K):
    """不设闸门的混合检索，返回原始结果用于评测与标定。"""
    return I.search(query, collection=collection, k=k, hybrid=True, gate=False)


def norm_text(s):
    return re.sub(r'\s+', '', s)


def point_coverage(evidence, key_points):
    ev = norm_text(evidence)
    total = len(key_points)
    hit = 0
    for alts in key_points:
        if any(norm_text(a) in ev for a in alts):
            hit += 1
    return hit / float(total) if total else 0.0


def evaluate_retrieval(items, collection, key_to_ids, k=C.TOP_K):
    details = []
    for it in items:
        rel_ids = set()
        for rk in it['rel_keys']:
            if rk not in key_to_ids:
                raise KeyError('评测集标注的小节不存在: %s（第 %d 题）' % (rk, it['no']))
            rel_ids |= key_to_ids[rk]
        out = norm_scores(it['query'], collection, k=k)
        hits = out['hits']
        ids = [h['id'] for h in hits]
        rank = next((p for p, i in enumerate(ids, 1) if i in rel_ids), 0)
        recall = len(set(ids) & rel_ids) / float(len(rel_ids))
        evidence = ' '.join(h['text'] for h in hits)
        coverage = point_coverage(evidence, it.get('key_points', []))
        accepted = not (out['top_vec'] < C.VEC_THRESHOLD or out['top_fused'] < C.FUSED_THRESHOLD)
        usable = bool(accepted and coverage >= C.POINT_COVERAGE_MIN and len(hits) > 0)
        details.append({
            'no': it['no'], 'kind': it['kind'], 'query': it['query'], 'rel_keys': it['rel_keys'],
            'top_vec': out['top_vec'], 'top_fused': out['top_fused'],
            'gate_pass': accepted, 'rank': rank, 'recall': round(recall, 3),
            'coverage': round(coverage, 3), 'usable': usable,
            'hits': [{'id': h['id'], 'doc': h['doc'], 'section': h['section'],
                      'vec': h['vec'], 'kw': h['kw'], 'score': h['score']} for h in hits],
            'evidence': evidence,
        })
    return details


def summary(details):
    n = len(details)
    hit1 = sum(1 for d in details if d['rank'] == 1) / float(n)
    hit3 = sum(1 for d in details if 1 <= d['rank'] <= 3) / float(n)
    mrr = sum((1.0 / d['rank']) if d['rank'] else 0.0 for d in details) / float(n)
    rec3 = sum(d['recall'] for d in details) / float(n)
    passed = sum(1 for d in details if d['gate_pass'])
    usable = sum(1 for d in details if d['usable'])
    gated_rank = sum(1 for d in details if d['gate_pass'] and 1 <= d['rank'] <= 3) / float(n)
    return {
        'n': n, 'hit@1': hit1, 'hit@3': hit3, 'mrr': mrr, 'recall@3': rec3,
        'gate_pass': passed, 'gate_pass_rate': passed / float(n),
        'hit@3_after_gate': gated_rank,
        'usable': usable, 'usable_rate': usable / float(n),
    }


def fmt_pct(x):
    return '%.1f%%' % (x * 100)


def main():
    os.makedirs(C.EVAL_DIR, exist_ok=True)
    chunks, stats = load_chunks()
    key_to_ids = defaultdict(set)
    for c in chunks:
        key_to_ids[c['key']].add(c['id'])
    collection, manifest = I.load_index()

    eval_set = json.load(open(os.path.join(C.EVAL_DIR, 'eval_set_30.json'), encoding='utf-8'))
    ood = json.load(open(os.path.join(C.EVAL_DIR, 'ood_10.json'), encoding='utf-8'))
    items = eval_set['items']

    print('=' * 86)
    print('老年人健康照护助手 —— M2 知识库与检索评测')
    print('知识库: 护理文档 %d 篇 + FAQ %d 条，%d 个块；模型 %s；索引构建于 %s' % (
        manifest['docs'], manifest['faq'], manifest['chunks'], manifest['embed_model'], manifest['built_at']))
    print('评测集: 30 题（基础 %d / 口语改写 %d / 多约束 %d）；超纲问题 %d 条' % (
        sum(1 for x in items if x['kind'] == '基础'),
        sum(1 for x in items if x['kind'] == '口语改写'),
        sum(1 for x in items if x['kind'] == '多约束'), len(ood['items'])))
    print('指标口径: Hit@K = Top-K 中任一块属于相关小节即命中；Recall@K = Top-K 命中的相关块 / 全部相关块；')
    print('          MRR = 第一个相关块排名的倒数（未命中记 0）；回答可用率 = 通过闸门且 Top-3 覆盖参考要点 ≥%d%% 的题目占比' % (
        int(C.POINT_COVERAGE_MIN * 100)))
    print('=' * 86)

    details = evaluate_retrieval(items, collection, key_to_ids)
    s = summary(details)

    # 1) 检索指标（未开闸门）
    print('\n一、检索指标（混合重排：0.5×向量 + 0.5×关键词，Top-3，未开闸门）')
    print('-' * 86)
    print('%-10s %4s  %8s  %8s  %8s  %8s' % ('题型', '题数', 'Hit@1', 'Hit@3', 'Recall@3', 'MRR'))
    print('-' * 86)
    for kind in ('基础', '口语改写', '多约束', None):
        sub = [d for d in details if (d['kind'] == kind if kind else True)]
        ss = summary(sub)
        print('%-10s %4d  %7s  %7s  %7s  %7.3f' % (
            kind or '全部', ss['n'], fmt_pct(ss['hit@1']), fmt_pct(ss['hit@3']),
            fmt_pct(ss['recall@3']), ss['mrr']))
    print('-' * 86)
    print('目标: Hit@3 ≥ 85.0%%  →  %s' % ('通过' if s['hit@3'] >= 0.85 else '未通过'))

    # 2) 阈值与回答可用率
    print('\n二、阈值过滤与回答可用率')
    print('-' * 86)
    print('闸门: Top1 向量得分 ≥ %.2f 且 Top1 融合得分 ≥ %.2f 才进入生成' % (
        C.VEC_THRESHOLD, C.FUSED_THRESHOLD))
    rejected = [d for d in details if not d['gate_pass']]
    print('通过闸门: %d/%d（%s）' % (s['gate_pass'], s['n'], fmt_pct(s['gate_pass_rate'])))
    print('被闸门误拒: %d 题%s' % (len(rejected), (' ' + '、'.join('#%02d' % d['no'] for d in rejected)) if rejected else ''))
    print('答案要点覆盖达标（≥%d%%）且通过闸门: %d/%d' % (
        int(C.POINT_COVERAGE_MIN * 100), s['usable'], s['n']))
    print('回答可用率 = %s  →  %s' % (fmt_pct(s['usable_rate']), '通过' if s['usable_rate'] >= 0.80 else '未通过'))
    low_cov = [d for d in details if d['coverage'] < C.POINT_COVERAGE_MIN]
    if low_cov:
        print('要点覆盖不足的题目: ' + '、'.join('#%02d(%.0f%%)' % (d['no'], d['coverage'] * 100) for d in low_cov))

    # 3) 超纲问题
    print('\n三、超纲与无关问题拒答（10 条）')
    print('-' * 86)
    ood_rows, ood_vec, ood_fused = [], [], []
    for it in ood['items']:
        out = norm_scores(it['query'], collection)
        rejected_ood = out['top_vec'] < C.VEC_THRESHOLD or out['top_fused'] < C.FUSED_THRESHOLD
        ood_rows.append({'no': it['no'], 'query': it['query'], 'top_vec': out['top_vec'],
                         'top_fused': out['top_fused'], 'rejected': rejected_ood,
                         'top1': out['hits'][0]['id'] if out['hits'] else ''})
        ood_vec.append(out['top_vec'])
        ood_fused.append(out['top_fused'])
    ood_rej = sum(1 for r in ood_rows if r['rejected'])
    print('拒答（低于阈值）: %d/%d = %s  →  %s' % (
        ood_rej, len(ood_rows), fmt_pct(ood_rej / len(ood_rows)), '通过' if ood_rej == len(ood_rows) else '未通过'))
    for r in ood_rows:
        print('  #%02d %-4s top1_vec=%.3f top1_fused=%.3f  %s  | %s' % (
            r['no'], '拒答' if r['rejected'] else '误答', r['top_vec'], r['top_fused'], r['query'], r['top1']))

    # 4) 阈值标定
    print('\n四、阈值标定（Top1 向量得分）')
    print('-' * 86)
    in_vec = [d['top_vec'] for d in details]
    in_min = min(in_vec)
    in_min_no = details[in_vec.index(in_min)]['no']
    low_ood_reject = 0.0
    print('域内 30 题: min %.3f（#%02d）  max %.3f' % (in_min, in_min_no, max(in_vec)))
    print('域外 10 题: min %.3f  max %.3f' % (min(ood_vec), max(ood_vec)))
    print('%-8s %14s %14s' % ('阈值', '域内通过率', '域外拒答率'))
    for t in [0.40, 0.45, 0.48, 0.50, 0.52, 0.53, 0.54, 0.55, 0.58, 0.60]:
        acc = sum(1 for v in in_vec if v >= t) / float(len(in_vec))
        rej = sum(1 for v in ood_vec if v < t) / float(len(ood_vec))
        mark = '  ← 选定' if abs(t - C.VEC_THRESHOLD) < 1e-9 else ''
        print('%-8.2f %13s %14s%s' % (t, fmt_pct(acc), fmt_pct(rej), mark))
    sep_lo, sep_hi = max(ood_vec), in_min
    if sep_hi > sep_lo:
        print('分离区间: 域外最高 %.3f < 阈值 ≤ 域内最低 %.3f，可选阈值区间 (%.3f, %.3f]；0.53 %s' % (
            sep_lo, sep_hi, sep_lo, sep_hi,
            '落在区间内，标定通过' if sep_lo < C.VEC_THRESHOLD <= sep_hi else '不在区间内，需要调整'))
    else:
        print('注意: 域内最低分 %.3f 不高于域外最高分 %.3f，阈值无法完全分离，需要优化知识库或评测集' % (sep_hi, sep_lo))

    # 5) 逐题明细
    print('\n五、逐题明细（Top-3 命中情况与要点覆盖）')
    print('-' * 86)
    for d in details:
        flag = '可用' if d['usable'] else '不可用'
        print('#%02d [%s] %s' % (d['no'], d['kind'], d['query']))
        print('    命中=%-2s rank=%s  Top1_vec=%.3f Top1_fused=%.3f  覆盖=%.0f%%  %s' % (
            '是' if d['rank'] else '否', d['rank'] if d['rank'] else '-', d['top_vec'], d['top_fused'],
            d['coverage'] * 100, flag))
        for i, h in enumerate(d['hits'], 1):
            mark = '★' if h['id'] in key_to_ids and any(h['id'] in key_to_ids[k] for k in d['rel_keys']) else ' '
            print('    %s[%d] %-46s vec=%.3f kw=%.3f fused=%.3f' % (mark, i, h['id'], h['vec'], h['kw'], h['score']))
    print('-' * 86)

    # 未通过题目汇总
    bad = [d for d in details if not (d['rank'] in (1, 2, 3) and d['usable'])]
    print('\n六、未通过题目（未命中 Top-3 或回答不可用）: %d 题' % len(bad))
    for d in bad:
        reasons = []
        if not (1 <= d['rank'] <= 3):
            reasons.append('相关小节未进入 Top-3')
        if not d['gate_pass']:
            reasons.append('被阈值误拒')
        if d['coverage'] < C.POINT_COVERAGE_MIN:
            reasons.append('Top-3 要点覆盖 %.0f%% 低于 %.0f%%' % (d['coverage'] * 100, C.POINT_COVERAGE_MIN * 100))
        print('  #%02d [%s] %s —— %s' % (d['no'], d['kind'], d['query'], '；'.join(reasons) or '其他'))

    result = {
        'evaluated_at': manifest.get('built_at'),
        'knowledge': {'docs': manifest['docs'], 'faq': manifest['faq'], 'chunks': manifest['chunks'],
                      'formats': manifest['formats'], 'care_chars': manifest['care_chars'],
                      'faq_chars': manifest['faq_chars']},
        'thresholds': {'vec': C.VEC_THRESHOLD, 'fused': C.FUSED_THRESHOLD,
                       'in_domain_vec_min': in_min, 'in_domain_vec_max': max(in_vec),
                       'ood_vec_min': min(ood_vec), 'ood_vec_max': max(ood_vec)},
        'retrieval': {k: round(v, 4) for k, v in s.items()},
        'ood': {'n': len(ood_rows), 'rejected': ood_rej,
                'reject_rate': round(ood_rej / float(len(ood_rows)), 4), 'rows': ood_rows},
        'details': [{k: v for k, v in d.items() if k != 'evidence'} for d in details],
    }
    out_path = os.path.join(C.EVAL_DIR, 'M2_评测结果.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print('\n结果已写入: %s' % out_path)
    print('=' * 86)
    ok = (s['hit@3'] >= 0.85 and s['usable_rate'] >= 0.80 and ood_rej == len(ood_rows)
          and sep_hi > sep_lo and sep_lo < C.VEC_THRESHOLD <= sep_hi)
    print('M2 验收: Hit@3 %s（≥85%%）、回答可用率 %s（≥80%%）、超纲拒答 %d/%d、阈值 0.53 标定 %s  →  %s' % (
        fmt_pct(s['hit@3']), fmt_pct(s['usable_rate']), ood_rej, len(ood_rows),
        '通过' if sep_lo < C.VEC_THRESHOLD <= sep_hi else '未通过', '全部通过' if ok else '存在未通过项'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
