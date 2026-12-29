import logging
import os
from collections import defaultdict

import jieba
import numpy as np
from doc_loader import load_chunks
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

jieba.setLogLevel(logging.WARNING)

KS = (1, 3, 5)
MAIN_K = 3

# 评估集：问题，相关小节（文件名#小节名，可以有多个），题型
EVAL_SET = [
    ('校医院在哪儿？', ['05_急诊与夜间值班.md#值班电话与联系方式'], '改写'),
    ('普通门诊一年最多能报多少钱？', ['02_医保报销.md#校内门诊报销'], '改写'),
    ('半夜肚子疼去哪看？', ['05_急诊与夜间值班.md#夜间急诊时间'], '改写'),
    ('在宿舍突然胸口疼怎么办？', ['05_急诊与夜间值班.md#夜间急诊时间'], '改写'),
    ('夜里两点能看病吗？', ['05_急诊与夜间值班.md#夜间急诊时间'], '改写'),
    ('住院部探望病人几点去合适？', ['04_住院与转诊.md#探视与陪护规定'], '改写'),
    ('体检报告多久能拿？', ['03_体检与检验.md#检验报告领取时间'], '改写'),
    ('门诊几点开始挂号？', ['01_门诊就医流程.md#挂号时间与方式'], '基础'),
    ('门诊下午几点结束？', ['01_门诊就医流程.md#挂号时间与方式'], '基础'),
    ('医生开的化验单去哪里交钱？', ['01_门诊就医流程.md#就诊步骤'], '改写'),
    ('挂号费能报销吗？', ['02_医保报销.md#校内门诊报销'], '基础'),
    ('报销要等几个工作日？', ['02_医保报销.md#报销时间与材料'], '改写'),
    ('抽血是不是得饿着肚子？', ['03_体检与检验.md#空腹体检注意事项'], '改写'),
    ('体检能加做甲状腺彩超吗？', ['03_体检与检验.md#体检套餐与预约'], '改写'),
    ('体检在哪栋楼做？', ['03_体检与检验.md#体检套餐与预约'], '改写'),
    ('做手术要交多少押金？', ['04_住院与转诊.md#住院办理与押金'], '基础'),
    ('普通病房最多能陪几个人？', ['04_住院与转诊.md#探视与陪护规定'], '改写'),
    ('急诊收费能用现金吗？', ['05_急诊与夜间值班.md#夜间就诊提醒'], '基础'),
    ('晚上十点后从哪儿进医院大楼？', ['05_急诊与夜间值班.md#夜间急诊时间'], '改写'),
    ('急诊可以做清创缝合吗？', ['05_急诊与夜间值班.md#夜间急诊时间'], '基础'),
    ('做泌尿系B超需要憋尿吗？', ['06_检查项目须知.pdf#检查前准备'], '改写'),
    ('高血压慢病一次最多能开几天药？', ['07_药品领取与处方.docx#处方有效期与限量'], '改写'),
    ('医保断缴超过 3 个月有什么影响？', ['08_学生医保常见问题.html#断缴与补缴'], '改写'),
    ('口腔科在几楼？', ['09_科室与楼层导引.csv#口腔科'], '基础'),
    ('九价 HPV 疫苗多少钱？', ['10_疫苗接种安排.json#九价 HPV 疫苗'], '改写'),
    ('病房里能用热得快吗？', ['11_住院须知.txt#病房规定'], '改写'),
    ('抽血前要空腹多久，心电图在哪做？',
     ['06_检查项目须知.pdf#检查前准备', '06_检查项目须知.pdf#检查地点与取报告'], '多节'),
    ('取药窗口几点开，处方多久有效？',
     ['07_药品领取与处方.docx#取药窗口与时间', '07_药品领取与处方.docx#处方有效期与限量'], '多节'),
    ('住院押金交多少，陪护要办什么手续？',
     ['04_住院与转诊.md#住院办理与押金', '04_住院与转诊.md#探视与陪护规定'], '多节'),
    ('住院要带哪些东西，押金交多少，几点熄灯，能用电器吗？',
     ['11_住院须知.txt#住院携带物品', '04_住院与转诊.md#住院办理与押金',
      '04_住院与转诊.md#探视与陪护规定', '11_住院须知.txt#病房规定'], '多节'),
]

# 口语词 -> 文档里常用的书面词，查询时把这些词追加到原问题后面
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

BASE_CFG = dict(max_len=200, overlap=40, ngram=(1, 2), analyzer='char',
                sublinear=False, use_syn=False)

EXPERIMENTS = [
    ('A 基线 200/40 char(1,2)', BASE_CFG),
    ('B 切块 120 / 重叠 24', {**BASE_CFG, 'max_len': 120, 'overlap': 24}),
    ('C 切块 300 / 重叠 60', {**BASE_CFG, 'max_len': 300, 'overlap': 60}),
    ('D 重叠 0（200/0）', {**BASE_CFG, 'overlap': 0}),
    ('E 向量化 char(1,3)', {**BASE_CFG, 'ngram': (1, 3)}),
    ('F 向量化 jieba 词级', {**BASE_CFG, 'analyzer': 'word'}),
    ('G 同义词扩展', {**BASE_CFG, 'use_syn': True}),
]


def expand_query(query, use_syn=False):
    if not use_syn:
        return query
    extra = [words for key, words in SYNONYMS.items() if key in query]
    return query + (' ' + ' '.join(extra) if extra else '')


def build_index(chunks, cfg):
    texts = [c['text'] for c in chunks]
    if cfg['analyzer'] == 'word':
        vec = TfidfVectorizer(tokenizer=jieba.lcut, token_pattern=None, lowercase=False,
                              ngram_range=cfg['ngram'], sublinear_tf=cfg['sublinear'])
    else:
        vec = TfidfVectorizer(analyzer='char', ngram_range=cfg['ngram'],
                              sublinear_tf=cfg['sublinear'])
    return vec, vec.fit_transform(texts)


def retrieve(query, chunks, cfg, index, top_k=MAIN_K):
    vec, mat = index
    q = expand_query(query, cfg['use_syn'])
    scores = cosine_similarity(vec.transform([q]), mat)[0]
    order = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), chunks[i]) for i in order if scores[i] > 0]


def evaluate(cfg):
    chunks = load_chunks(cfg['max_len'], cfg['overlap'])
    index = build_index(chunks, cfg)
    key_to_ids = defaultdict(set)
    for c in chunks:
        key_to_ids[c['key']].add(c['id'])

    n = len(EVAL_SET)
    hit = {k: 0 for k in KS}
    recall = {k: 0.0 for k in KS}
    mrr = 0.0
    details = []

    for qi, (query, rel_keys, kind) in enumerate(EVAL_SET, 1):
        rel_ids = set()
        for rk in rel_keys:
            if rk not in key_to_ids:
                raise KeyError('评估集里的小节不存在: %s' % rk)
            rel_ids |= key_to_ids[rk]
        results = retrieve(query, chunks, cfg, index, max(KS))
        ids = [c['id'] for _, c in results]
        h = {k: any(i in rel_ids for i in ids[:k]) for k in KS}
        r = {k: len(set(ids[:k]) & rel_ids) / len(rel_ids) for k in KS}
        first = next((pos for pos, i in enumerate(ids[:MAIN_K], 1) if i in rel_ids), 0)
        for k in KS:
            hit[k] += h[k]
            recall[k] += r[k]
        if first:
            mrr += 1.0 / first
        details.append({
            'no': qi, 'query': query, 'kind': kind, 'rel_keys': rel_keys,
            'rel_n': len(rel_ids), 'ids': ids[:MAIN_K],
            'hit': h, 'recall': r, 'rank': first,
        })

    return {
        'chunks': len(chunks),
        'hit': {k: hit[k] / n for k in KS}, 'hit_n': hit,
        'recall': {k: recall[k] / n for k in KS},
        'mrr': mrr / n, 'n': n, 'details': details,
    }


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


if __name__ == '__main__':
    print('=' * 82)
    n_base = sum(1 for x in EVAL_SET if x[2] == '基础')
    n_multi = sum(1 for x in EVAL_SET if x[2] == '多节')
    print('评估集: %d 条（基础 %d / 改写 %d / 多节 %d），主指标 K=%d' % (
        len(EVAL_SET), n_base, len(EVAL_SET) - n_base - n_multi, n_multi, MAIN_K))
    print('Hit@K    = Top-K 里只要有一块属于相关小节，这道题就算命中；命中题数 / 总题数')
    print('Recall@K = Top-K 命中的相关块数 / 这道题全部相关块数，按题平均')
    print('MRR      = 第一个相关块在 Top-3 里排名的倒数，没找到记 0，按题平均')
    print('=' * 82)
    print('%-26s %4s  %8s  %8s  %8s  %10s  %6s' % (
        '方案', '块数', 'Hit@1', 'Hit@3', 'Hit@5', 'Recall@3', 'MRR'))
    print('-' * 82)

    rows = []
    for name, cfg in EXPERIMENTS:
        res = evaluate(cfg)
        rows.append((name, res))
        print('%-26s %4d  %7.1f%%  %7.1f%%  %7.1f%%  %9.1f%%  %6.3f' % (
            name, res['chunks'],
            res['hit'][1] * 100, res['hit'][3] * 100, res['hit'][5] * 100,
            res['recall'][3] * 100, res['mrr']))
    print('-' * 82)

    best_name, best_res = max(rows, key=lambda x: (x[1]['hit'][MAIN_K], x[1]['recall'][MAIN_K], x[1]['mrr']))
    print('选中的方案: %s' % best_name)

    base_name, base_res = rows[0]
    print_problems(base_res, '基线 A 未满分题目:')
    print_problems(best_res, '定稿 G 未满分题目:')
    print('=' * 82)
