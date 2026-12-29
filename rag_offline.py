import argparse
import os
import pickle
from datetime import datetime

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from doc_loader import DOC_DIR, doc_files, format_summary, load_chunks

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(BASE_DIR, 'rag_index.pkl')

# 检索测试题，第二个值是这道题应该命中的来源文档
TEST_QUERIES = [
    ('异地就医怎么报销？', '02_医保报销.md'),
    ('核酸检测多久能出结果？', '03_体检与检验.md'),
    ('空腹体检有哪些要求？', '03_体检与检验.md'),
    ('门诊几点开始挂号？', '01_门诊就医流程.md'),
    ('住院押金交多少？', '04_住院与转诊.md'),
    ('晚上突然不舒服去哪里看急诊？', '05_急诊与夜间值班.md'),
    ('做泌尿系B超需要憋尿吗？', '06_检查项目须知.pdf'),
    ('高血压慢病一次最多能开几天药？', '07_药品领取与处方.docx'),
    ('医保断缴超过3个月有什么影响？', '08_学生医保常见问题.html'),
    ('口腔科在几楼？', '09_科室与楼层导引.csv'),
    ('九价HPV疫苗多少钱？', '10_疫苗接种安排.json'),
    ('病房里能用热得快吗？', '11_住院须知.txt'),
]


def build_index(chunks):
    # 中文没空格，按单字 + 相邻两字组合切特征，不依赖分词库
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([c['text'] for c in chunks])
    return vectorizer, matrix


def save_index(path, vectorizer, matrix, chunks):
    with open(path, 'wb') as f:
        pickle.dump({
            'vectorizer': vectorizer,
            'matrix': matrix,
            'chunks': chunks,
            'built_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }, f)


def load_index(path):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return data['vectorizer'], data['matrix'], data['chunks'], data['built_at']


def index_stale(path):
    # 索引文件不存在，或者 docs 里有文档比索引新，就需要重建
    if not os.path.exists(path):
        return True
    built = os.path.getmtime(path)
    return any(os.path.getmtime(p) > built for p in doc_files())


def retrieve(query, vectorizer, matrix, chunks, top_k=3):
    q_vec = vectorizer.transform([query])
    scores = cosine_similarity(q_vec, matrix)[0]
    order = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), chunks[i]) for i in order if scores[i] > 0]


def main():
    parser = argparse.ArgumentParser(description='RAG 离线检索测试：多格式解析 + 切块 + TF-IDF + 检索')
    parser.add_argument('--rebuild', action='store_true', help='强制重建索引')
    parser.add_argument('--topk', type=int, default=3, help='返回前几个块，默认 3')
    parser.add_argument('--query', default=None, help='只查这一条，默认跑内置测试题')
    args = parser.parse_args()

    files = doc_files()
    if not files:
        print('docs 目录下没有找到文档: %s' % DOC_DIR)
        return

    fmts = format_summary()
    print('=' * 64)
    print('文档目录: %s' % DOC_DIR)
    print('共 %d 篇 / %d 种格式: %s' % (
        len(files), len(fmts), '、'.join('%s %d 篇' % (k, v) for k, v in fmts.items())))

    if args.rebuild or index_stale(INDEX_PATH):
        chunks = load_chunks()
        vectorizer, matrix = build_index(chunks)
        save_index(INDEX_PATH, vectorizer, matrix, chunks)
        print('1. 文档解析 + 切块 + 2. TF-IDF 向量化：重新构建索引')
    else:
        vectorizer, matrix, chunks, built_at = load_index(INDEX_PATH)
        print('1 & 2. 加载已有索引（%s 生成，跳过解析、切块和向量化）' % built_at)

    lens = [len(c['text']) for c in chunks]
    print('   解析 %d 篇文档 -> 切出 %d 个块，长度 %d~%d 字，平均 %d 字' % (
        len(files), len(chunks), min(lens), max(lens), sum(lens) // len(lens)))
    print('   TF-IDF 参数: analyzer=char, ngram_range=(1, 2)，词表维度 %d' % len(vectorizer.vocabulary_))
    print('   向量矩阵形状 %s，非零元素 %d 个' % (matrix.shape, matrix.nnz))

    print('-' * 64)
    print('3. 持久化')
    print('   %s 大小 %.1f KB' % (os.path.basename(INDEX_PATH), os.path.getsize(INDEX_PATH) / 1024))
    print('   路径: %s' % INDEX_PATH)
    print('   下次运行直接读它；改了 docs 或者想重算，加 --rebuild')

    print('-' * 64)
    print('4. 检索测试（top_k=%d）' % args.topk)
    cases = [(args.query, None)] if args.query else TEST_QUERIES
    hit = 0
    for i, (query, gold) in enumerate(cases, 1):
        results = retrieve(query, vectorizer, matrix, chunks, args.topk)
        print('\n   Q%d: %s' % (i, query))
        if not results:
            print('       没有命中的块')
        for rank, (score, chunk) in enumerate(results, 1):
            snippet = chunk['text'].replace('\n', ' ').replace('#', '').strip()[:46]
            print('       %d. [%.3f] %s | %s...' % (rank, score, chunk['source'], snippet))
        if gold:
            top_source = results[0][1]['source'] if results else ''
            ok = top_source == gold
            hit += ok
            print('       期望来源 %s -> %s' % (gold, '命中' if ok else '未命中'))

    if not args.query:
        print('\n   来源命中率(Top1): %d/%d = %.1f%%' % (hit, len(cases), hit / len(cases) * 100))
    print('=' * 64)


if __name__ == '__main__':
    main()
