import argparse
import os

from doc_loader import DOC_DIR, doc_files, format_summary, load_chunks
from rag_offline import TEST_QUERIES

import embed_store as S


def main():
    parser = argparse.ArgumentParser(description='RAG 升级版：多格式切块 + Embedding + ChromaDB 持久化 + 检索测试')
    parser.add_argument('--rebuild', action='store_true', help='强制重建 ChromaDB 索引')
    parser.add_argument('--topk', type=int, default=3, help='返回前几个块，默认 3')
    parser.add_argument('--query', default=None, help='只查这一条，默认跑内置 12 道测试题')
    parser.add_argument('--mode', choices=('embedding', 'hybrid'), default='embedding',
                        help='embedding=纯向量检索；hybrid=向量+关键词混合（第 5 步优化用）')
    args = parser.parse_args()

    files = doc_files()
    if not files:
        print('docs 目录下没有找到文档: %s' % DOC_DIR)
        return

    fmts = format_summary()
    print('=' * 68)
    print('文档目录: %s' % DOC_DIR)
    print('共 %d 篇 / %d 种格式: %s' % (
        len(files), len(fmts), '、'.join('%s %d 篇' % (k, v) for k, v in fmts.items())))

    chunks = load_chunks()
    collection, built, manifest = S.get_collection(
        chunks, rebuild=args.rebuild, verbose=False)

    lens = [len(c['text']) for c in chunks]
    print('1. 文档解析 + 切块')
    print('   解析 %d 篇文档 -> 切出 %d 个块，长度 %d~%d 字，平均 %d 字' % (
        len(files), len(chunks), min(lens), max(lens), sum(lens) // len(lens)))

    if built:
        print('2. Embedding 向量化 + 3. 持久化到 ChromaDB：重新构建索引')
    else:
        print('2 & 3. Embedding 向量化 + ChromaDB 持久化：加载已有索引（%s 生成，跳过切块和 embedding 计算）'
              % manifest['built_at'])
    print('   向量模型: %s，本地 CPU 推理' % S.MODEL_NAME)
    print('   每块先拼上所属文档名再编码，向量做 L2 归一化')
    print('   ChromaDB collection: %s，向量数 %d，维度 %d，距离 cosine' % (
        S.COLLECTION_NAME, collection.count(), manifest['dim']))
    print('   存储目录: %s（%.1f KB）' % (S.CHROMA_DIR, S.collection_size() / 1024))

    print('-' * 68)
    mode_text = '纯 embedding 向量检索' if args.mode == 'embedding' else 'embedding 向量 + 关键词混合检索'
    print('4. 检索测试（%s，top_k=%d）' % (mode_text, args.topk))
    cases = [(args.query, None)] if args.query else TEST_QUERIES
    hit = 0
    for i, (query, gold) in enumerate(cases, 1):
        results = S.search(collection, query, chunks, k=args.topk,
                           hybrid=(args.mode == 'hybrid'))
        print('\n   Q%d: %s' % (i, query))
        if not results:
            print('       没有命中的块')
        for rank, item in enumerate(results, 1):
            snippet = item['text'].replace('\n', ' ').replace('#', '').strip()[:44]
            print('       %d. [%.3f] %s | #%s | %s...' % (
                rank, item['score'], item['source'], item['section'], snippet))
        if gold:
            top_source = results[0]['source'] if results else ''
            ok = top_source == gold
            hit += ok
            print('       期望来源 %s -> %s' % (gold, '命中' if ok else '未命中'))

    if not args.query:
        print('\n   来源命中率(Top1): %d/%d = %.1f%%' % (hit, len(cases), hit / len(cases) * 100))
    print('=' * 68)


if __name__ == '__main__':
    main()
