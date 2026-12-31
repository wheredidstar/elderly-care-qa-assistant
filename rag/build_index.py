# -*- coding: utf-8 -*-
"""知识库索引构建命令行入口。

用法：
    python -m rag.build_index            # 知识库有变化时重建，无变化则复用
    python -m rag.build_index --force    # 强制重建
    python -m rag.build_index --check    # 只检查是否需要重建，不写入
"""
import argparse
import json
import os
import sys

from . import config as C
from . import index as I
from .loader import fingerprint, load_chunks


def check():
    chunks, stats = load_chunks()
    fp = fingerprint()
    manifest = None
    if os.path.exists(C.MANIFEST_PATH):
        manifest = json.load(open(C.MANIFEST_PATH, encoding='utf-8'))
    n_doc = sum(1 for c in chunks if c['kind'] == 'doc')
    n_faq = len(chunks) - n_doc
    fresh = bool(manifest and manifest.get('fingerprint') == fp
                 and manifest.get('chunks') == n_doc and manifest.get('faq_chunks') == n_faq)
    return chunks, stats, fp, manifest, fresh


def main():
    ap = argparse.ArgumentParser(description='构建老年人健康照护知识库索引')
    ap.add_argument('--force', action='store_true', help='强制重建索引')
    ap.add_argument('--check', action='store_true', help='只检查是否需要重建')
    args = ap.parse_args()

    chunks, stats, fp, manifest, fresh = check()
    print('=' * 72)
    print('知识库目录: %s' % C.KNOWLEDGE_DIR)
    n_doc = sum(1 for c in chunks if c['kind'] == 'doc')
    print('文档 %d 篇（%s），FAQ %d 条，小节 %d 个；文档库 %d 块 + FAQ 库 %d 块' % (
        stats['docs'], '、'.join('%s %d 篇' % (k, v) for k, v in sorted(stats['formats'].items())),
        stats['faq'], stats['sections'], n_doc, stats['chunks'] - n_doc))
    print('正文 %d 字（护理文档），FAQ %d 字；解析失败 %d 个%s' % (
        stats['care_chars'], stats['faq_chars'], len(stats['failures']),
        ('：' + '、'.join(f['file'] for f in stats['failures'])) if stats['failures'] else ''))
    print('目录指纹: %s' % fp[:16])
    print('=' * 72)

    if args.check:
        print('索引状态: %s' % ('最新，无需重建' if fresh else '需要重建（执行 python -m rag.build_index --force）'))
        return

    if fresh and not args.force:
        print('索引已是最新（built_at=%s，chunks=%d），复用现有索引。' % (
            manifest.get('built_at'), manifest.get('chunks')))
        return

    collection, manifest = I.build_index(force=True)
    print('重建完成: built_at=%s，chunks=%d，dim=%d，耗时 %.1f 秒' % (
        manifest['built_at'], manifest['chunks'], manifest['dim'], manifest['elapsed']))
    print('manifest: %s' % C.MANIFEST_PATH)


if __name__ == '__main__':
    sys.exit(main())
