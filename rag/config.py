# -*- coding: utf-8 -*-
"""RAG 模块配置：路径与检索参数。"""
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KNOWLEDGE_DIR = os.path.join(BASE_DIR, 'knowledge')
DATA_DIR = os.path.join(BASE_DIR, 'data')
CHROMA_DIR = os.path.join(DATA_DIR, 'chroma_db')
MANIFEST_PATH = os.path.join(DATA_DIR, 'manifest.json')
EVAL_DIR = os.path.join(BASE_DIR, 'eval')

EMBED_MODEL_DIR = os.path.join(
    BASE_DIR, 'models', 'models', 'BAAI--bge-small-zh-v1.5', 'snapshots', 'master')
EMBED_MODEL_NAME = 'BAAI/bge-small-zh-v1.5 (512 维)'
QUERY_INSTRUCTION = '为这个句子生成表示以用于检索相关文章：'

COLLECTION_NAME = 'elderly_care_docs'
FAQ_COLLECTION_NAME = 'elderly_care_faq'
FAQ_FILE = 'FAQ_100条.md'

# 切块参数：300–500 字滑窗，相邻块重叠约 80 字
CHUNK_MIN = 300
CHUNK_MAX = 500
CHUNK_OVERLAP = 80
# FAQ 条目较短，单独按整条切块，不再拆分
FAQ_CHUNK_MAX = 500

# 检索参数
ALPHA = 0.5          # 融合得分 = 0.5 * 向量得分 + 0.5 * 关键词得分
CANDIDATE_N = 16     # ChromaDB 召回候选数
TOP_K = 3            # 最终返回块数
MAX_PER_DOC = 2      # 同一文档最多保留块数（与设计说明书一致）
VEC_THRESHOLD = 0.53  # Top1 向量相似度阈值（经过标定）
FUSED_THRESHOLD = 0.45  # Top1 融合得分阈值

# 回答可用率判定：Top-3 片段对参考答案要点的覆盖率阈值
POINT_COVERAGE_MIN = 0.6
