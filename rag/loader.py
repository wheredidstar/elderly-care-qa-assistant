# -*- coding: utf-8 -*-
"""知识库文档加载、解析与切块。

支持 md / txt / pdf / docx / html / csv / json 七种格式；
按小节切块（300–500 字滑窗，相邻块重叠约 80 字），块文本带 [文档名#小节名] 块头。
"""
import glob
import hashlib
import json
import os
import re

from doc_loader import FORMAT_NAME, SUPPORTED, parse_csv, parse_docx, parse_html, parse_markdown, parse_pdf, stem

from . import config as C

PUNCT = '。！？；\n'


def parse_json_doc(path):
    """知识库 JSON：{"标题": str, "小节": [{"标题": str, "正文": str 或 [str]}]}。"""
    data = json.load(open(path, encoding='utf-8'))
    title = data.get('标题', stem(path)) if isinstance(data, dict) else stem(path)
    sections = []
    if isinstance(data, dict) and isinstance(data.get('小节'), list):
        for item in data['小节']:
            if not isinstance(item, dict):
                continue
            head = str(item.get('标题', '未命名'))
            body = item.get('正文', '')
            if isinstance(body, list):
                body = '\n'.join(str(x) for x in body)
            body = str(body).strip()
            if body:
                sections.append((head, body))
    return title, sections


def parse_document(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.md', '.txt'):
        return parse_markdown(open(path, encoding='utf-8').read(), stem(path))
    if ext == '.docx':
        return parse_docx(path)
    if ext == '.pdf':
        return parse_pdf(path)
    if ext in ('.html', '.htm'):
        return parse_html(path)
    if ext == '.csv':
        return parse_csv(path)
    if ext == '.json':
        return parse_json_doc(path)
    raise ValueError('不支持的文件类型: %s' % ext)


def split_section(body, min_len=C.CHUNK_MIN, max_len=C.CHUNK_MAX, overlap=C.CHUNK_OVERLAP):
    """按 300–500 字滑窗切分小节正文，尽量在句末标点处断开。"""
    body = body.strip()
    if len(body) <= max_len:
        return [body] if body else []
    pieces = []
    start, n = 0, len(body)
    while start < n:
        end = min(start + max_len, n)
        if end < n:
            seg = body[start + min_len:end]
            idx = max(seg.rfind(ch) for ch in PUNCT)
            if idx >= 0:
                end = start + min_len + idx + 1
        piece = body[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    if len(pieces) > 1 and len(pieces[-1]) < 80:
        tail = pieces.pop()
        pieces[-1] = pieces[-1] + tail
    return pieces


def doc_files(knowledge_dir=None):
    """knowledge 目录下参与索引的文件（`_` 开头的来源清单等不参与检索）。"""
    kb = knowledge_dir or C.KNOWLEDGE_DIR
    files = []
    for ext in SUPPORTED:
        files += glob.glob(os.path.join(kb, '*' + ext))
    return sorted(p for p in files if not os.path.basename(p).startswith('_'))


def load_chunks(knowledge_dir=None):
    """解析 knowledge 目录，返回 (chunks, stats)。"""
    kb = knowledge_dir or C.KNOWLEDGE_DIR
    chunks, failures, files, sections_n = [], [], [], 0
    fmt_files, care_docs, care_chars, faq_n, faq_chars = {}, 0, 0, 0, 0
    for path in doc_files(kb):
        name = os.path.basename(path)
        ext = os.path.splitext(path)[1].lower()
        doc = stem(path)
        is_faq = (name == C.FAQ_FILE)
        try:
            title, sections = parse_document(path)
        except Exception as e:  # 单个文件解析失败跳过，不中断构建
            failures.append({'file': name, 'reason': '%s: %s' % (type(e).__name__, e)})
            continue
        files.append(name)
        fmt = FORMAT_NAME.get(ext, ext)
        fmt_files[fmt] = fmt_files.get(fmt, 0) + 1
        if is_faq:
            faq_n += len(sections)
        else:
            care_docs += 1
            care_chars += sum(len(body) for _, body in sections)
        for sec_title, body in sections:
            body = body.strip()
            if not body:
                continue
            sections_n += 1
            if is_faq:
                faq_chars += len(sec_title) + len(body)
                pieces = [body]
                if len(body) > C.FAQ_CHUNK_MAX:
                    pieces = split_section(body, 100, C.FAQ_CHUNK_MAX, 0)
            else:
                pieces = split_section(body)
            for i, piece in enumerate(pieces, 1):
                text = '[%s#%s] %s' % (doc, sec_title, piece)
                chunks.append({
                    'id': '%s#%s#%d' % (doc, sec_title, i),
                    'doc': doc, 'section': sec_title, 'seq': i,
                    'key': '%s#%s' % (doc, sec_title),
                    'source': name, 'format': fmt,
                    'kind': 'faq' if is_faq else 'doc',
                    'text': text,
                })
    stats = {
        'files': len(files),
        'docs': care_docs,
        'faq': faq_n,
        'formats': fmt_files,
        'sections': sections_n,
        'chunks': len(chunks),
        'care_chars': care_chars,
        'faq_chars': faq_chars,
        'failures': failures,
    }
    return chunks, stats


def fingerprint(knowledge_dir=None):
    """knowledge 目录指纹：相对路径 + 大小 + 修改时间 排序后取 SHA-256。"""
    kb = knowledge_dir or C.KNOWLEDGE_DIR
    items = []
    for path in doc_files(kb):
        st = os.stat(path)
        items.append('%s|%d|%d' % (os.path.basename(path), st.st_size, int(st.st_mtime)))
    return hashlib.sha256('\n'.join(items).encode('utf-8')).hexdigest()


if __name__ == '__main__':
    chunks, stats = load_chunks()
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    lens = [len(c['text']) for c in chunks]
    print('chunk 长度 %d~%d，平均 %.0f' % (min(lens), max(lens), sum(lens) / len(lens)))
