import csv
import glob
import json
import os
import re
from html.parser import HTMLParser

from docx import Document
from pypdf import PdfReader

SUPPORTED = ('.md', '.txt', '.docx', '.pdf', '.html', '.htm', '.csv', '.json')
FORMAT_NAME = {
    '.md': 'Markdown', '.txt': 'TXT', '.docx': 'Word', '.pdf': 'PDF',
    '.html': 'HTML', '.htm': 'HTML', '.csv': 'CSV', '.json': 'JSON',
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOC_DIR = os.path.join(BASE_DIR, 'docs')


def doc_files(doc_dir=None):
    doc_dir = doc_dir or DOC_DIR
    files = []
    for ext in SUPPORTED:
        files += glob.glob(os.path.join(doc_dir, '*' + ext))
    return sorted(files)


def stem(path):
    return re.sub(r'^\d+[_-]?', '', os.path.splitext(os.path.basename(path))[0])


def split_long(text, max_len=200, overlap=40):
    if len(text) <= max_len:
        return [text]
    pieces = []
    start = 0
    while start < len(text):
        piece = text[start:start + max_len].strip()
        if piece:
            pieces.append(piece)
        if start + max_len >= len(text):
            break
        start += max_len - overlap
    return pieces


def parse_markdown(text, fallback_title=''):
    """md / txt / html 转出的文本（# 一级、## 二级标题）统一按标题切节"""
    title = fallback_title
    sections = []
    cur_title = None
    cur = []

    def flush():
        if cur_title is not None:
            body = '\n'.join(cur).strip()
            if body:
                sections.append((cur_title, body))

    for line in text.splitlines():
        m = re.match(r'^(#{1,3})\s+(.*)$', line.strip())
        if m:
            level = len(m.group(1))
            head = m.group(2).strip()
            if level == 1 and cur_title is None and not cur:
                title = head or fallback_title
                continue
            flush()
            cur_title = head
            cur = []
        else:
            cur.append(line)
    flush()
    return title, sections


def parse_docx(path):
    doc = Document(path)
    title = stem(path)
    sections = []
    cur_title = None
    cur = []

    def flush():
        if cur_title is not None:
            body = '\n'.join(cur).strip()
            if body:
                sections.append((cur_title, body))

    for p in doc.paragraphs:
        text = p.text.strip()
        if not text:
            continue
        style = p.style.name if p.style is not None else ''
        if style == 'Title' or style.startswith('Heading'):
            if style == 'Title':
                level = 1
            else:
                tail = style.split()[-1]
                level = int(tail) if tail.isdigit() else 2
            if level == 1 and cur_title is None and not cur:
                title = text
                continue
            flush()
            cur_title = text
            cur = []
        else:
            cur.append(text)
    flush()
    return title, sections


def parse_pdf(path):
    reader = PdfReader(path)
    title = stem(path)
    sections = []
    cur_title = None
    cur = []
    got_title = False

    def flush():
        nonlocal cur
        if cur_title is not None:
            # pdf 抽出来的换行多是排版自动折行，直接接起来
            body = ''.join(line.strip() for line in cur).strip()
            if body:
                sections.append((cur_title, body))
        cur = []

    for page in reader.pages:
        text = page.extract_text() or ''
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            m = re.match(r'^【(.+?)】$', line)
            if m:
                flush()
                cur_title = m.group(1)
                cur = []
            elif not got_title and cur_title is None:
                title = line
                got_title = True
            else:
                cur.append(line)
    flush()
    return title, sections


class _HTMLToText(HTMLParser):
    BLOCKS = {'p', 'div', 'li', 'tr', 'br'}
    HEADS = {'h1': 1, 'h2': 2, 'h3': 3, 'h4': 4}

    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style', 'title'):
            self.skip += 1
        elif tag in self.HEADS:
            self.parts.append('\n' + '#' * self.HEADS[tag] + ' ')
        elif tag in self.BLOCKS:
            self.parts.append('\n')

    def handle_endtag(self, tag):
        if tag in ('script', 'style', 'title'):
            self.skip = max(0, self.skip - 1)
        elif tag in self.HEADS or tag in self.BLOCKS:
            self.parts.append('\n')

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(re.sub(r'\s+', ' ', data))


def parse_html(path):
    raw = open(path, encoding='utf-8').read()
    parser = _HTMLToText()
    parser.feed(raw)
    text = re.sub(r'[ \t]+', ' ', ''.join(parser.parts))
    text = re.sub(r'\n\s*\n+', '\n', text)
    return parse_markdown(text, stem(path))


def parse_csv(path):
    title = stem(path)
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.reader(f) if any(str(x).strip() for x in r)]
    if not rows:
        return title, []
    header = [x.strip() for x in rows[0]]
    sections = []
    for row in rows[1:]:
        row = [x.strip() for x in row]
        if not row[0]:
            continue
        body = '；'.join('%s：%s' % (header[i], row[i]) for i in range(1, min(len(header), len(row))) if row[i])
        sections.append((row[0], body))
    return title, sections


def parse_json(path):
    data = json.load(open(path, encoding='utf-8'))
    title = data.get('标题', stem(path)) if isinstance(data, dict) else stem(path)
    sections = []
    if isinstance(data, dict):
        meta = {k: v for k, v in data.items()
                if k != '标题' and not isinstance(v, (list, dict))}
        if meta:
            sections.append(('与'.join(meta.keys()),
                             '；'.join('%s：%s' % (k, v) for k, v in meta.items())))
        items = data.get('疫苗') if isinstance(data.get('疫苗'), list) else []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get('名称', '未命名'))
            body = '；'.join('%s：%s' % (k, v) for k, v in item.items() if k != '名称')
            sections.append((name, body))
        if not sections:
            for k, v in data.items():
                if k == '标题':
                    continue
                if isinstance(v, list):
                    for i, item in enumerate(v, 1):
                        sections.append(('%s%d' % (k, i), json.dumps(item, ensure_ascii=False)))
                else:
                    sections.append((k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)))
    elif isinstance(data, list):
        for i, item in enumerate(data, 1):
            sections.append((str(i), json.dumps(item, ensure_ascii=False) if not isinstance(item, str) else item))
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
        return parse_json(path)
    raise ValueError('不支持的文件类型: %s' % ext)


def load_chunks(max_len=200, overlap=40, doc_dir=None):
    doc_dir = doc_dir or DOC_DIR
    chunks = []
    for path in doc_files(doc_dir):
        title, sections = parse_document(path)
        source = os.path.basename(path)
        ext = os.path.splitext(path)[1].lower()
        for sec_title, body in sections:
            body = body.strip()
            if not body:
                continue
            text = '## %s\n\n%s' % (sec_title, body)
            if len(text) < 30:
                continue
            for i, piece in enumerate(split_long(text, max_len, overlap), 1):
                chunks.append({
                    'id': '%s#%s#%d' % (source, sec_title, i),
                    'source': source,
                    'format': ext,
                    'title': '%s %s' % (title, sec_title),
                    'section': sec_title,
                    'key': '%s#%s' % (source, sec_title),
                    'text': piece,
                })
    return chunks


def format_summary(doc_dir=None):
    doc_dir = doc_dir or DOC_DIR
    counts = {}
    for path in doc_files(doc_dir):
        ext = os.path.splitext(path)[1].lower()
        name = FORMAT_NAME.get(ext, ext)
        counts[name] = counts.get(name, 0) + 1
    return counts


def main():
    counts = format_summary()
    files = doc_files()
    print('文档目录: %s' % DOC_DIR)
    print('共 %d 篇 / %d 种格式: %s' % (
        len(files), len(counts), '、'.join('%s %d 篇' % (k, v) for k, v in counts.items())))
    print('-' * 64)
    for path in files:
        ext = os.path.splitext(path)[1].lower()
        title, sections = parse_document(path)
        chars = sum(len(b) for _, b in sections)
        print('%-28s %-9s 标题: %-20s 小节: %2d 字数: %d' % (
            os.path.basename(path), FORMAT_NAME.get(ext, ext), title, len(sections), chars))
    print('-' * 64)
    chunks = load_chunks()
    lengths = [len(c['text']) for c in chunks]
    print('切块总数: %d，单块长度 %d~%d 字，平均 %.0f 字' % (
        len(chunks), min(lengths), max(lengths), sum(lengths) / len(lengths)))


if __name__ == '__main__':
    main()
