# -*- coding: utf-8 -*-
"""生成老年人健康照护知识库文件（knowledge/）：36 篇护理文档 + 100 条 FAQ + 数据来源清单。

用法：python make_knowledge.py
输出：knowledge/ 目录，覆盖 md/txt/html/csv/json/pdf/docx 七种格式。
"""
import csv
import json
import os

from kb_content import DISCLAIMER, DOCS, FAQ, SOURCES, SYMPTOM_CSV

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KB_DIR = os.path.join(BASE_DIR, 'knowledge')


def write_md(title, sections, path):
    lines = ['# %s' % title, '']
    for head, paras in sections:
        lines.append('## %s' % head)
        lines.append('')
        for p in paras:
            lines.append(p)
            lines.append('')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines).rstrip() + '\n')


def write_txt(title, sections, path):
    write_md(title, sections, path)


def write_html(title, sections, path):
    from html import escape
    parts = ['<!DOCTYPE html>', '<html lang="zh-CN">', '<head><meta charset="utf-8"><title>%s</title></head>' % escape(title), '<body>']
    parts.append('<h1>%s</h1>' % escape(title))
    for head, paras in sections:
        parts.append('<h2>%s</h2>' % escape(head))
        for p in paras:
            parts.append('<p>%s</p>' % escape(p))
    parts.append('</body></html>')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(parts) + '\n')


def write_docx(title, sections, path):
    from docx import Document
    doc = Document()
    doc.add_heading(title, level=1)
    for head, paras in sections:
        doc.add_heading(head, level=2)
        for p in paras:
            doc.add_paragraph(p)
    doc.save(path)


def write_pdf(title, sections, path):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    font_path = r'C:\Windows\Fonts\simhei.ttf'
    pdfmetrics.registerFont(TTFont('KBHei', font_path))
    h1 = ParagraphStyle('h1', fontName='KBHei', fontSize=16, leading=24, spaceAfter=10)
    h2 = ParagraphStyle('h2', fontName='KBHei', fontSize=13, leading=20, spaceBefore=8, spaceAfter=4)
    body = ParagraphStyle('body', fontName='KBHei', fontSize=10.5, leading=17, spaceAfter=4)
    story = [Paragraph(title, h1)]
    for head, paras in sections:
        story.append(Paragraph('【%s】' % head, h2))
        for p in paras:
            story.append(Paragraph(p, body))
        story.append(Spacer(1, 6))
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm, title=title)
    doc.build(story)


def write_json(title, sections, path):
    data = {'标题': title, '小节': [{'标题': h, '正文': '\n'.join(ps)} for h, ps in sections]}
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_csv(spec, path):
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(spec['header'])
        for row in spec['rows']:
            w.writerow(row)


def write_faq(path):
    lines = ['# 老年人健康照护常见问题 100 条', '',
             '说明：以下问答根据本知识库护理文档整理，仅用于课程演示与健康教育，不构成诊疗建议。', '']
    for i, (q, a) in enumerate(FAQ, 1):
        lines.append('## %d. %s' % (i, q))
        lines.append('答：%s' % a)
        lines.append('')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines).rstrip() + '\n')


def write_sources(path):
    lines = ['# 数据来源清单', '',
             '本清单登记 knowledge 目录下老年人健康照护知识库文档与 FAQ 的资料来源、版本年份、获取途径与用途。'
             '所有内容均为公开资料整理改写，用于课程项目演示与科普，不构成诊疗建议。', '',
             '| 序号 | 来源机构 | 资料名称 / 版本 | 年份 | 获取途径 | 用途 |', '| --- | --- | --- | --- | --- | --- |']
    for i, (org, name, year, way, use) in enumerate(SOURCES, 1):
        lines.append('| %d | %s | %s | %s | %s | %s |' % (i, org, name, year, way, use))
    lines += ['', '## 许可与使用说明', '',
              '- 以上资料均为公开政策文件、公开指南摘要与健康教育科普内容，本项目仅作学习、整理与改写，不用于商业用途；',
              '- 指南中的具体数值、用药方案与诊疗标准请以正式发布的最新版本和医生意见为准；',
              '- 家庭医生签约与服务包数据为课程模拟数据，不代表任何社区卫生服务中心的真实服务安排；',
              '- 知识库文档和 FAQ 不包含真实患者个人信息，不包含处方剂量建议。', '',
              DISCLAIMER]
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    os.makedirs(KB_DIR, exist_ok=True)
    # 清理旧文件中本脚本管理的格式文件，避免残留过期文档
    for fn in os.listdir(KB_DIR):
        if os.path.splitext(fn)[1].lower() in ('.md', '.txt', '.html', '.csv', '.json', '.pdf', '.docx'):
            os.remove(os.path.join(KB_DIR, fn))

    writers = {'md': write_md, 'txt': write_txt, 'html': write_html, 'docx': write_docx,
               'pdf': write_pdf, 'json': write_json}
    total_chars = 0
    for d in DOCS:
        ext = '.' + d['fmt']
        path = os.path.join(KB_DIR, d['name'] + ext)
        writers[d['fmt']](d['title'], d['sections'], path)
        total_chars += sum(len(p) for _, ps in d['sections'] for p in ps)
        print('%-4s %s' % (d['fmt'], os.path.basename(path)))

    csv_path = os.path.join(KB_DIR, SYMPTOM_CSV['name'] + '.csv')
    write_csv(SYMPTOM_CSV, csv_path)
    total_chars += sum(len(''.join(r)) for r in SYMPTOM_CSV['rows'])
    print('csv  %s' % os.path.basename(csv_path))

    write_faq(os.path.join(KB_DIR, 'FAQ_100条.md'))
    write_sources(os.path.join(KB_DIR, '_来源清单.md'))

    n_docs = len(DOCS) + 1  # 含 CSV 速查表
    faq_chars = sum(len(q) + len(a) + 3 for q, a in FAQ)
    print('-' * 60)
    print('护理文档 %d 篇，正文约 %d 字；FAQ %d 条，约 %d 字；来源清单 1 份' % (
        n_docs, total_chars, len(FAQ), faq_chars))
    if len(FAQ) < 100:
        raise SystemExit('FAQ 不足 100 条: %d' % len(FAQ))


if __name__ == '__main__':
    main()
