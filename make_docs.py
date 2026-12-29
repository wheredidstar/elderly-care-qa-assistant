import csv
import json
import os

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOC_DIR = os.path.join(BASE_DIR, 'docs')

pdfmetrics.registerFont(TTFont('SimHei', r'C:\Windows\Fonts\simhei.ttf'))
H1 = ParagraphStyle('h1', fontName='SimHei', fontSize=16, leading=24, spaceAfter=10)
H2 = ParagraphStyle('h2', fontName='SimHei', fontSize=13, leading=20, spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle('body', fontName='SimHei', fontSize=10.5, leading=17, spaceAfter=4)


def make_pdf():
    path = os.path.join(DOC_DIR, '06_检查项目须知.pdf')
    sections = [
        ('检查前准备', [
            '抽血、腹部 B 超和幽门螺杆菌呼气试验要求空腹 8 小时以上，检查前一天晚上 10 点以后不要吃东西，可以少量喝白开水。',
            '泌尿系 B 超需要憋尿，检查前 1 小时喝 500 毫升水并且不要排尿。',
            '拍胸片要摘掉项链、金属纽扣和带钢圈的内衣，孕妇不能做胸片。',
            '做心电图前不要剧烈运动，休息 10 分钟再进诊室。',
        ]),
        ('检查地点与取报告', [
            '心电图在二楼东侧心电科做，当场取报告。',
            '腹部和泌尿系 B 超在二楼西侧超声科做，检查后 30 分钟在分诊台取报告。',
            '胸片在放射科一楼东侧拍，2 小时后在自助报告机打印。',
            '抽血在二楼检验中心，血常规 30 分钟到 1 小时出结果。',
        ]),
        ('特殊检查预约', [
            '胃镜和肠镜要提前三天到二楼内镜中心预约，检查当天需要一名家属陪同，无痛胃镜还要先做心电图和麻醉评估。',
            '增强 CT 要提前一天预约，检查前禁食 4 小时，并带上最近一周的肾功能化验单。',
            '检查当天如果发热或者咳嗽，需要先电话改约。',
        ]),
    ]
    story = [Paragraph('检查项目须知', H1)]
    for title, paras in sections:
        story.append(Paragraph('【%s】' % title, H2))
        for p in paras:
            story.append(Paragraph(p, BODY))
        story.append(Spacer(1, 6))
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm, title='检查项目须知')
    doc.build(story)
    print('written', path)


def make_docx():
    path = os.path.join(DOC_DIR, '07_药品领取与处方.docx')
    doc = Document()
    doc.add_heading('药品领取与处方', level=1)
    sections = [
        ('取药窗口与时间', [
            '药房在一楼大厅东侧，普通门诊取药窗口开放时间是每天 8:00 到 17:30。',
            '取药时出示电子缴费单和校园卡，叫号后到对应窗口领药。',
            '夜间 22:00 以后急诊患者需要用药，到急诊楼一层值班药房窗口取药，那里 24 小时有人值班。',
        ]),
        ('处方有效期与限量', [
            '普通门诊处方当天有效，过了当天需要重新挂号开方。',
            '普通疾病一次最多开 7 天用量，高血压、糖尿病等慢性病一次最多开 30 天用量，超量部分医保不报销。',
            '退药要在取药后 24 小时以内带着原发票和未拆封的药品到药房办理，拆封的药品原则上不退。',
        ]),
        ('外购药与自费药', [
            '校医院没有储备的药品，医生可以开外购处方，患者自行到定点药店购买。',
            '外购药费用先自己支付，回学校申请手工报销时需要带上外购处方、药店发票和药品明细清单。',
            '自费药不参与学校门诊报销，取药前医生会先告知价格并让患者签字确认。',
        ]),
    ]
    for title, paras in sections:
        doc.add_heading(title, level=2)
        for p in paras:
            doc.add_paragraph(p)
    doc.save(path)
    print('written', path)


def make_html():
    path = os.path.join(DOC_DIR, '08_学生医保常见问题.html')
    sections = [
        ('新生参保时间',
         '每年 9 月 1 日到 9 月 30 日集中办理新生参保缴费，医保待遇从当年 9 月 1 日开始，到次年 8 月 31 日结束。'
         '新生入学体检结束后，由班级统一收身份证复印件和参保回执，也可以自己在校园缴费平台交费，标准是每人每年 380 元。'),
        ('断缴与补缴',
         '医保断缴超过 3 个月，重新缴费后有 3 个月等待期，等待期内门诊和住院费用都不能报销。'
         '断缴 3 个月以内的，补缴以后从次月起恢复待遇。毕业当年 8 月 31 日之后停保，工作以后要由单位重新办理职工医保。'),
        ('门诊慢特病',
         '高血压、糖尿病、冠心病、慢性肾病等 12 种病可以申请门诊慢特病，申请时带二级以上医院的诊断证明和病历到医保办登记。'
         '审批通过后，门诊报销比例从 80% 提高到 85%，每个学年封顶 800 元。慢特病资格每年 9 月复审一次。'),
    ]
    html = ['<!DOCTYPE html>', '<html lang="zh-CN">', '<head>', '<meta charset="utf-8">',
            '<title>学生医保常见问题</title>', '</head>', '<body>', '<h1>学生医保常见问题</h1>']
    for title, body in sections:
        html += ['<h2>%s</h2>' % title, '<p>%s</p>' % body]
    html += ['</body>', '</html>']
    open(path, 'w', encoding='utf-8').write('\n'.join(html))
    print('written', path)


def make_csv():
    path = os.path.join(DOC_DIR, '09_科室与楼层导引.csv')
    rows = [
        ('科室', '位置', '楼层', '电话', '备注'),
        ('全科医学科', '门诊一楼东侧', '1', '027-8765-1100', '初诊分诊'),
        ('呼吸内科', '门诊一楼西侧', '1', '027-8765-1101', '咳嗽发热'),
        ('消化内科', '门诊一楼西侧', '1', '027-8765-1102', '反酸胃痛'),
        ('心内科', '门诊一楼东侧', '1', '027-8765-1103', '胸痛高血压'),
        ('外科诊室', '门诊二楼西侧', '2', '027-8765-1104', '换药拆线'),
        ('妇产科', '门诊二楼东侧', '2', '027-8765-1105', '早孕初诊'),
        ('口腔科', '门诊三楼西侧', '3', '027-8765-1106', '洁牙补牙'),
        ('眼科', '门诊三楼东侧', '3', '027-8765-1107', '验光配镜'),
        ('耳鼻喉科', '门诊二楼东侧', '2', '027-8765-1108', '鼻炎咽炎'),
        ('皮肤科', '门诊一楼北侧', '1', '027-8765-1109', '皮疹过敏'),
        ('换药室', '门诊一楼西侧', '1', '027-8765-1110', '外科换药拆线'),
        ('检验科', '二楼检验中心', '2', '027-8765-1111', '血常规生化'),
        ('放射科', '一楼东侧', '1', '027-8765-1112', '胸片CT'),
        ('超声科', '二楼西侧', '2', '027-8765-1113', 'B超彩超'),
        ('心电科', '二楼东侧', '2', '027-8765-1114', '心电图'),
        ('药房', '一楼大厅东侧', '1', '027-8765-1115', '取药窗口'),
        ('体检中心', '二楼体检中心', '2', '027-8765-1116', '体检报到'),
    ]
    with open(path, 'w', encoding='utf-8', newline='') as f:
        csv.writer(f).writerows(rows)
    print('written', path)


def make_json():
    path = os.path.join(DOC_DIR, '10_疫苗接种安排.json')
    data = {
        '标题': '疫苗接种安排',
        '接种地点': '门诊三楼预防保健科',
        '接种时间': '周一至周五下午 14:00 到 16:30',
        '疫苗': [
            {'名称': '流感疫苗', '价格': '98 元', '接种对象': '全校师生',
             '备注': '每年 10 月到 12 月接种，需要在公众号提前预约'},
            {'名称': '乙肝疫苗', '价格': '三针共 180 元', '接种对象': '乙肝抗体阴性的师生',
             '备注': '按 0、1、6 个月的程序接种'},
            {'名称': '九价 HPV 疫苗', '价格': '每针 1298 元', '接种对象': '9 到 45 岁女性',
             '备注': '带身份证和校园卡现场登记，先到先得'},
            {'名称': '狂犬疫苗', '价格': '按疗程收费', '接种对象': '被动物咬伤或抓伤的师生',
             '备注': '受伤后 24 小时内到接种门诊处理伤口并打第一针'},
        ],
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print('written', path)


def make_txt():
    path = os.path.join(DOC_DIR, '11_住院须知.txt')
    text = '''# 住院须知

## 住院携带物品
住院时请带好换洗衣服、防滑拖鞋、洗漱用品、水杯和充电器。贵重物品和大量现金不要带到病区，可以交给家属保管。需要陪护的提前在护士站登记，病房提供陪护床，每晚 5 元，早上 7 点前收起来。医院提供一日三餐订餐服务，可以在床头二维码上点餐。

## 病房规定
病房内禁止使用电饭锅、电热毯、热得快等大功率电器，也不能饮酒和吸烟。晚上 21:00 熄灯，探视时间结束后家属要离开病区。患者住院期间不能自行离院，特殊情况需要向主管医生请假并在护士站登记。早上 8:00 到 10:00 是查房时间，家属请先在走廊等候。

## 出院与复查
出院当天先找主管医生开出出院小结，再到住院部一楼结算窗口办理出院结算。出院后一般 1 周到 2 周回门诊复查，出院小结上会写明复查时间和需要空腹的项目。出院带药最多开 7 天，吃完以后到门诊挂号续开。复印病历要等出院 7 个工作日以后到病案室申请。
'''
    open(path, 'w', encoding='utf-8').write(text)
    print('written', path)


if __name__ == '__main__':
    make_pdf()
    make_docx()
    make_html()
    make_csv()
    make_json()
    make_txt()
