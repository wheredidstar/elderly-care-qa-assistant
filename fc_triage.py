# -*- coding: utf-8 -*-
"""Function Calling 练习：校医院导诊主线（知识库 / 排班 / 挂号 / 报告 + 多轮记忆）。

结构按课上示例来：
    SYSTEM + TOOLS + TOOL_MAP + client.chat.completions.create()
    run_agent(user_msg, history=None) 里的 for step in range(6) 就是 ReAct 循环

四个工具：
    search_knowledge  把 RAG（ChromaDB + bge-small-zh）注册成工具
    query_schedule    查排班
    book_appointment  挂号
    query_report      查检查报告

两层记忆：
    短期  history 滑动窗口（只带最近 HISTORY_TURNS 条消息，默认 12 条 = 6 轮）
    长期  agent_memory.json（挂号成功后写入，跨会话有效）

在线 API（DashScope → DeepSeek）不可用时，自动改用 models 里下载好的
本地 Qwen2.5-3B-Instruct（GGUF 4bit），函数签名和循环逻辑完全不变。
"""

import argparse
import json
import os
import re
import time
from collections import Counter
from datetime import date as _date, datetime, timedelta

from openai import OpenAI

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_MODEL_CANDIDATES = (
    os.path.join(BASE_DIR, 'models', 'models', 'Qwen--Qwen2.5-3B-Instruct', 'snapshots', 'master'),
    os.path.join(BASE_DIR, 'models', 'models', 'Qwen--Qwen2.5-1.5B-Instruct', 'snapshots', 'master'),
)


def local_model_dir():
    for path in LOCAL_MODEL_CANDIDATES:
        if os.path.isdir(path):
            return path
    return None


def gguf_model_path():
    """models/gguf 下的 4bit GGUF（llama.cpp 用，比 transformers 版快很多）。"""
    root = os.path.join(BASE_DIR, 'models', 'gguf')
    if not os.path.isdir(root):
        return None
    hits = []
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if fn.lower().endswith('.gguf'):
                hits.append(os.path.join(dirpath, fn))
    hits.sort(key=lambda p: (0 if '3b' in os.path.basename(p).lower() else 1,
                             0 if 'q4_k_m' in os.path.basename(p).lower() else 1, p))
    return hits[0] if hits else None

WEEKDAYS = ('周一', '周二', '周三', '周四', '周五', '周六', '周日')
DEPT_LIST = ('呼吸内科', '消化内科', '心内科', '骨科', '皮肤科')

# ----------------------------- 模拟数据 -----------------------------

# 科室 -> 星期 -> [(时段, 医生, 职称, 号别, 费用, 诊室, 初始余号), ...]
# 皮肤科只在周一、周三、周五排班，周六停诊（用来演示停诊兜底）
SCHEDULE_TPL = {
    '呼吸内科': {
        '周一': [('上午', '王芳', '主任医师', '专家号', 30, '门诊楼2层205诊室', 6),
                 ('下午', '刘洋', '主治医师', '普通号', 10, '门诊楼2层206诊室', 12)],
        '周二': [('上午', '刘洋', '主治医师', '普通号', 10, '门诊楼2层206诊室', 15),
                 ('下午', '王芳', '主任医师', '专家号', 30, '门诊楼2层205诊室', 4)],
        '周三': [('上午', '王芳', '主任医师', '专家号', 30, '门诊楼2层205诊室', 8),
                 ('下午', '陈晨', '主治医师', '普通号', 10, '门诊楼2层207诊室', 10)],
        '周四': [('上午', '陈晨', '主治医师', '普通号', 10, '门诊楼2层207诊室', 14),
                 ('下午', '刘洋', '主治医师', '普通号', 10, '门诊楼2层206诊室', 9)],
        '周五': [('上午', '王芳', '主任医师', '专家号', 30, '门诊楼2层205诊室', 5),
                 ('下午', '陈晨', '主治医师', '普通号', 10, '门诊楼2层207诊室', 11)],
        '周六': [('上午', '刘洋', '主治医师', '普通号', 10, '门诊楼2层206诊室', 10)],
        '周日': [('上午', '陈晨', '主治医师', '普通号', 10, '门诊楼2层207诊室', 8)],
    },
    '消化内科': {
        '周一': [('上午', '赵敏', '主任医师', '专家号', 30, '门诊楼2层210诊室', 7),
                 ('下午', '周涛', '主治医师', '普通号', 10, '门诊楼2层211诊室', 13)],
        '周二': [('上午', '周涛', '主治医师', '普通号', 10, '门诊楼2层211诊室', 12),
                 ('下午', '赵敏', '主任医师', '专家号', 30, '门诊楼2层210诊室', 3)],
        '周三': [('上午', '赵敏', '主任医师', '专家号', 30, '门诊楼2层210诊室', 6),
                 ('下午', '周涛', '主治医师', '普通号', 10, '门诊楼2层211诊室', 9)],
        '周四': [('上午', '周涛', '主治医师', '普通号', 10, '门诊楼2层211诊室', 16),
                 ('下午', '赵敏', '主任医师', '专家号', 30, '门诊楼2层210诊室', 5)],
        '周五': [('上午', '赵敏', '主任医师', '专家号', 30, '门诊楼2层210诊室', 4),
                 ('下午', '周涛', '主治医师', '普通号', 10, '门诊楼2层211诊室', 12)],
        '周六': [('上午', '周涛', '主治医师', '普通号', 10, '门诊楼2层211诊室', 10)],
        '周日': [('上午', '赵敏', '主任医师', '专家号', 30, '门诊楼2层210诊室', 2)],
    },
    '心内科': {
        '周一': [('上午', '孙建', '主任医师', '专家号', 30, '门诊楼2层215诊室', 5)],
        '周三': [('上午', '李娜', '副主任医师', '专家号', 30, '门诊楼2层216诊室', 8),
                 ('下午', '孙建', '主任医师', '专家号', 30, '门诊楼2层215诊室', 4)],
        '周五': [('上午', '孙建', '主任医师', '专家号', 30, '门诊楼2层215诊室', 6),
                 ('下午', '李娜', '副主任医师', '专家号', 30, '门诊楼2层216诊室', 7)],
    },
    '骨科': {
        '周二': [('上午', '刘强', '主任医师', '专家号', 30, '门诊楼1层108诊室', 9),
                 ('下午', '陈磊', '主治医师', '普通号', 10, '门诊楼1层109诊室', 12)],
        '周四': [('上午', '陈磊', '主治医师', '普通号', 10, '门诊楼1层109诊室', 14),
                 ('下午', '刘强', '主任医师', '专家号', 30, '门诊楼1层108诊室', 5)],
        '周六': [('上午', '陈磊', '主治医师', '普通号', 10, '门诊楼1层108诊室', 11)],
    },
    '皮肤科': {
        '周一': [('上午', '吴婷', '副主任医师', '专家号', 30, '门诊楼3层302诊室', 8),
                 ('下午', '吴婷', '副主任医师', '专家号', 30, '门诊楼3层302诊室', 6)],
        '周三': [('上午', '吴婷', '副主任医师', '专家号', 30, '门诊楼3层302诊室', 10),
                 ('下午', '郑雪', '主治医师', '普通号', 10, '门诊楼3层303诊室', 15)],
        '周五': [('上午', '郑雪', '主治医师', '普通号', 10, '门诊楼3层303诊室', 13),
                 ('下午', '吴婷', '副主任医师', '专家号', 30, '门诊楼3层302诊室', 5)],
    },
}

# 检查报告：姓名 -> 报告列表
REPORTS = {
    '李明': [
        {'report_no': 'JY20261226-018', 'item': '血常规', 'date': '2026-12-26', 'status': '已出',
         'result': '白细胞 11.2×10^9/L（参考 3.5-9.5，偏高），中性粒细胞百分比 78%',
         'advice': '提示细菌感染可能，建议呼吸内科复诊'},
    ],
    '张伟': [
        {'report_no': 'CT20261227-006', 'item': '胸部CT', 'date': '2026-12-27', 'status': '已出',
         'result': '右肺下叶见 4mm 磨玻璃小结节，边界清',
         'advice': '建议呼吸内科复诊，3-6 个月后复查胸部 CT'},
    ],
    '王小雨': [
        {'report_no': 'US20261227-011', 'item': '腹部B超', 'date': '2026-12-27', 'status': '已出',
         'result': '胆囊壁毛糙，未见明显结石',
         'advice': '建议消化内科复诊'},
        {'report_no': 'JY20261227-022', 'item': '幽门螺杆菌呼气试验', 'date': '2026-12-27', 'status': '未出',
         'result': '结果未出，预计 2026-12-29 下午可取',
         'advice': '结果出来后再找医生解读'},
    ],
    '陈静': [
        {'report_no': 'ECG20261227-004', 'item': '心电图', 'date': '2026-12-27', 'status': '已出',
         'result': '窦性心律，大致正常',
         'advice': '如有心悸、胸闷，建议心内科随诊'},
        {'report_no': 'XR20261226-015', 'item': '膝关节X线', 'date': '2026-12-26', 'status': '已出',
         'result': '右膝未见明显骨折，考虑软组织损伤',
         'advice': '建议骨科复诊'},
    ],
}

# 剩余号源与挂号记录（内存里的，重跑脚本就恢复）
REMAINING = {}
for _dept, _week in SCHEDULE_TPL.items():
    for _wd, _rows in _week.items():
        for _r in _rows:
            REMAINING[(_dept, _wd, _r[0], _r[1])] = _r[6]

APPOINTMENTS = []
_APPT_SEQ = Counter()

# ----------------------------- 记忆（短期会话历史 + 长期文件） -----------------------------

MEMORY_FILE = os.path.join(BASE_DIR, 'agent_memory.json')
HISTORY_TURNS = 12          # 短期记忆最多带最近 12 条 user/assistant 消息


def load_memory():
    """读长期记忆：患者上次挂的科/医生/时间，跨进程保存在 agent_memory.json。"""
    try:
        with open(MEMORY_FILE, 'r', encoding='utf-8') as f:
            mem = json.load(f)
        return mem if isinstance(mem, dict) else {}
    except Exception:
        return {}


def save_memory(mem):
    try:
        tmp = MEMORY_FILE + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(mem, f, ensure_ascii=False, indent=2)
        os.replace(tmp, MEMORY_FILE)
    except Exception:
        pass


def memory_brief(mem=None):
    """压成一句话塞进 system prompt，让模型知道之前记住了什么。"""
    mem = load_memory() if mem is None else mem
    patients = mem.get('patients') or {}
    lines = []
    for name, info in patients.items():
        lines.append('%s：上次挂了%s %s（%s），%s，单号 %s' % (
            name, info.get('last_department', '?'), info.get('last_doctor', '?'),
            info.get('last_title', '?'), info.get('last_time_text', '?'),
            info.get('last_appointment_no', '?')))
    return '；'.join(lines) if lines else '暂无'


def remember_appointment(rec):
    """每次挂号成功后把患者信息写进长期记忆。"""
    mem = load_memory()
    patients = mem.setdefault('patients', {})
    patients[rec['patient']] = {
        'last_department': rec['department'],
        'last_doctor': rec['doctor'],
        'last_title': rec['title'],
        'last_session': rec['session'],
        'last_date': rec['date'],
        'last_time_text': rec['time_text'],
        'last_appointment_no': rec['appointment_no'],
    }
    mem['updated_at'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    save_memory(mem)
    print('  [记忆] 已写入 agent_memory.json：%s → %s %s（%s），单号 %s' % (
        rec['patient'], rec['department'], rec['doctor'], rec['time_text'], rec['appointment_no']))


def _clean_history(history):
    """只留 user/assistant 的文本轮次，工具调用过程不回灌，省 token 也不怕配对错。"""
    turns = []
    for item in (history or []):
        if isinstance(item, dict) and item.get('role') in ('user', 'assistant') and item.get('content'):
            turns.append({'role': item['role'], 'content': item['content']})
    return turns[-HISTORY_TURNS:]


def _history_with(history, user_msg, reply, used=None):
    turns = _clean_history(history)
    turns.append({'role': 'user', 'content': user_msg})
    turn = {'role': 'assistant', 'content': reply}
    if used:                                # 记下这轮已经调过哪些工具，下一轮继续有效
        turn['_used'] = sorted(set(used))
    turns.append(turn)
    return turns[-HISTORY_TURNS:]


# ----------------------------- 工具函数（返回字符串） -----------------------------

def _resolve_day(day_text):
    """把 今天/明天/后天/周X/YYYY-MM-DD 统一成 date，只接受今天起 7 天内。"""
    today = _date.today()
    raw = str(day_text or '').strip().replace('星期', '周')
    parts = [raw] + [p for p in re.split(r'[/、,，;；\s（）()\[\]【】]+', raw) if p and p != raw]
    for text in parts:
        text = re.sub(r'^(这|本|下)(?=周)', '', text)
        d = None
        if text in ('今天', '今日'):
            d = today
        elif text in ('明天', '明日'):
            d = today + timedelta(days=1)
        elif text in ('后天',):
            d = today + timedelta(days=2)
        elif re.fullmatch(r'周[一二三四五六日天]', text):
            ch = '日' if text[1] in ('日', '天') else text[1]
            d = today + timedelta(days=('一二三四五六日'.index(ch) - today.weekday()) % 7)
        else:
            try:
                d = datetime.strptime(text, '%Y-%m-%d').date()
            except ValueError:
                continue
        span = (d - today).days
        if 0 <= span <= 6:
            return d, ''
        return None, '只能查 %s 到 %s 这 7 天的排班' % (
            today.isoformat(), (today + timedelta(days=6)).isoformat())
    return None, '日期看不懂，请用 今天/明天/后天/周X 或 YYYY-MM-DD'


def _day_text(d):
    span = (d - _date.today()).days
    wd = WEEKDAYS[d.weekday()]
    if span == 0:
        return '今天（%s）' % wd
    if span == 1:
        return '明天（%s）' % wd
    if span == 2:
        return '后天（%s）' % wd
    return '%s（%s）' % (wd, d.isoformat())


def query_schedule(department, day):
    """查排班：某科室某天有哪些医生出诊、余号多少。"""
    d, err = _resolve_day(day)
    if d is None:
        return json.dumps({'ok': False, 'error': err}, ensure_ascii=False)
    dept = str(department).strip()
    if dept not in DEPT_LIST:
        return json.dumps({'ok': False, 'error': '校医院没有开设“%s”，可查科室：%s' % (
            dept, '、'.join(DEPT_LIST))}, ensure_ascii=False)
    wd = WEEKDAYS[d.weekday()]
    rows = SCHEDULE_TPL[dept].get(wd, [])
    out = {'ok': True, 'department': dept, 'date': d.isoformat(),
           'weekday': wd, 'day_text': _day_text(d)}
    if not rows:
        out['doctors'] = []
        out['note'] = '%s %s 停诊，当天没有排班' % (d.isoformat(), wd)
        return json.dumps(out, ensure_ascii=False)
    out['doctors'] = [{
        'doctor': doctor, 'title': title, 'session': session, 'type': kind,
        'fee': fee, 'room': room, 'remaining': REMAINING[(dept, wd, session, doctor)],
    } for session, doctor, title, kind, fee, room, _ in rows]
    return json.dumps(out, ensure_ascii=False)


def book_appointment(department, day, patient, doctor='', session=''):
    """挂号：按科室/日期/患者挂号，不指定医生就选余号最多的。"""
    d, err = _resolve_day(day)
    if d is None:
        return json.dumps({'ok': False, 'error': err}, ensure_ascii=False)
    dept = str(department).strip()
    if dept not in DEPT_LIST:
        return json.dumps({'ok': False, 'error': '校医院没有开设“%s”，可查科室：%s' % (
            dept, '、'.join(DEPT_LIST))}, ensure_ascii=False)
    patient = str(patient or '').strip()
    if not patient:
        return json.dumps({'ok': False, 'error': '缺少患者姓名'}, ensure_ascii=False)
    wd = WEEKDAYS[d.weekday()]
    rows = SCHEDULE_TPL[dept].get(wd, [])
    if not rows:
        return json.dumps({'ok': False, 'error': '%s %s %s 停诊，当天没有号源' % (
            d.isoformat(), wd, dept)}, ensure_ascii=False)
    cands = list(rows)
    if session:
        cands = [r for r in cands if r[0] == session]
        if not cands:
            return json.dumps({'ok': False, 'error': '%s %s 的排班只有 %s，请照排班选时段' % (
                dept, wd, '、'.join(r[0] for r in rows))}, ensure_ascii=False)
    if doctor:
        dname = re.sub(r'[（(].*?[）)]', '', str(doctor)).strip()
        hit = [r for r in cands if r[1] == dname or dname.startswith(r[1])]
        if not hit:
            return json.dumps({'ok': False, 'error': '%s %s %s 出诊医生是 %s，没有 %s' % (
                dept, wd, session or '当天', '、'.join(r[1] for r in cands), doctor)},
                ensure_ascii=False)
        cands = hit
    row = max(cands, key=lambda r: REMAINING[(dept, wd, r[0], r[1])])
    session_, doc, title, kind, fee, room, _ = row
    key = (dept, wd, session_, doc)
    if REMAINING[key] <= 0:
        return json.dumps({'ok': False, 'error': '%s %s %s %s 的号已挂满' % (
            d.isoformat(), dept, session_, doc)}, ensure_ascii=False)
    REMAINING[key] -= 1
    _APPT_SEQ[d.isoformat()] += 1
    appt_no = 'GH%s-%03d' % (d.strftime('%Y%m%d'), _APPT_SEQ[d.isoformat()])
    rec = {
        'ok': True, 'appointment_no': appt_no, 'patient': patient, 'department': dept,
        'doctor': doc, 'title': title, 'session': session_, 'date': d.isoformat(),
        'weekday': wd, 'day_text': _day_text(d),
        'time_text': '%s%s' % (_day_text(d), session_),
        'type': kind, 'fee': fee, 'room': room,
        'queue_no': '第 %d 号' % _APPT_SEQ[d.isoformat()],
        'note': '就诊当日请在自助机取号，提前 15 分钟到院，带身份证/就诊卡',
    }
    APPOINTMENTS.append(rec)
    remember_appointment(rec)
    return json.dumps(rec, ensure_ascii=False)


def query_report(patient, item=''):
    """查报告：按姓名查检查/检验报告，可选按项目名过滤。"""
    patient = str(patient or '').strip()
    if not patient:
        return json.dumps({'ok': False, 'error': '缺少患者姓名'}, ensure_ascii=False)
    if patient not in REPORTS:
        return json.dumps({'ok': False, 'error': '没有找到“%s”的检查记录（演示数据里有：%s）' % (
            patient, '、'.join(REPORTS))}, ensure_ascii=False)
    rows = REPORTS[patient]
    if item:
        hit = [r for r in rows if item in r['item'] or r['item'] in item]
        if not hit:
            return json.dumps({'ok': True, 'patient': patient, 'reports': [],
                               'note': '没有查到含“%s”的项目，现有报告：%s' % (
                                   item, '、'.join(r['item'] for r in rows))}, ensure_ascii=False)
        rows = hit
    return json.dumps({'ok': True, 'patient': patient, 'reports': rows}, ensure_ascii=False)


# ----------------------------- RAG 知识库（注册成 search_knowledge） -----------------------------

# 闸门一阈值沿用 rag_llm.py 的标定结果：域内问题 Top1 相似度基本 >= 0.65，
# 域外问题 <= 0.48；带业务关键词时放宽到 0.48。
RAG_GATE_SIM = 0.53
RAG_GATE_HINT_SIM = 0.48
RAG_HINTS = (
    '校医院', '医院', '门诊', '急诊', '挂号', '医保', '报销', '体检', '住院',
    '病房', '押金', '出院', '转诊', '疫苗', '接种', '科室', '药房', '取药',
    '处方', '药品', '化验', '检验', '抽血', 'B超', '心电图', '医生', '就诊',
    '看病', '病假', '发热', '发烧', '肚子疼', '胸口', '受伤', '缝合', '输液',
    '打针', '慢特病', '体检报告', '空腹', '楼层', '预约', '探视', '陪护',
)

_RAG_STATE = {}


def _rag_load():
    """懒加载 RAG 依赖：只在第一次调用 search_knowledge 时导入 torch/chromadb 并加载索引。"""
    if 'collection' not in _RAG_STATE:
        import embed_store as S
        from doc_loader import load_chunks
        chunks = load_chunks()
        collection, built, manifest = S.get_collection(chunks, rebuild=False, verbose=False)
        _RAG_STATE.update(S=S, chunks=chunks, collection=collection, built=built)
    return _RAG_STATE['S'], _RAG_STATE['collection'], _RAG_STATE['chunks']


def search_knowledge(query, top_k=3):
    """RAG 检索工具：查校医院知识库（docs/ 切块 + bge 向量），返回 top_k 个片段和出处。"""
    query = str(query or '').strip()
    if not query:
        return json.dumps({'ok': False, 'error': '缺少 query'}, ensure_ascii=False)
    try:
        S, collection, chunks = _rag_load()
        k = max(1, min(int(top_k or 3), 5))
        top = S.search(collection, query, chunks, k=1, hybrid=False)[0]
        sim = float(top['score'])
        hint = next((w for w in RAG_HINTS if w in query), None)
        passed = sim >= RAG_GATE_SIM or (hint is not None and sim >= RAG_GATE_HINT_SIM)
        if not passed:
            print('  [RAG] 未命中：Top1 相似度 %.3f < %.2f（%s#%s）' % (
                sim, RAG_GATE_SIM, top['source'], top['section']))
            return json.dumps({
                'ok': False, 'query': query,
                'error': '知识库里没有找到与“%s”直接相关的内容（Top1 相似度 %.3f，低于阈值 %.2f）' % (
                    query, sim, RAG_GATE_SIM),
            }, ensure_ascii=False)
        hits = S.search(collection, query, chunks, k=k, hybrid=True)
        out_hits = [{
            'rank': i,
            'source': h['source'],
            'section': h['section'],
            'score': round(float(h['score']), 3),
            'text': h['text'].strip(),
        } for i, h in enumerate(hits, 1)]
        print('  [RAG] 命中 %d 条：Top1 相似度 %.3f → %s#%s' % (
            len(out_hits), sim, out_hits[0]['source'], out_hits[0]['section']))
        return json.dumps({
            'ok': True, 'query': query, 'hits': out_hits,
            'note': '回答必须依据 hits 的内容，并在句末标注 [编号]（如 [1]）；hits 里没有的不要编',
        }, ensure_ascii=False)
    except Exception as e:
        return json.dumps({'ok': False, 'error': '知识库检索失败：%s: %s' % (
            type(e).__name__, e)}, ensure_ascii=False)


TOOL_MAP = {
    'search_knowledge': search_knowledge,
    'query_schedule': query_schedule,
    'book_appointment': book_appointment,
    'query_report': query_report,
}

# ----------------------------- 工具声明 tools -----------------------------

TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'search_knowledge',
            'description': '查校医院知识库（RAG）：门诊流程与时间、医保报销、体检检验、住院转诊、急诊值班、疫苗、科室楼层、取药、病假等事务问题。回答这类问题前必须先调用它。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'query': {'type': 'string', 'description': '用户关于校医院事务的问题或关键词，尽量保留原话'},
                    'top_k': {'type': 'integer', 'description': '返回片段数，1-5，默认 3'},
                },
                'required': ['query'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'query_schedule',
            'description': '查询某科室某天的排班和剩余号源，只能查今天起 7 天内。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'department': {'type': 'string', 'description': '科室：' + '/'.join(DEPT_LIST)},
                    'day': {'type': 'string', 'description': '填用户原话里的日期（如 明天/周二），不用换算'},
                },
                'required': ['department', 'day'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'book_appointment',
            'description': '预约挂号，返回挂号单号、医生、时间、诊室；doctor、session 照排班结果填，不填就选余号最多的。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'patient': {'type': 'string', 'description': '患者姓名'},
                    'department': {'type': 'string', 'description': '科室'},
                    'day': {'type': 'string', 'description': '就诊日期，同排班'},
                    'doctor': {'type': 'string', 'description': '医生姓名，取自排班'},
                    'session': {'type': 'string', 'enum': ['上午', '下午'], 'description': '时段'},
                },
                'required': ['patient', 'department', 'day'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'query_report',
            'description': '按姓名查检查报告，返回结果、状态和复诊建议。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'patient': {'type': 'string', 'description': '患者姓名'},
                    'item': {'type': 'string', 'description': '检查项目名，可不填'},
                },
                'required': ['patient'],
            },
        },
    },
]

# ----------------------------- 提示词 SYSTEM -----------------------------

SYSTEM_TMPL = """你是华中师范大学校医院导诊助手，只做导诊，不诊断、不开药；急症提醒立即去急诊或拨打 120。
今天是 {today}（{weekday}），排班只查今天起 7 天内。规则：
1. 查知识库、查排班、挂号、查报告都必须调用工具，不能凭记忆或常识编；第一步就调工具，不要先反问。
2. 校医院事务知识（医保报销、门诊时间与流程、体检检验、住院转诊、急诊值班、疫苗、科室楼层、取药、病假等）必须先调 search_knowledge；回答只依据返回的 hits，关键事实后标 [编号]（如 [1]），hits 里没有的不要编；ok=false 就如实说知识库没查到。
3. 要挂号且已有姓名：先 query_schedule，再 book_appointment；doctor、session 照排班结果，没说就选余号最多的，不要反问。
   day 参数直接填用户说的“明天/周二”这类原词，工具会自己换算，不要自己算成 YYYY-MM-DD。
4. 同一句话里既要问知识又要挂号（如“医保怎么报销？顺便帮我挂明天消化内科的号”）：先 search_knowledge 和 query_schedule，再 book_appointment；最终回答两块都要有：先写知识要点（带 [编号]），再给挂号结果。
5. 要查报告：调 query_report；报告建议复诊的，按建议科室查排班并帮用户挂号。
6. 工具返回 ok=false 或停诊时如实说明，并给出可选科室或日期。
7. 下方【长期记忆】是之前存下的挂号记录：用户只是问“上次挂的哪个科/哪位医生”，直接照【长期记忆】用文字回答，不要调用任何工具、不要重新挂号；用户说“按上次的”或没说科室但要挂号，再按记忆里的科室正常走查排班→挂号。
【长期记忆】{memory}
挂号成功时直接按下面格式回答（内容换成实际结果，不要带“导诊助手：”前缀）：
✅ 预约成功！信息如下：
- **患者**：张三
- **科室**：消化内科
- **医生**：周涛（主治医师）
- **时间**：明天（周二）上午
- **取号提示**：就诊当日请在自助机取号

温馨提醒：
- 就诊时请携带身份证/就诊卡，建议提前到院取号候诊。
- 如果症状突然加重，请立即前往急诊或拨打 120。"""


def system_prompt():
    today = _date.today()
    return (SYSTEM_TMPL.replace('{today}', today.isoformat())
            .replace('{weekday}', WEEKDAYS[today.weekday()])
            .replace('{memory}', memory_brief()))


# ----------------------------- 模型客户端（在线优先，本地兜底） -----------------------------

class _Function:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _ToolCall:
    def __init__(self, id, name, arguments):
        self.id = id
        self.type = 'function'
        self.function = _Function(name, arguments)


class _Message:
    def __init__(self, content='', tool_calls=None):
        self.role = 'assistant'
        self.content = content
        self.tool_calls = tool_calls or None


class _Choice:
    def __init__(self, message):
        self.message = message


class _Response:
    def __init__(self, message):
        self.choices = [_Choice(message)]


class _LocalCompletions:
    """把 Qwen2.5 包装成 client.chat.completions.create() 的样子。"""

    def __init__(self, model_dir):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.utils import logging as hf_logging
        hf_logging.disable_progress_bar()
        hf_logging.set_verbosity_error()
        torch.set_num_threads(max(4, os.cpu_count() or 4))
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.lm = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
        self.lm.eval()
        self.seq = 0

    @staticmethod
    def _as_dict(m):
        if isinstance(m, dict):
            return m
        d = {'role': getattr(m, 'role', 'assistant'), 'content': getattr(m, 'content', '') or ''}
        tcs = getattr(m, 'tool_calls', None)
        if tcs:
            d['tool_calls'] = [{
                'id': tc.id, 'type': 'function',
                'function': {'name': tc.function.name, 'arguments': tc.function.arguments},
            } for tc in tcs]
        if getattr(m, 'tool_call_id', None):
            d['tool_call_id'] = m.tool_call_id
        return d

    def create(self, model=None, messages=None, tools=None, temperature=0, **kwargs):
        msgs = [self._as_dict(m) for m in messages]
        prompt = self.tok.apply_chat_template(
            msgs, tools=tools, tokenize=False, add_generation_prompt=True)
        inputs = self.tok([prompt], return_tensors='pt')
        with self.torch.no_grad():
            out = self.lm.generate(**inputs, max_new_tokens=260, do_sample=False)
        text = self.tok.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

        # 正常的工具调用长这样：<tool_call>{"name": "...", "arguments": {...}}</tool_call>
        raws = [m.group(1).strip() for m in re.finditer(r'<tool_call>\s*(.*?)\s*</tool_call>', text, re.S)]
        if not raws:
            bare = re.sub(r'^```(?:json)?|```$', '', text.strip(), flags=re.M).strip()
            if bare.startswith('{') and '"name"' in bare and '"arguments"' in bare:
                raws = [bare]
        calls = []
        for raw in raws:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            if not isinstance(obj, dict) or 'name' not in obj:
                continue
            args = obj.get('arguments', {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            self.seq += 1
            calls.append(_ToolCall('call_local_%d' % self.seq, obj['name'],
                                   json.dumps(args, ensure_ascii=False)))
        content = re.sub(r'<tool_call>.*?</tool_call>', '', text, flags=re.S).strip()
        if calls and content == text.strip():
            content = ''
        return _Response(_Message(content, calls))


class _LocalChat:
    def __init__(self, completions):
        self.completions = completions


class LocalClient:
    def __init__(self, model_dir):
        self.chat = _LocalChat(_LocalCompletions(model_dir))


class _LlamaCompletions:
    """用 llama.cpp 跑 GGUF 量化模型，速度比 transformers 快，同样包成 OpenAI 风格。"""

    def __init__(self, model_path):
        from llama_cpp import Llama
        self.llm = Llama(model_path=model_path, n_ctx=4096, n_threads=16, verbose=False)
        self.seq = 0

    @staticmethod
    def _as_dict(m):
        if isinstance(m, dict):
            return m
        d = {'role': getattr(m, 'role', 'assistant'), 'content': getattr(m, 'content', '') or ''}
        tcs = getattr(m, 'tool_calls', None)
        if tcs:
            d['tool_calls'] = [{
                'id': tc.id, 'type': 'function',
                'function': {'name': tc.function.name, 'arguments': tc.function.arguments},
            } for tc in tcs]
        if getattr(m, 'tool_call_id', None):
            d['tool_call_id'] = m.tool_call_id
        return d

    def create(self, model=None, messages=None, tools=None, temperature=0, **kwargs):
        msgs = [self._as_dict(m) for m in messages]
        out = self.llm.create_chat_completion(
            messages=msgs, tools=tools, temperature=temperature,
            max_tokens=kwargs.get('max_tokens', 300))
        m = out['choices'][0]['message']
        content = (m.get('content') or '').strip()
        calls = []
        for tc in (m.get('tool_calls') or []):
            fn = tc.get('function') or {}
            args = fn.get('arguments', '{}')
            if isinstance(args, dict):
                args = json.dumps(args, ensure_ascii=False)
            self.seq += 1
            calls.append(_ToolCall(tc.get('id') or 'call_local_%d' % self.seq,
                                   fn.get('name', ''), args))
        if not calls:
            # llama.cpp 0.3.x 不会解析 Qwen 的 <tool_call>，这里从文本里取出来
            raws = [x.group(1).strip() for x in re.finditer(r'<tool_call>\s*(.*?)\s*</tool_call>', content, re.S)]
            if not raws:
                bare = re.sub(r'^```(?:json)?|```$', '', content, flags=re.M).strip()
                if bare.startswith('{') and '"name"' in bare and '"arguments"' in bare:
                    raws = [bare]
            for raw in raws:
                # llama.cpp 0.3.x 的 Qwen 模板会在 JSON 外面多包一层 { }，这里兼容几种情况
                cands = [raw]
                if raw.startswith('{'): cands.append(raw[1:])
                if raw.startswith('{') and raw.endswith('}'): cands.append(raw[1:-1])
                if raw.endswith('}'): cands.append(raw[:-1])
                obj = None
                for cand in cands:
                    try:
                        obj = json.loads(cand)
                        break
                    except Exception:
                        continue
                if not isinstance(obj, dict) or 'name' not in obj:
                    continue
                args = obj.get('arguments', {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                if not isinstance(args, dict):
                    args = {}
                self.seq += 1
                calls.append(_ToolCall('call_local_%d' % self.seq, obj['name'],
                                       json.dumps(args, ensure_ascii=False)))
            content = re.sub(r'<tool_call>.*?</tool_call>', '', content, flags=re.S).strip()
        return _Response(_Message(content, calls))


class LlamaClient:
    def __init__(self, model_path):
        self.chat = _LocalChat(_LlamaCompletions(model_path))


def _try_online(env_key, base_url, model):
    key = os.environ.get(env_key)
    if not key:
        print('[提示] 环境变量 %s 未设置，跳过 %s' % (env_key, model))
        return None
    try:
        c = OpenAI(api_key=key, base_url=base_url, timeout=30, max_retries=0)
        c.chat.completions.create(
            model=model, messages=[{'role': 'user', 'content': '只回复两个字：收到'}],
            temperature=0, max_tokens=8)
        return c, model, model
    except Exception as e:
        print('[提示] %s 调用失败（%s），换下一个模型' % (model, type(e).__name__))
        return None


def build_client(provider='auto'):
    """优先 DashScope → DeepSeek；都不行就用本地 Qwen2.5-3B。"""
    if provider in ('auto', 'dashscope'):
        got = _try_online('DASHSCOPE_API_KEY', 'https://dashscope.aliyuncs.com/compatible-mode/v1', 'qwen-flash')
        if got:
            return got
    if provider in ('auto', 'deepseek'):
        got = _try_online('DEEPSEEK_API_KEY', 'https://api.deepseek.com', 'deepseek-chat')
        if got:
            return got
    gguf = gguf_model_path()
    if provider == 'local' or gguf or local_model_dir():
        if gguf:
            print('[提示] 使用本地模型 Qwen2.5-3B-Instruct（GGUF 4bit，CPU 推理）')
            return LlamaClient(gguf), 'local', '本地 Qwen2.5-3B-Instruct'
        model_dir = local_model_dir()
        if model_dir:
            name = os.path.basename(os.path.dirname(os.path.dirname(model_dir))).split('--')[-1]
            print('[提示] 使用本地模型 Qwen2.5-%s（CPU 推理，会慢一些）' % name)
            return LocalClient(model_dir), 'local', '本地 Qwen2.5-%s' % name
    raise RuntimeError('没有可用的模型：请配置 DASHSCOPE_API_KEY / DEEPSEEK_API_KEY，或把本地模型放到 models/ 下')


# 模块级全局变量，和课上示例里的 client / MODEL / TOOLS 一一对应
client = None
MODEL = None
MODEL_LABEL = None


# ----------------------------- ReAct 循环（核心） -----------------------------

KNOWLEDGE_INTENT_HINTS = (
    '医保', '报销', '门诊', '急诊', '体检', '检验', '住院', '转诊', '疫苗',
    '接种', '楼层', '药房', '取药', '病假', '探视', '陪护', '流程',
    '几点', '空腹', '慢特病', '异地', '有效期', '自费',
)
# 只在用户明确要“帮我挂/预约一个号”时才算挂号意图，
# 避免把“门诊几点开始挂号？”这种问流程的句子误判成要挂号
_BOOK_RE = re.compile(
    r'(帮我|给我|帮忙|直接|顺便|再帮|请帮|我要|我想).{0,12}(挂|预约|约.{0,4}号)'
    r'|(把|将).{0,4}号.{0,3}挂|挂(上|一?个).{0,8}号')


def _next_nudge(user_msg, used):
    """模型中途停下反问时，按还缺哪一步补一句提醒，让它把工具调完。"""
    want_know = any(k in user_msg for k in KNOWLEDGE_INTENT_HINTS)
    want_book = bool(_BOOK_RE.search(user_msg))
    want_report = '报告' in user_msg
    steps = []
    if want_know and 'search_knowledge' not in used:
        steps.append('调用 search_knowledge 查知识库（query 填用户的问题）')
    if want_report and 'query_report' not in used:
        steps.append('调用 query_report 查报告（patient 填用户说的姓名）')
    if want_book and 'book_appointment' not in used:
        if 'query_schedule' not in used:
            steps.append('调用 query_schedule 查排班（科室和日期照用户原话），再调用 book_appointment 挂号')
        else:
            steps.append('调用 book_appointment 把号挂上（参数照排班结果，医生选余号最多的）')
    if steps:
        return '请继续调用工具，不要反问：' + '；'.join(steps) + '。'
    return None


def run_agent(user_msg, history=None, show_window=False):
    """一次导诊对话：模型要工具就执行并回填，直到给出最终回答（最多 6 轮）。
    返回 (最终回答, 新的会话历史)；history 传上一轮的返回值即可多轮接着聊。
    show_window=True 时打印本轮带入了多少条历史，用于验证记忆窗口。"""
    window = _clean_history(history)
    if show_window:
        first = ('；最早：' + window[0]['content'].replace('\n', ' ')[:20]) if window else ''
        print('  [记忆窗口] 本轮带入 %d 条历史 / 上限 %d 条（约 %d 轮）%s' % (
            len(window), HISTORY_TURNS, HISTORY_TURNS // 2, first))
    messages = [{'role': 'system', 'content': system_prompt()}]
    messages += window
    messages.append({'role': 'user', 'content': user_msg})
    shown = user_msg[3:].lstrip('：: ') if user_msg.startswith('患者：') else user_msg
    print('患者：%s' % shown)
    used = []
    for item in reversed(history or []):       # 上一轮查过排班，这轮接着挂号就不用重查
        if isinstance(item, dict) and item.get('role') == 'assistant':
            used = list(item.get('_used') or [])
            break
    nudges = 0

    for step in range(6):                      # 最多 6 轮工具调用，防死循环
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, temperature=0, max_tokens=300)
        msg = resp.choices[0].message
        if not msg.tool_calls:                 # 模型给出最终回答
            content = (msg.content or '').strip()
            if content.startswith('导诊助手：'):
                content = content[len('导诊助手：'):].lstrip()
            content = re.sub(r'\n+#\s*Tools\s*\n\{\s*\}\s*$', '', content).strip()
            # 小模型偶尔会把同一段挂号结果再抄一遍，只保留第一份
            key = '预约成功！信息如下'
            first = content.find(key)
            if first != -1:
                second = content.find(key, first + len(key))
                if second != -1:
                    cut = content.rfind('\n', 0, second)
                    content = content[:cut if cut > first else second].rstrip()
                    content = re.sub(r'\n+#\s*$', '', content).strip()
            nudge = _next_nudge(user_msg, used) if nudges < 2 else None
            if nudge:                          # 活还没干完，把半截回答记上、催它继续调工具
                messages.append({'role': 'assistant', 'content': content})
                messages.append({'role': 'user', 'content': nudge})
                nudges += 1
                continue
            print('导诊助手：%s' % content)
            return content, _history_with(history, user_msg, content, used)
        messages.append(msg)
        for tc in msg.tool_calls:              # 执行模型要求的工具
            fn = TOOL_MAP.get(tc.function.name)
            try:
                args = json.loads(tc.function.arguments or '{}')
            except Exception:
                args = {}
            print('  [工具调用] %s(%s)' % (tc.function.name, args))
            if fn is None:
                result = json.dumps({'ok': False, 'error': '没有这个工具：%s' % tc.function.name}, ensure_ascii=False)
            elif tc.function.name == 'book_appointment' and 'query_schedule' not in used:
                result = json.dumps({'ok': False, 'error': '挂号前必须先用 query_schedule 查排班，请先调用 query_schedule(department=..., day=...)'}, ensure_ascii=False)
            else:
                used.append(tc.function.name)
                try:
                    result = fn(**args)
                except TypeError as e:
                    result = json.dumps({'ok': False, 'error': '参数不对：%s' % e}, ensure_ascii=False)
            messages.append({'role': 'tool', 'tool_call_id': tc.id, 'content': result})
    print('导诊助手：工具调用超过 6 轮，已停止。')
    return '工具调用超过 6 轮，已停止。', _history_with(history, user_msg, '工具调用超过 6 轮，已停止。')


def build_cases():
    """导诊主线的 7 个案例：查排班、挂号、报告→排班→挂号、停诊兜底、没有这个科室、查知识库、三工具联动。"""
    return [
        '患者：小明，明天呼吸内科有哪些医生出诊？',
        '患者：张三，明天周二，消化内科，帮我挂号。',
        '患者：王小雨，帮我查一下检查报告；如果报告建议复诊，就按建议帮我挂明天消化内科的号。',
        '患者：陈静，这周六下午皮肤科有号吗？',
        '患者：李明，明天眼科有号吗？',
        '患者：校医院门诊几点开始挂号？',
        '患者：我是林小满，想了解学生医保在校医院门诊能报销多少，顺便帮我挂明天消化内科的号。',
    ]


def demo_short_term_memory():
    """短期记忆：同一个会话里把上一轮的 (user, assistant) 回填进 messages。"""
    print('-' * 72)
    print('【记忆演示 1】同一会话多轮：第 2 轮不再提姓名、科室、日期，靠会话历史接着说')
    history = []
    for i, q in enumerate([
        '患者：陈静，明天呼吸内科有号吗？',
        '患者：那直接帮我把号挂上吧，医生按排班选余号最多的。',
    ], 1):
        print('---- 第 %d 轮 ----' % i)
        _, history = run_agent(q, history=history)
        print()


def demo_long_term_memory():
    """长期记忆：新会话（history 为空）只靠 agent_memory.json 的内容回答。"""
    print('-' * 72)
    print('【记忆演示 2】新会话（history 为空）：只靠长期记忆文件 agent_memory.json 回答')
    print('（此时长期记忆：%s）' % memory_brief())
    for q in [
        '患者：张三之前是在哪个科看的病？是哪位医生？',
        '患者：那再帮张三按上次的科室挂一个后天的号。',
    ]:
        run_agent(q)
        print()


def demo_memory_window():
    """记忆窗口验证：同一会话真实多轮，观察第 1 轮信息在窗口内 / 滑出后的表现。"""
    print('-' * 72)
    print('【记忆演示 3】记忆窗口验证：窗口上限 %d 条消息（约 %d 轮），看真实多轮对话里何时忘' % (
        HISTORY_TURNS, HISTORY_TURNS // 2))
    first_q = '患者：周舟，帮我查一下明天呼吸内科有号吗？'
    turns = [first_q] + ['患者：谢谢。'] * 5 + [
        '患者：我最开始查的是哪个科室？',
        '患者：我最开始说的名字是什么？',
    ]
    history = []
    last = len(turns)
    for i, q in enumerate(turns, 1):
        print('---- 第 %d 轮 ----' % i)
        if i > 1:
            in_window = any(m.get('content') == first_q for m in _clean_history(history))
            print('  [窗口检查] 第 1 轮原话是否还在窗口内：%s' % ('是' if in_window else '否'))
        reply, history = run_agent(q, history=history, show_window=True)
        if i == last:
            recalled = '周舟' in reply
            print('  [验证结果] 窗口已滑出第 1 轮；第 %d 轮回答里%s“周舟” → %s' % (
                last, '仍然出现' if recalled else '没有出现',
                '仍在靠猜测/长期记忆回答' if recalled else '已不记得名字'))
        print()


def main():
    global client, MODEL, MODEL_LABEL, HISTORY_TURNS
    parser = argparse.ArgumentParser(description='Function Calling：校医院导诊主线（知识库/排班/挂号/报告 + 记忆窗口）')
    parser.add_argument('--query', default=None, help='只跑这一句；不填就跑 7 条内置案例 + 记忆演示')
    parser.add_argument('--provider', default='auto', choices=('auto', 'dashscope', 'deepseek', 'local'))
    parser.add_argument('--schema', action='store_true', help='只打印工具 JSON Schema 后退出')
    parser.add_argument('--reset-memory', action='store_true', help='清空长期记忆 agent_memory.json 再跑')
    parser.add_argument('--show-memory', action='store_true', help='只打印长期记忆文件内容后退出')
    parser.add_argument('--window', type=int, default=None, help='短期记忆窗口（消息条数，默认 12 = 6 轮）')
    parser.add_argument('--no-memory-demo', action='store_true', help='只跑基础案例，不跑记忆演示')
    parser.add_argument('--no-window-demo', action='store_true', help='跑记忆演示 1/2，跳过记忆窗口验证')
    args = parser.parse_args()

    if args.schema:
        print(json.dumps(TOOLS, ensure_ascii=False, indent=2))
        return
    if args.show_memory:
        print(json.dumps(load_memory(), ensure_ascii=False, indent=2))
        return
    if args.window:
        HISTORY_TURNS = max(2, int(args.window))
    if args.reset_memory and os.path.exists(MEMORY_FILE):
        os.remove(MEMORY_FILE)
        print('[记忆] 已清空长期记忆 agent_memory.json')

    t0 = time.time()
    client, MODEL, MODEL_LABEL = build_client(args.provider)
    today = _date.today()
    print('=' * 72)
    print('校医院导诊 Function Calling：4 个工具 + ReAct 循环 + 记忆（最近 %d 条历史 / agent_memory.json）'
          % HISTORY_TURNS)
    print('工具：search_knowledge（RAG 知识库）/ query_schedule / book_appointment / query_report')
    print('模型：%s' % MODEL_LABEL)
    print('今天：%s（%s），排班可查 %s ~ %s' % (
        today.isoformat(), WEEKDAYS[today.weekday()], today.isoformat(),
        (today + timedelta(days=6)).isoformat()))
    mem = load_memory()
    print('长期记忆：%s' % ('暂无（挂号成功后自动写入 agent_memory.json）'
                        if not mem.get('patients') else memory_brief(mem)))
    print('=' * 72)

    if args.query:
        run_agent(args.query)
        print('\n用时 %.1f 秒' % (time.time() - t0))
        return

    cases = build_cases()
    for q in cases:
        run_agent(q)
        print()
    if not args.no_memory_demo:
        demo_short_term_memory()
        demo_long_term_memory()
        if not args.no_window_demo:
            demo_memory_window()
    print('=' * 72)
    print('完成：%d 条基础案例%s，用时 %.1f 秒' % (
        len(cases),
        '' if args.no_memory_demo else ' + 记忆演示（短期多轮 / 长期记忆 / 记忆窗口验证）',
        time.time() - t0))
    print('本次成功挂号 %d 个：%s' % (
        len(APPOINTMENTS), '、'.join('%s %s %s %s' % (
            a['appointment_no'], a['patient'], a['department'], a['time_text']) for a in APPOINTMENTS)))
    print('=' * 72)


if __name__ == '__main__':
    main()
