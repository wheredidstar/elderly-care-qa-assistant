# -*- coding: utf-8 -*-
"""4 个工具：JSON Schema、参数校验与执行（设计 6.3 工具定义、7.1 工具调用接口）。

统一返回结构：{"ok": bool, "data": 任意, "message": 给用户看的说明, "hint": 给模型的下一步提示, "error_code": ""}
"""
import csv
import json
import os

from . import config as C
from . import dates, store


def result(ok, data=None, message='', hint='', error_code=''):
    return {'ok': bool(ok), 'data': data, 'message': message, 'hint': hint,
            'error_code': '' if ok else error_code}


# ----------------------------- JSON Schema -----------------------------

TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'query_care_knowledge',
            'description': '检索老年人护理知识库。用户询问护理方法、症状照护、饮食起居、用药常识等知识性问题时，必须先调用本工具，再依据返回的片段回答。返回最相关的 3 个知识片段。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'query': {'type': 'string', 'description': '用户问题原文，1-500 字。例如：老人吃饭老呛怎么办'},
                    'top_k': {'type': 'integer', 'description': '可选，向量召回数量，3-20，默认 8；重排后仍返回前 3 块'},
                },
                'required': ['query'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'query_family_doctor',
            'description': '按社区和服务包查询家庭医生团队、坐诊时间、联系电话、服务包内容与签约材料。用户问家庭医生、社区医生、签约服务时调用。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'community': {'type': 'string', 'description': '社区名称，例如：和平里社区、朝阳门社区、幸福里社区。用户没说时用当前档案社区'},
                    'service': {'type': 'string', 'enum': ['hypertension', 'diabetes', 'general'],
                                'description': '服务包类型：hypertension=高血压，diabetes=糖尿病，general=一般签约；不传返回该社区全部团队'},
                },
                'required': ['community'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'create_followup_reminder',
            'description': '为被照护者创建一条复诊、复查或体检提醒并保存。用户说“记一下”“帮我记”“提醒我”“安排复诊”时调用。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'patient': {'type': 'string', 'description': '被照护者称呼，只能是档案中的“奶奶”或“爷爷”'},
                    'item': {'type': 'string', 'description': '复诊项目，1-50 字，例如：复查血压、内分泌科复诊、复查血糖'},
                    'date': {'type': 'string', 'description': '复诊日期，必须换算成 YYYY-MM-DD 格式，例如 2027-01-06；范围是今天起 30 天内'},
                    'advance_days': {'type': 'integer', 'description': '提前几天提醒，1-7，默认 1'},
                    'note': {'type': 'string', 'description': '备注，0-50 字，例如：带医保卡和化验单'},
                },
                'required': ['patient', 'item', 'date'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'query_followup_reminders',
            'description': '查询被照护者已有的复诊提醒列表（提醒编号、项目、日期、状态）。用户问“有什么复诊安排”“之前记了哪些提醒”，或者要改期之前，必须先调用本工具。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'patient': {'type': 'string', 'description': '被照护者称呼，可选；不传默认当前被照护者“奶奶”'},
                    'status': {'type': 'string', 'enum': ['pending', 'done', 'expired'],
                               'description': '可选，按状态筛选：pending 待完成，done 已完成，expired 已过期'},
                },
                'required': [],
            },
        },
    },
]


# ----------------------------- 参数小工具 -----------------------------

def _strip(v):
    return v.strip() if isinstance(v, str) else ('' if v is None else str(v).strip())


def _as_int(v, default=None):
    if v is None or v == '':
        return default
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v == int(v):
        return int(v)
    s = str(v).strip()
    if s.lstrip('-').isdigit():
        return int(s)
    return None


def validate_required(name, args):
    """检查必填参数是否存在且非空（设计 6.3 算法（三））。"""
    for t in TOOLS:
        fn = t['function']
        if fn['name'] != name:
            continue
        for key in fn['parameters'].get('required', []):
            if key not in args or _strip(args.get(key)) == '':
                return result(False, None, '参数错误：缺少必填参数 %s' % key,
                              '请补全 %s 后重新调用 %s' % (key, name), 'INVALID_ARGS')
    return None


# ----------------------------- 工具实现 -----------------------------

def query_care_knowledge(args, ctx):
    query = _strip(args.get('query'))
    if not query or len(query) > 500:
        return result(False, None, '参数错误：query 为空或超过 500 字',
                      '请传入 1-500 字的护理问题', 'EMPTY_QUERY')
    top_k = _as_int(args.get('top_k'), 8)
    if top_k is None or not (3 <= top_k <= 20):
        return result(False, None, '参数错误：top_k 须为 3-20 的整数', '可省略 top_k，或传入 3-20 的整数', 'INVALID_ARGS')
    try:
        from rag import index as rag_index
        out = rag_index.search(query, k=3, gate=True)
    except Exception as e:  # 索引缺失 / 指纹不一致
        return result(False, None, '护理知识库暂时不可用：%s' % type(e).__name__,
                      '请如实告诉用户知识库暂时不可用，并建议咨询家庭医生', 'DATA_UNAVAILABLE')
    if out.get('low_confidence') or not out.get('hits'):
        return result(False, None,
                      '知识库中没有找到足够可靠的依据（Top1 向量相似度 %.3f，低于阈值 %.2f）' % (
                          out.get('top_vec', 0.0), 0.53),
                      '不要编造答案；请告诉用户资料中没有可靠依据，建议咨询家庭医生或到正规医疗机构就诊',
                      'LOW_CONFIDENCE')
    hits = [{'rank': i + 1, 'text': h['text'], 'doc': h['doc'], 'section': h['section'],
             'vec_score': h['vec'], 'fused_score': h['score']} for i, h in enumerate(out['hits'])]
    ctx.setdefault('citations', [])
    ctx['citations'].extend({'rank': h['rank'], 'doc': h['doc'], 'section': h['section']} for h in hits)
    return result(True, hits, '找到 %d 条护理知识片段' % len(hits),
                  '请依据片段用简短中文回答，并在对应句末标注 [1][2][3]，不要编造片段之外的内容')


SERVICE_ALIASES = {
    '': '', '全部': '', 'all': '',
    'hypertension': 'hypertension', '高血压': 'hypertension', '高血压包': 'hypertension', '高血压全程管理包': 'hypertension',
    'diabetes': 'diabetes', '糖尿病': 'diabetes', '糖尿病包': 'diabetes', '糖尿病健康管理包': 'diabetes',
    'general': 'general', '一般': 'general', '一般签约': 'general', '一般签约服务包': 'general',
}
SERVICE_NAMES = {'hypertension': '高血压', 'diabetes': '糖尿病', 'general': '一般签约'}


def _load_doctors():
    if not os.path.exists(C.DOCTORS_PATH):
        return None
    with open(C.DOCTORS_PATH, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    return rows


def _parse_packages(text):
    out = []
    for part in (text or '').split('|'):
        seg = [x.strip() for x in part.split(':')]
        if len(seg) < 5:
            continue
        code = SERVICE_ALIASES.get(seg[0], seg[0])
        out.append({'code': code, 'name': seg[1], 'items': [x for x in seg[2].replace('；', '、').split('、') if x],
                    'fee': seg[3], 'valid_period': seg[4]})
    return out


def query_family_doctor(args, ctx):
    community = _strip(args.get('community'))
    if not community:
        community = ctx['profile'].get('community', '')
    service_raw = _strip(args.get('service'))
    if service_raw not in SERVICE_ALIASES:
        return result(False, None, '参数错误：service 只能是 hypertension、diabetes 或 general',
                      '请把服务包换成 hypertension/diabetes/general，或不传', 'INVALID_ARGS')
    service = SERVICE_ALIASES[service_raw]
    rows = _load_doctors()
    if not rows:
        return result(False, None, '家庭医生数据文件缺失或无法读取',
                      '请告诉用户家庭医生数据暂时不可用，稍后再试', 'DATA_UNAVAILABLE')
    communities = []
    for r in rows:
        if r['community'] not in communities:
            communities.append(r['community'])
    if community not in communities:
        return result(False, None, '未找到社区“%s”的家庭医生团队' % community,
                      '可查询的社区只有：%s；请让用户从中选择' % '、'.join(communities), 'COMMUNITY_NOT_FOUND')
    teams = []
    for r in rows:
        if r['community'] != community:
            continue
        pkgs = _parse_packages(r['packages'])
        if service and not any(p['code'] == service for p in pkgs):
            continue
        teams.append({
            'team': r['team'], 'org': r['org'], 'community': r['community'], 'doctor': r['doctor'],
            'title': r['title'], 'phone': r['phone'],
            'specialty': [x for x in r['specialty'].split('；') if x],
            'work_time': r['work_time'], 'address': r['address'],
            'packages': pkgs,
            'materials': [x for x in r['materials'].split('；') if x],
        })
    if not teams:
        return result(True, {'community': community, 'service': service, 'teams': []},
                      '%s暂无可提供“%s”服务包的家庭医生团队（模拟数据，仅供演示）' % (
                          community, SERVICE_NAMES.get(service, service)),
                      '请如实告诉用户该社区没有对应服务包，可建议改查其他社区或选一般签约', '')
    label = SERVICE_NAMES.get(service, '')
    return result(True, {'community': community, 'service': service, 'teams': teams},
                  '在%s找到 %d 个%s家庭医生团队（模拟数据，仅供演示）' % (
                      community, len(teams), ('提供' + label + '服务包的') if service else ''),
                  '请把团队、医生、坐诊时间、电话和服务包要点告诉用户，并说明是模拟数据')


def create_followup_reminder(args, ctx):
    profile, today = ctx['profile'], ctx['today']
    raw_patient = _strip(args.get('patient'))
    patient, _filled = store.resolve_patient(raw_patient, profile)
    names = '、'.join(store.patient_names(profile)) or '（档案为空）'
    if not patient:
        return result(False, None, '档案里没有“%s”这位被照护者' % (raw_patient or '空'),
                      '档案中的被照护者只有：%s；请向用户确认后再记' % names, 'PATIENT_NOT_FOUND')
    item = _strip(args.get('item'))
    if not item or len(item) > 50:
        return result(False, None, '参数错误：复诊项目 item 不能为空，且不超过 50 字',
                      '请把 item 写成“复查血压”这类简短项目名', 'INVALID_ITEM')
    raw_date = _strip(args.get('date'))
    if not raw_date:
        return result(False, None, '参数错误：缺少复诊日期 date', '请给出 YYYY-MM-DD 格式的日期', 'INVALID_DATE')
    try:
        d = dates.parse_date(raw_date, today, check_range=True)
    except dates.DateError as e:
        return result(False, None, '日期不可用：%s' % e,
                      '只能记今天（%s）起 30 天内的日期，请换算成 YYYY-MM-DD 后重新调用' % today.isoformat(),
                      'INVALID_DATE')
    adv = _as_int(args.get('advance_days'), 1)
    if adv is None or not (C.ADVANCE_MIN <= adv <= C.ADVANCE_MAX):
        return result(False, None, '参数错误：提前提醒天数 advance_days 须为 1-7 的整数',
                      '请把 advance_days 改为 1 到 7 之间的整数', 'INVALID_ADVANCE')
    note = _strip(args.get('note'))
    if len(note) > 50:
        return result(False, None, '参数错误：备注 note 不能超过 50 字', '请缩短备注后重新调用', 'INVALID_ARGS')
    community = profile.get('community', '')
    try:
        rec, existed = store.create_reminder(patient, item, d, adv, note, today, community=community)
    except Exception as e:
        return result(False, None, '写入提醒失败：%s' % type(e).__name__,
                      '请告诉用户这次没有保存成功，可稍后重试', 'WRITE_FAILED')
    data = {'id': rec['reminder_no'], 'reminder_no': rec['reminder_no'], 'patient': rec['patient'],
            'item': rec['item'], 'date': rec['remind_date'], 'remind_date': rec['remind_date'],
            'advance_days': rec['advance_days'], 'note': rec['note'], 'status': rec['status'],
            'created_at': rec['created_at']}
    if existed:
        data['existing_id'] = rec['reminder_no']
        return result(False, data, '已存在相同提醒 %s：%s %s %s，没有重复创建' % (
            rec['reminder_no'], rec['patient'], rec['remind_date'], rec['item']),
            '请告诉用户这条提醒之前已经记过，无需重复创建', 'DUPLICATE_REMINDER')
    return result(True, data,
                  '已创建复诊提醒 %s：%s %s %s，提前 %d 天提醒' % (
                      rec['reminder_no'], rec['patient'], rec['remind_date'], rec['item'], rec['advance_days']),
                  '请把提醒编号、项目、日期和提前提醒天数告诉用户')


def query_followup_reminders(args, ctx):
    profile, today = ctx['profile'], ctx['today']
    raw_patient = _strip(args.get('patient'))
    names = '、'.join(store.patient_names(profile)) or '（档案为空）'
    if raw_patient:
        patient, filled = store.resolve_patient(raw_patient, profile)
        if not patient:
            return result(False, None, '档案里没有“%s”这位被照护者' % raw_patient,
                          '档案中的被照护者只有：%s' % names, 'PATIENT_NOT_FOUND')
    else:
        patient, filled = store.default_patient(profile), True
    status = _strip(args.get('status'))
    if status and status not in ('pending', 'done', 'expired'):
        return result(False, None, '参数错误：status 只能是 pending、done 或 expired',
                      '请省略 status，或改为 pending/done/expired', 'INVALID_ARGS')
    rows = store.query_reminders(patient=patient, status=status, today=today)
    label = {'pending': '待完成', 'done': '已完成', 'expired': '已过期', '': '全部'}[status]
    data = [{'id': r['reminder_no'], 'reminder_no': r['reminder_no'], 'patient': r['patient'],
             'item': r['item'], 'date': r['remind_date'], 'remind_date': r['remind_date'],
             'advance_days': r['advance_days'], 'note': r.get('note', ''), 'status': r['status'],
             'advised': bool(r.get('notified', 0))} for r in rows]
    if not data:
        return result(True, [], '%s暂无%s复诊提醒' % (patient, label),
                      '请告诉用户目前没有登记的复诊提醒；如需要可以帮用户创建')
    return result(True, data, '%s共有 %d 条%s复诊提醒' % (patient, len(data), label),
                  '请按日期先后把每条提醒的项目、日期、状态和提醒编号列给用户')


# ----------------------------- 调度 -----------------------------

TOOL_MAP = {
    'query_care_knowledge': query_care_knowledge,
    'query_family_doctor': query_family_doctor,
    'create_followup_reminder': create_followup_reminder,
    'query_followup_reminders': query_followup_reminders,
}
QUERY_TOOLS = ('query_care_knowledge', 'query_family_doctor', 'query_followup_reminders')


def call_tool(name, args, ctx):
    """执行工具：未知工具 → UNKNOWN_TOOL；缺少必填参数 → INVALID_ARGS；否则分派到实现。"""
    if name not in TOOL_MAP:
        return result(False, None, '未知工具：%s' % name,
                      '只能使用 query_care_knowledge、query_family_doctor、create_followup_reminder、query_followup_reminders 四个工具',
                      'UNKNOWN_TOOL')
    if not isinstance(args, dict):
        return result(False, None, '参数错误：arguments 不是合法的 JSON 对象', '请重新输出该工具的 JSON 参数', 'INVALID_ARGS')
    bad = validate_required(name, args)
    if bad:
        return bad
    try:
        return TOOL_MAP[name](args, ctx)
    except Exception as e:
        return result(False, None, '工具执行出错：%s' % type(e).__name__,
                      '请如实告诉用户这次操作没有成功，不要编造结果', 'TOOL_ERROR')


if __name__ == '__main__':
    print(json.dumps(TOOLS, ensure_ascii=False, indent=2))
