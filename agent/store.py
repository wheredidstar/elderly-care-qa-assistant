# -*- coding: utf-8 -*-
"""本地存储：档案、复诊提醒、长期记忆（设计 6.4；表 7-8）。

- 写入：写临时文件 → fsync → 旧文件备份 .bak → os.replace 原子替换
- 读取：主文件损坏时回退 .bak；仍失败则返回空结构
"""
import json
import os
import shutil
from datetime import datetime, timedelta

from . import config as C

import make_seed_data as _seed


def now_str():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def read_json(path, default):
    for p in (path, path + '.bak'):
        if not os.path.exists(p):
            continue
        try:
            with open(p, encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            continue
    return default


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(path):
        try:
            shutil.copy2(path, path + '.bak')
        except Exception:
            pass
    os.replace(tmp, path)


# ----------------------------- 档案 -----------------------------

def load_profiles():
    _seed.ensure_seed()
    return read_json(C.PROFILES_PATH, {'version': 1, 'current_profile_id': '', 'profiles': []})


def get_profile(profile_id=None):
    doc = load_profiles()
    profiles = doc.get('profiles') or []
    if not profiles:
        return {'profile_id': '', 'role': '家属', 'name': '', 'community': '', 'patients': []}
    if profile_id:
        for p in profiles:
            if p.get('profile_id') == profile_id:
                return p
    cid = doc.get('current_profile_id')
    for p in profiles:
        if p.get('profile_id') == cid:
            return p
    return profiles[0]


def patient_names(profile):
    return [p['name'] for p in profile.get('patients', [])]


def default_patient(profile):
    names = patient_names(profile)
    return names[0] if names else ''


PRONOUNS = ('她', '他', '老人', '老人家', '老人本人', '本人', '我爸', '我妈', '我奶奶', '我爷爷',
            '家里老人', '老伴', '老伴儿')


def resolve_patient(name, profile, allow_default=True):
    """把模型给的患者称呼解析为档案中的被照护者；指代词归到当前/default 被照护者。

    返回 (实际称呼 or None, 是否由指代/缺省补全)。
    """
    names = patient_names(profile)
    name = (name or '').strip()
    if name in names:
        return name, False
    if name and name != '*':
        for n in names:           # “我奶奶”“奶奶本人”等带称呼的说法
            if n and n in name:
                return n, True
        if name in PRONOUNS:      # “她／他／老人”
            return (default_patient(profile), True) if (allow_default and names) else (None, False)
        return None, False
    if allow_default and names:   # 省略患者，默认当前被照护者
        return default_patient(profile), True
    return None, False


# ----------------------------- 长期记忆 -----------------------------

def load_memory():
    mem = read_json(C.MEMORY_PATH, {'version': 1, 'patients': {}, 'updated_at': ''})
    if 'patients' not in mem or not isinstance(mem['patients'], dict):
        mem = {'version': 1, 'patients': {}, 'updated_at': ''}
    return mem


def save_memory(mem):
    mem['updated_at'] = now_str()
    write_json(C.MEMORY_PATH, mem)


def remember_reminder(patient, community, rec):
    """把提醒摘要写入长期记忆（同一 reminder_no 去重，每个被照护者最多 50 条）。"""
    mem = load_memory()
    node = mem['patients'].setdefault(patient, {'community': community or '', 'reminders': []})
    if community and not node.get('community'):
        node['community'] = community
    item = {'reminder_no': rec['reminder_no'], 'patient': patient,
            'item': rec['item'], 'remind_date': rec['remind_date']}
    node['reminders'] = [r for r in node.get('reminders', []) if r.get('reminder_no') != rec['reminder_no']]
    node['reminders'].append(item)
    node['reminders'] = node['reminders'][-C.MEMORY_MAX_REMINDERS:]
    node['updated_at'] = now_str()
    save_memory(mem)


def forget_reminder(patient, reminder_no):
    mem = load_memory()
    node = mem['patients'].get(patient)
    if not node:
        return
    node['reminders'] = [r for r in node.get('reminders', []) if r.get('reminder_no') != reminder_no]
    if not node['reminders']:
        mem['patients'].pop(patient, None)
    else:
        node['updated_at'] = now_str()
    save_memory(mem)


def memory_brief(patient=None):
    """不超过 200 字的长期记忆摘要，供系统提示词注入。"""
    mem = load_memory()
    parts = []
    for name, node in mem.get('patients', {}).items():
        if patient and name != patient:
            continue
        rems = node.get('reminders', [])
        if not rems:
            continue
        txt = '、'.join('%s %s（%s）' % (r.get('remind_date', ''), r.get('item', ''), r.get('reminder_no', ''))
                       for r in rems[-3:])
        parts.append('%s：%s' % (name, txt))
    out = '；'.join(parts)
    return out[:200] if out else '暂无'


# ----------------------------- 复诊提醒 -----------------------------

def _reminders_doc():
    doc = read_json(C.REMINDERS_PATH, {'version': 1, 'reminders': []})
    if 'reminders' not in doc or not isinstance(doc['reminders'], list):
        doc = {'version': 1, 'reminders': []}
    return doc


def save_reminders(doc):
    write_json(C.REMINDERS_PATH, doc)


def refresh_expired(today):
    """把 remind_date 已过且仍为 pending 的记录置为 expired（设计 6.4 二.2）。"""
    doc = _reminders_doc()
    changed = 0
    for r in doc['reminders']:
        if r.get('status') == 'pending' and r.get('remind_date', '') < today.isoformat():
            r['status'] = 'expired'
            r['updated_at'] = now_str()
            changed += 1
    if changed:
        save_reminders(doc)
    return changed


def next_no(today, doc=None):
    doc = doc or _reminders_doc()
    prefix = 'FL%s-' % today.strftime('%Y%m%d')
    seqs = [int(r['reminder_no'].rsplit('-', 1)[-1]) for r in doc['reminders']
            if str(r.get('reminder_no', '')).startswith(prefix) and r['reminder_no'].rsplit('-', 1)[-1].isdigit()]
    return prefix + '%03d' % ((max(seqs) if seqs else 0) + 1)


def find_reminder(reminder_no, doc=None):
    doc = doc or _reminders_doc()
    for r in doc['reminders']:
        if r.get('reminder_no') == reminder_no:
            return r
    return None


def create_reminder(patient, item, remind_date, advance_days, note, today, community=''):
    """写提醒 + 同步长期记忆。remind_date 为 date 对象。"""
    doc = _reminders_doc()
    for r in doc['reminders']:
        if (r.get('patient') == patient and r.get('item') == item
                and r.get('remind_date') == remind_date.isoformat() and r.get('status') == 'pending'):
            return r, True   # 已存在
    ts = now_str()
    rec = {'reminder_no': next_no(today, doc), 'patient': patient, 'item': item,
           'remind_date': remind_date.isoformat(), 'advance_days': int(advance_days),
           'note': note or '', 'status': 'pending', 'notified': 0,
           'created_at': ts, 'updated_at': ts, 'completed_at': ''}
    doc['reminders'].append(rec)
    save_reminders(doc)
    remember_reminder(patient, community, rec)
    return rec, False


def query_reminders(patient=None, status='', today=None):
    if today is not None:
        refresh_expired(today)
    doc = _reminders_doc()
    rows = []
    for r in doc['reminders']:
        if patient and r.get('patient') != patient:
            continue
        if status and r.get('status') != status:
            continue
        rows.append(r)
    rows.sort(key=lambda r: (r.get('remind_date', ''), r.get('reminder_no', '')))
    return rows


def update_reminder(reminder_no, today, **changes):
    doc = _reminders_doc()
    r = find_reminder(reminder_no, doc)
    if r is None:
        return None
    for k in ('remind_date', 'item', 'advance_days', 'note', 'status', 'notified', 'completed_at'):
        if k in changes and changes[k] is not None:
            r[k] = changes[k]
    r['updated_at'] = now_str()
    save_reminders(doc)
    remember_reminder(r['patient'], '', r)   # 同步长期记忆摘要
    return r


def complete_reminder(reminder_no):
    doc = _reminders_doc()
    r = find_reminder(reminder_no, doc)
    if r is None:
        return None
    r['status'] = 'done'
    r['notified'] = 1
    r['completed_at'] = now_str()
    r['updated_at'] = r['completed_at']
    save_reminders(doc)
    return r


def delete_reminder(reminder_no):
    doc = _reminders_doc()
    r = find_reminder(reminder_no, doc)
    if r is None:
        return None
    doc['reminders'] = [x for x in doc['reminders'] if x.get('reminder_no') != reminder_no]
    save_reminders(doc)
    forget_reminder(r.get('patient'), reminder_no)
    return r


def check_due(today):
    """到期检查：pending 且未提醒，remind_date - advance_days <= today 的进入待提醒列表。"""
    refresh_expired(today)
    doc = _reminders_doc()
    due = []
    changed = False
    for r in doc['reminders']:
        if r.get('status') != 'pending' or r.get('notified'):
            continue
        try:
            d = datetime.strptime(r['remind_date'], '%Y-%m-%d').date()
        except Exception:
            continue
        if (d - timedelta(days=int(r.get('advance_days') or 0))) <= today:
            due.append(r)
            r['notified'] = 1
            r['updated_at'] = now_str()
            changed = True
    if changed:
        save_reminders(doc)
    return due


def reset_runtime():
    """清空提醒与长期记忆（评测/演示前使用）。"""
    write_json(C.REMINDERS_PATH, {'version': 1, 'reminders': []})
    write_json(C.MEMORY_PATH, {'version': 1, 'patients': {}, 'updated_at': ''})
