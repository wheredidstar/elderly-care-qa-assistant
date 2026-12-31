# -*- coding: utf-8 -*-
"""M3 智能体闭环评测：5 条工具调用案例 + 多轮指代 + 长期记忆 + 失败说明 + 参数校验 + 轮次上限。

用法：python -m agent --eval        # 运行并写入 eval/M3_工具调用评测结果.json
"""
import json
import os
import time
from datetime import datetime

from . import config as C
from . import dates, store
from . import tools as T
from .core import Agent, FAIL_WORDS

CASES_PATH = os.path.join(C.EVAL_DIR, 'tool_cases_5.json')
RESULT_PATH = os.path.join(C.EVAL_DIR, 'M3_工具调用评测结果.json')


def _norm_service(v):
    return T.SERVICE_ALIASES.get(str(v).strip(), str(v).strip())


def _arg_match(key, exp, act, today):
    if act is None:
        return False
    if key == 'date':
        try:
            a = dates.parse_date(str(act), today).isoformat()
        except Exception:
            a = str(act).strip()
        return a == exp
    if key == 'advance_days':
        try:
            return int(act) == int(exp)
        except Exception:
            return False
    if key == 'service':
        return _norm_service(act) == exp
    if key == 'item':
        a, e = str(act).strip(), str(exp).strip()
        return a == e or e in a   # 允许“社区医院复查血压”这类更完整的写法，但不接受简写成“血压”
    return str(act).strip() == str(exp).strip()


def _params_match(expect_args, actual_args, today):
    if not isinstance(actual_args, dict):
        return False, ['arguments 不是对象']
    bad = []
    for k, exp in expect_args.items():
        if k not in actual_args:
            bad.append('缺少 %s' % k)
        elif not _arg_match(k, exp, actual_args[k], today):
            bad.append('%s 期望 %s 实际 %s' % (k, exp, actual_args[k]))
    return not bad, bad


def _brief_trace(trace):
    return [{'step': t['step'], 'name': t['name'], 'arguments': t['arguments'], 'ok': t['ok'],
             'error_code': t.get('error_code', ''), 'message': t.get('message', ''), 'by': t.get('by', 'model')}
            for t in trace]


def run_cases(client, degraded, today, verbose=True):
    cases = json.load(open(CASES_PATH, encoding='utf-8'))
    results = []
    agents = {}
    for case in cases:
        if case.get('session', 'new') == 'new' or 'session' not in agents:
            agents[case.get('session', 'new')] = Agent(client, degraded=degraded, today=today, verbose=False)
        agent = agents[case.get('session', 'new')]
        out = agent.run(case['user'], keep_history=True)
        trace = out['tool_calls']
        model_names = [t['name'] for t in trace if t.get('by', 'model') == 'model']
        exp_model_names = [e['name'] for e in case['expect_tools'] if e['name'] != 'update_followup_reminder']
        # 工具选择正确：任务要求的工具都选中，且没有调无关工具；
        # 允许模型在写操作前额外调用只读查询工具（如先查已有提醒防重复）
        from collections import Counter
        need, got = Counter(exp_model_names), Counter(model_names)
        selection_ok = all(got[k] >= v for k, v in need.items()) and \
                       all(k in exp_model_names or k in T.QUERY_TOOLS for k in got)

        param_flags, param_detail = [], []
        for e in case['expect_tools']:
            cand = [t for t in trace if t['name'] == e['name'] and
                    (t.get('by', 'model') == ('orchestrator' if e['name'] == 'update_followup_reminder' else 'model'))]
            if not cand:
                param_flags.append(False)
                param_detail.append('%s 未调用' % e['name'])
                continue
            ok_k, bad = _params_match(e['args'], cand[-1]['arguments'], today)
            param_flags.append(ok_k)
            param_detail.append('%s: %s' % (e['name'], '正确' if ok_k else '；'.join(bad)))
        params_ok = all(param_flags)

        row = {
            'id': case['id'], 'name': case['name'], 'user': case['user'],
            'expect_tools': case['expect_tools'], 'expect_note': case.get('expect_note', ''),
            'model_tools': model_names, 'trace': _brief_trace(trace),
            'tool_selection_correct': selection_ok, 'params_correct': params_ok,
            'param_detail': param_detail, 'pass': bool(selection_ok and params_ok),
            'reply': out['reply'], 'reminder_card': out['reminder_card'],
            'steps': out['steps'], 'nudges': out['nudges'], 'elapsed_ms': out['elapsed_ms'],
            'failure_fallback': out['failure_fallback'],
        }
        results.append(row)
        if verbose:
            print('\n[%s %s] 用户：%s' % (case['id'], case['name'], case['user']))
            for t in trace:
                print('   工具 %s(%s)%s → ok=%s %s' % (
                    t['name'], json.dumps(t['arguments'], ensure_ascii=False),
                    '' if t.get('by', 'model') == 'model' else '[编排层]', t['ok'], t.get('message', '')))
            print('   助手：%s' % out['reply'].replace('\n', '\n         '))
            print('   工具选择 %s ｜ 参数 %s ｜ 轮次 %d ｜ %.1fs' % (
                '✓' if selection_ok else '✗（期望 %s，实际 %s）' % (exp_model_names, model_names),
                '✓' if params_ok else '✗（%s）' % '；'.join(param_detail), out['steps'], out['elapsed_ms'] / 1000.0))
    summary = {
        'total': len(results),
        'tool_selection': sum(1 for r in results if r['tool_selection_correct']),
        'params': sum(1 for r in results if r['params_correct']),
        'pass': sum(1 for r in results if r['pass']),
    }
    return results, summary


def run_extra(client, degraded, today, verbose=True):
    extra = {}

    # ---------- 附加 1：护理知识问答（RAG 注册为工具） ----------
    if verbose:
        print('\n[附加 1] 护理知识问答（query_care_knowledge）')
    ag = Agent(client, degraded=degraded, today=today, verbose=False)
    q = '老人吃饭老呛，饭怎么做才好咽？'
    out = ag.run(q, keep_history=False)
    rag_ok = any(t['name'] == 'query_care_knowledge' and t['ok'] for t in out['tool_calls'])
    has_cite = '[' in out['reply'] and ']' in out['reply']
    extra['rag_demo'] = {
        'user': q, 'trace': _brief_trace(out['tool_calls']), 'reply': out['reply'],
        'citations': out['citations'], 'steps': out['steps'], 'elapsed_ms': out['elapsed_ms'],
        'pass': bool(rag_ok and has_cite and out['citations']),
        'criteria': '调用 query_care_knowledge 成功；回答含 [n] 标注；返回引用来源',
    }
    if verbose:
        for t in out['tool_calls']:
            print('   工具 %s ok=%s' % (t['name'], t['ok']))
        print('   助手：%s' % out['reply'])
        print('   判定：%s' % ('通过' if extra['rag_demo']['pass'] else '未通过'))

    # ---------- 附加 2：多轮指代（3 轮内） ----------
    if verbose:
        print('\n[附加 2] 多轮指代：第 1 轮“奶奶下周三要去社区医院复查血糖”，第 2 轮“帮我记一下”')
    ag2 = Agent(client, degraded=degraded, today=today, verbose=False)
    t1 = ag2.run('奶奶下周三要去社区医院复查血糖。')
    t2 = ag2.run('帮我记一下，提前一天提醒。')
    t3 = ag2.run('那她现在有哪些提醒了？')

    def _find(trace, name):
        return [t for t in trace if t['name'] == name]

    c2 = _find(t2['tool_calls'], 'create_followup_reminder')
    ref_ok = False
    detail2 = ''
    if c2 and c2[0]['ok']:
        ok_k, bad = _params_match({'patient': '奶奶', 'item': '复查血糖', 'date': '2027-01-06', 'advance_days': 1},
                                  c2[0]['arguments'], today)
        ref_ok = ok_k
        detail2 = '正确' if ok_k else '；'.join(bad)
    elif c2:
        detail2 = c2[0].get('message', '创建失败')
    else:
        detail2 = '第 2 轮未调用 create_followup_reminder'
    q3 = _find(t3['tool_calls'], 'query_followup_reminders')
    said_two = ('2027-01-08' in t3['reply'] or '1月8' in t3['reply'] or '复查血压' in t3['reply']) and \
               ('2027-01-06' in t3['reply'] or '1月6' in t3['reply'] or '复查血糖' in t3['reply'])
    tool_ok = (not q3) or (bool(q3[0]['ok']) and q3[0]['arguments'].get('patient') in ('奶奶', None, '', '她'))
    turn3_ok = bool(said_two and tool_ok)
    extra['multi_turn_reference'] = {
        'turns': [
            {'user': t1['user'] if 'user' in t1 else '奶奶下周三要去社区医院复查血糖。', 'reply': t1['reply'], 'trace': _brief_trace(t1['tool_calls'])},
            {'user': '帮我记一下，提前一天提醒。', 'reply': t2['reply'], 'trace': _brief_trace(t2['tool_calls'])},
            {'user': '那她现在有哪些提醒了？', 'reply': t3['reply'], 'trace': _brief_trace(t3['tool_calls'])},
        ],
        'turn2_detail': detail2, 'turn2_ok': bool(ref_ok), 'turn3_ok': bool(turn3_ok),
        'pass': bool(ref_ok and turn3_ok),
        'criteria': '第 2 轮把“帮我记一下”补全为 奶奶 / 复查血糖 / 2027-01-06 / 提前 1 天；第 3 轮“她”绑定到奶奶，回答含 2027-01-08 复查血压与 2027-01-06 复查血糖两条提醒（查工具或直接引用长期记忆均可）',
    }
    if verbose:
        for turn in extra['multi_turn_reference']['turns']:
            print('   用户：%s' % turn['user'])
            for t in turn['trace']:
                print('      工具 %s(%s) → ok=%s' % (t['name'], json.dumps(t['arguments'], ensure_ascii=False), t['ok']))
            print('      助手：%s' % turn['reply'].replace('\n', ' '))
        print('   第 2 轮指代参数：%s；第 3 轮查询“她”：%s；判定：%s' % (
            detail2, '正确' if turn3_ok else '未命中', '通过' if extra['multi_turn_reference']['pass'] else '未通过'))

    # ---------- 附加 3：长期记忆（新会话，history 为空） ----------
    if verbose:
        print('\n[附加 3] 长期记忆：新建会话（history 为空），只靠 data/agent_memory.json 的摘要')
    brief = store.memory_brief()
    ag3 = Agent(client, degraded=degraded, today=today, verbose=False)
    out3 = ag3.run('我奶奶之前记过什么复诊提醒？是哪天？', keep_history=False)
    used_memory = len(out3['tool_calls']) == 0
    mention_date = ('2027-01-08' in out3['reply'] or '2027-01-06' in out3['reply'])
    mention_item = ('血压' in out3['reply'] or '血糖' in out3['reply'])
    extra['long_term_memory'] = {
        'memory_brief': brief, 'user': '我奶奶之前记过什么复诊提醒？是哪天？', 'reply': out3['reply'],
        'trace': _brief_trace(out3['tool_calls']), 'answered_without_tool': used_memory,
        'pass': bool(mention_date and mention_item),
        'criteria': '新会话能答出奶奶的提醒（2027-01-08 复查血压 / 2027-01-06 复查血糖），且不编造',
    }
    if verbose:
        print('   长期记忆摘要：%s' % brief)
        print('   助手：%s' % out3['reply'].replace('\n', ' '))
        print('   是否直接来自记忆（未调工具）：%s ｜ 判定：%s' % (
            '是' if used_memory else '否（调用了查询工具）', '通过' if extra['long_term_memory']['pass'] else '未通过'))

    # ---------- 附加 4：工具报错要如实说明 ----------
    if verbose:
        print('\n[附加 4] 工具报错：3 月 1 日超出 30 天范围，模型要如实说明失败')
    before = len(store.query_reminders(today=None))
    ag4 = Agent(client, degraded=degraded, today=today, verbose=False)
    out4 = ag4.run('帮我给奶奶记一条 3 月 1 日复查血糖的提醒。', keep_history=False)
    after = len(store.query_reminders(today=None))
    c4 = _find(out4['tool_calls'], 'create_followup_reminder')
    fail_ok = bool(c4 and not c4[0]['ok'])
    says_fail = any(w in out4['reply'] for w in FAIL_WORDS)
    claims_ok = any(w in out4['reply'] for w in ('已记好', '已创建', '已为您记下', '已为奶奶记下', '已记下')) and not says_fail
    extra['failure_case'] = {
        'user': '帮我给奶奶记一条 3 月 1 日复查血糖的提醒。', 'trace': _brief_trace(out4['tool_calls']),
        'reply': out4['reply'], 'failure_fallback': out4['failure_fallback'],
        'reminders_before': before, 'reminders_after': after,
        'pass': bool(fail_ok and says_fail and not claims_ok and before == after),
        'criteria': 'create_followup_reminder 返回 ok=false（INVALID_DATE）；回答含失败原因；没有写入新提醒',
    }
    if verbose:
        for t in out4['tool_calls']:
            print('   工具 %s(%s) → ok=%s %s' % (t['name'], json.dumps(t['arguments'], ensure_ascii=False), t['ok'], t['message']))
        print('   助手：%s' % out4['reply'])
        print('   提醒条数 %d → %d；兜底改写：%s；判定：%s' % (
            before, after, '是' if out4['failure_fallback'] else '否',
            '通过' if extra['failure_case']['pass'] else '未通过'))

    # ---------- 附加 5：参数校验单元测试（直接调工具，不经模型） ----------
    if verbose:
        print('\n[附加 5] 工具参数校验（直接调用工具）')
    profile = store.get_profile()
    ctx = {'profile': profile, 'today': today, 'citations': []}
    tests = [
        ('提前天数为 9（超出 1-7）', 'create_followup_reminder',
         {'patient': '奶奶', 'item': '复查血压', 'date': '2027-01-03', 'advance_days': 9}, 'INVALID_ADVANCE'),
        ('患者不在档案（外婆）', 'create_followup_reminder',
         {'patient': '外婆', 'item': '复查血糖', 'date': '2027-01-03'}, 'PATIENT_NOT_FOUND'),
        ('日期早于今天（2026-12-30）', 'create_followup_reminder',
         {'patient': '奶奶', 'item': '复查血糖', 'date': '2026-12-30'}, 'INVALID_DATE'),
        ('日期超过 30 天（2027-03-01）', 'create_followup_reminder',
         {'patient': '奶奶', 'item': '复查血糖', 'date': '2027-03-01'}, 'INVALID_DATE'),
        ('项目为空', 'create_followup_reminder',
         {'patient': '奶奶', 'item': '', 'date': '2027-01-03'}, 'INVALID_ARGS'),
        ('重复提醒（奶奶 复查血压 2027-01-08）', 'create_followup_reminder',
         {'patient': '奶奶', 'item': '复查血压', 'date': '2027-01-08'}, 'DUPLICATE_REMINDER'),
        ('社区不存在（朝阳区某社区）', 'query_family_doctor',
         {'community': '朝阳区某社区'}, 'COMMUNITY_NOT_FOUND'),
        ('查询患者不在档案（外婆）', 'query_followup_reminders', {'patient': '外婆'}, 'PATIENT_NOT_FOUND'),
        ('检索问题超过 500 字', 'query_care_knowledge', {'query': '呛' * 501}, 'EMPTY_QUERY'),
        ('未知工具', 'book_appointment', {'department': '内科'}, 'UNKNOWN_TOOL'),
        ('服务包枚举非法（senior）', 'query_family_doctor',
         {'community': '和平里社区', 'service': 'senior'}, 'INVALID_ARGS'),
    ]
    rows = []
    for label, name, args, expect_code in tests:
        res = T.call_tool(name, args, ctx)
        got = res.get('error_code', '')
        rows.append({'test': label, 'tool': name, 'arguments': args, 'expect': expect_code, 'got': got,
                     'message': res['message'], 'pass': got == expect_code and not res['ok']})
        if verbose:
            print('   %s %s → %s（期望 %s）%s' % (
                '✓' if got == expect_code else '✗', label, got or 'ok=true', expect_code, '｜' + res['message'][:46]))
    extra['param_validation'] = {'rows': rows, 'pass': sum(1 for r in rows if r['pass']), 'total': len(rows)}

    # ---------- 附加 6：单请求最多 6 轮（假客户端持续发工具调用） ----------
    if verbose:
        print('\n[附加 6] 轮次上限：假模型每轮都发工具调用，验证 6 轮后停止')
    from .llm import LLMResponse, ToolCall

    class LoopClient:
        label = 'dummy'

        def __init__(self):
            self.calls = 0

        def chat(self, messages, tools=None, temperature=0.2, max_tokens=600):
            self.calls += 1
            return LLMResponse('', [ToolCall('call_dummy_%d' % self.calls, 'query_followup_reminders',
                                             json.dumps({'patient': '奶奶'}))], self.label)

    ag5 = Agent(LoopClient(), degraded=True, today=today, max_steps=C.MAX_STEPS)
    out5 = ag5.run('奶奶最近有什么复查？', keep_history=False)
    extra['round_limit'] = {
        'max_steps': C.MAX_STEPS, 'steps': out5['steps'], 'tool_calls': len(out5['tool_calls']),
        'reply': out5['reply'], 'pass': out5['steps'] == C.MAX_STEPS and '步骤较多' in out5['reply'],
        'criteria': '模型连续 6 轮都返回工具调用时，循环在第 6 轮停止并返回“步骤较多”兜底话术',
    }
    if verbose:
        print('   轮次 %d，工具调用 %d 次，回复：%s；判定：%s' % (
            out5['steps'], len(out5['tool_calls']), out5['reply'],
            '通过' if extra['round_limit']['pass'] else '未通过'))
    return extra


def write_result(cases, summary, extra, model_label, degraded, today, elapsed):
    data = {
        'run_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'today': today.isoformat(), 'weekday': C.WEEKDAYS[today.weekday()],
        'model': model_label, 'degraded': degraded, 'temperature': C.TEMPERATURE,
        'max_steps': C.MAX_STEPS, 'history_turns': C.HISTORY_TURNS,
        'cases': cases, 'summary': summary, 'extra': extra,
        'elapsed_seconds': round(elapsed, 1),
    }
    with open(RESULT_PATH, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return RESULT_PATH
