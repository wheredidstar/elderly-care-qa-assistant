# -*- coding: utf-8 -*-
"""智能体编排：意图路由 → ReAct 工具循环 → 后置校验 → 记忆写回（设计 6.3）。

对外：Agent(client, degraded=False, profile_id=None, today=None).run(message)
"""
import json
import re
import time

from . import config as C
from . import dates, store
from . import tools as T


WRITE_WORDS = ('记一下', '帮我记', '记下', '记一条', '记个', '再记', '帮我约', '帮我预约', '安排', '创建', '建个',
               '提醒我', '改到', '改期', '改成', '推迟', '换到', '调到', '延后', '改在')
RESCHEDULE_WORDS = ('改到', '改期', '改成', '推迟到', '推迟至', '换到', '调到', '延后到', '改在', '推到')
FAIL_WORDS = ('无法', '不能', '没有', '没', '未', '失败', '超出', '超过', '不行', '不可以', '抱歉', '暂时',
              '只支持', '只能', '早于', '晚于', '范围', '不可用', '不合法', '不支持')
# 护理/健康知识类问题的触发词：模型若一次工具都没调就直接作答，编排层提醒一次“先检索”
CARE_HINTS = ('呛', '噎', '咳', '发烧', '发热', '便秘', '拉不出', '睡不着', '失眠', '跌倒', '摔', '压疮', '褥疮',
              '洗澡', '饮食', '吃什么', '怎么做', '怎么弄', '怎么办', '咋办', '护理', '照护', '吃药', '用药',
              '头晕', '胸闷', '水肿', '脚肿', '失禁', '失智', '糊涂', '抑郁', '烫伤', '中暑', '腹泻', '拉肚子',
              '胃口', '吃不下', '乏力', '血压高', '血糖高', '噎食', '误吸')


def looks_like_care_question(text):
    return any(w in (text or '') for w in CARE_HINTS)


def has_reschedule_intent(text):
    return any(w in (text or '') for w in RESCHEDULE_WORDS)


def extract_reschedule_date(text, today):
    """从“改到 1月8号”“推迟到下周一”里取出新日期；解析失败返回 (None, 原因)。"""
    for m in re.finditer(r'(?:改到|改期到|改成|推迟到|推迟至|换到|调到|延后到|改在|推到)\s*([^，。,.!?！？；;]*)', text or ''):
        seg = m.group(1)
        if not seg:
            continue
        try:
            return dates.parse_date(seg, today, check_range=True), ''
        except dates.DateError as e:
            return None, str(e)
    return None, ''


class Agent:
    def __init__(self, client, degraded=False, profile_id=None, today=None, max_steps=None, verbose=False):
        self.client = client
        self.degraded = degraded
        self.profile_id = profile_id
        self.today = today or C.today()
        self.max_steps = max_steps or C.MAX_STEPS
        self.verbose = verbose
        self.history = []          # 短期记忆：最近 HISTORY_TURNS 轮（用户+助手）

    # ---------------- 提示词 ----------------
    def build_system(self, profile):
        pts = []
        for p in profile.get('patients', []):
            pts.append('%s（%d岁，%s，%s）' % (
                p.get('name', ''), int(p.get('age', 0) or 0), '、'.join(p.get('tags', [])) or '无慢病标签',
                p.get('community', '')))
        names = '、'.join(store.patient_names(profile)) or '无'
        default = store.default_patient(profile) or '无'
        memory = store.memory_brief()
        return (
            '你是“银龄守护”老年人健康照护助手，服务对象是老人的家属和照护者。\n'
            '今天是 %s（%s）。\n'
            '日期对照：%s。\n'
            '当前档案：照护者 %s，社区 %s；被照护者：%s。默认被照护者：%s。\n'
            '长期记忆（之前记下的提醒）：%s。\n'
            '工具使用规则：\n'
            '1. 【硬性】凡是护理、饮食、症状、起居、急救、用药常识类问题（例如“老人吃饭老呛，饭怎么做才好咽”），第一步必须调用 query_care_knowledge 检索，再依据返回片段回答，句末标注 [1][2][3]，不得编造片段之外的内容，也不得不检索就直接回答。\n'
            '2. 查家庭医生团队、坐诊时间、服务包、签约材料：调用 query_family_doctor；用户没说社区就用当前社区 %s。\n'
            '3. 用户要记复诊、复查、体检安排：调用 create_followup_reminder。patient 只能是档案中的被照护者（%s）；date 必须换算成 YYYY-MM-DD（如 2027-01-06），范围是今天起 30 天内；advance_days 为提前提醒天数，默认 1；item 写完整项目名（如“复查血压”“复查血糖”），不要简写成“血压”；note 可写注意事项。只有用户明确要求记录（如“帮我记一下”“提醒我”“记一条”）时才创建；用户只是陈述安排、没有要求记录时不要调用创建工具，可问一句是否需要帮记。\n'
            '4. 查询复诊提醒、回答“最近有什么复查”、改期之前：必须先调用 query_followup_reminders 查询，不要凭空回答。\n'
            '   示例：用户说“奶奶那个复查血压的提醒，改到1月8号吧”→ 只调用 query_followup_reminders(patient=“奶奶”)，不要调用 create_followup_reminder；改期由系统按查询结果完成，系统会告诉你改期结果，直接向用户说明新日期即可，不要再调用任何工具。\n'
            '5. 工具返回 ok=false 时（改期由系统完成的除外），必须如实告诉用户没有办成及原因，绝不能说已经记好或已经办成。引用编号 [1][2][3] 只用于护理知识回答，其他回答不要带。\n'
            '6. 回答用简短中文口语，不超过 80 字；不要用 markdown 列表、加粗（**）或表格；查家庭医生时用 1-2 句话概括团队名、医生、电话和坐诊时间即可。'
        ) % (self.today.isoformat(), C.WEEKDAYS[self.today.weekday()], dates.date_table(self.today),
             profile.get('name', ''), profile.get('community', ''), '；'.join(pts), default, memory,
             profile.get('community', ''), names)

    # ---------------- 单轮对话 ----------------
    def run(self, user_msg, keep_history=True, history=None):
        t0 = time.time()
        user_msg = (user_msg or '').strip()
        profile = store.get_profile(self.profile_id)
        hist = [dict(m) for m in (history if history is not None else self.history)][-C.HISTORY_TURNS * 2:]
        messages = [{'role': 'system', 'content': self.build_system(profile)}] + hist + \
                   [{'role': 'user', 'content': user_msg}]
        ctx = {'profile': profile, 'today': self.today, 'citations': []}
        trace, cited, cards = [], [], []
        used, nudges, steps = [], 0, 0
        wrote = False
        nudged_once = False
        care_nudged = False
        final = None

        for step in range(1, self.max_steps + 1):
            steps = step
            resp = self.client.chat(messages, tools=T.TOOLS, temperature=C.TEMPERATURE, max_tokens=C.MAX_TOKENS)
            tcs = resp.tool_calls
            if not tcs:
                content = (resp.content or '').strip()
                if (not care_nudged) and (not used) and steps < self.max_steps and looks_like_care_question(user_msg):
                    # 护理知识问题不能不经检索直接作答：提醒模型一次（设计 6.3：知识类问题必须经 query_care_knowledge）
                    care_nudged = True
                    messages.append({'role': 'assistant', 'content': content})
                    messages.append({'role': 'system', 'content': '这是护理/健康知识问题，不能直接回答。请立即调用 query_care_knowledge 检索资料，再依据返回片段回答并标注 [1][2][3]。'})
                    continue
                final = content
                break
            messages.append({'role': 'assistant', 'content': resp.content or '', 'tool_calls': [
                {'id': tc.id, 'type': 'function', 'function': {'name': tc.name, 'arguments': tc.arguments}}
                for tc in tcs]})

            for tc in tcs:
                name = tc.name
                try:
                    args = json.loads(tc.arguments) if isinstance(tc.arguments, str) else tc.arguments
                except Exception:
                    args = None
                if not isinstance(args, dict):
                    res = T.result(False, None, '参数错误：arguments 不是合法的 JSON 对象',
                                   '请重新输出该工具的 JSON 参数', 'INVALID_ARGS')
                    args = {}
                elif name == 'create_followup_reminder' and has_reschedule_intent(user_msg):
                    # 改期保护：不能把“改期”变成新建/重复提醒（改期已由编排层完成后，模型也可能再调一次 create）
                    res = T.result(
                        False, None,
                        '改期已完成，无需再新建提醒，本次没有创建' if wrote else '用户是要修改已有提醒的日期，不是新建提醒，本次没有创建',
                        '请直接告知用户改期结果，不要再调用任何工具' if wrote else '请先调用 query_followup_reminders(patient=被照护者) 查询已有提醒，再根据查询结果办理',
                        'RESCHEDULE_FIRST')
                else:
                    res = T.call_tool(name, args, ctx)
                if self.verbose:
                    print('  [工具调用] %s(%s) → ok=%s %s' % (
                        name, json.dumps(args, ensure_ascii=False), res['ok'], res['message']))
                trace.append({'step': step, 'name': name, 'arguments': args, 'ok': bool(res['ok']),
                              'error_code': res.get('error_code', ''), 'message': res.get('message', ''),
                              'by': 'model'})
                used.append(name)
                if res['ok'] and name == 'create_followup_reminder':
                    cards.append(res['data'])
                    wrote = True
                messages.append({'role': 'tool', 'tool_call_id': tc.id,
                                 'content': json.dumps(res, ensure_ascii=False)})

                # 编排层固定流程：改期（设计 6.4：update_followup_reminder 不作为大模型工具）
                if name == 'query_followup_reminders' and res['ok'] and has_reschedule_intent(user_msg) and not wrote:
                    upd = self._apply_reschedule(user_msg, res['data'], ctx)
                    if upd.get('updated'):
                        rec = upd['updated']
                        trace.append({'step': step, 'name': 'update_followup_reminder',
                                      'arguments': {'reminder_no': rec['reminder_no'], 'date': rec['remind_date']},
                                      'ok': True, 'error_code': '', 'by': 'orchestrator',
                                      'message': '已把提醒 %s 改期到 %s' % (rec['reminder_no'], rec['remind_date'])})
                        cards.append({'id': rec['reminder_no'], 'reminder_no': rec['reminder_no'],
                                      'patient': rec['patient'], 'item': rec['item'], 'date': rec['remind_date'],
                                      'advance_days': rec['advance_days'], 'note': rec.get('note', ''),
                                      'status': rec['status'], 'created_at': rec['created_at'],
                                      'updated': True})
                        messages.append({'role': 'system', 'content': upd['note']})
                        wrote = True
                    elif upd.get('note'):
                        messages.append({'role': 'system', 'content': upd['note']})

            # 催促：已调用查询工具但用户有办理类诉求，且还没有写操作
            if (not wrote) and (not nudged_once) and nudges < 2 and used and \
                    all(u in T.QUERY_TOOLS for u in used) and any(w in user_msg for w in WRITE_WORDS):
                nudges += 1
                nudged_once = True
                messages.append({'role': 'system', 'content':
                                 '用户还有办理类需求没有完成。请根据上面的查询结果继续调用相应工具办理；如果确实无法办理，请如实告诉用户原因。'})

        if final is None:
            if steps >= self.max_steps and trace:
                final = '步骤较多，我已暂停处理，请把问题拆开再问一次。'
            else:
                final = '抱歉，这次没有生成回复，请再说一次。'

        # 后置校验 1：写操作失败时不得说成成功
        fail_fallback = False
        failed_writes = [t for t in trace if t['name'] == 'create_followup_reminder' and not t['ok']
                         and t.get('error_code') != 'RESCHEDULE_FIRST']
        if failed_writes and not any(w in final for w in FAIL_WORDS):
            t = failed_writes[-1]
            final = '抱歉，没能记上这条复诊提醒：%s。%s' % (t['message'], '请换成今天起 30 天内的日期再试，或告诉我想改到哪一天。' if '日期' in t['message'] or 'INVALID' in t['error_code'] or '范围' in t['message'] else '您可以检查后让我再试一次。')
            fail_fallback = True

        # 后置校验 2：有引用片段但回答里没标编号时，补上参考来源
        cites = []
        for c in ctx.get('citations', []):
            if c not in cites:
                cites.append(c)
        if cites:
            label = {c['rank']: c for c in cites}
            if not re.search(r'\[\d+\]', final):
                lines = ['', '', '参考来源：']
                for c in cites:
                    lines.append('[%d] %s#%s' % (c['rank'], c['doc'], c['section']))
                final = final + '\n'.join(lines)

        if keep_history:
            self.history = (hist + [{'role': 'user', 'content': user_msg},
                                    {'role': 'assistant', 'content': final}])[-C.HISTORY_TURNS * 2:]

        return {
            'reply': final, 'citations': cites, 'tool_calls': trace,
            'reminder_card': cards[-1] if cards else None, 'steps': steps, 'nudges': nudges,
            'failure_fallback': fail_fallback, 'model': resp.model, 'degraded': self.degraded,
            'elapsed_ms': int((time.time() - t0) * 1000), 'messages': messages,
        }

    # ---------------- 改期 ----------------
    def _apply_reschedule(self, user_msg, rows, ctx):
        """查到提醒后，按用户原话把匹配的一条改期；返回 {'updated': rec} 或 {'note': 给模型的说明}。"""
        today = ctx['today']
        new_date, err = extract_reschedule_date(user_msg, today)
        if err:
            return {'note': '用户要求改期，但新日期不合法：%s。请如实向用户说明，不要修改提醒。' % err}
        if new_date is None:
            return {'note': '用户似乎想改期，但没有说出新日期。请向用户确认要改到哪一天。'}
        pending = [r for r in rows if r.get('status') == 'pending']
        if not pending:
            return {'note': '用户想改期，但该被照护者目前没有待完成的提醒。请如实告知用户。'}
        target = None
        if len(pending) == 1:
            target = pending[0]
        else:
            for r in pending:
                if r.get('item') and r['item'] in user_msg:
                    target = r
                    break
        if target is None:
            return {'note': '用户有多条待完成提醒，无法确定要改哪一条。请向用户确认提醒项目。'}
        new_adv = None
        m = re.search(r'提前\s*([1-7一二三四五六七])\s*天', user_msg)
        if m:
            tok = m.group(1)
            new_adv = int(tok) if tok.isdigit() else '一二三四五六七'.index(tok) + 1
        rec = store.update_reminder(target['reminder_no'], today,
                                    remind_date=new_date.isoformat(), advance_days=new_adv)
        return {'updated': rec, 'note': '编排出于用户要求已执行改期：提醒 %s（%s）的日期由 %s 改为 %s（提前 %d 天提醒），'
                                        '请据此告知用户新日期，不要说没有办理，也不要再调用 create_followup_reminder 或其他工具。' % (
                                            rec['reminder_no'], rec['item'], target['remind_date'],
                                            rec['remind_date'], rec['advance_days'])}
