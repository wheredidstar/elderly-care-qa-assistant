# -*- coding: utf-8 -*-
"""命令行入口：
    python -m agent "奶奶下周三复查血压，帮我记一下"   # 单条对话（保持会话内记忆）
    python -m agent --eval [--no-reset]                # 跑 M3 全部评测并写 eval/M3_工具调用评测结果.json
    python -m agent --reset                            # 清空复诊提醒与长期记忆
"""
import argparse
import json
import os
import sys
import time

from . import config as C
from . import llm, store


def _client(provider, verbose=True):
    return llm.build_client(provider, verbose=verbose)


def run_query(text, provider='auto', profile_id=None, verbose=True):
    client, label, degraded = _client(provider, verbose=verbose)
    from .core import Agent
    ag = Agent(client, degraded=degraded, profile_id=profile_id, verbose=False)
    out = ag.run(text)
    print('用户：%s' % text)
    for t in out['tool_calls']:
        print('  [工具调用] %s(%s)%s → ok=%s %s' % (
            t['name'], json.dumps(t['arguments'], ensure_ascii=False),
            '' if t.get('by', 'model') == 'model' else '[编排层]', t['ok'], t.get('message', '')))
    print('助手：%s' % out['reply'])
    for c in out['citations']:
        print('  [%d] %s#%s' % (c['rank'], c['doc'], c['section']))
    print('（模型：%s；%d 轮，%.1f 秒）' % (out['model'], out['steps'], out['elapsed_ms'] / 1000.0))
    return out


def run_eval(provider='auto', reset=True):
    from . import evaluate
    t0 = time.time()
    if reset:
        store.reset_runtime()
    today = C.today()
    print('=' * 86)
    print('老年人健康照护问答助手 —— M3 智能体闭环（4 个工具 + ReAct 循环 + 两层记忆）')
    print('日期：%s（%s）    运行时间：%s' % (today.isoformat(), C.WEEKDAYS[today.weekday()],
                                       time.strftime('%Y-%m-%d %H:%M:%S')))
    print('参数：MAX_STEPS=%d（单请求最多 6 轮工具调用）  HISTORY_TURNS=%d（短期记忆最近 10 轮）  temperature=%.1f  日期范围：今天起 %d 天' % (
        C.MAX_STEPS, C.HISTORY_TURNS, C.TEMPERATURE, C.DATE_RANGE_DAYS))
    print('工具：query_care_knowledge / query_family_doctor / create_followup_reminder / query_followup_reminders')
    print('数据：%s（重置提醒与长期记忆）' % ('是' if reset else '否'))
    print('=' * 86)
    client, label, degraded = _client(provider, verbose=True)
    print('模型：%s    降级模式：%s' % (label, '是（在线 API 不可用，自动切换本地模型）' if degraded else '否'))
    print('=' * 86)

    print('\n一、5 条工具调用案例（查家庭医生 / 创建提醒 / 查询提醒 / 修改提醒 / 多步串联）')
    print('-' * 86)
    cases, summary = evaluate.run_cases(client, degraded, today, verbose=True)
    print('\n汇总：工具选择正确 %d/%d，参数正确 %d/%d，整体通过 %d/%d' % (
        summary['tool_selection'], summary['total'], summary['params'], summary['total'],
        summary['pass'], summary['total']))

    print('\n二、附加验证（RAG 工具 / 多轮指代 / 长期记忆 / 失败说明 / 参数校验 / 轮次上限）')
    print('-' * 86)
    extra = evaluate.run_extra(client, degraded, today, verbose=True)

    elapsed = time.time() - t0
    path = evaluate.write_result(cases, summary, extra, label, degraded, today, elapsed)

    print('\n' + '=' * 86)
    print('验收对照（项目计划 M3 智能体闭环）')
    print('  5/5 工具选择与参数正确：%d/%d 通过（工具选择 %d/%d，参数 %d/%d）' % (
        summary['pass'], summary['total'], summary['tool_selection'], summary['total'],
        summary['params'], summary['total']))
    print('  3 轮内指代正确：%s（第 2 轮补全“帮我记一下”为 奶奶/复查血糖/2027-01-06/提前 1 天）' % (
        '通过' if extra['multi_turn_reference']['pass'] else '未通过'))
    print('  单请求 ≤6 轮：%s（超过 6 轮返回“步骤较多”兜底）' % (
        '通过' if extra['round_limit']['pass'] else '未通过'))
    print('  失败有说明：%s（日期超范围返回 INVALID_DATE，回答说明原因且未写入）' % (
        '通过' if extra['failure_case']['pass'] else '未通过'))
    print('  附加：护理知识问答 %s ｜ 长期记忆 %s ｜ 参数校验 %d/%d' % (
        '通过' if extra['rag_demo']['pass'] else '未通过',
        '通过' if extra['long_term_memory']['pass'] else '未通过',
        extra['param_validation']['pass'], extra['param_validation']['total']))
    print('评测结果已写入：%s' % path)
    print('总用时：%.1f 秒' % elapsed)
    print('=' * 86)
    return cases, summary, extra


def main():
    ap = argparse.ArgumentParser(prog='python -m agent', description='老年人健康照护问答助手 · 智能体模块')
    ap.add_argument('query', nargs='*', help='单条提问；不传则配合 --eval / --reset')
    ap.add_argument('--eval', action='store_true', help='运行 M3 全部评测')
    ap.add_argument('--no-reset', action='store_true', help='评测前不清空提醒与长期记忆')
    ap.add_argument('--reset', action='store_true', help='清空复诊提醒与长期记忆')
    ap.add_argument('--provider', default='auto', choices=['auto', 'dashscope', 'deepseek', 'local'])
    args = ap.parse_args()

    if args.reset:
        store.reset_runtime()
        print('已清空：data/reminders.json、data/agent_memory.json')
        if not args.query and not args.eval:
            return
    if args.eval:
        run_eval(provider=args.provider, reset=not args.no_reset)
        return
    if args.query:
        run_query(' '.join(args.query), provider=args.provider)
        return
    ap.print_help()


if __name__ == '__main__':
    main()
