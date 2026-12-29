import json
import os
import re

from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

CASE = '我这两天一直咳嗽，还有点发烧38度2，嗓子疼，该挂哪个科？'

json_prompt = [{'role': 'user', 'content':
    '你是医院分诊助手。根据患者主诉抽取信息，严格按下面的 JSON 结构输出：\n'
    '{"department":"科室","urgency":"普通|尽快|急诊","symptoms":["症状"],"duration":"病程","advice":"一句话建议"}\n'
    '约束：\n'
    '1. 只输出一个 JSON 对象，必须以 { 开头、以 } 结尾。\n'
    '2. 禁止输出任何解释、前后缀、说明文字，禁止使用 Markdown 代码围栏（```）。\n'
    '3. urgency 只能取 "普通"、"尽快"、"急诊" 三者之一。\n'
    '4. symptoms 为字符串数组，其余字段为字符串，5 个字段都必须存在。\n'
    '5. department 填推荐就诊科室，duration 填主诉中的病程，advice 为一句不超过 30 字的建议。\n'
    f'患者主诉：{CASE}'}]

必填字段 = ['department', 'urgency', 'symptoms', 'duration', 'advice']


def 清洗围栏(文本):
    文本 = 文本.strip()
    if 文本.startswith('```'):
        文本 = re.sub(r'^```[a-zA-Z]*\s*', '', 文本)
    文本 = re.sub(r'\s*```$', '', 文本).strip()
    return 文本


def 校验字段(数据):
    if not isinstance(数据, dict):
        return '顶层不是 JSON 对象'
    缺少 = [字段 for 字段 in 必填字段 if 字段 not in 数据]
    if 缺少:
        return '缺少字段: ' + ', '.join(缺少)
    if 数据['urgency'] not in ('普通', '尽快', '急诊'):
        return 'urgency 取值不合法: ' + str(数据['urgency'])
    if not isinstance(数据['symptoms'], list) or not all(isinstance(项, str) for 项 in 数据['symptoms']):
        return 'symptoms 不是字符串数组'
    字符串字段 = ['department', 'duration', 'advice']
    不合规 = [字段 for 字段 in 字符串字段 if not isinstance(数据[字段], str) or not 数据[字段].strip()]
    if 不合规:
        return '字段为空或不是字符串: ' + ', '.join(不合规)
    return ''


def 分析缺口(原始, 错误):
    原因 = []
    if '```' in 原始:
        原因.append('输出仍带 Markdown 代码围栏，约束第 2 条对围栏的禁止不够硬')
    if 原始.strip()[:1] != '{':
        原因.append('JSON 前后夹带了解释文字，约束第 2 条未能把输出锁死在 JSON 内')
    if 'Extra data' in str(错误):
        原因.append('JSON 之后还有多余内容，约束第 1 条“只输出一个 JSON 对象”需要更明确')
    错误文本 = str(错误)
    if 'Expecting' in 错误文本:
        原因.append('输出不是合法 JSON 语法，约束里需要强调引号、逗号等格式')
    if '缺少字段' in 错误文本 or '不合法' in 错误文本 or '字符串数组' in 错误文本:
        原因.append('字段缺失或取值越界，约束第 3、4 条的字段要求没有落实')
    if not 原因:
        原因.append('模型未按约束输出，需要在约束层进一步强调“只输出 JSON”')
    return '；'.join(原因)


成功次数 = 0
for 次 in range(1, 11):
    resp = client.chat.completions.create(
        model='deepseek-chat',
        messages=json_prompt,
        temperature=0.7,
        max_tokens=300,
    )
    原始输出 = resp.choices[0].message.content
    try:
        数据 = json.loads(清洗围栏(原始输出))
        问题 = 校验字段(数据)
        if 问题:
            raise ValueError(问题)
        成功次数 += 1
        print(f"第{次}次 成功: department={数据['department']} urgency={数据['urgency']} "
              f"symptoms={数据['symptoms']} duration={数据['duration']} advice={数据['advice']}")
    except Exception as 错误:
        print(f'第{次}次 失败: {错误}')
        print('原始输出:', repr(原始输出))
        print('提示词缺口分析:', 分析缺口(原始输出 or '', 错误))

print(f'解析成功次数: {成功次数}/10，解析成功率: {成功次数 * 10}%')
