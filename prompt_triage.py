import os

from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

# ============== 实验1：零样本 vs 少样本（主诉->科室分诊） ==============
CASE = '我这两天一直咳嗽，还有点发烧38度2，嗓子疼，该挂哪个科？'

# 四层：角色 / 任务 / 约束 / 输出格式
zero_shot = [{'role': 'user', 'content':
    f'你是医院分诊助手。\n'
    f'根据患者主诉推荐就诊科室。\n'
    f'只回答科室名称，不得出现解释性文字。\n'
    f'直接输出一个科室名称，不要加序号、标点或前后缀。\n'
    f'患者主诉：{CASE}'}]

FEW_CONTENT = (
    '你是医院分诊助手。根据患者主诉推荐就诊科室，只输出“科室名（就诊类型）”，就诊类型分普通门诊和急诊，不要解释。\n'
    '主诉：最近饭后总是反酸、烧心，躺下更明显 → 消化内科（普通门诊）\n'
    '主诉：胸口压榨性疼痛，大汗淋漓，持续二十分钟不缓解 → 心内科（急诊）\n'
    '主诉：右手腕摔了一跤，肿得动不了 → 骨科（普通门诊）\n'
    '主诉：' + CASE + ' →'
)
few_shot = [{'role': 'user', 'content': FEW_CONTENT}]


def ask(messages):
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,
        temperature=0,
        max_tokens=32,
    )
    return resp.choices[0].message.content.strip()


print('零样本输出:', ask(zero_shot))
print('少样本输出:', ask(few_shot))

# 破坏实验：去掉第 2 个示例的 → 再跑，跑完恢复原样
broken = [{'role': 'user', 'content': FEW_CONTENT.replace('不缓解 → 心内科', '不缓解 心内科')}]
print('破坏实验输出（去掉示例2的→）:', ask(broken))
