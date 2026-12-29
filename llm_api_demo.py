import os

from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DASHSCOPE_API_KEY"],
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

response = client.chat.completions.create(
    model="qwen-flash",  # 模型名：flash 便宜快速，plus/max 更强
    messages=[
        {"role": "system", "content": "你是一名简洁的大模型学习助手。"},
        {"role": "user", "content": "用一句话解释什么是下一个词预测。"},
    ],
    temperature=0.7,
    max_tokens=200,
)

print(response.choices[0].message.content)  # 模型回答
print(response.usage)  # token 用量（用来算成本）
