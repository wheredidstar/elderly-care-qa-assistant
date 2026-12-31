# -*- coding: utf-8 -*-
"""智能体模块配置：路径与运行参数（与设计说明书第 6.3、6.4、8 章一致）。"""
import os
from datetime import date

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
EVAL_DIR = os.path.join(BASE_DIR, 'eval')

# 存储文件（设计 7.4 表 7-8）
PROFILES_PATH = os.path.join(DATA_DIR, 'profiles.json')
REMINDERS_PATH = os.path.join(DATA_DIR, 'reminders.json')
MEMORY_PATH = os.path.join(DATA_DIR, 'agent_memory.json')
DOCTORS_PATH = os.path.join(DATA_DIR, 'family_doctors.csv')

# 运行参数
MAX_STEPS = 6            # 单请求 ReAct 工具循环上限
HISTORY_TURNS = 10       # 短期记忆：最近 10 轮（20 条消息）
MAX_TOKENS = 480         # 单次生成上限（回答要求简短，避免本地模型截断/耗时）
TEMPERATURE = 0.2
DATE_RANGE_DAYS = 30     # 复诊日期可预约范围：今天至未来 30 天
ADVANCE_MIN, ADVANCE_MAX = 1, 7
MEMORY_MAX_REMINDERS = 50

WEEKDAYS = ('周一', '周二', '周三', '周四', '周五', '周六', '周日')
CN_WEEKDAYS = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '日': 7, '天': 7}

MODEL_DIR_CANDIDATES = (
    os.path.join(BASE_DIR, 'models', 'gguf'),
)


def today():
    """业务日期：默认系统当天；设置环境变量 CARE_TODAY=YYYY-MM-DD 可固定日期复现评测。"""
    s = os.environ.get('CARE_TODAY', '').strip()
    if s:
        return date.fromisoformat(s)
    return date.today()


def local_gguf_path():
    """models/gguf 下的 4bit GGUF（llama.cpp 用，Qwen2.5-3B-Instruct）。"""
    hits = []
    for root in MODEL_DIR_CANDIDATES:
        if not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root):
            for fn in files:
                if fn.lower().endswith('.gguf'):
                    hits.append(os.path.join(dirpath, fn))
    hits.sort(key=lambda p: (0 if '3b' in os.path.basename(p).lower() else 1,
                             0 if 'q4_k_m' in os.path.basename(p).lower() else 1, p))
    return hits[0] if hits else None
