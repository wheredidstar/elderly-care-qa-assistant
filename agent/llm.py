# -*- coding: utf-8 -*-
"""模型客户端：在线（DashScope → DeepSeek）优先，失败自动降级本地 Qwen2.5-3B-Instruct（GGUF 4bit）。

对外统一接口：client.chat(messages, tools=None, temperature=0.2, max_tokens=600) -> LLMResponse(content, tool_calls, model)
- messages 使用 OpenAI Chat Completions 的 dict 结构（system / user / assistant[tool_calls] / tool）
- tool_calls 中每项为 ToolCall(id, name, arguments)，arguments 为 JSON 字符串
"""
import json
import os
import re

from . import config as C


class ToolCall:
    def __init__(self, id, name, arguments):
        self.id = id
        self.name = name
        self.arguments = arguments if isinstance(arguments, str) else json.dumps(arguments or {}, ensure_ascii=False)


class LLMResponse:
    def __init__(self, content='', tool_calls=None, model=''):
        self.content = content or ''
        self.tool_calls = tool_calls or []
        self.model = model


def _parse_qwen_tool_calls(text, seq_start=0):
    """从 Qwen2.5 的 <tool_call>{...}</tool_call> 文本里解析工具调用（llama.cpp 0.3.x 不自动解析）。"""
    calls, seq = [], seq_start
    raws = [m.group(1).strip() for m in re.finditer(r'<tool_call>\s*(.*?)\s*</tool_call>', text or '', re.S)]
    if not raws:
        bare = re.sub(r'^```(?:json)?|```$', '', (text or '').strip(), flags=re.M).strip()
        if bare.startswith('{') and '"name"' in bare and ('"arguments"' in bare or '"parameters"' in bare):
            raws = [bare]
    for raw in raws:
        cands = [raw]
        if raw.startswith('{'):
            cands.append(raw[1:])
        if raw.startswith('{') and raw.endswith('}'):
            cands.append(raw[1:-1])
        if raw.endswith('}'):
            cands.append(raw[:-1])
        obj = None
        for cand in cands:
            try:
                obj = json.loads(cand)
                break
            except Exception:
                continue
        if not isinstance(obj, dict) or 'name' not in obj:
            continue
        args = obj.get('arguments', obj.get('parameters', {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        if not isinstance(args, dict):
            args = {}
        seq += 1
        calls.append(ToolCall('call_local_%d' % seq, obj['name'], json.dumps(args, ensure_ascii=False)))
    return calls, seq


class LocalLlamaClient:
    """本地 Qwen2.5-3B-Instruct GGUF（CPU 推理），接口与在线客户端一致。"""

    def __init__(self, model_path, n_ctx=8192, n_threads=None):
        from llama_cpp import Llama
        self.model_path = model_path
        self.label = '本地 Qwen2.5-3B-Instruct（GGUF 4bit，CPU）'
        self.llm = Llama(model_path=model_path, n_ctx=n_ctx,
                         n_threads=n_threads or (os.cpu_count() or 8), verbose=False)
        self.seq = 0

    def chat(self, messages, tools=None, temperature=C.TEMPERATURE, max_tokens=C.MAX_TOKENS):
        out = self.llm.create_chat_completion(
            messages=messages, tools=tools or None, temperature=temperature, max_tokens=max_tokens)
        m = out['choices'][0]['message']
        content = (m.get('content') or '').strip()
        calls = []
        for tc in (m.get('tool_calls') or []):
            fn = tc.get('function') or {}
            if not fn.get('name'):
                continue
            args = fn.get('arguments', '{}')
            if isinstance(args, dict):
                args = json.dumps(args, ensure_ascii=False)
            self.seq += 1
            calls.append(ToolCall(tc.get('id') or 'call_local_%d' % self.seq, fn['name'], args))
        if not calls and '<tool_call>' in content:
            calls, self.seq = _parse_qwen_tool_calls(content, self.seq)
            if calls:
                content = re.sub(r'<tool_call>.*?</tool_call>', '', content, flags=re.S).strip()
        return LLMResponse(content, calls, self.label)


class OnlineClient:
    """OpenAI 兼容接口（DashScope 通义千问 / DeepSeek）。"""

    def __init__(self, api_key, base_url, model, label=None):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=40, max_retries=0)
        self.model = model
        self.label = label or model

    def chat(self, messages, tools=None, temperature=C.TEMPERATURE, max_tokens=C.MAX_TOKENS):
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools or None, temperature=temperature,
            max_tokens=max_tokens)
        m = resp.choices[0].message
        calls = []
        for tc in (m.tool_calls or []):
            calls.append(ToolCall(tc.id, tc.function.name, tc.function.arguments or '{}'))
        return LLMResponse(m.content or '', calls, self.label)


def _try_online(name, env_key, base_url, model):
    key = os.environ.get(env_key, '').strip()
    if not key:
        return None, '%s 未设置' % env_key
    try:
        c = OnlineClient(key, base_url, model, label='%s（在线）' % model)
        c.client.chat.completions.create(
            model=model, messages=[{'role': 'user', 'content': '只回复两个字：收到'}],
            temperature=0, max_tokens=8)
        return c, ''
    except Exception as e:
        msg = str(e)
        if '401' in msg or 'Authentication' in type(e).__name__ or 'invalid_api_key' in msg.lower():
            return None, '%s 的 Key 无效或已过期（401）' % env_key
        return None, '%s 调用失败（%s）' % (env_key, type(e).__name__)


def build_client(provider='auto', verbose=True):
    """返回 (client, label, degraded)。provider: auto / dashscope / deepseek / local。"""
    notes = []
    candidates = []
    if provider in ('auto', 'dashscope'):
        candidates.append(('dashscope', 'DASHSCOPE_API_KEY', 'https://dashscope.aliyuncs.com/compatible-mode/v1', 'qwen-flash'))
    if provider in ('auto', 'deepseek'):
        candidates.append(('deepseek', 'DEEPSEEK_API_KEY', 'https://api.deepseek.com', 'deepseek-chat'))
    for name, env_key, base_url, model in candidates:
        if provider not in ('auto', name):
            continue
        got, why = _try_online(name, env_key, base_url, model)
        if got:
            if verbose:
                print('[模型] 在线模型可用：%s' % got.label)
            return got, got.label, False
        notes.append(why)
    gguf = C.local_gguf_path()
    if not gguf:
        raise RuntimeError('没有可用的模型：在线模型不可用（%s），且 models/gguf 下没有本地 GGUF' % '；'.join(notes))
    if verbose:
        print('[模型] 在线模型不可用（%s），已降级为%s' % ('；'.join(notes) or '未选择在线模型', '本地 Qwen2.5-3B-Instruct（GGUF 4bit，CPU）'))
    client = LocalLlamaClient(gguf)
    return client, client.label, True
