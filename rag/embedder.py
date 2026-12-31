# -*- coding: utf-8 -*-
"""bge-small-zh-v1.5 向量编码：均值池化 + L2 归一化，输出 512 维向量。"""
import os

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from . import config as C

_STATE = {'tokenizer': None, 'model': None}


def load_model():
    if _STATE['model'] is None:
        if not os.path.isdir(C.EMBED_MODEL_DIR):
            raise FileNotFoundError('本地向量模型不存在: %s' % C.EMBED_MODEL_DIR)
        _STATE['tokenizer'] = AutoTokenizer.from_pretrained(C.EMBED_MODEL_DIR)
        _STATE['model'] = AutoModel.from_pretrained(C.EMBED_MODEL_DIR)
        _STATE['model'].eval()
    return _STATE['tokenizer'], _STATE['model']


@torch.no_grad()
def encode(texts, is_query=False, batch_size=16):
    tokenizer, model = load_model()
    if is_query:
        texts = [C.QUERY_INSTRUCTION + t for t in texts]
    outputs = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                          max_length=512, return_tensors='pt')
        hidden = model(**batch).last_hidden_state
        mask = batch['attention_mask'].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        outputs.append(pooled.cpu().numpy())
    return np.vstack(outputs).astype(np.float32)
