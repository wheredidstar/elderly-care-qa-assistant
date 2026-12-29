# 老年人健康照护问答助手（elderly-care-qa-assistant）

基于 **RAG + Function Calling** 的老年人健康照护问答与智能导诊助手，医疗 AIGC 应用开发实训项目（个人项目）。

## 功能

- **护理知识问答（RAG）**：文档解析切块 → bge-small-zh 向量化 → ChromaDB 入库 → 混合检索重排 → 引用校验，相似度与引用双闸门，超纲问题拒答并给出安全提示
- **智能体与工具调用**：意图路由 + ReAct 多轮循环，4 个工具
  - 护理知识检索（RAG 注册为工具）
  - 家庭医生 / 排班查询
  - 复诊提醒创建
  - 复诊提醒查询
- **两层记忆**：短期 `history` 滑动窗口（最近若干轮对话）+ 长期 `agent_memory.json`（跨会话保留）
- **安全护栏**：急症、用药、隐私前置拦截（如跌倒后意识改变、剧烈疼痛、突发言语肢体异常 → 建议立即拨打 120）
- **模型降级**：在线 API（DashScope / DeepSeek）不可用时自动切换本地 Qwen2.5-3B-Instruct（GGUF 4bit），工具签名与循环逻辑不变

## 快速开始

```bash
# 1. 配置在线模型 Key（不写入代码；不配置则使用本地模型）
# Windows PowerShell:
$env:DEEPSEEK_API_KEY="sk-xxxx"
# CMD:
set DEEPSEEK_API_KEY=sk-xxxx

# 2. 运行
python fc_triage.py
```

## 目录说明

| 文件 / 目录 | 说明 |
| --- | --- |
| `fc_triage.py` | 主程序：Function Calling 导诊智能体（工具、ReAct 循环、两层记忆、护栏、降级） |
| `doc_loader.py` / `embed_store.py` | 文档解析切块、向量化与 ChromaDB 入库 |
| `rag_chroma.py` / `rag_llm.py` / `rag_eval.py` | RAG 检索、生成与 30 题评测 |
| `prompt_triage.py` / `prompt_eval.py` | 提示词与 Prompt 评测 |
| `json_extract.py` | 结构化输出解析 |
| `docs/` | 知识库文档（md / pdf / docx / html / csv / json / txt） |
| `docker_demo/` | Docker 部署示例（Dockerfile、app.py、requirements.txt） |
| `*_报告.txt` / `*_运行结果.txt` | 各阶段实验报告与运行记录 |

## 说明

- `models/`、`chroma_db/`、`.venv/`、`runs/`、`data/` 等目录体积大，不纳入版本管理，需本地生成或下载
- 项目中的健康与医疗内容仅用于课程演示，不作为临床诊疗依据
