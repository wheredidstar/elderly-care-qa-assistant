# 老年人健康照护问答助手（elderly-care-qa-assistant）

基于 **RAG + Function Calling** 的老年人健康照护问答与智能导诊助手，医疗 AIGC 应用开发实训项目（个人项目）。

## 功能

- **护理知识问答（RAG）**：文档解析切块 → bge-small-zh 向量化 → ChromaDB 入库 → 混合检索重排 → 引用校验，相似度与引用双闸门，超纲问题拒答并给出安全提示
- **智能体与工具调用**：意图路由 + ReAct 多轮循环（单请求 ≤6 轮），4 个工具
  - `query_care_knowledge` 护理知识检索（M2 的 RAG 注册为工具）
  - `query_family_doctor` 家庭医生团队 / 服务包查询
  - `create_followup_reminder` 复诊提醒创建
  - `query_followup_reminders` 复诊提醒查询（改期由编排层固定流程 `update_followup_reminder` 完成）
- **两层记忆**：短期 `history` 滑动窗口（最近 10 轮）+ 长期 `data/agent_memory.json`（跨会话保留）
- **安全护栏**：急症、用药、隐私前置拦截（M4 完成，见需求与设计文档；`fc_triage.py` 中有前期练习版实现）
- **模型降级**：在线 API（DashScope / DeepSeek）不可用（未配置 / 401 / 超时）时自动切换本地 Qwen2.5-3B-Instruct（GGUF 4bit），工具签名与循环逻辑不变

## 快速开始

```bash
# 1. 初始化演示数据（家庭医生模拟数据、档案、提醒与长期记忆）
python make_seed_data.py              # 已有数据不覆盖；--force 重置提醒与长期记忆

# 2. 单条对话（在线 Key 可选：不配置或失效时自动用本地模型）
python -m agent "奶奶下周三要去社区医院复查血压，帮我记一下，提前两天提醒。"

# 3. 运行 M3 全部评测（5 条工具案例 + 附加验证；在线模型约 30 秒，本地降级约 12 分钟）
python -m agent --eval
```

如需在线模型（PowerShell）：`$env:DEEPSEEK_API_KEY="sk-xxxx"`（Key 只放环境变量，用完即删，不写入任何文件）。

## 目录说明

| 文件 / 目录 | 说明 |
| --- | --- |
| `agent/` | 期末项目智能体包：`config` 参数、`dates` 日期解析、`store` 档案/提醒/长期记忆、`tools` 4 个工具与 JSON Schema、`llm` 在线/本地模型客户端、`core` ReAct 编排与改期/失败/引用后置校验、`evaluate` M3 评测 |
| `make_seed_data.py` | 生成 `data/family_doctors.csv`（模拟数据）、`data/profiles.json`、`data/reminders.json`、`data/agent_memory.json` |
| `knowledge/` | 期末项目知识库：35 篇老年人护理文档（7 种格式）+ 100 条 FAQ + 数据来源清单 |
| `rag/` | 期末项目 RAG 包：解析切块、bge 向量编码、ChromaDB 双集合索引、混合检索与闸门、30 题评测 |
| `eval/` | 30 题检索评测集、10 条超纲问题、`tool_cases_5.json`、M2 / M3 评测结果 JSON |
| `kb_content.py` / `make_knowledge.py` | 知识库内容数据与七种格式生成脚本 |
| `M2_知识库与评测_报告.txt` / `M2_知识库与评测_运行结果.txt` | M2 阶段报告与评测运行记录 |
| `M3_智能体闭环_报告.txt` / `M3_智能体闭环_运行结果.txt` | M3 阶段报告与评测运行记录 |
| `fc_triage.py` | 前期课上 Function Calling 练习：校医院导诊智能体（4 个校内工具、ReAct、记忆、降级），保留作对比 |
| `doc_loader.py` / `embed_store.py` / `rag_*.py` / `rag_chroma*.py` | 前期课程实验：文档解析、向量化、ChromaDB 与 RAG 评测练习 |
| `prompt_triage.py` / `prompt_eval.py` / `json_extract.py` | 提示词与结构化输出练习 |
| `docs/` | 前期实验用知识库文档（校医院导诊，7 种格式） |
| `docker_demo/` | Docker 部署示例（Dockerfile、app.py、requirements.txt） |
| `*_报告.txt` / `*_运行结果.txt` | 各阶段实验报告与运行记录 |

## 知识库与检索评测（M2，2026-12-30）

```bash
python make_knowledge.py              # 生成 knowledge/：35 篇护理文档 + 100 条 FAQ + 来源清单
python -m rag.build_index --force     # 构建向量索引（文档库 elderly_care_docs 146 块 + FAQ 库 elderly_care_faq 100 块）
python -m rag.evaluate                # 30 题检索评测 + 回答可用率 + 10 条超纲拒答 + 0.53 阈值标定
python -m rag.index "老人吃饭呛到怎么办"   # 单条检索演示
```

当前基线：Hit@3 96.7%（29/30）、回答可用率 96.7%（29/30）、超纲拒答 10/10、阈值 0.53 标定区间 (0.506, 0.560]。

## 智能体闭环（M3，2026-12-31）

```bash
python make_seed_data.py
python -m agent "我奶奶签约在和平里社区，有高血压，帮我查一下家庭医生团队？"
python -m agent "奶奶下周三要去社区医院复查血压，帮我记一下，提前两天提醒。"
python -m agent "奶奶那个复查血压的提醒，改到1月8号吧。"
python -m agent "老人吃饭老呛，饭怎么做才好咽？"
python -m agent --eval            # 评测并写 eval/M3_工具调用评测结果.json
python -m agent --reset           # 清空提醒与长期记忆
```

M3 实测（2026-12-31，模型链 DashScope qwen-flash → DeepSeek → 本地 Qwen2.5-3B-Instruct）：

- 在线 qwen-flash：整套评测 29.3 秒，工具选择 5/5、参数 5/5，附加 6 项全过（单条案例 1.0–2.2 秒）
- 自动降级本地 Qwen2.5-3B-Instruct GGUF 4bit（CPU）：首轮无 Key/Key 失效时自动触发，759 秒，同样 5/5 通过（留档 `eval/_degraded_backup/`）
- 5 条工具调用案例（查家庭医生 / 创建提醒 / 查询提醒 / 修改提醒 / 多步串联）：工具选择 5/5、参数 5/5
- 3 轮内指代正确（“奶奶下周三复查血糖”→“帮我记一下”→“她现在有哪些提醒”）；单请求 ≤6 轮；工具报错如实说明且不写入；参数校验 11/11
- 附加：护理知识问答（RAG 工具）通过，引用 3 条来源
- `data/` 下的提醒与长期记忆为运行时数据，不纳入版本库（`reminders.json`、`agent_memory.json` 可用 `--reset` 重置）
- 环境变量：`DASHSCOPE_API_KEY`（或 `DEEPSEEK_API_KEY`）存在时自动走在线，移除后自动降级本地；Key 不写入任何文件

## 说明

- `models/`、`chroma_db/`、`.venv/`、`runs/`、`data/` 等目录体积大，不纳入版本管理，需本地生成或下载
- 项目中的健康与医疗内容、家庭医生与提醒数据仅用于课程演示，不作为临床诊疗依据
