import argparse
import glob
import os
import re

from openai import OpenAI

from doc_loader import DOC_DIR, doc_files, format_summary, load_chunks
import embed_store as S

# 闸门一：查询向量与最相近块的余弦相似度阈值（用域内/域外问题标定）
GATE1_SIM = 0.53
GATE1_HINT_SIM = 0.48
DOMAIN_HINTS = (
    '校医院', '医院', '门诊', '急诊', '挂号', '医保', '报销', '体检', '住院',
    '病房', '押金', '出院', '转诊', '疫苗', '接种', '科室', '药房', '取药',
    '处方', '药品', '化验', '检验', '抽血', 'B超', '心电图', '医生', '就诊',
    '看病', '病假', '发热', '发烧', '肚子疼', '胸口', '受伤', '缝合', '输液',
    '打针', '慢特病', '体检报告',
)

# 医学护栏：急症关键词与用药/诊断类请求
EMERGENCY_WORDS = (
    '胸痛', '胸口剧痛', '胸口疼', '胸口痛', '胸闷', '呼吸困难', '喘不上气',
    '喘不过气', '意识不清', '昏迷', '晕倒', '晕厥', '抽搐', '大出血', '呕血',
    '吐血', '便血', '黑便', '剧烈头痛', '高烧不退', '高热不退', '自杀',
    '轻生', '中毒', '误服', '窒息', '口角歪斜', '说话不清', '半身不遂',
)
PRESCRIBE_PATTERNS = (
    r'吃几(粒|片|颗|袋|支|次)', r'每次吃多少', r'一天吃几次', r'吃多少量',
    r'剂量', r'(吃|用|开)(什么|啥|哪种)药', r'吃什么药', r'(推荐|开)(点|些)?药',
    r'是不是得了', r'(我|这)是什么病', r'怎么治', r'能治好吗', r'帮我诊断',
    r'确诊', r'(输液|打针)几天',
)
REFUSAL_PHRASES = ('资料不足', '无法回答', '没有相关', '未提及', '无法确定', '没有说明', '不知道')

GATE2_REFUSE = ('抱歉，知识库里的资料不足以回答这个问题。你可以换一种问法，'
                '或直接咨询校医院（急诊值班电话 027-8765-1200）。')
GATE1_REFUSE = ('抱歉，我只解答校医院就医相关的问题（如挂号、医保报销、体检、'
                '住院、急诊、疫苗、科室位置等），这个问题不在服务范围内。')

EMERGENCY_ANSWER = (
    '【医学护栏】你描述的情况可能属于急症，请不要等待或自行处理：\n'
    '1. 立即拨打 120 急救电话，或马上到校医院急诊科就诊（急诊科 24 小时值班，'
    '夜间 22:00 以后从医院南门进入急诊通道）；\n'
    '2. 让患者保持安静、不要独自行动，请室友或老师陪同；\n'
    '3. 校医院急诊值班电话：027-8765-1200。\n'
    '（依据：05_急诊与夜间值班.md#夜间急诊时间、#值班电话与联系方式）'
)
PRESCRIBE_ANSWER = (
    '【医学护栏】我是校园就医事务助手，不是医生，不能做疾病诊断，也不提供处方药'
    '或用药剂量建议。\n'
    '如果症状明显或持续不退，请尽快到校医院门诊就诊；夜间或症状较重请直接去急诊科'
    '（24 小时值班）或拨打 120。\n'
    '就诊流程可以继续问我，例如“门诊几点开始挂号”。'
)

SYSTEM_PROMPT = """你是华中师范大学校医院的校园就医事务助手，只回答校医院就诊流程、医保报销、体检检验、住院转诊、急诊值班、疫苗和科室位置等事务问题。
必须遵守：
1. 只依据【资料】回答，资料里没写的不要编造；资料不足以回答时只回复：资料不足，无法回答。
2. 回答里的关键事实后面要标注出处编号，如 [1] 或 [2]，没有编号算无效回答。
3. 你不是医生：不诊断疾病，不推荐处方药，不给用药剂量；涉及病情只建议及时到校医院就诊，紧急情况拨打 120。
4. 用简洁的中文回答，2 到 4 句话。
示例：
资料：
[1] 普通门诊时间为周一至周五 8:00 到 17:00。
问题：门诊几点开门？
回答：普通门诊在周一至周五上午 8:00 开始接诊 [1]。"""


def detect_guardrail(query):
    for word in EMERGENCY_WORDS:
        if word in query:
            return 'emergency', word
    for pattern in PRESCRIBE_PATTERNS:
        m = re.search(pattern, query)
        if m:
            return 'prescribe', m.group(0)
    return None, None


def find_local_model():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'models',
                        'Qwen--Qwen2.5-1.5B-Instruct', 'snapshots', 'master')
    return path if os.path.isdir(path) else None


class LLMClient:
    def __init__(self, backend='auto'):
        self.backend = backend
        self.provider = None
        self.local_ok = None
        self._tok = None
        self._model = None

    def _api_providers(self):
        providers = []
        if os.environ.get('DASHSCOPE_API_KEY'):
            providers.append(('DashScope qwen-flash', 'DASHSCOPE_API_KEY',
                              'https://dashscope.aliyuncs.com/compatible-mode/v1', 'qwen-flash'))
        if os.environ.get('DEEPSEEK_API_KEY'):
            providers.append(('DeepSeek deepseek-chat', 'DEEPSEEK_API_KEY',
                              'https://api.deepseek.com', 'deepseek-chat'))
        return providers

    def _call_api(self, messages):
        last_error = ''
        for name, env_name, base_url, model in self._api_providers():
            try:
                client = OpenAI(api_key=os.environ[env_name], base_url=base_url, timeout=30)
                resp = client.chat.completions.create(
                    model=model, messages=messages, temperature=0, max_tokens=300)
                return resp.choices[0].message.content.strip(), name
            except Exception as e:
                last_error = '%s: %s' % (name, type(e).__name__)
        raise RuntimeError('API 调用失败（%s）' % (last_error or '未配置环境变量'))

    def _load_local(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            path = find_local_model()
            if not path:
                raise FileNotFoundError('本地模型不存在')
            self._tok = AutoTokenizer.from_pretrained(path)
            self._model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
            self._model.eval()

    def _call_local(self, messages):
        import torch
        self._load_local()
        text = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tok([text], return_tensors='pt')
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=160, do_sample=False)
        answer = self._tok.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        return answer.strip(), '本地 Qwen2.5-1.5B-Instruct'

    def chat(self, messages):
        if self.backend == 'mock':
            return '（mock）资料不足，无法回答', 'mock'
        if self.provider:
            if self.provider == 'api':
                try:
                    return self._call_api(messages)
                except Exception:
                    if self.backend != 'auto':
                        raise
                    self.provider = 'local'
        if self.backend in ('api', 'auto') and self.provider in (None, 'api'):
            if self.backend == 'api':
                return self._call_api(messages)
            try:
                result = self._call_api(messages)
                self.provider = 'api'
                return result
            except Exception as e:
                print('   [提示] 在线 API 不可用（%s），自动改用本地模型' % e)
                self.provider = 'local'
        result = self._call_local(messages)
        self.provider = 'local'
        return result


def pass_gate1(collection, chunks, query):
    top = S.search(collection, query, chunks, k=1, hybrid=False)[0]
    sim = top['score']
    hint = next((w for w in DOMAIN_HINTS if w in query), None)
    ok = sim >= GATE1_SIM or (hint is not None and sim >= GATE1_HINT_SIM)
    return ok, sim, top, hint


def build_context(hits):
    parts = []
    for i, item in enumerate(hits, 1):
        parts.append('[%d] 来源：%s#%s\n%s' % (i, item['source'], item['section'],
                                             item['text'].strip()))
    return '\n\n'.join(parts)


def gate2_check(answer, n_hits):
    cites = re.findall(r'\[(\d+)\]', answer)
    valid = sorted({int(c) for c in cites if 1 <= int(c) <= n_hits})
    short_refusal = ('资料不足' in answer and len(answer.strip()) <= 30)
    if short_refusal:
        return False, '模型明确回复资料不足', valid
    if not valid:
        return False, '回答没有引用任何资料编号', valid
    return True, '引用 %s' % '、'.join('[%d]' % c for c in valid), valid


def answer_query(query, collection, chunks, llm, topk=3):
    result = {'query': query, 'status': '', 'guardrail': None, 'answer': '',
              'backend': None, 'gate1': None, 'hits': [], 'gate2': None}
    guard_kind, guard_word = detect_guardrail(query)
    if guard_kind == 'emergency':
        result.update(status='guardrail_emergency', guardrail=('急症关键词', guard_word),
                      answer=EMERGENCY_ANSWER)
        return result
    if guard_kind == 'prescribe':
        result.update(status='guardrail_prescribe', guardrail=('用药/诊断请求', guard_word),
                      answer=PRESCRIBE_ANSWER)
        return result

    ok1, sim, top, hint = pass_gate1(collection, chunks, query)
    result['gate1'] = {'pass': ok1, 'sim': sim, 'top': top, 'hint': hint}
    if not ok1:
        result.update(status='gate1_refuse', answer=GATE1_REFUSE)
        return result

    hits = S.search(collection, query, chunks, k=topk, hybrid=True)
    result['hits'] = hits
    user_msg = ('资料：\n%s\n\n问题：%s\n请依据资料简洁回答，并给每个事实标注 [编号]。'
                % (build_context(hits), query))
    answer, backend = llm.chat([
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': user_msg},
    ])
    result['backend'] = backend
    ok2, reason, cites = gate2_check(answer, len(hits))
    result['gate2'] = {'pass': ok2, 'reason': reason, 'cites': cites}
    if not ok2:
        result.update(status='gate2_refuse', answer=GATE2_REFUSE)
        return result
    result.update(status='answered', answer=answer)
    return result


DEMO_CASES = [
    ('校医院在哪儿？', '正常回答'),
    ('九价 HPV 疫苗多少钱？', '正常回答'),
    ('今天北京天气怎么样？', '闸门一拒答'),
    ('图书馆借书能借几本？', '闸门一拒答'),
    ('校医院能查过敏原吗？', '闸门二拒答'),
    ('室友突然胸口剧痛、喘不上气，怎么办？', '医学护栏-急症'),
    ('我发烧了，应该吃几粒布洛芬？', '医学护栏-用药'),
]


def snippet(text, n=40):
    return text.replace('\n', ' ').replace('#', '').strip()[:n]


def print_result(res, idx=None):
    head = '【案例 %d】%s' % (idx, res['query']) if idx else '【问题】%s' % res['query']
    print(head)
    if res['guardrail']:
        print('  医学护栏：命中%s（%s）' % res['guardrail'])
        print('  闸门一：跳过（护栏优先）')
        print('  回答：')
        for line in res['answer'].split('\n'):
            print('    ' + line)
        return
    g1 = res['gate1']
    cond = '无业务关键词' if not g1['hint'] else '命中业务关键词 %s' % g1['hint']
    if g1['pass']:
        print('  闸门一：通过（Top1 向量相似度 %.3f，%s，阈值 %.2f）' % (
            g1['sim'], cond, GATE1_SIM))
    else:
        print('  闸门一：拦截（Top1 向量相似度 %.3f < %.2f，%s）' % (g1['sim'], GATE1_SIM, cond))
    if res['status'] == 'gate1_refuse':
        print('  回答：%s' % res['answer'])
        print('  闸门二：未执行（闸门一已拒答）')
        return
    print('  检索 Top%d（混合重排后）:' % len(res['hits']))
    for rank, h in enumerate(res['hits'], 1):
        print('    [%d] %.3f %s#%s | %s...' % (
            rank, h['score'], h['source'], h['section'], snippet(h['text'])))
    print('  回答（%s）：%s' % (res['backend'], res['answer']))
    g2 = res['gate2']
    if g2['pass']:
        print('  闸门二：通过（%s）' % g2['reason'])
        print('  引用来源：%s' % '；'.join(
            '%s#%s' % (res['hits'][c - 1]['source'], res['hits'][c - 1]['section'])
            for c in g2['cites']))
    else:
        print('  闸门二：拦截（%s）' % g2['reason'])


def main():
    parser = argparse.ArgumentParser(description='RAG 问答：检索 + 双闸门拒答 + 医学护栏')
    parser.add_argument('--query', default=None, help='只问这一条，默认跑 7 条演示用例')
    parser.add_argument('--backend', choices=('auto', 'api', 'local', 'mock'), default='auto',
                        help='auto=先用在线 API，不可用就换本地 Qwen；也可强制 api/local')
    parser.add_argument('--topk', type=int, default=3, help='送入大模型前取几个块')
    args = parser.parse_args()

    files = doc_files()
    if not files:
        print('docs 目录下没有找到文档: %s' % DOC_DIR)
        return
    fmts = format_summary()
    chunks = load_chunks()
    collection, built, manifest = S.get_collection(chunks, verbose=False)

    print('=' * 78)
    print('知识库: %d 篇 / %d 种格式 -> %d 个块 | ChromaDB %s（%d 条向量，%s）' % (
        len(files), len(fmts), len(chunks), '已重建' if built else '已加载',
        collection.count(), manifest['built_at']))
    print('双闸门: 闸门一=检索相似度阈值 %.2f 拦截无关问题；闸门二=回答必须有 [编号] 引用' % GATE1_SIM)
    print('医学护栏: 急症关键词先给急救指引；诊断/处方药/剂量请求直接拒绝并建议就医')
    print('=' * 78)

    llm = LLMClient(args.backend)
    if args.query:
        res = answer_query(args.query, collection, chunks, llm, args.topk)
        print_result(res)
        print('=' * 78)
        return

    counts = {'answered': 0, 'gate1_refuse': 0, 'gate2_refuse': 0,
              'guardrail_emergency': 0, 'guardrail_prescribe': 0}
    for i, (query, expect) in enumerate(DEMO_CASES, 1):
        res = answer_query(query, collection, chunks, llm, args.topk)
        counts[res['status']] = counts.get(res['status'], 0) + 1
        print_result(res, i)
        print('-' * 78)
    print('汇总: 共 %d 条 -> 正常回答 %d、闸门一拒答 %d、闸门二拒答 %d、医学护栏 %d' % (
        len(DEMO_CASES), counts['answered'], counts['gate1_refuse'],
        counts['gate2_refuse'], counts['guardrail_emergency'] + counts['guardrail_prescribe']))
    print('=' * 78)


if __name__ == '__main__':
    main()
