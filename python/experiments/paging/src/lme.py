"""LongMemEval harness: build each question's memory from its own haystack, retrieve, answer, judge.

    python src/lme.py --systems moyuan,rag,full --types knowledge-update --limit 5 --run pilot

Systems
  full    : every session (user+assistant turns, with dates) placed in the prompt  — long-context baseline
  rag     : bge-m3 dense retrieval over individual user turns, top-k with dates     — standard RAG baseline
  moyuan  : moyuan 2.4.7 MemoryService (default local mode, no curator), user turns ingested in time order,
            service clock set to the question date; context() output is what the reader sees
Reader and judge: DeepSeek (OpenAI-compatible API). Judge prompts are LongMemEval's own get_anscheck_prompt.
Everything per question is cached under runs/<run>/<system>/<qid>.json so reruns resume.
"""
import argparse, json, re, sys, time, hashlib, tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'longmemeval_s_cleaned.json'
import os
# LLM_PROVIDER=opencode (default since 2026-11-22: OpenCode Go, model hy4-flash-free) or deepseek (DeepSeek API, deepseek-flash).
# Runs before 2026-11-22 used opencode + deepseek-v4.1-flash (set LLM_MODEL=deepseek-v4.1-flash to reproduce them).
PROVIDER = os.environ.get('LLM_PROVIDER', 'opencode')
if PROVIDER == 'opencode':
    KEY = (ROOT / 'secrets' / 'opencode.key').read_text().strip(); BASE = 'https://opencode.ai/inference/go/openai/v1'
    READER = JUDGE = os.environ.get('LLM_MODEL', 'hy4-flash-free')
    HEADERS = {'User-Agent': 'moyuan-eval/1.0 (LongMemEval benchmark harness)'}
else:
    KEY = (ROOT / 'secrets' / 'deepseek.key').read_text().strip(); BASE = 'https://api.deepseek.com'
    READER = JUDGE = 'deepseek-flash'; HEADERS = {}
# Reasoning off: DeepSeek models take {"thinking": {"type": "disabled"}}; hy4 ignores that and needs reasoning_effort "none".
THINK_OFF = {'thinking': {'type': 'disabled'}} if READER.startswith('deepseek') else {'reasoning_effort': 'none'}

def guard_run(out):
    """Refuse to resume a run directory that was started with a different reader/judge model."""
    f = Path(out) / 'config.json'
    if f.exists():
        old = json.loads(f.read_text(encoding='utf-8'))
        if old.get('reader') and old['reader'] != READER:
            raise SystemExit(f"{out} was started with reader {old['reader']}; current reader is {READER}. Use a new --run name.")

# LongMemEval's judge prompts, taken verbatim from the official evaluate_qa.py
_src = (ROOT / 'src' / 'third_party' / 'lme_evaluate_qa.py').read_text(encoding='utf-8')
_fn = _src[_src.index('def get_anscheck_prompt'):]; _fn = _fn[:_fn.index('\n\n\n') if '\n\n\n' in _fn else len(_fn)]
_ns = {}; exec(_fn, _ns); get_anscheck_prompt = _ns['get_anscheck_prompt']

from openai import OpenAI
client = OpenAI(api_key=KEY, base_url=BASE, timeout=180, max_retries=0, default_headers=HEADERS)

# Transport only (results unaffected): one retry loop with exponential backoff that honours Retry-After, plus optional
# pacing (LLM_MIN_INTERVAL seconds between request starts, shared by all threads) so a run leaves rate-limit headroom
# for other users of the same account.
import random, threading
MIN_INTERVAL = float(os.environ.get('LLM_MIN_INTERVAL', '0'))
_pace_lock, _pace_next = threading.Lock(), [0.0]
RATE_LIMITED = [0]

def _pace():
    if MIN_INTERVAL <= 0: return
    with _pace_lock:
        wait = _pace_next[0] - time.time()
        if wait > 0: time.sleep(wait)
        _pace_next[0] = time.time() + MIN_INTERVAL

def chat(prompt, max_tokens=800, model=READER, session=None):
    from openai import RateLimitError, APIStatusError
    hdr = {'x-opencode-session': session} if (session and PROVIDER == 'opencode') else None
    for attempt in range(10):
        _pace()
        try:
            r = client.chat.completions.create(model=model, messages=[{'role': 'user', 'content': prompt}], temperature=0,
                                               max_tokens=max_tokens, extra_body=THINK_OFF, extra_headers=hdr)
            return r.choices[0].message.content or '', r.usage.prompt_tokens, r.usage.completion_tokens
        except Exception as e:
            if attempt == 9: raise
            delay = min(120, 5 * 2 ** attempt) * random.uniform(0.8, 1.2)
            if isinstance(e, RateLimitError) or (isinstance(e, APIStatusError) and e.status_code == 429):
                RATE_LIMITED[0] += 1
                try: delay = max(delay, float(e.response.headers.get('retry-after') or 0))
                except (TypeError, ValueError, AttributeError): pass
            time.sleep(delay)

def parse_date(s):  # '2023/05/20 (Sat) 02:21'
    return datetime.strptime(re.sub(r'\s*\(.*?\)\s*', ' ', s).strip(), '%Y/%m/%d %H:%M')

READ_PROMPT = ('I will give you several history chats between you and a user. Please answer the question based on the relevant chat history.\n\n\n'
               'History Chats:\n\n{history}\n\nCurrent Date: {date}\nQuestion: {question}\nAnswer:')

# ---------------------------------------------------------------- memory systems
def ctx_full(q):
    parts = []
    for date, sess in sorted(zip(q['haystack_dates'], q['haystack_sessions']), key=lambda x: parse_date(x[0])):
        parts.append(f'### Session Date: {date}\n' + '\n'.join(f"{t['role']}: {t['content']}" for t in sess))
    return '\n\n'.join(parts)

_EMB = None
def embedder():
    global _EMB
    if _EMB is None:
        from sentence_transformers import SentenceTransformer
        _EMB = SentenceTransformer('BAAI/bge-m3', device='cuda')
    return _EMB

def ctx_rag(q, k=10):
    turns = [(date, t['content']) for date, sess in zip(q['haystack_dates'], q['haystack_sessions']) for t in sess if t['role'] == 'user']
    m = embedder()
    import numpy as np
    m.max_seq_length = 1024
    E = m.encode([t for _, t in turns], batch_size=32, normalize_embeddings=True)
    qv = m.encode([q['question']], normalize_embeddings=True)[0]
    top = np.argsort(-(E @ qv))[:k]
    picked = sorted(top, key=lambda i: parse_date(turns[i][0]))
    return '\n\n'.join(f'### Session Date: {turns[i][0]}\nuser: {turns[i][1]}' for i in picked)

def bge_client():
    """moyuan EmbeddingClient backed by the same local bge-m3 the RAG baseline uses."""
    from moyuan.adapters.embedding import EmbeddingClient
    class LocalBGE(EmbeddingClient):
        backend = 'local-sentence-transformers'
        model_version = 'BAAI/bge-m3'
        def __init__(self): super().__init__(model='BAAI/bge-m3', dim=1024, timeout=60)
        def embed(self, texts):
            m = embedder(); m.max_seq_length = 1024
            return [v.tolist() for v in m.encode(list(texts), batch_size=32, normalize_embeddings=True)]
        def embed_one(self, text): return self.embed([text])[0]
    return LocalBGE()

def ctx_moyuan(q, dense=False):
    from moyuan import HumanMessage, MemoryService
    qdate = parse_date(q['question_date']).timestamp()
    with tempfile.TemporaryDirectory(dir=ROOT / 'runs') as t:
        factory = None
        if dense:   # multi-model mode: bge-m3 dense retrieval inside moyuan; rules, scope checks and rendering unchanged
            from moyuan.adapters.rag_adapter import RAGAdapter
            from moyuan.adapters.vector_store import SqliteVectorStore
            factory = lambda engine: RAGAdapter(bge_client(), SqliteVectorStore(Path(t) / 'm.vec.db'), engine=engine, require_rerank=False)
        svc = MemoryService(Path(t) / 'm.db', clock=lambda: qdate, adapter_factory=factory)
        n = 0
        order = sorted(zip(q['haystack_dates'], q['haystack_session_ids'], q['haystack_sessions']), key=lambda x: parse_date(x[0]))
        for date, sid, sess in order:
            at = parse_date(date).timestamp()
            for j, turn in enumerate(sess):
                if turn['role'] != 'user' or not turn['content'].strip(): continue
                n += 1
                svc.ingest(HumanMessage(f'{sid}-{j}', 'lme', 'user', turn['content'][:100000], at + j, session=sid))
        while svc.drain():
            pass
        if dense: svc.sync_index()
        out = svc.context('lme', 'user', q['question']).text
        svc.shutdown() if hasattr(svc, 'shutdown') else None
    return out

SYSTEMS = {'full': ctx_full, 'rag': ctx_rag, 'moyuan': ctx_moyuan, 'moyuan-bge': lambda q: ctx_moyuan(q, dense=True)}

# ---------------------------------------------------------------- run
def run_one(q, system, outdir):
    f = outdir / system / f"{q['question_id']}.json"
    if f.exists(): return json.loads(f.read_text(encoding='utf-8'))
    t0 = time.time(); context = SYSTEMS[system](q); t_mem = time.time() - t0
    sid = f"{outdir.name}-{system}-{q['question_id']}"
    hyp, pin, pout = chat(READ_PROMPT.format(history=context, date=q['question_date'], question=q['question']), session=sid)
    judge_prompt = get_anscheck_prompt(q['question_type'], q['question'], q['answer'], hyp, abstention='_abs' in q['question_id'])
    verdict, jin, jout = chat(judge_prompt, max_tokens=10, model=JUDGE, session=sid + '-judge')
    rec = dict(qid=q['question_id'], type=q['question_type'], question=q['question'], answer=q['answer'], hypothesis=hyp,
               correct='yes' in verdict.lower(), judge=verdict, context_chars=len(context), memory_seconds=round(t_mem, 2),
               tokens=dict(reader_in=pin, reader_out=pout, judge_in=jin, judge_out=jout), context=context if system != 'full' else None)
    f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding='utf-8')
    return rec

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--systems', default='moyuan,rag,full'); ap.add_argument('--types', default='')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--run', default='pilot'); ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    qs = json.load(open(DATA, encoding='utf-8'))
    if a.types: qs = [q for q in qs if q['question_type'] in a.types.split(',')]
    if a.limit: qs = qs[:a.limit]
    out = ROOT / 'runs' / a.run; out.mkdir(parents=True, exist_ok=True); guard_run(out)
    (out / 'config.json').write_text(json.dumps(dict(vars(a), provider=PROVIDER, reader=READER, judge=JUDGE, data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                                                     n=len(qs), started=time.strftime('%Y-%m-%d %H:%M:%S')), ensure_ascii=False, indent=1))
    for system in a.systems.split(','):
        workers = 1 if system in ('rag', 'moyuan', 'moyuan-bge') else a.workers   # GPU / sqlite work stays serial; API-only work runs in parallel
        with ThreadPoolExecutor(workers) as ex:
            recs = list(ex.map(lambda q: run_one(q, system, out), qs))
        acc = sum(r['correct'] for r in recs) / len(recs)
        tok = sum(r['tokens']['reader_in'] for r in recs)
        print(f'{system:7s} n={len(recs)} acc={acc:.3f} reader_in_tokens={tok} avg_ctx_chars={sum(r["context_chars"] for r in recs)/len(recs):.0f}', flush=True)
