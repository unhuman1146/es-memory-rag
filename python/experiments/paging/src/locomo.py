"""LoCoMo confirmatory run (protocols/2026-11-21-locomo-confirmatory.md).

    LLM_PROVIDER=opencode python src/locomo.py --systems full,rag,pager2 --run locomo [--limit N] [--convs 0]
Categories 1-4 only. Reader = lme.READ_PROMPT, judge = Mem0's LoCoMo ACCURACY_PROMPT (aae5989), both via lme.chat.
Per-question records are cached under runs/<run>/<system>/<qid>.json, so reruns resume.
"""
import argparse, json, re, sqlite3, string, tempfile, time, hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import lme
from lme import ROOT, READ_PROMPT, chat, embedder, bge_client
from moyuan.adapters.chat_path import estimate_tokens
from moyuan.adapters.context_pager import ContextPager, HistoryTurn

DATA = ROOT / 'data' / 'locomo10.json'
_src = (ROOT / 'src' / 'third_party' / 'mem0_llm_judge_aae5989.py').read_text(encoding='utf-8')
JUDGE_PROMPT = _src[_src.index('ACCURACY_PROMPT = """') + len('ACCURACY_PROMPT = """'):]
JUDGE_PROMPT = JUDGE_PROMPT[:JUDGE_PROMPT.index('"""')]          # read as text only; the file is never executed
MEM_BUDGET_PER_SPEAKER = 2800                                      # v2's 5,600 split between the two authors

def parse_dt(s):
    s = ' '.join(s.split())
    for f in ('%I:%M %p on %d %B, %Y', '%I:%M %p on %d %b, %Y', '%I:%M%p on %d %B, %Y'):
        try: return datetime.strptime(s, f)
        except ValueError: pass
    raise ValueError('unparsed date: ' + s)

def conversation(x):
    c = x['conversation']; keys = sorted((k for k in c if re.fullmatch(r'session_\d+', k)), key=lambda k: int(k.split('_')[1]))
    rows = []
    for k in keys:
        date = c[k + '_date_time']; ts = parse_dt(date).timestamp()
        for j, t in enumerate(c[k]):
            txt = t['text'] + (f" [shares {t['blip_caption']}]" if t.get('blip_caption') else '')
            rows.append(dict(id=t['dia_id'], session=k, date=date, ts=ts + j, speaker=t['speaker'], text=txt))
    return rows, c['speaker_a'], c['speaker_b'], c[keys[-1] + '_date_time']

def fmt(rows):
    out, last = [], None
    for r in rows:
        if r['date'] != last: out.append(f"### Session Date: {r['date']}"); last = r['date']
        out.append(f"{r['speaker']}: {r['text']}")
    return '\n'.join(out)

def norm_tokens(s):
    s = str(s).lower(); s = ''.join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r'\b(a|an|the)\b', ' ', s); return s.split()

def f1(pred, gold):
    p, g = norm_tokens(pred), norm_tokens(gold)
    common = Counter(p) & Counter(g); n = sum(common.values())
    if not p or not g or n == 0: return 0.0
    pr, rc = n / len(p), n / len(g); return 2 * pr * rc / (pr + rc)

def judge(q, gold, hyp, sid):
    raw, jin, jout = chat(JUDGE_PROMPT.format(question=q, gold_answer=gold, generated_answer=hyp), max_tokens=200, model=lme.JUDGE, session=sid)
    m = re.search(r'"label"\s*:\s*"?(CORRECT|WRONG)', raw, re.I)
    if m: lab = m.group(1).upper()
    else:
        hits = re.findall(r'\b(CORRECT|WRONG)\b', raw.upper()); lab = hits[-1] if hits else 'WRONG'
    return lab == 'CORRECT', raw, jin, jout

# ---------------------------------------------------------------- context builders (one conversation at a time)
class Full:
    def __init__(self, x): self.rows, *_ = conversation(x)
    def __call__(self, q): return fmt(self.rows), {}

class Rag:
    def __init__(self, x, k=10):
        import numpy as np
        self.rows, *_ = conversation(x); self.k = k; m = embedder(); m.max_seq_length = 1024
        self.E = m.encode([f"{r['speaker']}: {r['text']}" for r in self.rows], batch_size=32, normalize_embeddings=True); self.np = np
    def __call__(self, q):
        qv = embedder().encode([q['question']], normalize_embeddings=True)[0]
        top = set(self.np.argsort(-(self.E @ qv))[:self.k].tolist())
        return fmt([r for i, r in enumerate(self.rows) if i in top]), {}

class _MemoryPath:
    def __init__(self, text): self.text = text
    def inject(self, messages, **kw): return {'block': self.text}

class Pager2:
    def __init__(self, x):
        from moyuan import HumanMessage, MemoryService
        from moyuan.adapters.rag_adapter import RAGAdapter
        from moyuan.adapters.vector_store import SqliteVectorStore
        self.rows, self.a, self.b, self.last = conversation(x); self.scope = x['sample_id']
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT / 'runs'); t = self.tmp.name
        now = parse_dt(self.last).timestamp() + 3600
        factory = lambda engine: RAGAdapter(bge_client(), SqliteVectorStore(Path(t) / 'm.vec.db'), engine=engine, require_rerank=False)
        self.svc = MemoryService(Path(t) / 'm.db', clock=lambda: now, adapter_factory=factory)
        t0 = time.time()
        for r in self.rows:
            self.svc.ingest(HumanMessage(r['id'], self.scope, r['speaker'], r['text'][:100000], r['ts'], session=r['session']))
        while self.svc.drain(): pass
        self.svc.sync_index(); self.build_seconds = time.time() - t0
        from moyuan.contracts import stable_id
        self.key_to_id = {stable_id(self.scope, r['speaker'], r['id']): r['id'] for r in self.rows}
        self.pos = {r['id']: k for k, r in enumerate(self.rows)}
        self.hist = [HistoryTurn(r['id'], 'user', r['text'], r['speaker'], self.scope, True, metadata={'date': r['date']}) for r in self.rows]
        self.dbs = list(Path(t).glob('*.db'))
    def _sources(self, receipt):
        mids, relevant = [], set()
        for db in self.dbs:
            con = sqlite3.connect(db)
            try:
                tabs = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if 'my_receipts' in tabs:
                    row = con.execute('SELECT items FROM my_receipts WHERE id=?', (receipt,)).fetchone()
                    if row: mids += [i['id'] for i in json.loads(row[0])]
            finally: con.close()
        for db in self.dbs:
            con = sqlite3.connect(db)
            try:
                if 'memories' in {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}:
                    for mid in mids:
                        row = con.execute('SELECT source_ids FROM memories WHERE id=?', (mid,)).fetchone()
                        for s in json.loads(row[0]) if row else []: relevant.add(str(s))
            finally: con.close()
        return relevant
    def __call__(self, q):
        blocks, relevant = [], set()
        for who in (self.a, self.b):
            c = self.svc.context(self.scope, who, q['question'], token_budget=MEM_BUDGET_PER_SPEAKER)
            blocks.append(c.text); relevant |= self._sources(c.receipt)
        ids = sorted({self.key_to_id[s] for s in relevant if s in self.key_to_id})
        paired = []
        for i in ids:   # v2 pairing: the next turn in the same session by the other speaker
            k = self.pos[i] + 1
            if k < len(self.rows) and self.rows[k]['session'] == self.rows[self.pos[i]]['session'] and self.rows[k]['speaker'] != self.rows[self.pos[i]]['speaker']:
                paired.append(self.rows[k]['id'])
        req = sorted(set(ids) | set(paired))
        current = f"Current Date: {self.last}\nQuestion: {q['question']}"
        f = ContextPager(acl=lambda *_: True).prepare(system='', ledger='', current=current, history=self.hist, requester='reader',
                                                   scope=self.scope, relevant_ids=req, path=_MemoryPath('\n\n'.join(blocks)))
        page = dict(f.sections)['active_page']
        return page, dict(frame_tokens=f.estimated_input_tokens, requested=len(req), paired_requested=len(paired),
                          resident_turns=len(f.history_ids), paged_in=len(set(req) & set(f.history_ids)), evicted=len(f.evicted_history_ids),
                          memory_tokens=estimate_tokens('\n\n'.join(blocks)), unmapped_sources=len(relevant) - len([s for s in relevant if s in self.key_to_id]))
    def close(self):
        if hasattr(self.svc, 'shutdown'): self.svc.shutdown()
        self.tmp.cleanup()

BUDGET_DIR = ROOT / 'runs' / 'locomo' / 'pager2'   # exploratory rageq: protocols/2026-11-21-locomo-equal-budget-rag.md

class RagEq(Rag):
    """Dense retrieval filled up to the token count of pager2's context for the same question."""
    def __init__(self, x): super().__init__(x, k=0)
    def __call__(self, q):
        budget = estimate_tokens(json.loads((BUDGET_DIR / f"{q['qid']}.json").read_text(encoding='utf-8'))['context'])
        qv = embedder().encode([q['question']], normalize_embeddings=True)[0]
        order = self.np.argsort(-(self.E @ qv)).tolist()
        cost = lambda k: estimate_tokens(fmt([self.rows[j] for j in sorted(order[:k])]))
        lo, hi = 0, len(order)                      # largest k with cost(k) <= budget; cost is monotone in k
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if cost(mid) <= budget: lo = mid
            else: hi = mid - 1
        text = fmt([self.rows[j] for j in sorted(order[:lo])])
        return text, dict(budget=budget, turns=lo, context_tokens=estimate_tokens(text))

CHUNK_TOKENS = 512                                  # exploratory ragchunk: protocols/2026-11-21-locomo-chunked-rag.md

class RagChunk:
    """Sessions cut into consecutive-turn chunks of <= 512 estimated tokens (no overlap); top 10 chunks by bge-m3."""
    def __init__(self, x, k=10):
        import numpy as np
        self.rows, *_ = conversation(x); self.k = k; self.np = np
        line = lambda r: f"{r['speaker']}: {r['text']}"
        self.chunks, cur = [], []
        for i, r in enumerate(self.rows):
            if cur and (self.rows[cur[-1]]['session'] != r['session'] or estimate_tokens('\n'.join(line(self.rows[j]) for j in cur + [i])) > CHUNK_TOKENS):
                self.chunks.append(cur); cur = []
            cur.append(i)
        if cur: self.chunks.append(cur)
        m = embedder(); m.max_seq_length = 1024
        self.E = m.encode(['\n'.join(line(self.rows[j]) for j in c) for c in self.chunks], batch_size=16, normalize_embeddings=True)
    def __call__(self, q):
        qv = embedder().encode([q['question']], normalize_embeddings=True)[0]
        top = self.np.argsort(-(self.E @ qv))[:self.k].tolist()
        keep = sorted({j for c in top for j in self.chunks[c]})
        text = fmt([self.rows[j] for j in keep])
        return text, dict(chunks=len(self.chunks), turns=len(keep), context_tokens=estimate_tokens(text))

import os
import pager_v3
V3_BUDGET = int(os.environ.get('V3_BUDGET', 4000))   # development runs of the v3 prototype (src/pager_v3.py)
V3_MEM = int(os.environ.get('V3_MEM', 1000))         # memory block tokens for v3m, split between the two speakers

class V3:
    """Relevance-ranked paging over all raw turns; v3m adds moyuan's memory block."""
    def __init__(self, x, mem=False):
        self.rows, self.a, self.b, self.last = conversation(x)
        self.pr = [dict(id=r['id'], date=r['date'], who=r['speaker'], text=r['text']) for r in self.rows]
        m = embedder(); m.max_seq_length = 1024
        self.E = m.encode([f"{r['speaker']}: {r['text']}" for r in self.rows], batch_size=32, normalize_embeddings=True)
        self.mem = Pager2(x) if mem else None
    def __call__(self, q):
        qv = embedder().encode([q['question']], normalize_embeddings=True)[0]
        memory = ''
        if self.mem:
            memory = '\n\n'.join(t for t in (self.mem.svc.context(self.mem.scope, who, q['question'], token_budget=V3_MEM // 2).text
                                             for who in (self.a, self.b)) if t)
        return pager_v3.page(self.pr, self.E, qv, V3_BUDGET, memory=memory)
    def close(self):
        if self.mem: self.mem.close()

SYSTEMS = {'full': Full, 'rag': Rag, 'pager2': Pager2, 'rageq': RagEq, 'ragchunk': RagChunk,
           'v3': V3, 'v3m': lambda x: V3(x, mem=True)}

def answer(rec, out, system):
    f = out / system / f"{rec['qid']}.json"
    if f.exists(): return json.loads(f.read_text(encoding='utf-8'))
    sid = f"{out.name}-{system}-{rec['qid']}"
    prompt = READ_PROMPT.format(history=rec['context'], date=rec['date'], question=rec['question'])
    hyp, pin, pout = chat(prompt, session=sid)
    ok, raw, jin, jout = judge(rec['question'], rec['answer'], hyp, sid + '-judge')
    r = dict(rec, hypothesis=hyp, correct=ok, judge=raw, f1=round(f1(hyp, rec['answer']), 4), est_tokens=estimate_tokens(prompt),
             tokens=dict(reader_in=pin, reader_out=pout, judge_in=jin, judge_out=jout))
    f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding='utf-8')
    return r

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--systems', default='full,rag,pager2'); ap.add_argument('--run', default='locomo')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--convs', default=''); ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--dry', action='store_true', help='build contexts only and print sizes; no reader or judge calls')
    a = ap.parse_args()
    data = json.load(open(DATA, encoding='utf-8'))
    convs = [int(c) for c in a.convs.split(',')] if a.convs else list(range(len(data)))
    if a.dry:
        for system in a.systems.split(','):
            for ci in convs:
                x = data[ci]; qs = [q for q in x['qa'] if q['category'] in (1, 2, 3, 4) and 'answer' in q][:a.limit or None]
                ctx = SYSTEMS[system](x)
                for n, q in enumerate(qs):
                    c, info = ctx(dict(q, qid=f"{x['sample_id']}-q{n}")); print(system, x['sample_id'], n, len(c), info, flush=True)
                if hasattr(ctx, 'close'): ctx.close()
        raise SystemExit
    out = ROOT / 'runs' / a.run; out.mkdir(parents=True, exist_ok=True); lme.guard_run(out)
    (out / 'config.json').write_text(json.dumps(dict(vars(a), provider=lme.PROVIDER, reader=lme.READER, judge=lme.JUDGE, v3_budget=V3_BUDGET, v3_mem=V3_MEM,
        data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(), started=time.strftime('%Y-%m-%d %H:%M:%S')), indent=1), encoding='utf-8')
    for system in a.systems.split(','):
        recs = []
        for ci in convs:
            x = data[ci]; qs = [q for q in x['qa'] if q['category'] in (1, 2, 3, 4) and 'answer' in q]
            if a.limit: qs = qs[:a.limit]
            todo = [(n, q) for n, q in enumerate(qs) if not (out / system / f"{x['sample_id']}-q{n}.json").exists()]
            done = [json.loads((out / system / f"{x['sample_id']}-q{n}.json").read_text(encoding='utf-8')) for n, q in enumerate(qs) if (n, q) not in todo]
            built = []
            if todo:
                t0 = time.time(); ctx = SYSTEMS[system](x); setup = time.time() - t0; last = conversation(x)[3]
                for n, q in todo:
                    t1 = time.time(); c, info = ctx(dict(q, qid=f"{x['sample_id']}-q{n}"))
                    built.append(dict(qid=f"{x['sample_id']}-q{n}", conv=x['sample_id'], category=q['category'], question=q['question'], answer=str(q['answer']),
                                      evidence=q.get('evidence'), date=last, context=c, context_chars=len(c), info=dict(info, setup_seconds=round(setup, 1), seconds=round(time.time() - t1, 2))))
                if hasattr(ctx, 'close'): ctx.close()
            with ThreadPoolExecutor(a.workers) as ex:
                recs += done + list(ex.map(lambda r: answer(r, out, system), built))
            print(f"  {system} {x['sample_id']}: {len(qs)} questions", flush=True)
        acc = sum(r['correct'] for r in recs) / len(recs)
        print(f"{system:7s} n={len(recs)} acc={acc:.3f} f1={sum(r['f1'] for r in recs)/len(recs):.3f} "
              f"avg_reader_in={sum(r['tokens']['reader_in'] for r in recs)/len(recs):.0f}", flush=True)
