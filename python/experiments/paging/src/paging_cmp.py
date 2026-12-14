"""Context-paging comparison on LongMemEval-S: every system gets the same 32K active window.

The whole haystack (user + assistant turns, dated) is the conversation so far; the question is the
current user turn. Each system builds the prompt the model would actually see:

  window      : most recent raw turns that fit the budget (what chat apps do when they truncate)
  window-rag  : bge-m3 top-10 user turns from anywhere in the history, then recent turns up to the budget
  pager       : moyuan ContextPager in normal mode. Recent 12 turns, plus older raw turns paged back in
                by id (the source turns of the memories moyuan recalls), plus moyuan's memory block
                (bge-m3 retrieval inside moyuan, same model as window-rag)

Budget: active 32,768 tokens, 8,192 reserved for output -> at most 24,576 input tokens, counted with
moyuan's estimate_tokens for all systems. Reader/judge and caching as in lme.py.
    python src/paging_cmp.py --systems window,window-rag,pager --sample 100 --run paging-s100
"""
import argparse, json, random, sqlite3, tempfile, time, hashlib
from pathlib import Path
import lme
from lme import ROOT, DATA, READ_PROMPT, chat, get_anscheck_prompt, parse_date, embedder, bge_client
from moyuan.adapters.chat_path import estimate_tokens
from moyuan.adapters.context_pager import ContextPager, HistoryTurn

ACTIVE, RESERVE = 32768, 8192
LIMIT = ACTIVE - RESERVE

def turns_of(q):
    out = []
    for date, sid, sess in sorted(zip(q['haystack_dates'], q['haystack_session_ids'], q['haystack_sessions']),
                                  key=lambda x: parse_date(x[0])):
        for j, t in enumerate(sess):
            if t['content'].strip():
                out.append(dict(id=f'{sid}-{j}', date=date, role=t['role'], text=t['content']))
    return out

def fmt(rows):
    parts, last = [], None
    for r in rows:
        if r['date'] != last:
            parts.append(f"### Session Date: {r['date']}"); last = r['date']
        parts.append(f"{r['role']}: {r['text']}")
    return '\n'.join(parts)

def fill_recent(rows, budget, fixed=''):
    """Newest-first until the rendered text would exceed budget; returned in chronological order."""
    kept = []
    for r in reversed(rows):
        trial = [r] + kept
        if estimate_tokens(fixed + fmt(trial)) > budget: break
        kept = trial
    return kept

def prompt_cost(history, q):
    return estimate_tokens(READ_PROMPT.format(history=history, date=q['question_date'], question=q['question']))

def ctx_window(q):
    rows = turns_of(q)
    base = prompt_cost('', q)
    return fmt(fill_recent(rows, LIMIT - base)), {}

def ctx_window_rag(q, k=10):
    import numpy as np
    rows = turns_of(q)
    users = [r for r in rows if r['role'] == 'user']
    m = embedder(); m.max_seq_length = 1024
    E = m.encode([r['text'] for r in users], batch_size=32, normalize_embeddings=True)
    qv = m.encode([q['question']], normalize_embeddings=True)[0]
    hit_ids = {users[i]['id'] for i in np.argsort(-(E @ qv))[:k]}
    hits = [r for r in rows if r['id'] in hit_ids]
    retrieved = '[Retrieved from earlier in the conversation]\n' + fmt(hits)
    while hits and prompt_cost(retrieved, q) > LIMIT // 2:      # retrieval may use at most half the window
        hits = hits[:-1]; retrieved = '[Retrieved from earlier in the conversation]\n' + fmt(hits)
    recent = [r for r in fill_recent([r for r in rows if r['id'] not in {h['id'] for h in hits}],
                                     LIMIT - prompt_cost(retrieved + '\n\n[Recent conversation]\n', q))]
    return retrieved + '\n\n[Recent conversation]\n' + fmt(recent), dict(rag_hits=len(hits), recent_turns=len(recent))

class _MemoryPath:
    """Hands the pager the block moyuan's own context() produced, sized to the pager's memory quota."""
    def __init__(self, text): self.text = text
    def inject(self, messages, **kw): return {'block': self.text}

def ctx_pager(q, v2=False):
    """v2 (protocols/2026-11-21-pager-v2-reply-pairing.md): assistant turns archived with archive_reply, and each
    recalled user turn is paged in together with the assistant reply that follows it."""
    from moyuan import HumanMessage, MemoryService
    from moyuan.adapters.rag_adapter import RAGAdapter
    from moyuan.adapters.vector_store import SqliteVectorStore
    rows = turns_of(q)
    qdate = parse_date(q['question_date']).timestamp()
    with tempfile.TemporaryDirectory(dir=ROOT / 'runs') as t:
        factory = lambda engine: RAGAdapter(bge_client(), SqliteVectorStore(Path(t) / 'm.vec.db'), engine=engine, require_rerank=False)
        svc = MemoryService(Path(t) / 'm.db', clock=lambda: qdate, adapter_factory=factory)
        for r in rows:
            if r['role'] == 'user':
                svc.ingest(HumanMessage(r['id'], 'lme', 'user', r['text'][:100000], parse_date(r['date']).timestamp(), session=r['id'].rsplit('-', 1)[0]))
            elif v2 and r['role'] == 'assistant':
                svc.archive_reply('lme', 'user', r['id'], r['text'])
        while svc.drain(): pass
        svc.sync_index()
        mem_budget = ContextPager(acl=lambda *_: True).cfg.normal_memory_tokens
        c = svc.context('lme', 'user', q['question'], token_budget=mem_budget - 400)   # headroom for the state/mood header
        # Page-in requests: the raw turns the recalled memories came from.
        relevant = set()
        for db in Path(t).glob('*.db'):
            con = sqlite3.connect(db)
            try:
                tabs = {x[0] for x in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if 'my_receipts' in tabs:
                    items = json.loads(con.execute('SELECT items FROM my_receipts WHERE id=?', (c.receipt,)).fetchone()[0])
                    mids = [i['id'] for i in items]
                if 'memories' in tabs: mem_db = db
            finally: con.close()
        con = sqlite3.connect(mem_db)
        for mid in mids:
            row = con.execute('SELECT source_ids FROM memories WHERE id=?', (mid,)).fetchone()
            for s in json.loads(row[0]) if row else []:
                relevant.add(str(s))
        con.close()
        svc.shutdown() if hasattr(svc, 'shutdown') else None
    from moyuan.contracts import stable_id      # a memory's source id is HumanMessage.key = sha256(scope, author, event_id)
    key_to_id = {stable_id('lme', 'user', r['id']): r['id'] for r in rows if r['role'] == 'user'}
    relevant_ids = sorted(key_to_id[x] for x in relevant if x in key_to_id)
    paired = []
    if v2:   # the assistant reply that immediately follows each recalled user turn, same session
        pos = {r['id']: k for k, r in enumerate(rows)}
        for i in relevant_ids:
            k = pos[i] + 1
            if k < len(rows) and rows[k]['role'] == 'assistant' and rows[k]['id'].rsplit('-', 1)[0] == i.rsplit('-', 1)[0]: paired.append(rows[k]['id'])
        relevant_ids = sorted(set(relevant_ids) | set(paired))
    hist = [HistoryTurn(r['id'], r['role'], r['text'], 'user' if r['role'] == 'user' else 'assistant', 'lme', True,
                        metadata={'date': r['date']}) for r in rows]
    pager = ContextPager(acl=lambda *_: True)
    current = f"Current Date: {q['question_date']}\nQuestion: {q['question']}"
    f = pager.prepare(system='', ledger='', current=current, history=hist, requester='user', scope='lme',
                      relevant_ids=relevant_ids, path=_MemoryPath(c.text))
    page = dict(f.sections)['active_page']
    return page, dict(frame_tokens=f.estimated_input_tokens, paged_in=len(set(relevant_ids) & set(f.history_ids)),
                      requested=len(relevant_ids), resident_turns=len(f.history_ids), evicted=len(f.evicted_history_ids),
                      unmapped_sources=len(relevant) - len(set(relevant_ids) - set(paired)), paired_requested=len(paired),
                      paired_resident=len(set(paired) & set(f.history_ids)))

import os
V3_BUDGET = int(os.environ.get('V3_BUDGET', 4000))   # development runs of the v3 prototype (src/pager_v3.py)
V3_MEM = int(os.environ.get('V3_MEM', 1000))
_LME = None
def _lme_cache():
    """bge-m3 embeddings of every haystack turn (runs/lme-turn-emb.npz, built by relevance_eval.py --embed-lme)."""
    global _LME
    if _LME is None:
        import numpy as np
        z = np.load(ROOT / 'runs' / 'lme-turn-emb.npz')
        _LME = (z['E'], {k: i for i, k in enumerate(z['keys'])}, z['Q'],
                {q['question_id']: i for i, q in enumerate(json.load(open(DATA, encoding='utf-8')))})
    return _LME

def lme_memory(q, budget):
    """moyuan's memory block for this haystack (user turns ingested, assistant replies archived, as in pager v2)."""
    from moyuan import HumanMessage, MemoryService
    from moyuan.adapters.rag_adapter import RAGAdapter
    from moyuan.adapters.vector_store import SqliteVectorStore
    rows = turns_of(q); qdate = parse_date(q['question_date']).timestamp()
    with tempfile.TemporaryDirectory(dir=ROOT / 'runs') as t:
        factory = lambda engine: RAGAdapter(bge_client(), SqliteVectorStore(Path(t) / 'm.vec.db'), engine=engine, require_rerank=False)
        svc = MemoryService(Path(t) / 'm.db', clock=lambda: qdate, adapter_factory=factory)
        for r in rows:
            if r['role'] == 'user':
                svc.ingest(HumanMessage(r['id'], 'lme', 'user', r['text'][:100000], parse_date(r['date']).timestamp(), session=r['id'].rsplit('-', 1)[0]))
            else:
                svc.archive_reply('lme', 'user', r['id'], r['text'])
        while svc.drain(): pass
        svc.sync_index()
        text = svc.context('lme', 'user', q['question'], token_budget=budget).text
        svc.shutdown() if hasattr(svc, 'shutdown') else None
    return text

def ctx_v3(q, mem=False):
    import numpy as np, pager_v3
    E, index, Q, qix = _lme_cache()
    rows, keys = [], []
    for date, sid, sess in sorted(zip(q['haystack_dates'], q['haystack_session_ids'], q['haystack_sessions']), key=lambda x: parse_date(x[0])):
        for j, t in enumerate(sess):
            if t['content'].strip():
                rows.append(dict(id=f'{sid}-{j}', date=date, who=t['role'], text=t['content'])); keys.append(index[f'{sid}#{j}'])
    memory = lme_memory(q, V3_MEM) if mem else ''
    return pager_v3.page(rows, E[keys].astype(np.float32), Q[qix[q['question_id']]].astype(np.float32), V3_BUDGET, memory=memory)

SYSTEMS = {'window': ctx_window, 'window-rag': ctx_window_rag, 'pager': ctx_pager, 'pager2': lambda q: ctx_pager(q, v2=True),
           'v3': ctx_v3, 'v3m': lambda q: ctx_v3(q, mem=True)}

REUSE = None   # --reuse RUN: take the context each system built in an earlier run (same input, new reader/judge)
def run_one(q, system, outdir):
    f = outdir / system / f"{q['question_id']}.json"
    if f.exists(): return json.loads(f.read_text(encoding='utf-8'))
    old = REUSE / system / f"{q['question_id']}.json" if REUSE else None
    if old and old.exists():
        o = json.loads(old.read_text(encoding='utf-8')); context, info, t_mem = o['context'], dict(o.get('info') or {}, reused_from=REUSE.name), o['memory_seconds']
    else:
        t0 = time.time(); context, info = SYSTEMS[system](q); t_mem = time.time() - t0
    prompt = READ_PROMPT.format(history=context, date=q['question_date'], question=q['question'])
    assert estimate_tokens(prompt) <= LIMIT + 200, (system, estimate_tokens(prompt))
    sid = f"{outdir.name}-{system}-{q['question_id']}"
    hyp, pin, pout = chat(prompt, session=sid)
    judge_prompt = get_anscheck_prompt(q['question_type'], q['question'], q['answer'], hyp, abstention='_abs' in q['question_id'])
    verdict, jin, jout = chat(judge_prompt, max_tokens=10, model=lme.JUDGE, session=sid + '-judge')
    rec = dict(qid=q['question_id'], type=q['question_type'], question=q['question'], answer=q['answer'], hypothesis=hyp,
               correct='yes' in verdict.lower(), judge=verdict, context_chars=len(context), est_tokens=estimate_tokens(prompt),
               memory_seconds=round(t_mem, 2), info=info,
               tokens=dict(reader_in=pin, reader_out=pout, judge_in=jin, judge_out=jout), context=context)
    f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding='utf-8')
    return rec

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--systems', default='window,window-rag,pager'); ap.add_argument('--sample', type=int, default=0)
    ap.add_argument('--ids', default=''); ap.add_argument('--run', default='paging-smoke'); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--reuse', default=''); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    if a.reuse: REUSE = ROOT / 'runs' / a.reuse
    qs = json.load(open(DATA, encoding='utf-8'))
    if a.ids: qs = [q for q in qs if q['question_id'] in a.ids.split(',')]
    elif a.sample:  # stratified by question type, fixed seed
        rnd = random.Random(20261121); by = {}
        for q in qs: by.setdefault(q['question_type'], []).append(q)
        qs = [q for t in sorted(by) for q in rnd.sample(by[t], round(a.sample * len(by[t]) / 500))]
    if a.limit: qs = qs[:a.limit]
    out = ROOT / 'runs' / a.run; out.mkdir(parents=True, exist_ok=True); lme.guard_run(out)
    (out / 'config.json').write_text(json.dumps(dict(vars(a), active=ACTIVE, reserve=RESERVE, provider=lme.PROVIDER, reader=lme.READER, judge=lme.JUDGE, v3_budget=V3_BUDGET, v3_mem=V3_MEM,
        data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(), qids=[q['question_id'] for q in qs],
        started=time.strftime('%Y-%m-%d %H:%M:%S')), ensure_ascii=False, indent=1))
    for system in a.systems.split(','):
        reusable = REUSE and all((REUSE / system / f"{q['question_id']}.json").exists() for q in qs)
        workers = a.workers if (system in ('window', 'v3') or reusable) else 1
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as ex:
            recs = list(ex.map(lambda q: run_one(q, system, out), qs))
        print(f"{system:10s} n={len(recs)} acc={sum(r['correct'] for r in recs)/len(recs):.3f} "
              f"avg_reader_in={sum(r['tokens']['reader_in'] for r in recs)/len(recs):.0f}", flush=True)
