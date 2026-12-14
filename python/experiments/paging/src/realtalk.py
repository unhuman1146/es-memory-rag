"""REALTALK confirmatory run of the frozen pager v3 (protocols/2026-11-22-realtalk-confirmatory.md).

    python src/realtalk.py --convert                      # data/realtalk/Chat_*.json -> data/realtalk10.json
    python src/realtalk.py --systems full,v3-64k,... --run realtalk [--limit N] [--convs 0] [--dry]

Reader = lme.READ_PROMPT, judge = Mem0's LoCoMo ACCURACY_PROMPT (via locomo.answer), model hy4-flash-free.
Per-question records are cached under runs/<run>/<system>/<qid>.json, so reruns resume.
"""
import argparse, hashlib, json, re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import lme, locomo, pager_v3
from lme import ROOT
from moyuan.adapters.chat_path import estimate_tokens

RAW = ROOT / 'data' / 'realtalk'
DATA = ROOT / 'data' / 'realtalk10.json'
PROTOCOL = ROOT / 'protocols' / '2026-11-22-realtalk-confirmatory.md'
FROZEN = 'ae60d709337cd8a9e0675ca785d9ac3dbf5ed5cde74b63b798280777b836c474'
CATS = {1: 'factual', 2: 'temporal', 3: 'multi-hop'}      # counts 301/319/108 match the paper (protocol rule)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def convert():
    out = []
    for f in sorted(RAW.glob('Chat_*.json'), key=lambda p: int(re.search(r'Chat_(\d+)_', p.name).group(1))):
        x = json.loads(f.read_text(encoding='utf-8'))
        keys = sorted((k for k in x if re.fullmatch(r'session_\d+', k)), key=lambda k: int(k.split('_')[1]))
        sessions = [dict(key=k, date=x[k + '_date_time'], turns=[dict(
            dia_id=t['dia_id'], speaker=t['speaker'],
            text=(t.get('clean_text') or t.get('text') or '') + (f" [shares {t['blip_caption']}]" if t.get('blip_caption') else ''))
            for t in x[k]]) for k in keys]
        qa = [dict(question=q['question'], answer=str(q['answer']), evidence=q.get('evidence'), category=q['category'])
              for q in x['qa'] if q.get('category') in CATS and str(q.get('question', '')).strip() and str(q.get('answer', '')).strip()]
        num = re.search(r'Chat_(\d+)_', f.name).group(1)
        out.append(dict(sample_id=f'rt-{num}', source=f.name, sessions=sessions, qa=qa))
    DATA.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'{DATA.name}: {len(out)} conversations, {sum(len(c["qa"]) for c in out)} questions, sha256 {sha(DATA)}')

def conversation(x):
    rows = [dict(id=t['dia_id'], session=s['key'], date=s['date'], speaker=t['speaker'], text=t['text']) for s in x['sessions'] for t in s['turns']]
    return rows, x['sessions'][-1]['date']

_ENC = None
def encode(texts, max_len):
    """bge-m3 on GPU, fp16, normalized (frozen v3 setting); max_len 512 for turns and questions, 1,024 for chunks."""
    global _ENC
    if _ENC is None:
        from sentence_transformers import SentenceTransformer
        _ENC = SentenceTransformer('BAAI/bge-m3', device='cuda'); _ENC.half()
    _ENC.max_seq_length = max_len
    return np.asarray(_ENC.encode(list(texts), batch_size=32, normalize_embeddings=True), dtype=np.float32)

line = lambda r: f"{r['speaker']}: {r['text']}"

class Full:
    def __init__(self, x): self.rows, _ = conversation(x)
    def __call__(self, q):
        text = locomo.fmt(self.rows); return text, dict(context_tokens=estimate_tokens(text))

class Rag:
    def __init__(self, x, k=10):
        self.rows, _ = conversation(x); self.k = k; self.E = encode([line(r) for r in self.rows], 512)
    def order(self, q): return np.argsort(-(self.E @ encode([q['question']], 512)[0])).tolist()
    def __call__(self, q):
        keep = sorted(self.order(q)[:self.k]); text = locomo.fmt([self.rows[j] for j in keep])
        return text, dict(turns=len(keep), context_tokens=estimate_tokens(text))

class RagEq(Rag):
    """Largest prefix of the dense ranking whose rendered text fits the budget."""
    def __init__(self, x, budget=4000): super().__init__(x, k=0); self.budget = budget
    def __call__(self, q):
        order = self.order(q); cost = lambda k: estimate_tokens(locomo.fmt([self.rows[j] for j in sorted(order[:k])]))
        lo, hi = 0, len(order)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if cost(mid) <= self.budget: lo = mid
            else: hi = mid - 1
        text = locomo.fmt([self.rows[j] for j in sorted(order[:lo])])
        return text, dict(budget=self.budget, turns=lo, context_tokens=estimate_tokens(text))

class RagChunk:
    def __init__(self, x, k=10):
        self.rows, _ = conversation(x); self.k = k; self.chunks, cur = [], []
        for i, r in enumerate(self.rows):
            if cur and (self.rows[cur[-1]]['session'] != r['session'] or estimate_tokens('\n'.join(line(self.rows[j]) for j in cur + [i])) > locomo.CHUNK_TOKENS):
                self.chunks.append(cur); cur = []
            cur.append(i)
        if cur: self.chunks.append(cur)
        self.E = encode(['\n'.join(line(self.rows[j]) for j in c) for c in self.chunks], 1024)
    def __call__(self, q):
        top = np.argsort(-(self.E @ encode([q['question']], 512)[0]))[:self.k].tolist()
        keep = sorted({j for c in top for j in self.chunks[c]}); text = locomo.fmt([self.rows[j] for j in keep])
        return text, dict(chunks=len(self.chunks), turns=len(keep), context_tokens=estimate_tokens(text))

class V3:
    def __init__(self, x, budget):
        rows, _ = conversation(x); self.budget = budget
        self.pr = [dict(id=r['id'], date=r['date'], who=r['speaker'], text=r['text']) for r in rows]
        self.E = encode([f"{r['who']}: {r['text']}" for r in self.pr], 512)
    def __call__(self, q):
        return pager_v3.page(self.pr, self.E, encode([q['question']], 512)[0], self.budget)

SYSTEMS = {'full': Full, 'rag': Rag, 'ragchunk': RagChunk, 'rageq4k': RagEq,
           'v3-4k': lambda x: V3(x, 4000), 'v3-16k': lambda x: V3(x, 16000), 'v3-64k': lambda x: V3(x, 64000)}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--convert', action='store_true'); ap.add_argument('--systems', default=','.join(SYSTEMS)); ap.add_argument('--run', default='realtalk')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--convs', default=''); ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--dry', action='store_true', help='build contexts only; no reader or judge calls')
    a = ap.parse_args()
    if a.convert: convert(); raise SystemExit
    if sha(Path(pager_v3.__file__)) != FROZEN: raise SystemExit('pager_v3.py does not match the frozen hash')
    data = json.loads(DATA.read_text(encoding='utf-8'))
    convs = [int(c) for c in a.convs.split(',')] if a.convs else list(range(len(data)))
    if a.dry:
        for ci in convs:
            rows, _ = conversation(data[ci]); qs = data[ci]['qa'][:a.limit or None]
            print(f"{data[ci]['sample_id']}: {len(rows)} turns, full {estimate_tokens(locomo.fmt(rows)):,} tokens, {len(data[ci]['qa'])} questions", flush=True)
            for system in a.systems.split(','):
                ctx = SYSTEMS[system](data[ci]); t = [estimate_tokens(ctx(q)[0]) for q in qs]
                print(f"   {system:9s} context tokens mean {np.mean(t):8,.0f}  min {min(t):6,}  max {max(t):6,}", flush=True)
        raise SystemExit
    out = ROOT / 'runs' / a.run; out.mkdir(parents=True, exist_ok=True); lme.guard_run(out)
    (out / 'config.json').write_text(json.dumps(dict(vars(a), provider=lme.PROVIDER, reader=lme.READER, judge=lme.JUDGE, reasoning_off=lme.THINK_OFF,
        min_interval=lme.MIN_INTERVAL, data_sha256=sha(DATA), protocol_sha256=sha(PROTOCOL), pager_v3_sha256=FROZEN,
        started=time.strftime('%Y-%m-%d %H:%M:%S')), indent=1), encoding='utf-8')
    for system in a.systems.split(','):
        recs = []
        for ci in convs:
            x = data[ci]; qs = x['qa'][:a.limit or None]
            qid = lambda n: f"{x['sample_id']}-q{n}"
            todo = [(n, q) for n, q in enumerate(qs) if not (out / system / f'{qid(n)}.json').exists()]
            done = [json.loads((out / system / f'{qid(n)}.json').read_text(encoding='utf-8')) for n, q in enumerate(qs) if (n, q) not in todo]
            built = []
            if todo:
                t0 = time.time(); ctx = SYSTEMS[system](x); setup = time.time() - t0; _, last = conversation(x)
                for n, q in todo:
                    t1 = time.time(); c, info = ctx(q)
                    built.append(dict(qid=qid(n), conv=x['sample_id'], category=q['category'], question=q['question'], answer=q['answer'],
                                      evidence=q['evidence'], date=last, context=c, context_chars=len(c),
                                      info=dict(info, setup_seconds=round(setup, 1), seconds=round(time.time() - t1, 2))))
            with ThreadPoolExecutor(a.workers) as ex:
                recs += done + list(ex.map(lambda r: locomo.answer(r, out, system), built))
            print(f'  {system} {x["sample_id"]}: {len(qs)} questions', flush=True)
        acc = sum(r['correct'] for r in recs) / len(recs)
        print(f"{system:9s} n={len(recs)} acc={acc:.3f} avg_reader_in={sum(r['tokens']['reader_in'] for r in recs)/len(recs):.0f}  429s={lme.RATE_LIMITED[0]}", flush=True)
