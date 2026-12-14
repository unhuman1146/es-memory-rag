"""Offline check of LLM-free relevance components (development data only; no reader or judge calls).

    python src/relevance_eval.py locomo            # uses runs/paging-signals-emb.npz (bge-m3, built by paging_signals.py)
    python src/relevance_eval.py longmemeval       # needs runs/lme-turn-emb.npz (built by --embed-lme, GPU)

For every question a planner builds a page of at most B tokens (`speaker: text` lines, moyuan's estimator) from the
conversation's turns. Metrics: question recall (all evidence turns in the page), turn recall (1 - miss rate), and
multi-hop question recall. Components are added one at a time on top of plain dense ranking; a component is kept only
if it helps on BOTH datasets with the same settings.
"""
import json, math, re, sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from moyuan.adapters.chat_path import estimate_tokens
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parents[1]
STOP = set(ENGLISH_STOP_WORDS) | {'did', 'does', 'do', 'would', 'could', 'like', 'likely', 'kind', 'kinds', 'type', 'types',
       'think', 'thing', 'things', 'really', 'just', 'get', 'got', 'going', 'make', 'made', 'time', 'times', 'ago', 'recently',
       'many', 'much', 'long', 'lot', 'way', 'also', 'yes', 'yeah', 'know', 'want', 'wanted', 'tell', 'told', 'said', 'say'}
WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*[A-Za-z]|\d+(?:\.\d+)?")

def stem(w):
    w = w.lower().replace("'s", '')
    for suf in ('ies', 'es', 's'):
        if len(w) > 4 and w.endswith(suf): return w[:-len(suf)] + ('y' if suf == 'ies' else '')
    return w

def cues(text):
    """Proper nouns (capitalised, not sentence-initial), numbers, and other content words."""
    out, toks = {}, list(WORD.finditer(text))
    for k, m in enumerate(toks):
        w = m.group(0); s = stem(w)
        if s in STOP or len(s) < 3 and not w.isdigit(): continue
        initial = k == 0 or text[max(0, m.start() - 2):m.start()].strip() in {'.', '?', '!'}
        out[s] = 'proper' if (w[0].isupper() and not initial) or w.isdigit() else out.get(s, 'word')
    return out

# ---------------------------------------------------------------- datasets
def load_locomo():
    from locomo import DATA, conversation
    z = np.load(ROOT / 'runs' / 'paging-signals-emb.npz', allow_pickle=True); E, Q = list(z['E']), z['Q']
    items, qi = [], 0
    for ci, x in enumerate(json.load(open(DATA, encoding='utf-8'))):
        rows, *_ = conversation(x); pos = {r['id']: k for k, r in enumerate(rows)}
        pages = [dict(text=f"{r['speaker']}: {r['text']}", session=r['session'], ts=r['ts']) for r in rows]
        for q in x['qa']:
            if q['category'] in (1, 2, 3, 4) and 'answer' in q and q.get('evidence') and all(e in pos for e in q['evidence']):
                items.append(dict(conv=ci, pages=pages, E=E[ci], q=q['question'], qv=Q[qi], qdate=None,
                                  ev={pos[e] for e in q['evidence']}, cat={1: 'multi-hop', 2: 'temporal', 3: 'open', 4: 'single'}[q['category']]))
                qi += 1
    return items

def lme_turns(q):
    from lme import parse_date
    order = sorted(zip(q['haystack_dates'], q['haystack_session_ids'], q['haystack_sessions']), key=lambda x: parse_date(x[0]))
    out = []
    for date, sid, sess in order:
        for j, t in enumerate(sess):
            out.append(dict(key=f'{sid}#{j}', text=f"{t['role']}: {t['content']}", session=sid, ts=parse_date(date).timestamp() + j, ev=bool(t.get('has_answer'))))
    return out

def embed_lme():
    from sentence_transformers import SentenceTransformer
    qs = json.load(open(ROOT / 'data' / 'longmemeval_s_cleaned.json', encoding='utf-8'))
    keys, texts = {}, []
    for q in qs:
        for t in lme_turns(q):
            if t['key'] not in keys: keys[t['key']] = len(texts); texts.append(t['text'])
    m = SentenceTransformer('BAAI/bge-m3', device='cuda'); m.half(); m.max_seq_length = 512
    order = np.argsort([len(t) for t in texts])                            # length-sorted batches are much faster
    E = np.zeros((len(texts), 1024), dtype=np.float16)
    for a in range(0, len(order), 4096):
        idx = order[a:a + 4096]; E[idx] = m.encode([texts[i] for i in idx], batch_size=64, normalize_embeddings=True)
        print(f'  {a + len(idx):,}/{len(texts):,}', flush=True)
    Q = m.encode([q['question'] for q in qs], batch_size=64, normalize_embeddings=True)
    np.savez(ROOT / 'runs' / 'lme-turn-emb.npz', E=E, Q=Q, keys=np.array(list(keys)))

def load_lme():
    from lme import parse_date
    z = np.load(ROOT / 'runs' / 'lme-turn-emb.npz'); E = z['E'].astype(np.float32); index = {k: i for i, k in enumerate(z['keys'])}
    items = []
    for qi, q in enumerate(json.load(open(ROOT / 'data' / 'longmemeval_s_cleaned.json', encoding='utf-8'))):
        ts = lme_turns(q); ev = {k for k, t in enumerate(ts) if t['ev']}
        if not ev or q['question_id'].endswith('_abs'): continue
        items.append(dict(conv=q['question_id'], pages=ts, E=E[[index[t['key']] for t in ts]], q=q['question'], qv=z['Q'][qi].astype(np.float32),
                          qdate=parse_date(q['question_date']), ev=ev, cat='multi-session' if q['question_type'] == 'multi-session' else q['question_type']))
    return items

# ---------------------------------------------------------------- time anchors (rule-based)
MONTHS = {m: i for i, m in enumerate(['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september',
          'october', 'november', 'december'], 1)}
NUMW = {'a': 1, 'an': 1, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}
def time_window(q, qdate):
    """Return (start, end) datetimes the question points at, or None."""
    s = q.lower()
    m = re.search(r'\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+(day|week|month|year)s?\s+ago\b', s)
    if m and qdate:
        n = int(m.group(1)) if m.group(1).isdigit() else NUMW[m.group(1)]; d = {'day': 1, 'week': 7, 'month': 30, 'year': 365}[m.group(2)] * n
        c = qdate - timedelta(days=d); w = max(2, d * .35); return c - timedelta(days=w), c + timedelta(days=w)
    m = re.search(r'\blast\s+(week|weekend|month|year|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b', s)
    if m and qdate:
        d = {'week': 7, 'weekend': 7, 'month': 30, 'year': 365}.get(m.group(1), 7); return qdate - timedelta(days=d * 1.6), qdate
    m = re.search(r'\byesterday\b', s)
    if m and qdate: return qdate - timedelta(days=2), qdate
    m = re.search(r'\b(' + '|'.join(MONTHS) + r')\b(?:\s+(\d{4}))?', s)
    if m and not (m.group(1) == 'may' and not m.group(2) and re.search(r'\bmay\s+(i|you|he|she|we|they)\b', s)):
        year = int(m.group(2)) if m.group(2) else (qdate.year if qdate else None)
        if year:
            a = datetime(year, MONTHS[m.group(1)], 1); return a - timedelta(days=3), a + timedelta(days=34)
    return None

# ---------------------------------------------------------------- planner
def plan(it, budget, cue_w=0., bridge_w=0., time_w=0., cover=False, mmr=0., cont=False):
    pages, E = it['pages'], it['E']
    if 'cost' not in it: it['cost'] = np.array([estimate_tokens(p['text']) + 1 for p in pages])
    if 'pc' not in it: it['pc'] = [set(cues(p['text'])) for p in pages]
    cost, pc = it['cost'], it['pc']
    R = E @ it['qv']
    if cue_w or bridge_w or cover:
        df = Counter(c for s in pc for c in s); N = len(pages); idf = lambda c: math.log((N + 1) / (df.get(c, 0) + 1))
        qc = {c: idf(c) for c in cues(it['q']) if df.get(c)}
    if cue_w and qc:
        tot = sum(qc.values()); R = R + cue_w * np.array([sum(w for c, w in qc.items() if c in s) / tot for s in pc])
    if bridge_w:
        top = np.argsort(-R)[:5]; br = Counter()
        for t in top:
            for c in pc[t]:
                if c not in qc and df[c] <= max(2, .02 * N): br[c] = idf(c)
        if br:
            tot = sum(br.values()); R = R + bridge_w * np.array([sum(w for c, w in br.items() if c in s) / tot for s in pc])
    if time_w and (win := time_window(it['q'], it['qdate'])):
        a, b = win[0].timestamp(), win[1].timestamp(); R = R + time_w * np.array([a <= p['ts'] <= b + 86400 for p in pages])
        it['_time'] = True
    order = list(np.argsort(-R))
    if mmr:                                                               # redundancy: greedy MMR over the top 400
        cand, sel = order[:400], []
        best = R[cand].copy(); sim = np.zeros(len(cand))
        while cand and len(sel) < 400:
            k = int(np.argmax(best - mmr * sim)); t = cand.pop(k); sel.append(t)
            best = np.delete(best, k); sim = np.delete(sim, k)
            if cand: sim = np.maximum(sim, E[cand] @ E[t])
        order = sel + order[400:]
    keep, used = [], 0
    if cover and qc:                                                      # reconcile: give each uncovered cue its own lookup
        half = budget // 2
        for t in order:
            if used + cost[t] > half:
                if cont: continue
                break
            keep.append(t); used += cost[t]
        have = set().union(*(pc[t] for t in keep)) if keep else set()
        for c in sorted(qc, key=lambda c: -qc[c]):
            if c in have: continue
            hits = [t for t in order if c in pc[t] and t not in keep][:2]
            for t in hits:
                if used + cost[t] <= budget: keep.append(t); used += cost[t]; have |= pc[t]
    ks = set(keep)
    for t in order:
        if t in ks: continue
        if used + cost[t] > budget:
            if cont: continue
            break
        keep.append(t); ks.add(t); used += cost[t]
    return ks, used

CONFIGS = {
    'dense (baseline)': {},
    'dense, keep filling past a long turn': dict(cont=True),
    '+ cue hits w=0.05': dict(cue_w=.05), '+ cue hits w=0.1': dict(cue_w=.1), '+ cue hits w=0.2': dict(cue_w=.2),
    '+ entity bridge w=0.05': dict(bridge_w=.05), '+ entity bridge w=0.1': dict(bridge_w=.1),
    '+ time window w=0.1': dict(time_w=.1), '+ time window w=0.2': dict(time_w=.2),
    '+ reconcile uncovered cues': dict(cover=True),
    '+ redundancy (MMR 0.3)': dict(mmr=.3),
}

def evaluate(items, budgets=(2000, 4000, 8000), configs=CONFIGS):
    cats = sorted({it['cat'] for it in items}); hard = 'multi-hop' if 'multi-hop' in cats else 'multi-session'
    print(f'{len(items)} questions; mean conversation {np.mean([sum(estimate_tokens(p["text"]) + 1 for p in it["pages"]) for it in items[:200]]):,.0f} tokens (first 200)')
    print(f"{'':40s}" + ''.join(f'  q-recall@{b//1000}K' for b in budgets) + f'  turn-rec@4K  {hard}@4K')
    res = {}
    for name, kw in configs.items():
        row = {}
        for b in budgets:
            qr, tr, hr = [], [], []
            for it in items:
                ks, _ = plan(it, b, **kw); ok = it['ev'] <= ks
                qr.append(ok); tr.append(len(it['ev'] & ks) / len(it['ev']))
                if it['cat'] == hard: hr.append(ok)
            row[b] = (np.mean(qr), np.mean(tr), np.mean(hr))
        res[name] = row
        print(f'{name:40s}' + ''.join(f'{100*row[b][0]:12.1f}%' for b in budgets) + f'{100*row[4000][1]:12.1f}%{100*row[4000][2]:12.1f}%', flush=True)
    return res

if __name__ == '__main__':
    if sys.argv[1] == '--embed-lme': embed_lme(); raise SystemExit
    items = load_locomo() if sys.argv[1] == 'locomo' else load_lme()
    n_time = sum(time_window(it['q'], it['qdate']) is not None for it in items)
    print(f'questions with a parsed time anchor: {n_time}')
    evaluate(items)
