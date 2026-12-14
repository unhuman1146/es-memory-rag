"""Dev analysis (LoCoMo, no LLM calls): which LLM-free signals put the evidence turns into a page of a given size?

    python src/paging_signals.py
Evidence recall = share of questions whose evidence turns are ALL in the selected turns. Budget counts
`speaker: text` lines with moyuan's estimator. LoCoMo has been used for the confirmatory test, so it now serves as
development data only; nothing here is a confirmatory result.
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from locomo import DATA, ROOT, conversation
from moyuan.adapters.chat_path import estimate_tokens
from sklearn.feature_extraction.text import TfidfVectorizer

CACHE = ROOT / 'runs' / 'paging-signals-emb.npz'
data = json.load(open(DATA, encoding='utf-8'))
convs, qs = [], []
for x in data:
    rows, *_ = conversation(x)
    convs.append(rows)
    pos = {r['id']: k for k, r in enumerate(rows)}
    for q in x['qa']:
        if q['category'] in (1, 2, 3, 4) and 'answer' in q and q.get('evidence') and all(e in pos for e in q['evidence']):
            qs.append(dict(c=len(convs) - 1, q=q['question'], cat=q['category'], ev=[pos[e] for e in q['evidence']]))
texts = [[f"{r['speaker']}: {r['text']}" for r in rows] for rows in convs]
if CACHE.exists():
    z = np.load(CACHE, allow_pickle=True); E = list(z['E']); Q = z['Q']
else:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer('BAAI/bge-m3', device='cpu'); m.max_seq_length = 512
    E = [m.encode(t, batch_size=32, normalize_embeddings=True) for t in texts]
    Q = m.encode([q['q'] for q in qs], batch_size=32, normalize_embeddings=True)
    np.savez(CACHE, E=np.array(E, dtype=object), Q=Q)
cost = [[estimate_tokens(t) + 1 for t in tt] for tt in texts]
tfidf = [TfidfVectorizer(stop_words='english', sublinear_tf=True).fit(tt) for tt in texts]

def rrf(*ranks, k=60):
    s = defaultdict(float)
    for r in ranks:
        for i, t in enumerate(r): s[t] += 1 / (k + i)
    return sorted(s, key=lambda t: -s[t])

def neighbours(order, rows, width=1):
    """Spatial locality: each hit brings the adjacent turns of the same session right after it."""
    out, seen = [], set()
    for t in order:
        for u in [t] + [t + d for w in range(1, width + 1) for d in (w, -w)]:
            if 0 <= u < len(rows) and u not in seen and rows[u]['session'] == rows[t]['session']:
                seen.add(u); out.append(u)
    return out

def strategies(qi):
    q = qs[qi]; c = q['c']; e = E[c]; rows = convs[c]
    s1 = e @ Q[qi]; dense = list(np.argsort(-s1))
    top = e[dense[:5]].mean(0); q2 = Q[qi] + top; q2 /= np.linalg.norm(q2)
    hop2 = list(np.argsort(-(e @ q2)))                                 # pseudo-relevance feedback, one extra hop
    vec = tfidf[c]; lex = list(np.argsort(-(vec.transform(texts[c]) @ vec.transform([q['q']]).T).toarray().ravel()))
    hyb = rrf(dense, lex)
    allr = rrf(dense, lex, hop2)
    return {'dense': dense, 'dense+lexical': hyb, 'dense+neighbours': neighbours(dense, rows),
            'dense+2hop': rrf(dense, hop2), 'all three + neighbours': neighbours(allr, rows)}

def fill(order, c, budget):
    used, keep = 0, set()
    for t in order:
        if used + cost[c][t] > budget: break
        used += cost[c][t]; keep.add(t)
    return keep

BUDGETS = (2000, 4000, 8000, 16000)
CAT = {1: 'multi-hop', 2: 'temporal', 3: 'open', 4: 'single'}
hit = defaultdict(lambda: defaultdict(list))
for qi, q in enumerate(qs):
    for name, order in strategies(qi).items():
        for b in BUDGETS:
            ok = set(q['ev']) <= fill(order, q['c'], b)
            hit[name][b].append(ok); hit[name][(b, q['cat'])].append(ok)
conv_tokens = [sum(c) for c in cost]
print(f'questions with mapped evidence: {len(qs)}; conversation size {min(conv_tokens):,}-{max(conv_tokens):,} tokens (mean {np.mean(conv_tokens):,.0f})')
print(f"\nall evidence in page, by budget        " + ''.join(f'{b:>9,}' for b in BUDGETS) + '    multi-hop @4K / @8K')
for name in hit:
    r = hit[name]
    print(f'{name:38s}' + ''.join(f'{100*np.mean(r[b]):8.1f}%' for b in BUDGETS)
          + f'    {100*np.mean(r[(4000, 1)]):5.1f}% / {100*np.mean(r[(8000, 1)]):5.1f}%')
print('\nreference: pager2 as run (memory block + JSON history <= 4,096, ~4.7K total): 57.6% overall, 18.7% multi-hop')
