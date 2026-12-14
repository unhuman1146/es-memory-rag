"""Summarise a run: accuracy per question type, evidence recall, paired McNemar tests.

    python src/analyze.py runs/rest422-v248dev rag moyuan-bge moyuan
Evidence: a question counts as 'evidence-all' when every user turn LongMemEval marks has_answer=True
appears (first 80 chars) in the context the reader saw. Assistant-side evidence is reported separately,
since all three systems index user turns only.
"""
import json, sys, collections
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
qs = {q['question_id']: q for q in json.load(open(ROOT / 'data' / 'longmemeval_s_cleaned.json', encoding='utf-8'))}
run = Path(sys.argv[1]); systems = sys.argv[2:]

def norm(s): return ' '.join(s.split())

def evidence(q, ctx):
    ev = [t for s in q['haystack_sessions'] for t in s if t.get('has_answer') and t['role'] == 'user']
    if not ev: return None
    c = norm(ctx or '')
    return all(norm(t['content'])[:80] in c for t in ev)

def mcnemar(a, b):
    n = a + b
    if n == 0: return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)

R = {s: {f.stem: json.loads(f.read_text(encoding='utf-8')) for f in (run / s).glob('*.json')} for s in systems}
ids = sorted(set.intersection(*(set(r) for r in R.values())))
types = sorted({qs[i]['question_type'] for i in ids})
print(f'n={len(ids)}')
hdr = f"{'type':28s}{'n':>5s}" + ''.join(f'{s:>12s}' for s in systems)
print(hdr)
for t in types + ['ALL', 'abstention']:
    sel = [i for i in ids if (t == 'ALL') or (t == 'abstention' and '_abs' in i) or qs[i]['question_type'] == t]
    if not sel: continue
    print(f'{t:28s}{len(sel):5d}' + ''.join(f"{sum(R[s][i]['correct'] for i in sel):7d} {100*sum(R[s][i]['correct'] for i in sel)/len(sel):3.0f}%" for s in systems))
print()
for s in systems:
    ev = [evidence(qs[i], R[s][i].get('context')) for i in ids]
    ev = [e for e in ev if e is not None]
    print(f'{s:12s} user-evidence-all {sum(ev)}/{len(ev)}  avg ctx chars {sum(R[s][i]["context_chars"] for i in ids)/len(ids):.0f}  '
          f'reader_in tokens {sum(R[s][i]["tokens"]["reader_in"] for i in ids)}  mem s/q {sum(R[s][i]["memory_seconds"] for i in ids)/len(ids):.1f}')
print()
for i, a in enumerate(systems):
    for b in systems[i + 1:]:
        x = sum(R[a][q]['correct'] and not R[b][q]['correct'] for q in ids)
        y = sum(R[b][q]['correct'] and not R[a][q]['correct'] for q in ids)
        print(f'{a} vs {b}: {a}-only {x}, {b}-only {y}, McNemar exact p={mcnemar(x, y):.4f}')
