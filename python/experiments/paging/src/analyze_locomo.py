"""LoCoMo endpoints exactly as protocols/2026-11-21-locomo-confirmatory.md states.

    python src/analyze_locomo.py runs/locomo
"""
import json, math, sys
from math import comb
from pathlib import Path

run = Path(sys.argv[1]); systems = [s for s in ('full', 'rag', 'pager2') if (run / s).exists()]
R = {s: {f.stem: json.loads(f.read_text(encoding='utf-8')) for f in (run / s).glob('*.json')} for s in systems}
ids = sorted(set.intersection(*(set(r) for r in R.values())))
CAT = {1: '多跳推理', 2: '时间', 3: '常识推断', 4: '单跳'}
print(f'paired questions: {len(ids)}  (' + ', '.join(f'{s} {len(R[s])}' for s in systems) + ')\n')
print(f"{'category':10s}{'n':>6s}" + ''.join(f'{s:>16s}' for s in systems))
for c in (1, 2, 3, 4, None):
    sel = [i for i in ids if c is None or R[systems[0]][i]['category'] == c]
    if not sel: continue
    print(f"{(CAT.get(c) or '合计'):10s}{len(sel):6d}" + ''.join(f"{sum(R[s][i]['correct'] for i in sel):8d} {100*sum(R[s][i]['correct'] for i in sel)/len(sel):5.1f}%" for s in systems))
print()
for s in systems:
    n = len(ids)
    print(f"{s:7s} F1 {sum(R[s][i]['f1'] for i in ids)/n:.3f}   reader input tokens mean {sum(R[s][i]['tokens']['reader_in'] for i in ids)/n:,.0f}")

def mcn(a, b):
    n = a + b; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)
def pair(A, B, name):
    d = [int(R[A][i]['correct']) - int(R[B][i]['correct']) for i in ids]; n = len(d); m = sum(d) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1)); lo, hi = m - 1.96 * sd / math.sqrt(n), m + 1.96 * sd / math.sqrt(n)
    print(f"{name}: {100*m:+.1f} pts, 95% CI [{100*lo:+.1f}, {100*hi:+.1f}], {A}-only {d.count(1)}, {B}-only {d.count(-1)}, McNemar p={mcn(d.count(1), d.count(-1)):.4f}"
          + ('  -> NON-INFERIOR (3 pts)' if lo > -.03 else '  -> non-inferiority not shown') + ('  SUPERIOR' if lo > 0 else ''))
print()
if 'pager2' in systems and 'full' in systems: pair('pager2', 'full', 'PRIMARY  pager2 - full')
if 'pager2' in systems and 'rag' in systems: pair('pager2', 'rag', 'secondary pager2 - rag')
