"""Exploratory endpoints of protocols/2026-11-21-locomo-equal-budget-rag.md and 2026-11-21-locomo-chunked-rag.md.

    python src/analyze_locomo_eq.py
"""
import json, math
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRS = {'pager2': ROOT / 'runs/locomo/pager2', 'rag': ROOT / 'runs/locomo/rag', 'rageq': ROOT / 'runs/locomo-rageq/rageq', 'ragchunk': ROOT / 'runs/locomo-ragchunk/ragchunk'}
R = {s: {f.stem: json.loads(f.read_text(encoding='utf-8')) for f in d.glob('*.json')} for s, d in DIRS.items() if d.exists()}
systems = [s for s in ('pager2', 'rageq', 'ragchunk', 'rag') if s in R]
ids = sorted(set.intersection(*(set(R[s]) for s in systems)))
CAT = {1: '多跳推理', 2: '时间', 3: '常识推断', 4: '单跳'}
print('EXPLORATORY (not confirmatory)')
print(f'paired questions: {len(ids)}  (' + ', '.join(f'{s} {len(R[s])}' for s in systems) + ')\n')
print(f"{'category':10s}{'n':>6s}" + ''.join(f'{s:>16s}' for s in systems))
for c in (1, 2, 3, 4, None):
    sel = [i for i in ids if c is None or R[systems[0]][i]['category'] == c]
    if sel: print(f"{(CAT.get(c) or '合计'):10s}{len(sel):6d}" + ''.join(
        f"{sum(R[s][i]['correct'] for i in sel):8d} {100*sum(R[s][i]['correct'] for i in sel)/len(sel):5.1f}%" for s in systems))
print()
for s in systems:
    print(f"{s:7s} F1 {sum(R[s][i]['f1'] for i in ids)/len(ids):.3f}   reader input tokens mean {sum(R[s][i]['tokens']['reader_in'] for i in ids)/len(ids):,.0f}")
if 'rageq' in R:
    t = [R['rageq'][i]['info'] for i in ids]
    print(f"rageq turns per question mean {sum(x['turns'] for x in t)/len(t):.1f}; context/budget mean {sum(x['context_tokens']/x['budget'] for x in t)/len(t):.3f}")

def mcn(a, b):
    n = a + b; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)
def pair(A, B):
    d = [int(R[A][i]['correct']) - int(R[B][i]['correct']) for i in ids]; n = len(d); m = sum(d) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1)); h = 1.96 * sd / math.sqrt(n)
    lo, hi = m - h, m + h
    reading = f'{A} better' if lo > 0 else (f'{B} better' if hi < 0 else 'no evidence of a difference')
    print(f"{A} - {B}: {100*m:+.1f} pts, 95% CI [{100*lo:+.1f}, {100*hi:+.1f}], {A}-only {d.count(1)}, {B}-only {d.count(-1)}, "
          f"McNemar p={mcn(d.count(1), d.count(-1)):.4f}  -> {reading}")
print()
if 'rageq' in R: pair('pager2', 'rageq')
if 'rageq' in R and 'rag' in R: pair('rageq', 'rag')
if 'ragchunk' in R: pair('pager2', 'ragchunk')
if 'ragchunk' in R and 'rag' in R: pair('ragchunk', 'rag')
if 'ragchunk' in R:
    t = [R['ragchunk'][i]['info'] for i in ids]
    print(f"ragchunk turns per question mean {sum(x['turns'] for x in t)/len(t):.1f}; context tokens mean {sum(x['context_tokens'] for x in t)/len(t):,.0f}")
