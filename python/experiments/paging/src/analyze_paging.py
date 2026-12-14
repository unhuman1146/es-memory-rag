"""Paging comparison summary: accuracy by type, tokens, paired McNemar, non-inferiority of pager.

    python src/analyze_paging.py runs/paging-500 [margin=0.03]
Non-inferiority: pager is non-inferior to X if the lower bound of the 95% CI for
acc(pager) - acc(X), computed from paired per-question differences, is above -margin.
"""
import json, sys, math
from math import comb
from pathlib import Path

run = Path(sys.argv[1]); margin = float(sys.argv[2]) if len(sys.argv) > 2 else 0.03
systems = [s for s in ('window', 'window-rag', 'pager') if (run / s).exists()]
R = {s: {f.stem: json.loads(f.read_text(encoding='utf-8')) for f in (run / s).glob('*.json')} for s in systems}
ids = sorted(set.intersection(*(set(r) for r in R.values())))
print(f'paired questions: {len(ids)}  (per system: ' + ', '.join(f'{s} {len(R[s])}' for s in systems) + ')')

types = sorted({R[systems[0]][i]['type'] for i in ids})
print(f"\n{'type':28s}{'n':>5s}" + ''.join(f'{s:>14s}' for s in systems))
for t in types + ['ALL']:
    sel = [i for i in ids if t == 'ALL' or R[systems[0]][i]['type'] == t]
    print(f'{t:28s}{len(sel):5d}' + ''.join(f"{sum(R[s][i]['correct'] for i in sel):8d} {100*sum(R[s][i]['correct'] for i in sel)/len(sel):3.0f}%" for s in systems))

print()
for s in systems:
    tin = [R[s][i]['tokens']['reader_in'] for i in ids]
    line = f'{s:11s} reader input tokens: mean {sum(tin)/len(tin):,.0f}  max {max(tin):,}  total {sum(tin):,}'
    if s == 'pager':
        inf = [R[s][i]['info'] for i in ids]
        line += (f"\n            paged in {sum(x['paged_in'] for x in inf)/len(inf):.1f} / requested {sum(x['requested'] for x in inf)/len(inf):.1f} turns per question,"
                 f" resident {sum(x['resident_turns'] for x in inf)/len(inf):.1f}, evicted {sum(x['evicted'] for x in inf)/len(inf):.0f},"
                 f" memory build {sum(R[s][i]['memory_seconds'] for i in ids)/len(ids):.1f} s/question")
    print(line)

def mcnemar(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)

if 'pager' in systems:
    print()
    for x in systems:
        if x == 'pager': continue
        d = [int(R['pager'][i]['correct']) - int(R[x][i]['correct']) for i in ids]
        n = len(d); m = sum(d) / n
        sd = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1)) if n > 1 else 0
        lo, hi = m - 1.96 * sd / math.sqrt(n), m + 1.96 * sd / math.sqrt(n)
        a, b = d.count(1), d.count(-1)
        verdict = 'NON-INFERIOR' if lo > -margin else 'not shown'
        if lo > 0: verdict += ', SUPERIOR'
        print(f'pager - {x}: {100*m:+.1f} pts, 95% CI [{100*lo:+.1f}, {100*hi:+.1f}]  pager-only {a}, {x}-only {b}, '
              f'McNemar p={mcnemar(a, b):.4f}  -> {verdict} (margin {100*margin:.0f} pts)')
