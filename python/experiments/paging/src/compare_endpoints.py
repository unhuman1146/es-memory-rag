"""Same contexts, two endpoints: how much does the reader/judge endpoint change the verdicts?

    python src/compare_endpoints.py runs/paging-500 runs/paging-oc window-rag pager
For each system: accuracy on both endpoints over the shared questions, per-question agreement,
Cohen's kappa, and an exact McNemar test of the accuracy difference. Also re-runs the paired
pager-vs-X comparison inside each endpoint, so the conclusion can be checked on both.
"""
import json, sys, math
from math import comb
from pathlib import Path

A, B = Path(sys.argv[1]), Path(sys.argv[2]); systems = sys.argv[3:]
load = lambda run, s: {f.stem: json.loads(f.read_text(encoding='utf-8')) for f in (run / s).glob('*.json')}
def mcnemar(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)
def ci(d):
    n = len(d); m = sum(d) / n; sd = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1)) if n > 1 else 0
    return m, m - 1.96 * sd / math.sqrt(n), m + 1.96 * sd / math.sqrt(n)

R = {s: (load(A, s), load(B, s)) for s in systems}
ids = sorted(set.intersection(*[set(a) & set(b) for a, b in R.values()]))
print(f'shared questions: {len(ids)}   endpoint A = {A.name}, endpoint B = {B.name}\n')
for s, (ra, rb) in R.items():
    x = [ra[i]['correct'] for i in ids]; y = [rb[i]['correct'] for i in ids]; n = len(ids)
    agree = sum(p == q for p, q in zip(x, y)) / n
    pa, pb = sum(x) / n, sum(y) / n; pe = pa * pb + (1 - pa) * (1 - pb); kappa = (agree - pe) / (1 - pe) if pe < 1 else 1
    a_only = sum(p and not q for p, q in zip(x, y)); b_only = sum(q and not p for p, q in zip(x, y))
    same_hyp = sum(ra[i]['hypothesis'].strip() == rb[i]['hypothesis'].strip() for i in ids)
    tin = sum(rb[i]['tokens']['reader_in'] for i in ids) / n
    print(f'{s:11s} acc A {100*pa:5.1f}%  B {100*pb:5.1f}%  agreement {100*agree:5.1f}%  kappa {kappa:.3f}  '
          f'A-only {a_only}  B-only {b_only}  McNemar p={mcnemar(a_only, b_only):.3f}  identical answers {same_hyp}/{n}  B reader_in {tin:,.0f}')
if 'pager' in R:
    print()
    for s in systems:
        if s == 'pager': continue
        for k, name in ((0, A.name), (1, B.name)):
            P, X = R['pager'][k], R[s][k]
            d = [int(P[i]['correct']) - int(X[i]['correct']) for i in ids]; m, lo, hi = ci(d)
            print(f'[{name}] pager - {s}: {100*m:+.1f} pts, 95% CI [{100*lo:+.1f}, {100*hi:+.1f}], pager-only {d.count(1)}, {s}-only {d.count(-1)}, '
                  f'p={mcnemar(d.count(1), d.count(-1)):.3f}' + ('  -> non-inferior at 3 pts' if lo > -.03 else ''))
