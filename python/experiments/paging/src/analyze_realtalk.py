"""Analysis of protocols/2026-11-22-realtalk-confirmatory.md (written and hashed before the main run finished).

    python src/analyze_realtalk.py [--run realtalk] > runs/realtalk-analysis.txt
"""
import argparse, json, math, random, re
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = ['full', 'v3-64k', 'v3-16k', 'v3-4k', 'rageq4k', 'ragchunk', 'rag']
CATS = {1: 'factual', 2: 'temporal', 3: 'multi-hop'}
MARGIN = -0.03

ap = argparse.ArgumentParser(); ap.add_argument('--run', default='realtalk'); a = ap.parse_args()
R = {s: {f.stem: json.loads(f.read_text(encoding='utf-8')) for f in (ROOT / 'runs' / a.run / s).glob('*.json')} for s in SYSTEMS}
data = json.loads((ROOT / 'data' / 'realtalk10.json').read_text(encoding='utf-8'))
expected = [f"{x['sample_id']}-q{n}" for x in data for n in range(len(x['qa']))]
ids = [i for i in expected if all(i in R[s] for s in SYSTEMS)]
print(f'REALTALK CONFIRMATORY ANALYSIS (run {a.run})')
print(f'questions expected {len(expected)}; complete for all systems {len(ids)}; ' + ', '.join(f'{s} {len(R[s])}' for s in SYSTEMS))
if not ids: raise SystemExit('no complete questions')

def diffs(A, B): return [int(R[A][i]['correct']) - int(R[B][i]['correct']) for i in ids]
def ci(d):
    n = len(d); m = sum(d) / n; sd = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1)) if n > 1 else 0.0; h = 1.96 * sd / math.sqrt(n)
    return m, m - h, m + h
def mcn(b, c):
    n = b + c; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
def cluster_boot(A, B, reps=10000, seed=0):
    rng = random.Random(seed); convs = sorted({R[A][i]['conv'] for i in ids})
    by = {c: [int(R[A][i]['correct']) - int(R[B][i]['correct']) for i in ids if R[A][i]['conv'] == c] for c in convs}
    est = []
    for _ in range(reps):
        pick = [rng.choice(convs) for _ in convs]; v = [x for c in pick for x in by[c]]; est.append(sum(v) / len(v))
    est.sort(); return est[int(0.025 * reps)], est[int(0.975 * reps) - 1]
def line(A, B, d):
    m, lo, hi = ci(d)
    return f'{A} - {B}: {100*m:+.1f} pts, 95% CI [{100*lo:+.1f}, {100*hi:+.1f}], {A}-only {d.count(1)}, {B}-only {d.count(-1)}'

print('\naccuracy by category (paired set)')
print(f"  {'':12s}{'n':>5s}" + ''.join(f'{s:>10s}' for s in SYSTEMS))
for c in list(CATS) + [None]:
    sel = [i for i in ids if c is None or R['full'][i]['category'] == c]
    print(f"  {(CATS.get(c) or 'all'):12s}{len(sel):5d}" + ''.join(f"{100*sum(R[s][i]['correct'] for i in sel)/len(sel):9.1f}%" for s in SYSTEMS))
print(f"  {'reader_in':12s}{'':5s}" + ''.join(f"{sum(R[s][i]['tokens']['reader_in'] for i in ids)/len(ids):10,.0f}" for s in SYSTEMS))
print(f"  {'F1':12s}{'':5s}" + ''.join(f"{sum(R[s][i]['f1'] for i in ids)/len(ids):10.3f}" for s in SYSTEMS))

print('\nPRIMARY: fixed-sequence non-inferiority vs full (margin -3 pts; order v3-64k, v3-16k, v3-4k; stop at first failure)')
open_ = True
for s in ('v3-64k', 'v3-16k', 'v3-4k'):
    d = diffs(s, 'full'); m, lo, hi = ci(d); blo, bhi = cluster_boot(s, 'full')
    ok = lo > MARGIN
    verdict = ('non-inferior' if ok else 'non-inferiority NOT shown') if open_ else 'not tested (sequence stopped earlier); reported only'
    print(f'  {line(s, "full", d)}  -> {verdict}')
    print(f'      sensitivity: conversation-level cluster bootstrap 95% CI [{100*blo:+.1f}, {100*bhi:+.1f}] (10,000 resamples, seed 0, 10 clusters)')
    if open_ and not ok: open_ = False

print('\nSECONDARY: superiority of v3-4k (exact two-sided McNemar, Holm across 2 comparisons, alpha 0.05)')
sec = []
for B in ('rag', 'ragchunk'):
    d = diffs('v3-4k', B); sec.append((B, d, mcn(d.count(1), d.count(-1))))
alive = True
for rank, (B, d, p) in enumerate(sorted(sec, key=lambda t: t[2])):
    thr = 0.05 / (len(sec) - rank); rej = alive and p <= thr; alive = rej
    m = ci(d)[0]
    print(f"  {line('v3-4k', B, d)}, p={p:.4g}, Holm threshold {thr:.3f} -> {('v3-4k better' if m > 0 else 'v3-4k worse') if rej else 'not significant'}")

print('\nEXPLORATORY (no claims)')
d = diffs('v3-4k', 'rageq4k'); print(f"  {line('v3-4k', 'rageq4k', d)}, McNemar p={mcn(d.count(1), d.count(-1)):.4g}")
d = diffs('v3-16k', 'v3-4k'); print(f"  {line('v3-16k', 'v3-4k', d)}, McNemar p={mcn(d.count(1), d.count(-1)):.4g}")
def ev(r): return {e for s in (r.get('evidence') or []) for e in re.split(r'[;,.\s]+', s) if re.fullmatch(r'D\d+:\d+', e)}
print('  evidence residency (all labelled evidence turns kept; questions with >=1 parseable id)')
for s in ('v3-4k', 'v3-16k', 'v3-64k'):
    rows = [(R[s][i], ev(R[s][i])) for i in ids]; rows = [(r, e) for r, e in rows if e]
    res = lambda r, e: r['info'].get('mode') == 'all-fit' or e <= set(r['info'].get('kept_ids') or [])
    allin = [r for r, e in rows if res(r, e)]; rest = [r for r, e in rows if not res(r, e)]
    bycat = {c: [res(r, e) for r, e in rows if r['category'] == c] for c in CATS}
    print(f"    {s:7s} {len(allin)}/{len(rows)} = {100*len(allin)/len(rows):.1f}%  (" + ', '.join(f'{CATS[c]} {100*sum(v)/len(v):.1f}%' for c, v in bycat.items() if v) +
          f")  acc when resident {100*sum(r['correct'] for r in allin)/max(1,len(allin)):.1f}%, otherwise {100*sum(r['correct'] for r in rest)/max(1,len(rest)):.1f}% (n={len(rest)})")
same = [i for i in ids if R['v3-64k'][i]['info'].get('mode') == 'all-fit']
d = [int(R['v3-64k'][i]['correct']) - int(R['full'][i]['correct']) for i in same]
print(f"  v3-64k all-fit on {len(same)}/{len(ids)} questions (same conversation text as full plus the v3 header); disagreement with full on "
      f"{sum(1 for v in d if v)} of them ({100*sum(1 for v in d if v)/max(1,len(d)):.1f}%) = reader/judge variability plus header effect")
