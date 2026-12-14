"""Development-only analysis of the pager v3 runs (LoCoMo and LongMemEval are spent; nothing here is a claim).

    python src/analyze_v3_dev.py > runs/v3-dev-analysis.txt
"""
import json, math, re
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def load(d): return {f.stem: json.loads(f.read_text(encoding='utf-8')) for f in (ROOT / 'runs' / d).glob('*.json')}

def mcn(a, b):
    n = a + b; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)
def pair(R, ids, A, B):
    d = [int(R[A][i]['correct']) - int(R[B][i]['correct']) for i in ids]; n = len(d); m = sum(d) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1)); h = 1.96 * sd / math.sqrt(n)
    print(f"  {A:9s} - {B:10s} {100*m:+5.1f} pts  95% CI [{100*(m-h):+5.1f}, {100*(m+h):+5.1f}]  "
          f"{A}-only {d.count(1):3d}  {B}-only {d.count(-1):3d}  McNemar p={mcn(d.count(1), d.count(-1)):.4f}")
def table(R, ids, systems, key, labels):
    print(f"  {'':16s}{'n':>5s}" + ''.join(f'{s:>11s}' for s in systems))
    for c in list(labels) + [None]:
        sel = [i for i in ids if c is None or R[systems[0]][i][key] == c]
        if sel: print(f"  {(labels.get(c) or 'all'):16s}{len(sel):5d}" + ''.join(f"{100*sum(R[s][i]['correct'] for i in sel)/len(sel):10.1f}%" for s in systems))
    print(f"  {'reader_in mean':16s}{'':5s}" + ''.join(f"{sum(R[s][i]['tokens']['reader_in'] for i in ids)/len(ids):11,.0f}" for s in systems))

print('PAGER v3 DEVELOPMENT RUNS - development data only, no claims (LoCoMo and LongMemEval were used to design v3).')
print('Reader and judge: deepseek-v4.1-flash via OpenCode Go for every system below. v3 soft budget 4,000 tokens; v3m = v3 + moyuan memory block (<=1,000 tokens inside the same budget).\n')

# ------------------------------------------------------------------ LoCoMo
R = {'v3': load('v3-locomo-4k/v3'), 'v3m': load('v3-locomo-4k/v3m'), 'full': load('locomo/full'), 'pager2': load('locomo/pager2'),
     'rageq': load('locomo-rageq/rageq'), 'ragchunk': load('locomo-ragchunk/ragchunk'), 'rag': load('locomo/rag')}
S = list(R); ids = sorted(set.intersection(*(set(R[s]) for s in S)))
print(f'== LoCoMo (paired n={len(ids)})')
table(R, ids, S, 'category', {1: 'multi-hop', 2: 'temporal', 3: 'open-domain', 4: 'single-hop'})
print('  F1 mean        ' + '     ' + ''.join(f"{sum(R[s][i]['f1'] for i in ids)/len(ids):11.3f}" for s in S))
print()
for B in ('full', 'pager2', 'rageq', 'ragchunk', 'rag'): pair(R, ids, 'v3', B)
pair(R, ids, 'v3m', 'v3')

def ev(r): return {e for x in r['evidence'] for e in re.split(r'[;,\s]+', x) if re.fullmatch(r'D\d+:\d+', e)}
print('\n  evidence residency (LoCoMo dia_id labels; questions with >=1 parseable label)')
for s in ('v3', 'v3m'):
    rows = [(R[s][i], ev(R[s][i])) for i in ids]; rows = [(r, e) for r, e in rows if e]
    allin = [r for r, e in rows if e <= set(r['info'].get('kept_ids') or [])]
    some = [r for r, e in rows if not (e <= set(r['info'].get('kept_ids') or []))]
    turn = sum(len(e & set(r['info'].get('kept_ids') or [])) for r, e in rows) / sum(len(e) for _, e in rows)
    print(f"  {s:4s} turn recall {100*turn:.1f}%   all evidence resident {len(allin)}/{len(rows)} = {100*len(allin)/len(rows):.1f}%   "
          f"acc when all resident {100*sum(r['correct'] for r in allin)/len(allin):.1f}%   acc otherwise {100*sum(r['correct'] for r in some)/max(1,len(some)):.1f}%")
    by = {}
    for r, e in rows: by.setdefault(r['category'], []).append(e <= set(r['info'].get('kept_ids') or []))
    print('       all-resident by category: ' + '  '.join(f"{ {1:'multi-hop',2:'temporal',3:'open-domain',4:'single-hop'}[c]} {100*sum(v)/len(v):.1f}%" for c, v in sorted(by.items())))
m = [R['v3'][i]['info'] for i in ids]
print(f"  v3 ledger: mode paged {sum(x['mode']=='paged' for x in m)}/{len(m)}; kept turns mean {sum(x['kept'] for x in m)/len(m):.1f}; "
      f"context tokens mean {sum(x['tokens'] for x in m)/len(m):,.0f}")
m = [R['v3m'][i]['info'] for i in ids]
print(f"  v3m ledger: memory block tokens mean {sum(x['memory_tokens'] for x in m)/len(m):,.0f}; kept turns mean {sum(x['kept'] for x in m)/len(m):.1f}")

# ------------------------------------------------------------------ LongMemEval
P2 = {**load('pager-v2-dev/pager2'), **load('pager-v2-test/pager2')}
R = {'v3': load('v3-lme-4k/v3'), 'v3m': load('v3-lme-4k/v3m'), 'pager2': P2, 'pager1': load('paging-oc/pager'),
     'window-rag': load('paging-oc/window-rag'), 'window': load('paging-oc/window')}
S = list(R); ids = sorted(set.intersection(*(set(R[s]) for s in S)))
print(f'\n== LongMemEval-S (paired n={len(ids)})')
types = ['single-session-user', 'single-session-assistant', 'single-session-preference', 'multi-session', 'temporal-reasoning', 'knowledge-update']
table(R, ids, S, 'type', {t: t.replace('single-session-', 'ss-') for t in types})
abs_ = [i for i in ids if '_abs' in i]
print(f"  {'abstention':16s}{len(abs_):5d}" + ''.join(f"{100*sum(R[s][i]['correct'] for i in abs_)/len(abs_):10.1f}%" for s in S))
print()
for B in ('pager2', 'pager1', 'window-rag', 'window'): pair(R, ids, 'v3', B)
pair(R, ids, 'v3m', 'v3')

data = {q['question_id']: q for q in json.load(open(ROOT / 'data' / 'longmemeval_s_cleaned.json', encoding='utf-8'))}
def lev(q): return {f'{sid}-{j}' for sid, sess in zip(q['haystack_session_ids'], q['haystack_sessions']) for j, t in enumerate(sess) if t.get('has_answer')}
print('\n  evidence residency (has_answer turns; abstention questions excluded)')
for s in ('v3', 'v3m'):
    rows = [(R[s][i], lev(data[i])) for i in ids if '_abs' not in i]; rows = [(r, e) for r, e in rows if e]
    allin = [r for r, e in rows if r['info'].get('mode') == 'all-fit' or e <= set(r['info'].get('kept_ids') or [])]
    some = [r for r in (x for x, _ in rows) if r not in allin]
    print(f"  {s:4s} all evidence resident {len(allin)}/{len(rows)} = {100*len(allin)/len(rows):.1f}%   "
          f"acc when all resident {100*sum(r['correct'] for r in allin)/len(allin):.1f}%   acc otherwise {100*sum(r['correct'] for r in some)/max(1,len(some)):.1f}%")
m = [R['v3m'][i]['info'] for i in ids]
print(f"  v3m memory block tokens mean {sum(x['memory_tokens'] for x in m)/len(m):,.0f}")
