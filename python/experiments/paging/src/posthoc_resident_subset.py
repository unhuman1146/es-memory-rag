"""Post-hoc (2026-11-24, exploratory): accuracy of full vs v3-4k on the questions where v3-4k kept all evidence, and on the rest."""
import json, re, sys
from pathlib import Path
ROOT = Path(r'D:\moyuan-eval')

def ev(r):
    return {e for s in (r.get('evidence') or []) for e in re.split(r'[;,.\s]+', s) if re.fullmatch(r'D\d+:\d+', e)}

def load(d):
    return {f.stem: json.loads(f.read_text(encoding='utf-8')) for f in Path(d).glob('*.json')}

def report(name, v3dir, fulldir):
    V, F = load(v3dir), load(fulldir)
    ids = [i for i in V if i in F]
    rows = [(i, ev(V[i])) for i in ids]; rows = [(i, e) for i, e in rows if e]
    res = lambda r, e: r['info'].get('mode') == 'all-fit' or e <= set(r['info'].get('kept_ids') or [])
    A = [i for i, e in rows if res(V[i], e)]; B = [i for i, e in rows if not res(V[i], e)]
    acc = lambda S, R: 100 * sum(R[i]['correct'] for i in S) / len(S)
    print(f"{name}: paired {len(ids)}, with evidence {len(rows)}")
    print(f"  resident n={len(A)}: v3-4k {acc(A, V):.1f}%  full {acc(A, F):.1f}%  diff {acc(A, V) - acc(A, F):+.1f}")
    print(f"  not resident n={len(B)}: v3-4k {acc(B, V):.1f}%  full {acc(B, F):.1f}%  diff {acc(B, V) - acc(B, F):+.1f}")

report('LoCoMo (deepseek-v4.1-flash)', ROOT / 'runs/v3-locomo-4k/v3', ROOT / 'runs/locomo/full')
report('REALTALK (hy4-flash-free)', ROOT / 'runs/realtalk/v3-4k', ROOT / 'runs/realtalk/full')
