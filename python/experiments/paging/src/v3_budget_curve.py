"""Offline budget curve of pager v3 (development only; no reader or judge calls).

    python src/v3_budget_curve.py > runs/v3-budget-curve.txt

Runs the exact v3 paging code (pager_v3.page, no memory block) at a fixed grid of soft budgets chosen before looking:
4K, 8K, 16K, 32K, 64K, 128K. Reports evidence residency (all labelled evidence turns resident), turn recall, mean
context tokens and the share of questions where the whole history fits (no eviction). The 4K point is checked against
the kept_ids recorded by the live runs (runs/v3-locomo-4k/v3, runs/v3-lme-4k/v3).
Evidence labels: LoCoMo dia_ids; LongMemEval has_answer turns (abstention questions excluded).
"""
import json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pager_v3

ROOT = Path(__file__).resolve().parents[1]
GRID = (4000, 8000, 16000, 32000, 64000, 128000)

def items_locomo():
    import locomo
    data = json.load(open(locomo.DATA, encoding='utf-8'))
    for x in data:
        v = locomo.V3(x)                                   # same rows and page embeddings as the live run
        qs = [q for q in x['qa'] if q['category'] in (1, 2, 3, 4) and 'answer' in q]
        Q = locomo.embedder().encode([q['question'] for q in qs], normalize_embeddings=True)
        for n, q in enumerate(qs):
            ev = {e for s in (q.get('evidence') or []) for e in re.split(r'[;,\s]+', s) if re.fullmatch(r'D\d+:\d+', e)}
            yield dict(qid=f"{x['sample_id']}-q{n}", cat={1: 'multi-hop', 2: 'temporal', 3: 'open-domain', 4: 'single-hop'}[q['category']],
                       rows=v.pr, E=v.E, qv=Q[n], ev=ev)

def items_lme():
    from lme import parse_date
    z = np.load(ROOT / 'runs' / 'lme-turn-emb.npz'); E = z['E']; index = {k: i for i, k in enumerate(z['keys'])}
    for qi, q in enumerate(json.load(open(ROOT / 'data' / 'longmemeval_s_cleaned.json', encoding='utf-8'))):
        rows, keys, ev = [], [], set()
        for date, sid, sess in sorted(zip(q['haystack_dates'], q['haystack_session_ids'], q['haystack_sessions']), key=lambda x: parse_date(x[0])):
            for j, t in enumerate(sess):
                if t['content'].strip():                       # same filter as paging_cmp.ctx_v3
                    rows.append(dict(id=f'{sid}-{j}', date=date, who=t['role'], text=t['content'])); keys.append(index[f'{sid}#{j}'])
                    if t.get('has_answer'): ev.add(f'{sid}-{j}')
        if '_abs' in q['question_id'] or not ev: continue
        yield dict(qid=q['question_id'], cat=q['question_type'], rows=rows, E=E[keys].astype(np.float32), qv=z['Q'][qi].astype(np.float32), ev=ev)

def curve(name, items, live_dir, hard):
    res = {b: [] for b in GRID}; agree = [0, 0]
    for it in items:
        if not it['ev']: continue
        ids = {r['id'] for r in it['rows']}
        for b in GRID:
            _, info = pager_v3.page(it['rows'], it['E'], it['qv'], b)
            kept = ids if info['mode'] == 'all-fit' else set(info['kept_ids'])
            res[b].append(dict(cat=it['cat'], ok=it['ev'] <= kept, tr=len(it['ev'] & kept) / len(it['ev']), tok=info['tokens'], fit=info['mode'] == 'all-fit'))
            if b == 4000:
                f = ROOT / 'runs' / live_dir / f"{it['qid']}.json"
                if f.exists():
                    li = json.loads(f.read_text(encoding='utf-8'))['info']
                    lk = ids if li['mode'] == 'all-fit' else set(li['kept_ids'])
                    agree[0] += lk == kept; agree[1] += 1
    n = len(res[GRID[0]]); cats = sorted({r['cat'] for r in res[GRID[0]]})
    print(f'== {name}: {n} questions with evidence labels; 4K kept set identical to live run for {agree[0]}/{agree[1]}')
    print(f"  {'budget':>8s}{'all evid.':>11s}{'turn rec.':>11s}{hard + ' all evid.':>24s}{'mean tokens':>13s}{'all-fit':>9s}")
    for b in GRID:
        r = res[b]; h = [x for x in r if x['cat'] == hard]
        print(f"  {b//1000:>7d}K{100*np.mean([x['ok'] for x in r]):10.1f}%{100*np.mean([x['tr'] for x in r]):10.1f}%"
              f"{100*np.mean([x['ok'] for x in h]):23.1f}%{np.mean([x['tok'] for x in r]):13,.0f}{100*np.mean([x['fit'] for x in r]):8.1f}%")
    print('  all evidence resident by category:')
    print(f"  {'':22s}" + ''.join(f'{b//1000:>7d}K' for b in GRID))
    for c in cats:
        print(f"  {c[:22]:22s}" + ''.join(f"{100*np.mean([x['ok'] for x in res[b] if x['cat'] == c]):7.1f}%" for b in GRID))
    print()

if __name__ == '__main__':
    print('PAGER v3 OFFLINE BUDGET CURVE - development data only; residency, not accuracy. Grid fixed in advance.\n')
    curve('LoCoMo', items_locomo(), 'v3-locomo-4k/v3', 'multi-hop')
    curve('LongMemEval-S', items_lme(), 'v3-lme-4k/v3', 'multi-session')
