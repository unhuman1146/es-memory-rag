"""Export LongMemEval results for the demo film -> <out>/bench.js (const BENCH = {...}).

Per-question correctness (500 questions, grouped by type) for: truncation window, moyuan pager,
plain RAG, moyuan+bge-m3; truncation+RAG on the 146 questions it finished. Plus the 500-conversation
pager stress curves (median / 5th / 95th percentile by position in the conversation).
    python src/export_film_data.py <viz dir>
"""
import json, sys, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
qs = json.load(open(ROOT / 'data' / 'longmemeval_s_cleaned.json', encoding='utf-8'))
L = lambda d: {f.stem: json.loads(f.read_text(encoding='utf-8')) for f in (ROOT / 'runs' / d).glob('*.json')}
W, P, WR = L('paging-500/window'), L('paging-500/pager'), L('paging-500/window-rag')
RAG = {**L('rest422-v248dev/rag'), **L('ku78-v248dev/rag')}
MB = {**L('rest422-v248dev/moyuan-bge'), **L('ku78-v248dev/moyuan-bge')}
MLX = {**L('rest422-v248dev/moyuan'), **L('ku78-v248dev/moyuan')}
TYPES = ['single-session-user', 'single-session-preference', 'single-session-assistant', 'multi-session', 'temporal-reasoning', 'knowledge-update']
NAMES = ['单会话·用户', '偏好', '单会话·助手', '多会话汇总', '时间推理', '知识更新']
order = sorted(qs, key=lambda q: (TYPES.index(q['question_type']), q['question_id']))
ids = [q['question_id'] for q in order]
assert all(i in W and i in P and i in RAG and i in MB and i in MLX for i in ids)
bits = lambda R: ''.join('1' if R[i]['correct'] else '0' for i in ids)
wr = ''.join(('1' if WR[i]['correct'] else '0') if i in WR else '.' for i in ids)
tok = lambda R, sel: round(sum(R[i]['tokens']['reader_in'] for i in sel) / len(sel))

curves = json.load(open(ROOT / 'runs' / 'pager_stream.json', encoding='utf-8'))
grid = [k / 20 for k in range(21)]
def at(curve, n, f, j):
    pts = [(t / n, c[j]) for t, *c in [(x[0], x[1], x[2]) for x in curve]]
    for (a, va), (b, vb) in zip(pts, pts[1:]):
        if a <= f <= b: return va + (vb - va) * ((f - a) / (b - a) if b > a else 0)
    return pts[0][1] if f < pts[0][0] else pts[-1][1]
pq = lambda v, q: sorted(v)[min(len(v) - 1, int(q * len(v)))]
stream = {'f': grid, 'pager_med': [], 'pager_p05': [], 'pager_p95': [], 'append_med': [], 'append_p05': [], 'append_p95': []}
for f in grid:
    pv = [at(c['curve'], c['turns'], f, 0) for c in curves]; av = [at(c['curve'], c['turns'], f, 1) for c in curves]
    stream['pager_med'].append(round(st.median(pv))); stream['pager_p05'].append(round(pq(pv, .05))); stream['pager_p95'].append(round(pq(pv, .95)))
    stream['append_med'].append(round(st.median(av))); stream['append_p05'].append(round(pq(av, .05))); stream['append_p95'].append(round(pq(av, .95)))
peaks = [c['peak_pager_tokens'] for c in curves]; finals = [c['final_append_tokens'] for c in curves]
stream.update(n=len(curves), over32k=sum(c['frames_over_32k'] for c in curves), refused=sum(c['paging_errors'] for c in curves),
              peak_med=sorted(peaks)[len(peaks) // 2], peak_max=max(peaks), final_min=min(finals), final_med=sorted(finals)[len(finals) // 2], final_max=max(finals))

counts = [sum(q['question_type'] == t for q in order) for t in TYPES]
wsel = [i for i in ids if i in WR]
out = dict(types=NAMES, counts=counts, window=bits(W), pager=bits(P), rag=bits(RAG), mbge=bits(MB), mlex=bits(MLX), wrag=wr,
           tok=dict(window=tok(W, ids), pager=tok(P, ids), rag=tok(RAG, ids), mbge=tok(MB, ids),
                    w146=tok(W, wsel), wr146=tok(WR, wsel), p146=tok(P, wsel)),
           pager_info=dict(paged_in=round(sum(P[i]['info']['paged_in'] for i in ids) / 500, 1), resident=round(sum(P[i]['info']['resident_turns'] for i in ids) / 500, 1),
                           evicted=round(sum(P[i]['info']['evicted'] for i in ids) / 500)),
           stream=stream)
for k in ('window', 'pager', 'rag', 'mbge', 'mlex'): out[k + '_n'] = out[k].count('1')
out['wrag_n'] = wr.count('1'); out['wrag_m'] = len(wsel)
out['w146_n'] = sum(W[i]['correct'] for i in wsel); out['p146_n'] = sum(P[i]['correct'] for i in wsel)
dst = Path(sys.argv[1]) / 'bench.js'
dst.write_text('// LongMemEval-S results exported by D:/moyuan-eval/src/export_film_data.py — do not edit by hand.\nconst BENCH = '
               + json.dumps(out, ensure_ascii=False) + ';\n', encoding='utf-8')
print({k: out[k] for k in out if k.endswith('_n') or k == 'wrag_m'}, out['tok'], out['pager_info'])
print({k: stream[k] for k in ('n', 'over32k', 'refused', 'peak_med', 'peak_max', 'final_min', 'final_med', 'final_max')})
print('pager_med', stream['pager_med']); print('append_med', stream['append_med'])

# ---- one real example for the "long conversation" scene: a knowledge-update question whose answer sits
# early in the history, which truncation answered wrongly and the pager answered correctly.
from moyuan.adapters.chat_path import estimate_tokens
from paging_cmp import turns_of, LIMIT
best = None
for q in order:
    if q['question_type'] != 'knowledge-update' or W[q['question_id']]['correct'] or not P[q['question_id']]['correct']: continue
    rows = turns_of(q); ev = [k for k, r in enumerate(rows) if any(t.get('has_answer') and t['content'].strip() == r['text'].strip() for s in q['haystack_sessions'] for t in s)]
    if not ev: continue
    frac = ev[0] / len(rows)
    if best is None or abs(frac - .3) < abs(best[0] - .3): best = (frac, q, rows, ev)
frac, q, rows, ev = best
toks = [estimate_tokens(r['text']) for r in rows]
sess, last, k = [], None, -1
for r in rows:
    if r['date'] != last: k += 1; last = r['date']
    sess.append(k)
# what truncation kept: newest turns within the input limit (same rule as paging_cmp.ctx_window, approximately by turn tokens)
acc, keep_from = 0, len(rows)
for i in range(len(rows) - 1, -1, -1):
    acc += toks[i] + 6
    if acc > LIMIT - 300: break
    keep_from = i
example = dict(qid=q['question_id'], question=q['question'], answer=str(q['answer']), toks=toks, sess=sess, ev=ev, keep_from=keep_from,
               total=sum(toks), sessions=k + 1, turns=len(rows), window_hyp=W[q['question_id']]['hypothesis'][:160], pager_hyp=P[q['question_id']]['hypothesis'][:160])
s = dst.read_text(encoding='utf-8')
dst.write_text(s + 'const BENCH_EXAMPLE = ' + json.dumps(example, ensure_ascii=False) + ';\n', encoding='utf-8')
print('example', example['qid'], example['question'], '| answer', example['answer'], '| turns', example['turns'], 'sessions', example['sessions'],
      'total', example['total'], 'evidence at', ev, 'keep_from', keep_from)
print(' window:', example['window_hyp'][:120]); print(' pager :', example['pager_hyp'][:120])

# ---- OpenCode replicate: all three groups on 500 questions (same contexts, second endpoint)
OW, OR, OP = L('paging-oc/window'), L('paging-oc/window-rag'), L('paging-oc/pager')
assert all(i in OW and i in OR and i in OP for i in ids)
ssa = [i for i in ids if next(q for q in order if q['question_id'] == i)['question_type'] == 'single-session-assistant']
oc = dict(n=500, window=sum(OW[i]['correct'] for i in ids), wrag=sum(OR[i]['correct'] for i in ids), pager=sum(OP[i]['correct'] for i in ids),
          tok=dict(window=tok(OW, ids), wrag=tok(OR, ids), pager=tok(OP, ids)),
          ssa_n=len(ssa), ssa_wrag=sum(OR[i]['correct'] for i in ssa), ssa_pager=sum(OP[i]['correct'] for i in ssa),
          diff=-2.4, lo=-5.7, hi=0.9, p=0.19)   # pager - window-rag, paired, from analyze_paging.py on runs/paging-oc
s2 = dst.read_text(encoding='utf-8')
dst.write_text(s2 + 'const BENCH_OC = ' + json.dumps(oc, ensure_ascii=False) + ';\n', encoding='utf-8')
print('oc', oc)

# ---- pager v2 on the held-out test split (protocols/2026-11-21-pager-v2-reply-pairing.md)
test = json.load(open(ROOT / 'protocols' / 'split-pager-v2.json'))['test']
V2 = L('pager-v2-test/pager2')
assert all(i in V2 and i in OP and i in OR for i in test)
tssa = [i for i in test if V2[i]['type'] == 'single-session-assistant']
v2 = dict(n=len(test), v2=sum(V2[i]['correct'] for i in test), v1=sum(OP[i]['correct'] for i in test), wrag=sum(OR[i]['correct'] for i in test),
          tok=dict(v2=tok(V2, test), v1=tok(OP, test), wrag=tok(OR, test)),
          ssa_n=len(tssa), ssa_v2=sum(V2[i]['correct'] for i in tssa), ssa_v1=sum(OP[i]['correct'] for i in tssa), ssa_wrag=sum(OR[i]['correct'] for i in tssa),
          diff=3.0, lo=-1.0, hi=7.1, p=0.18)   # v2 - truncation+RAG, paired, logged in protocols/LOG.md
s3 = dst.read_text(encoding='utf-8')
dst.write_text(s3 + 'const BENCH_V2 = ' + json.dumps(v2, ensure_ascii=False) + ';\n', encoding='utf-8')
print('v2', v2)
