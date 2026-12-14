"""Replay LongMemEval haystacks turn by turn through moyuan's ContextPager (no LLM calls).

For every turn t the pager builds a frame from all earlier raw turns; we record the frame's estimated
input tokens next to the size an append-everything prompt would have. Tokens use moyuan's own estimator.
    python src/pager_stream.py N   (N = number of questions, default 3)
"""
import json, sys
from pathlib import Path
from moyuan.adapters.context_pager import ContextPager, HistoryTurn, PagingError
from moyuan.adapters.chat_path import estimate_tokens

ROOT = Path(__file__).resolve().parents[1]
qs = json.load(open(ROOT / 'data' / 'longmemeval_s_cleaned.json', encoding='utf-8'))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
pager = ContextPager(acl=lambda row, req: True)
SYSTEM = 'You are a helpful assistant.'
out = []
for q in qs[:N]:
    turns = [HistoryTurn(f'{sid}-{j}', t['role'], t['content'], 'user' if t['role'] == 'user' else 'assistant', 'lme', True)
             for sid, sess in zip(q['haystack_session_ids'], q['haystack_sessions']) for j, t in enumerate(sess)]
    append, peak_pager, peak_append, errors, over = 0, 0, 0, [], 0
    curve = []
    for t, cur in enumerate(turns):
        append += estimate_tokens(cur.content)
        if cur.role != 'user':
            continue
        try:
            f = pager.prepare(system=SYSTEM, ledger='', current=cur.content, history=turns[:t],
                              requester='user', scope='lme', current_id=cur.message_id)
            tok = f.estimated_input_tokens
            over += tok + f.reserved_output_tokens > 32768
            peak_pager = max(peak_pager, tok)
            curve.append((t, tok, append))
        except PagingError as e:
            errors.append((t, str(e)[:80]))
        peak_append = max(peak_append, append)
    out.append(dict(qid=q['question_id'], turns=len(turns), user_turns=len(curve) + len(errors),
                    final_append_tokens=append, peak_pager_tokens=peak_pager, frames_over_32k=over,
                    paging_errors=len(errors), first_errors=errors[:3], curve=curve[::25]))
    print(f"{q['question_id']}: {len(turns)} turns | append-all ends at {append:,} tok | pager peak {peak_pager:,} tok | "
          f"frames over 32K: {over} | refused: {len(errors)}", flush=True)
    for e in errors[:3]: print('   refused at turn', e)
(ROOT / 'runs' / 'pager_stream.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
