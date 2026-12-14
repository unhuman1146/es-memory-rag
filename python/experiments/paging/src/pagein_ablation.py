"""Replay frozen v3m prompts with the same memory and recent resident rows."""
import json
from pathlib import Path

import pager_v3


ROOT = Path(__file__).resolve().parents[1]


def replay(question, record, *, length_control=False):
    rows = []
    sessions = zip(question['haystack_dates'], question['haystack_session_ids'],
                   question['haystack_sessions'])
    for date, sid, session in sorted(sessions, key=lambda s: s[0]):
        for j, turn in enumerate(session):
            if turn['content'].strip():
                rows.append(dict(id=f'{sid}-{j}', who=turn['role'], date=date, text=turn['content']))
    info = record['info']
    if info['mode'] == 'all-fit':
        assert pager_v3.assemble(rows, range(len(rows)), '') == record['context']
        result = record['context'], record['context'], []
        return (*result, record['context']) if length_control else result
    ids = set(info['kept_ids'])
    keep = [i for i, row in enumerate(rows) if row['id'] in ids]
    assert [rows[i]['id'] for i in keep] == info['kept_ids']
    recent = list(range(len(rows) - info['recent'], len(rows)))
    assert set(recent).issubset(keep)
    rendered = pager_v3.render([rows[i] for i in keep])
    prefix = record['context'].removesuffix('\n\n' + rendered)
    memory = prefix.removeprefix(pager_v3.HEADER).removeprefix('\n\n')
    with_page = pager_v3.assemble(rows, keep, memory)
    assert with_page == record['context']
    without_page = pager_v3.assemble(rows, recent, memory)
    paged_ids = [rows[i]['id'] for i in keep if i not in recent]
    assert len(paged_ids) == info['paged']
    result = with_page, without_page, paged_ids
    if not length_control:
        return result
    # Use a contiguous suffix. Only the oldest boundary turn may be partial.
    target = pager_v3.estimate_tokens(with_page)
    start = len(rows) - len(recent)
    control = without_page
    while start:
        start -= 1
        trial = pager_v3.assemble(rows, range(start, len(rows)), memory)
        if pager_v3.estimate_tokens(trial) <= target:
            control = trial
            continue
        source = rows[start]['text']
        lower, upper = 1, len(source)
        while lower <= upper:
            size = (lower + upper) // 2
            boundary = dict(rows[start], text='[…] ' + source[-size:])
            suffix = [boundary] + rows[start + 1:]
            trial = pager_v3.assemble(suffix, range(len(suffix)), memory)
            if pager_v3.estimate_tokens(trial) <= target:
                control = trial
                lower = size + 1
            else:
                upper = size - 1
        break
    return (*result, control)


if __name__ == '__main__':
    questions = json.loads((ROOT / 'data/longmemeval_s_cleaned.json').read_text(encoding='utf-8'))
    changed = total_extra = total_pages = 0
    for q in questions:
        path = ROOT / 'runs/v3-lme-4k/v3m' / (q['question_id'] + '.json')
        record = json.loads(path.read_text(encoding='utf-8'))
        on, off, paged = replay(q, record)
        changed += on != off
        total_extra += pager_v3.estimate_tokens(on) - pager_v3.estimate_tokens(off)
        total_pages += len(paged)
    print(f'{len(questions)} replayed; {changed} changed; {total_pages} pages; '
          f'{total_extra / len(questions):.1f} mean extra estimated context tokens')
