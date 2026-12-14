"""Audit response usage and frozen prompt identity for every cache-probe request."""
import hashlib
import json
import os

os.environ.update(LLM_PROVIDER='opencode', LLM_MODEL='hy4-flash-free')
import lme


def main():
    for arm in ('full', 'rageq4k', 'v3-4k'):
        totals = dict(requests=0, reader_in=0, reader_out=0, cached=0, cache_written=0, cost=0)
        for i in range(8):
            source = lme.ROOT / 'runs/realtalk' / arm / f'rt-1-q{i}.json'
            probe = lme.ROOT / 'runs/realtalk-cache-probe' / f'{arm}-q{i}.json'
            r, p = (json.loads(path.read_text(encoding='utf8')) for path in (source, probe))
            prompt = lme.READ_PROMPT.format(history=r['context'], date=r['date'], question=r['question'])
            assert hashlib.sha256(prompt.encode()).hexdigest() == p['prompt_sha256']
            assert p['answer'] and p['qid'] == r['qid'] and p['arm'] == arm
            u = p['usage']
            tokens = u['opencode']['tokens']
            assert tokens['cache_read'] == u['prompt_tokens_details']['cached_tokens']
            totals['requests'] += 1
            totals['reader_in'] += u['prompt_tokens']
            totals['reader_out'] += u['completion_tokens']
            totals['cached'] += tokens['cache_read']
            totals['cache_written'] += tokens['cache_write_5m'] + tokens['cache_write_1h']
            totals['cost'] += u['cost']
        print(arm, totals)


if __name__ == '__main__':
    main()
