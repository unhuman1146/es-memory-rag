"""Prospective reader-usage probe: first eight questions, rt-1, three frozen inputs."""
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.update(LLM_PROVIDER='opencode', LLM_MODEL='hy4-flash-free')
import lme

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('full','rageq4k','v3-4k')


def main():
    source = ROOT / 'runs/realtalk'
    assert json.loads((source / 'config.json').read_text(encoding='utf8'))['reader'] == lme.READER
    out = ROOT / 'runs/realtalk-cache-probe'
    out.mkdir(exist_ok=True)
    for i in range(8):
        for arm in ARMS[i % 3:] + ARMS[:i % 3]:
            path = out / f'{arm}-q{i}.json'
            if path.exists():
                continue
            record = json.loads((source / arm / f'rt-1-q{i}.json').read_text(encoding='utf8'))
            prompt = lme.READ_PROMPT.format(history=record['context'], date=record['date'], question=record['question'])
            start = time.perf_counter()
            response = lme.client.chat.completions.create(model=lme.READER, messages=[dict(role='user',content=prompt)],
                temperature=0, max_tokens=800, extra_body=lme.THINK_OFF, timeout=90,
                extra_headers={'x-opencode-session': 'rt-usage-probe-'+arm})
            data = dict(arm=arm,qid=record['qid'],utc=datetime.now(timezone.utc).isoformat(),
                model=response.model,completion_id=response.id,seconds=time.perf_counter()-start,
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                answer=response.choices[0].message.content, usage=response.usage.model_dump(exclude_none=True))
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(data,ensure_ascii=False), encoding='utf8')
            temp.replace(path)
            time.sleep(2)


if __name__ == '__main__':
    main()
