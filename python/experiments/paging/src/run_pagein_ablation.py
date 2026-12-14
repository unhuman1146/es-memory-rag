"""Sequential paired replay with resumable reader and judge checkpoints."""
import hashlib
import json
import os

os.environ['LLM_MODEL'] = 'deepseek-v4.1-flash'
os.environ['LLM_PROVIDER'] = 'opencode'
os.environ['LLM_MIN_INTERVAL'] = '2'

import lme
from pagein_ablation import ROOT, replay


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False), encoding='utf8')
    temp.replace(path)


def main():
    source = ROOT / 'runs/v3-lme-4k'
    config = json.loads((source / 'config.json').read_text(encoding='utf8'))
    assert config['reader'] == lme.READER and config['judge'] == lme.JUDGE
    out = ROOT / 'runs/pagein-controls-v1'
    for question in json.loads(lme.DATA.read_text(encoding='utf8')):
        qid = question['question_id']
        record = json.loads((source / 'v3m' / (qid + '.json')).read_text(encoding='utf8'))
        on, off, paged, recent = replay(question, record, length_control=True)
        for arm, context in [('off', off), ('recent', recent)]:
            folder = out / arm
            folder.mkdir(exist_ok=True, parents=True)
            path = folder / (qid + '.json')
            prompt = lme.READ_PROMPT.format(history=context, date=question['question_date'], question=question['question'])
            digest = hashlib.sha256(prompt.encode()).hexdigest()
            session = f'pagein-controls-v1-{arm}-{qid}'
            if path.exists():
                data = json.loads(path.read_text(encoding='utf8'))
                assert data['prompt_sha256'] == digest
                if 'correct' in data:
                    continue
            else:
                answer, pin, pout = lme.chat(prompt, session=session)
                if not answer.strip():
                    raise ValueError(f'empty reader response {session}')
                data = dict(qid=qid, model=lme.READER, prompt_sha256=digest, hypothesis=answer,
                            reader_in=pin, reader_out=pout, paired_page_ids=paged)
                save(path, data)
            grading = lme.get_anscheck_prompt(question['question_type'], question['question'],
                question['answer'], data['hypothesis'], abstention='_abs' in qid)
            verdict, jin, jout = lme.chat(grading, max_tokens=10, session=session+'-judge')
            if verdict.strip().lower().strip('.') not in ('yes','no'):
                raise ValueError(f'unrecognized verdict {session}: {verdict!r}')
            data.update(correct='yes' in verdict.lower(), judge=verdict, judge_in=jin, judge_out=jout)
            save(path, data)


if __name__ == '__main__':
    main()
