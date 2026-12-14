"""Verify paired prompt identity offline; export IDs and digests without source text."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

from pagein_ablation import ROOT, replay


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--complete', action='store_true')
    args = parser.parse_args()
    # Reuse the actual prompt without instantiating the remote client.
    import ast
    assignment = next(n for n in ast.parse((ROOT/'src/lme.py').read_text(encoding='utf8')).body
                      if isinstance(n, ast.Assign) and any(getattr(t,'id',None)=='READ_PROMPT' for t in n.targets))
    template = ast.literal_eval(assignment.value)
    questions = json.loads((ROOT/'data/longmemeval_s_cleaned.json').read_text(encoding='utf8'))
    assert len({q['question_id'] for q in questions}) == len(questions) == 500
    out = ROOT/'reports/pagein-input-manifest.csv'
    fields = ['qid','type','on_sha256','off_sha256','recent_sha256','resident_ids',
              'pagein_ids','added_gold_ids','gold_ids']
    count = {'off':0,'recent':0}
    with out.with_suffix('.tmp').open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for q in questions:
            qid = q['question_id']
            record = json.loads((ROOT/'runs/v3-lme-4k/v3m'/f'{qid}.json').read_text(encoding='utf8'))
            on,off,ids,recent = replay(q,record,length_control=True)
            gold = {f'{s}-{j}' for s,h in zip(q['haystack_session_ids'],q['haystack_sessions'])
                    for j,t in enumerate(h) if t.get('has_answer')}
            row = dict(qid=qid,type=q['question_type'],resident_ids='|'.join(record['info']['kept_ids']),
                       pagein_ids='|'.join(ids),gold_ids='|'.join(sorted(gold)),
                       added_gold_ids='|'.join(sorted(gold.intersection(ids))))
            for arm,text in [('on',on),('off',off),('recent',recent)]:
                key = digest(template.format(history=text,date=q['question_date'],question=q['question']))
                row[arm+'_sha256'] = key
                if arm == 'on':
                    continue
                result = ROOT/'runs/pagein-controls-v1'/arm/f'{qid}.json'
                if result.exists():
                    data = json.loads(result.read_text(encoding='utf8'))
                    assert data['qid']==qid and data['prompt_sha256']==key and data['paired_page_ids']==ids
                    if 'correct' in data:
                        assert data['correct'] == (data['judge'].strip().lower().strip('.')=='yes')
                        count[arm] += 1
            writer.writerow(row)
    if args.complete and count != {'off':500,'recent':500}:
        raise ValueError(f'Incomplete results: {count}')
    out.with_suffix('.tmp').replace(out)
    print('500 paired inputs verified. Controls with verified grades:',count)


if __name__ == '__main__':
    main()
