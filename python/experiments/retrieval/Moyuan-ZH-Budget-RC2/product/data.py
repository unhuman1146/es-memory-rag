"""Build a locally held-out transfer panel from previously unused public worlds."""
import collections
import datetime as dt
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT.parent / 'Moyuan-ZH-Routing-20261125'
LOG, TMP = ROOT/'logs', ROOT/'scratch'
sys.path.insert(0, str(PRIOR/'product'))
from shared_eval import SEAL, KAG, PREV, read, sha, digest
from moyuan_route3 import bucket
import tempfile
for key in ('TEMP','TMP','TMPDIR','HF_HOME','TORCH_HOME','TRITON_CACHE_DIR','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','MPLCONFIGDIR','XDG_CACHE_HOME','NUMBA_CACHE_DIR'):
    os.environ[key] = str(TMP)
tempfile.tempdir = str(TMP)

def save(path, value):
    material = json.dumps(value, ensure_ascii=False, separators=(',',':'),allow_nan=False).encode()
    if path.suffix == '.gz':
        material = gzip.compress(material, mtime=0)
    with path.open('xb') as stream:
        stream.write(material)
        stream.flush()
        os.fsync(stream.fileno())

def readzip(path):
    return json.loads(gzip.decompress(path.read_bytes()))

def fingerprint(value):
    return digest(json.dumps(value, ensure_ascii=False,sort_keys=True,separators=(',',':')))

def normalized(text):
    return ''.join(c for c in text.casefold() if c.isalnum())

def utc(s):
    end = dt.datetime.fromisoformat(s.split('->')[-1].strip().replace('Z','+00:00'))
    local = dt.timezone(dt.timedelta(hours=8))
    return (end if end.tzinfo else end.replace(tzinfo=local)).timestamp()

def get_public(split,name):
    import urllib.error
    for attempt in range(3):
        try:
            with urllib.request.urlopen(split['source']+name,timeout=35) as f:
                raw=f.read(16_000_001)
            break
        except OSError:
            if attempt==2:raise
            time.sleep(2)
    assert hashlib.sha256(raw).hexdigest()==split['source_sha256'][name]
    return [json.loads(x) for x in raw.splitlines()] if name.endswith('jsonl') else json.loads(raw)

def prepare():
    prior=read(PRIOR/'logs/split.json')
    ignored=set().union(*map(set,prior['worlds'].values()))
    old_ids=set().union(*map(set,prior['samples'].values()))
    for f,key in [(KAG/'logs/freeze.json','sample_ids'),(PREV/'logs/protocol.json','sample')]:
        old_ids.update(x for rows in read(f)[key].values() for x in rows)
    sessions=get_public(prior,'sessions.jsonl')
    questions=get_public(prior,'questions.jsonl')
    old_text={normalized(q['prompt']) for q in questions if q['question_id'] in old_ids}
    sessions_by_id={s['session_id']:s for s in sessions}
    docs=collections.defaultdict(list)
    for s in sessions:
        for t in s['turns']:
            docs[s['world_id']].append({'id':t['turn_id'],'text':t['timestamp'][:10]+'\n'+t['speaker_id']+': '+t['text'],
                'metadata':{'owner':s['world_id'],'thread':s['thread_id'],'session':s['session_id'],'turn':utc(t['timestamp']),
                            'speaker':t['speaker_id'],'chronological':True}})
    for rows in docs.values():rows.sort(key=lambda d:(d['metadata']['turn'],d['id']))
    by=collections.defaultdict(list)
    used_text=set(old_text)
    for q in sorted(questions,key=lambda q:digest('rc2-question-'+q['question_id'])):
        g=q['world_id'];key=q['question_id'];t=normalized(q['prompt'])
        if key in old_ids or t in used_text or g in ignored or q['unanswerable'] or q['question_type'] not in ('information_extraction','knowledge_update','temporal_reasoning','multi_session_reasoning','current_state'):continue
        s=sessions_by_id.get(q['source_session_window']['end_session_id'])
        if s is None or s['world_id']!=g:continue
        cutoff=utc(s['ended_at']);thread=s['thread_id']
        valid={d['id'] for d in docs[g] if d['metadata']['thread']==thread and d['metadata']['turn']<=cutoff}
        evidence=set(q['evidence_turn_ids'])
        if len(valid)<10 or not evidence or not evidence<=valid:continue
        used_text.add(t)
        by[g].append(({'id':key,'query':q['prompt'],'group':g,'cutoff':cutoff,'thread':thread,'src':'world'},sorted(evidence),[q['expected_answer'],*q.get('acceptable_answers',[])]))
    groups=sorted(by,key=lambda g:digest('rc2-world-transfer-'+g))
    if len(groups)<4:raise RuntimeError(f'only {len(groups)} untouched worlds')
    ndev=min(15,max(1,len(groups)//4))
    partitions={'dev':groups[:ndev],'test':groups[ndev:ndev+60]}
    corpus={};items={'dev':[],'test':[]};labels={'dev':{},'test':{}};answers={}
    for phase,worlds in partitions.items():
        for g in worlds:
            corpus[g]=docs[g]
            for q,ev,ans in by[g][:8]:
                items[phase].append(q);labels[phase][q['id']]=ev
                if phase=='test':answers[q['id']]=ans
    # Historical people provide separate regression and timing controls. Exclude earlier samples,
    # their paired bilingual variants, and previous prompts. These are not called untouched people.
    for phase,lan in [('dev','zh'),('test','zh'),('test','en')]:
        rows=read(SEAL/f'{phase}_{lan}.queries.json')
        keys=read(SEAL/f'{phase}_{lan}.gold.json')
        old_pairs={q['pair_id'] for p in ('dev','test') for lang in ('zh','en') for q in read(SEAL/f'{p}_{lang}.queries.json') if q['id'] in old_ids}
        eligible=collections.defaultdict(list)
        for q in rows:
            if q['id'] in old_ids or q['pair_id'] in old_pairs or normalized(q['query']) in used_text or not keys.get(q['id']):continue
            kind='english' if lan=='en' else ('date' if bucket(q['query'])=='dated' else 'long')
            eligible[(q['group'],kind)].append(q)
        for (g,kind),qr in sorted(eligible.items()):
            cap={'date':2,'english':2,'long':12 if phase=='dev' else 6}[kind]
            for q in sorted(qr,key=lambda q:digest('rc2-life-'+q['id']))[:cap]:
                if normalized(q['query']) in used_text:continue
                used_text.add(normalized(q['query']))
                items[phase].append({**q,'src':kind});labels[phase][q['id']]=keys[q['id']]
    for phase in items:
        ids=[q['id'] for q in items[phase]]
        assert len(ids)==len(set(ids)) and not old_ids.intersection(ids)
    assert not set(partitions['dev'])&set(partitions['test']) and not set(groups)&ignored
    save(TMP/'inputs.json.gz',{'docs':corpus,'items':items})
    for phase in items:save(TMP/(phase+'-gold.json.gz'),labels[phase])
    save(TMP/'answers.json.gz',answers)
    summary={'worlds':partitions,'prior_world_overlap':len(set(groups)&ignored),'old_id_overlap':0,'source':prior['source'],'source_sha256':prior['source_sha256'],
        'world_origin':'Previously unused worlds from published Chinese release, local transfer split. LifeBench figures are regressions.', 'samples':{p:[q['id'] for q in rs] for p,rs in items.items()},
        'counts':{p:dict(collections.Counter(q['src'] for q in rs)) for p,rs in items.items()},'hashes':{p.name:sha(p) for p in TMP.glob('*.gz')}}
    save(LOG/'split.json',summary)
    print('worlds', {p:len(w) for p,w in partitions.items()},summary['counts'],flush=True)
if __name__=='__main__':prepare()
