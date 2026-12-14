"""Freeze local evaluation inputs; no expected answer or evidence text enters an index."""
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
LOG=ROOT/'logs'; TMP=ROOT/'scratch'
RC2=ROOT.parent/'Moyuan-ZH-Budget-RC2'
sys.path.insert(0,str(RC2/'product'))
from data import PRIOR,PREV,KAG,SEAL,read,sha,digest,normalized,save,readzip
from moyuan_route3 import bucket
from shared_eval import HOME,BASE,POLICY
for name in ('TEMP','TMP','TMPDIR','HF_HOME','TORCH_HOME','TRITON_CACHE_DIR','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','MPLCONFIGDIR','XDG_CACHE_HOME','NUMBA_CACHE_DIR'):
    os.environ[name]=str(TMP)
tempfile.tempdir=str(TMP)
REV='e209267490c686980b29c1bd9571a01edcde1877'
URL=f'https://huggingface.co/datasets/justis-xu/memory-eval-zh/resolve/{REV}/locomo/locomo10_zh.json'
SOURCE_HASH='3e3d9aa70c59c35b0254553314e15a0df4a340a2aea7d3781b95c7d1944c7f5d'

def build():
    attempts=[(RC2/'logs/split.json','samples'),(PRIOR/'logs/split.json','samples'),
              (PREV/'logs/protocol.json','sample'),(KAG/'logs/freeze.json','sample_ids')]
    excluded={i for path,key in attempts for ids in read(path)[key].values() for i in ids}
    used=set();pairs=set()
    for p in ('dev','test'):
        for lang in ('en','zh'):
            for q in read(SEAL/f'{p}_{lang}.queries.json'):
                if q['id'] in excluded:
                    used.add(normalized(q['query']));pairs.add(q['pair_id'])
    corpus=read(SEAL/'corpora.json')
    public={};items={'dev':[],'test':[]};gold={'dev':{},'test':{}};answers={}
    for phase in items:
        groups=collections.defaultdict(list);keys=read(SEAL/f'{phase}_zh.gold.json')
        for q in read(SEAL/f'{phase}_zh.queries.json'):
            if q['id'] in excluded or q['pair_id'] in pairs or normalized(q['query']) in used:continue
            docs=corpus[q['group']]
            if sum(d['metadata']['turn']<q['cutoff'] for d in docs)<1000:continue
            kind='dated' if bucket(q['query'])=='dated' else 'undated'
            groups[q['group'],kind].append(q)
        for (g,kind),qs in sorted(groups.items()):
            cap=(18 if phase=='dev' else 12) if kind=='undated' else (0 if phase=='dev' else 2)
            take=0
            for q in sorted(qs,key=lambda v:digest('rc3-life-v1:'+v['id'])):
                if take>=cap:break
                prompt=normalized(q['query'])
                if prompt in used or not keys.get(q['id']):continue
                used.add(prompt);take+=1
                items[phase].append({**q,'source':'life','kind':kind})
                gold[phase][q['id']]=keys[q['id']]
    for attempt in range(3):
        try:
            with urllib.request.urlopen(URL,timeout=40) as stream:raw=stream.read(3_000_001)
            break
        except OSError:
            if attempt==2:raise
    assert hashlib.sha256(raw).hexdigest()==SOURCE_HASH
    external=json.loads(raw)
    for record in external:
        owner='locomo-zh-'+record['sample_id'];c=record['conversation'];parents={};docs=[]
        # Group contiguous dialogue turns from the same source session into an original-order record.
        session_keys=sorted((k for k in c if re.fullmatch(r'session_\d+',k)),key=lambda x:int(x.split('_')[1]))
        for s in session_keys:
            turns=c[s];date=c.get(s+'_date_time','')
            for start in range(0,len(turns),6):
                window=turns[start:start+6];key=owner+'|'+s+'|'+str(start);body=[]
                for t in window:
                    if not t.get('text','').strip():continue
                    assert t['dia_id'] not in parents
                    body.append(t['speaker']+'：'+t['text']);parents[t['dia_id']]=key
                if not body:continue
                docs.append({'id':key,'text':date+'\n'+'\n'.join(body),'metadata':{'owner':owner,'session':s,'thread':owner,
                    'speaker':'/'.join(dict.fromkeys(t['speaker'] for t in window)),'turn':len(docs),'chronological':True}})
        public[owner]=docs;groups=collections.defaultdict(list)
        for q in record['qa']:
            if q.get('category') not in (1,2,3,4) or not q.get('answer') or not q.get('evidence') or not set(q['evidence'])<=parents.keys():continue
            kind='dated' if bucket(q['question'])=='dated' else 'undated'
            key=owner+'|'+digest(normalized(q['question']))[:20]
            groups[kind].append((key,q))
        for kind,rows in sorted(groups.items()):
            take=0
            for k,q in sorted(rows,key=lambda e:digest('rc3-locomo-1:'+e[0])):
                if take>=(12 if kind=='undated' else 2):break
                prompt=normalized(q['question'])
                if prompt in used:continue
                assert k not in excluded;used.add(prompt);take+=1
                items['test'].append({'id':k,'group':owner,'query':q['question'],'source':'locomo','kind':kind,'cutoff':len(docs)})
                gold['test'][k]=sorted({parents[d] for d in q['evidence']});answers[k]=q['answer']
    for phase,qs in items.items():
        ids=[q['id'] for q in qs];assert len(ids)==len(set(ids)) and not set(ids)&excluded
    save(TMP/'inputs.gz',{'items':items,'external':public})
    for phase in items:save(TMP/(phase+'-gold.gz'),gold[phase])
    save(TMP/'answer-key.gz',answers)
    save(LOG/'split.json',{'utc':time.time(),'source':URL,'source_sha256':SOURCE_HASH,'life_seal':sha(SEAL/'seal.json'),
        'views':'LifeBench original documents, strictly before question time. LoCoMo end-of-dialogue questions, up to six consecutive raw text turns per record in the same session; evidence mapped to its parent record.',
        'earlier_sample_files':{p.as_posix():sha(p) for p,k in attempts},'excluded_known_ids':len(excluded),'excluded_known_pairs':len(pairs),
        'samples':{p:[q['id'] for q in rows] for p,rows in items.items()},'counts':{p:dict(collections.Counter(q['source']+'_'+q['kind'] for q in rows)) for p,rows in items.items()},
        'worlds':sorted(public),'inputs':{p.name:sha(p) for p in TMP.glob('*.gz')}})
    print(read(LOG/'split.json')['counts'],flush=True)
if __name__=='__main__':build()
