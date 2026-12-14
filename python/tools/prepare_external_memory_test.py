"""Seal a separate, untouched LongMemEval-S turn-retrieval challenge."""
import argparse,hashlib,json,re
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def date(value):
    cleaned=re.sub(r'\s*\([^)]*\)','',value).strip()
    for pattern in ('%Y/%m/%d %H:%M','%Y-%m-%d %H:%M','%Y/%m/%d','%Y-%m-%d'):
        try:return datetime.strptime(cleaned,pattern)
        except ValueError:pass
    raise ValueError('unrecognized benchmark timestamp')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    source=a.root/'data/longmemeval';dest=a.root/'runs/v241/sealed_external'
    if (dest/'seal.json').exists():raise ValueError('already sealed')
    manifest=read(source/'manifest.json');name='longmemeval_s_cleaned.json'
    if sha(source/name)!=manifest['files'][name]['sha256']:raise ValueError('pinned dataset changed')
    raw=read(source/name);eligible=[];excluded=Counter()
    for item in raw:
        if str(item['question_id']).endswith('_abs'):excluded['abstention_not_retrieval_task']+=1;continue
        if not any(turn.get('has_answer',False) and str(turn.get('content','')).strip() for session in item['haystack_sessions'] for turn in session):
            excluded['no_turn_evidence_annotation']+=1;continue
        query_time=date(item['question_date'])
        if any(date(when)>query_time and any(turn.get('has_answer',False) for turn in session)
               for when,session in zip(item['haystack_dates'],item['haystack_sessions'])):
            excluded['answer_evidence_after_question_timestamp']+=1;continue
        eligible.append(item)
    selected=sorted(eligible,key=lambda x:hashlib.sha256(('241-external|'+str(x['question_id'])).encode()).hexdigest())[:48]
    corpora={};queries=[];gold={}
    for item in selected:
        identity=str(item['question_id']);group='LongMemEval-'+identity;docs=[];relevant=[]
        query_time=date(item['question_date'])
        sessions=list(enumerate(zip(item['haystack_session_ids'],item['haystack_dates'],item['haystack_sessions'])))
        excluded['duplicate_session_identifiers_preserved_by_position']+=len(sessions)-len(set(item['haystack_session_ids']))
        for position,(sid,when,session) in sorted(sessions,key=lambda entry:(date(entry[1][1]),entry[0])):
            if date(when)>query_time:
                excluded['future_background_sessions_removed']+=1;continue
            for n,turn in enumerate(session):
                if not str(turn.get('content','')).strip():continue
                did=group+':session'+str(position)+':turn'+str(n)
                docs.append({'id':did,'text':turn['role']+' ['+when+']: '+turn['content'],
                    'metadata':{'turn':len(docs),'speaker':turn['role'],'chronological':True,'session_id':str(sid)}})
                if turn.get('has_answer',False):relevant.append(did)
        assert relevant and len({d['id'] for d in docs})==len(docs)
        corpora[group]=docs;gold[group]=relevant
        queries.append({'id':group,'group':group,'cluster':group,'language':'en','query':item['question']+'\nCurrent date: '+item['question_date'],
            'cutoff':len(docs),'kind':item['question_type'],'dataset':'LongMemEval-S'})
    write(dest/'corpora.json',corpora);write(dest/'external_en.queries.json',queries);write(dest/'external_en.gold.json',gold)
    protocol={'created_utc':datetime.now(timezone.utc).isoformat(),'source':manifest,'count':len(queries),
        'sampling':'first 48 eligible IDs by SHA256(241-external|question_id), selected before any model run',
        'purpose':'secondary out-of-source English challenge; no tuning or training on these histories/questions',
        'annotation':'official has_answer turn labels stripped from all model-facing documents; generated answers not evaluated',
        'normalization':'sort sessions by timestamp; preserve repeated session identifiers using original session/turn positions; supply question date as query context',
        'source_nature':'constructed benchmark histories, not claimed to be wholly natural human chat',
        'exclusions':dict(excluded),'documents':sum(len(d) for d in corpora.values()),
        'files':{f.name:sha(f) for f in dest.glob('*.json')}}
    write(dest/'seal.json',protocol)
    print(json.dumps({k:protocol[k] for k in ('count','documents','exclusions')}),flush=True)

if __name__=='__main__':main()
