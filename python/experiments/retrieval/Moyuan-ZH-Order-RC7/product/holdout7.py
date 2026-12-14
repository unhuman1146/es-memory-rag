"""Seal new Chinese questions by source and keep the corpora in memory until prediction."""
from collections import Counter,defaultdict
from datetime import datetime
import gc,re,urllib.request
from env7 import *
from moyuan_route3 import bucket
TIML='447b195344a2feaf995176446379e60632831f94'
def sorted_rows(rows,key):return sorted(rows,key=lambda q:digest('rc7-order-zh:'+str(key(q))))
def main():
    corpus,queries,detail=src.locomo();test=[];gold={};seen=set();answers={}
    manifest={'utc_start':time.time(),'sources':{'locomo':src.SOURCE_HASH,'longmem':src.LME_HASH,'timl':TIML}}
    def add(q,g):
        norm=normalized(q['query'])
        if norm in seen or q['id'] in gold:return False
        seen.add(norm);test.append(q);gold[q['id']]=sorted(set(g));return True
    prior=read(RC4/'logs/local-split.json');used=set(prior['test'])|set(read(RC5/'logs/split.json')['ids'])|set(read(RC6/'logs/split.json')['ids'])
    for root in (RC3,RC4,RC5,RC6):used.update(r['id'] for r in readzip(root/'logs/rankings.gz'))
    for path in prior['old_sources']:
        d=read(Path(path));field=next(k for k in ('samples','sample','sample_ids') if k in d)
        used.update(x for group in d[field].values() for x in group)
    oldloc=used&queries.keys()
    exclude_turns={(queries[k]['group'],t[0]) for k in oldloc for t in detail[k]['turns']}
    seen.update(normalized(queries[k]['query']) for k in oldloc)
    for g in sorted(corpus):
        eligible=[q for k,q in queries.items() if q['group']==g and q['kind']=='undated' and k not in used and all((g,t[0]) not in exclude_turns for t in detail[k]['turns'])]
        n=0
        for q in sorted_rows(eligible,lambda q:q['id']):
            if add(q,detail[q['id']]['gold']):
                answers[q['id']]=detail[q['id']]['answer'];n+=1
            if n==12:break
    assert not {q['id'] for q in test}&oldloc
    manifest['old_locomo_annotated_turn_overlap']=len(exclude_turns&{(q['group'],t[0]) for q in test for t in detail[q['id']]['turns']})
    life=read(SEAL/'corpora.json');corpus.update(life);pairs=set()
    for lang in ('zh','en'):
        for stage in ('dev','test'):
            for q in read(SEAL/f'{stage}_{lang}.queries.json'):
                if q['id'] in used:pairs.add(q['pair_id']);seen.add(normalized(q['query']))
    lg={**read(SEAL/'dev_zh.gold.json'),**read(SEAL/'test_zh.gold.json')};counts=Counter()
    for q in sorted_rows(read(SEAL/'test_zh.queries.json'),lambda q:q['id'])+sorted_rows(read(SEAL/'dev_zh.queries.json'),lambda q:q['id']):
        g=q['group'];kind='dated' if bucket(q['query'])=='dated' else 'undated'
        if q['id'] in used or q['pair_id'] in pairs or not lg.get(q['id']) or counts[g,kind]>=(2 if kind=='dated' else 12):continue
        visible=permit(q,life[g])
        if len(visible)<1000 or not set(lg[q['id']])<={life[g][i]['id'] for i in visible}:continue
        if add(dict(q,source='life',kind=kind),lg[q['id']]):counts[g,kind]+=1
    used_lme={g[4:] for key in ('external-split.json','external-v2/external-split.json') for g in read(RC4/'logs'/key)['ids']}
    used_lme.update(k[4:] for k in used if k.startswith('lme-'))
    used_lme.update(p.name.split('group-LongMemEval-',1)[-1].rsplit('-',1)[0] for p in (HOME/'runs').glob('*/evaluation/cache/group-LongMemEval-*.npy'))
    lme=src.fetch(src.LME_URL,src.LME_HASH,203747989)
    english_dir=Path('D:/moyuan-eval/runs/all500-v248dev/moyuan')
    english={p.stem for p in english_dir.glob('*.json')};english_overlap=0
    seen.update(normalized(v['question']) for v in lme if v['question_id'] in used_lme)
    n=0
    for v in sorted_rows(lme,lambda a:a['question_id']):
        k=v['question_id'];q=v['question'];g='lme-'+k
        if k in used_lme or k.endswith('_abs') or not v['answer_session_ids'] or bucket(q)=='dated' or normalized(q) in seen:continue
        def minute(x):return datetime.strptime(x[:10]+' '+x[-5:],'%Y/%m/%d %H:%M')
        mapping={};docs=[];bad=False;cut=minute(v['question_date'])
        for sid,history,date in zip(v['haystack_session_ids'],v['haystack_sessions'],v['haystack_dates'],strict=True):
            if minute(date)>cut:continue
            if sid in mapping:bad=True;break
            key=digest(g+'@'+sid)[:32]
            body='\n'.join(t['role']+'：'+t['content'] for t in history if isinstance(t.get('content'),str) and t['content'].strip())
            if not body:continue
            mapping[sid]=key;docs.append({'id':key,'text':date+'\n'+body,'metadata':{'owner':g,'speaker':'user/assistant','session':key,'thread':g,'turn':len(docs),'chronological':True}})
        if bad or len(docs)<20 or not set(v['answer_session_ids'])<=mapping.keys():continue
        if add({'id':g,'group':g,'query':q,'cutoff':len(docs),'source':'longmem','kind':'undated'},[mapping[s] for s in v['answer_session_ids']]):
            corpus[g]=docs;n+=1;english_overlap+=k in english
        if n==56:break
    del lme;gc.collect();manifest['english_sibling_longmem_id_overlap']=english_overlap
    def public(name):
        path='data/timlmembench/zh/canonical/'+name+'.jsonl'
        url='https://raw.githubusercontent.com/lyirs/TimlMemBench/'+TIML+'/'+path
        with urllib.request.urlopen(url,timeout=50) as f:raw=f.read(15000001)
        assert len(raw)<15000001
        manifest['sources']['timl_'+name]=hashlib.sha256(raw).hexdigest()
        return [json.loads(line) for line in raw.splitlines() if line]
    sessions=public('sessions');questions=public('questions');turns={};ends={}
    for s in sorted(sessions,key=lambda s:(s['started_at'],s['session_id'])):
        g='timl-'+s['world_id']+'|'+s['surface'];d=corpus.setdefault(g,[])
        for t in s['turns']:
            if not t['text'].strip():continue
            opaque=digest(g+t['turn_id'])[:32];turns[t['turn_id']]=(g,opaque)
            d.append({'id':opaque,'text':t['speaker_id']+'：'+t['text'],'metadata':{'owner':g,'session':digest(s['session_id'])[:16],'speaker':t['speaker_id'],'thread':g,'turn':len(d),'chronological':True}})
        ends[s['session_id']]=(g,len(d))
    n=0;worlds=Counter();past_worlds={r['group'][5:].rsplit('|',1)[0] for root in (RC5,RC6) for r in readzip(root/'logs/rankings.gz') if r['source']=='timl'}
    seen.update(normalized(q['question']) for q in questions if 'timl-'+q['question_id'] in used)
    for q in sorted_rows(questions,lambda v:v['question_id']):
        g='timl-'+q['world_id']+'|'+q['surface'];bound=ends.get(q['source_session_window']['end_session_id'])
        if q['world_id'] in past_worlds or not bound or bound[0]!=g or bound[1]<20 or q['unanswerable'] or not q['evidence_turn_ids'] or q.get('forbidden_memory_ids') or worlds[q['world_id']]>=2:continue
        if bucket(q['question'])=='dated' or any(turns.get(j,(None,))[0]!=g for j in q['evidence_turn_ids']):continue
        keys=[turns[j][1] for j in q['evidence_turn_ids']]
        if not set(keys)<={d['id'] for d in corpus[g][:bound[1]]}:continue
        if add({'id':'timl-'+q['question_id'],'query':q['question'],'group':g,'cutoff':bound[1],'kind':'undated','source':'timl'},keys):
            n+=1;worlds[q['world_id']]+=1
        if n==64:break
    corpus={g:corpus[g] for g in {q['group'] for q in test}}
    assert not set(gold)&used and len(test)==len(set(normalized(q['query']) for q in test))
    for q in test:
        docs=corpus[q['group']];scope={docs[i]['id'] for i in permit(q,docs)}
        assert set(gold[q['id']])<=scope and len(scope)>=16
    counts=Counter(q['source']+'_'+q['kind'] for q in test)
    assert counts['locomo_undated']>=40 and counts['life_undated']>=32 and counts['longmem_undated']>=25 and counts['timl_undated']>=22,counts
    splits={'queries':fingerprint(test),'gold':fingerprint(gold),'corpus':{g:fingerprint(d) for g,d in corpus.items()}}
    manifest.update(utc=time.time(),counts=counts,hashes=splits,ids=[q['id'] for q in test],script=sha(Path(__file__)))
    if (LOG/'split.json').exists():
        old=read(LOG/'split.json');assert old['hashes']==splits and old['script']==manifest['script']
    else:save(LOG/'split.json',manifest)
    print('sealed',counts,'prior sibling English LME',english_overlap,flush=True)
    until=time.monotonic()+6000
    while not (LOG/'ready.json').exists():
        if time.monotonic()>until:raise TimeoutError('missing frozen benchmark')
        time.sleep(2)
    import importlib
    importlib.invalidate_caches()
    sys.modules['moyuan_order_memory']=load_file('moyuan_order_memory',ROOT/'product/moyuan_order_memory.py')
    bench=load_file('rc7_sealed_benchmark',ROOT/'product/evaluate7.py')
    # No judgments or reference answers are passed into the prediction stage.
    rows=bench.predict(test,corpus)
    assert read(LOG/'committed.json')['sha']==sha(LOG/'rankings.gz')
    save(LOG/'gold.gz',gold);bench.grade(rows,gold)
    bench.reader_inputs(test,corpus,answers,gold,rows)
if __name__=='__main__':main()
