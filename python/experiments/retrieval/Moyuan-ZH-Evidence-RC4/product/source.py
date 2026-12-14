"""Rehydrate old misses, and seal new questions separately from judgments."""
import collections,datetime,gzip,hashlib,json,re,time,urllib.request
from support import *
from moyuan_route3 import bucket

def fetch(url,hash_value,size):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=70) as f:raw=f.read(size+1)
            assert len(raw)==size and hashlib.sha256(raw).hexdigest()==hash_value
            return json.loads(raw)
        except OSError:
            if attempt==2:raise
            time.sleep(2)

def locomo():
    records=fetch(URL,SOURCE_HASH,2135553)
    groups={};qmap={};details={}
    for record in records:
        group='locomo-zh-'+record['sample_id'];docs=[];parent={};spans={};c=record['conversation']
        for s in sorted((k for k in c if re.fullmatch(r'session_\d+',k)),key=lambda x:int(x.split('_')[1])):
            for start in range(0,len(c[s]),6):
                window=c[s][start:start+6];key=group+'|'+s+'|'+str(start)
                header=c.get(s+'_date_time','');lines=[];pos=len(header)+1
                for t in window:
                    if not t.get('text','').strip():continue
                    line=t['speaker']+'：'+t['text']
                    spans[t['dia_id']]=[pos+len(t['speaker'])+1,pos+len(line)]
                    parent[t['dia_id']]=key;pos+=len(line)+1;lines.append(line)
                if not lines:continue
                docs.append({'id':key,'text':header+'\n'+'\n'.join(lines),'metadata':{'owner':group,'session':s,'thread':group,
                         'speaker':'/'.join(dict.fromkeys(t['speaker'] for t in window)),'turn':len(docs),'chronological':True}})
        groups[group]=docs
        for q in record['qa']:
            if q.get('category') not in (1,2,3,4) or not q.get('answer') or not q.get('evidence') or not set(q['evidence'])<=parent.keys():continue
            k=group+'|'+digest(normalized(q['question']))[:20]
            if k in qmap:continue
            qmap[k]={'query':q['question'],'id':k,'group':group,'source':'locomo','kind':'dated' if bucket(q['question'])=='dated' else 'undated','cutoff':len(docs)}
            details[k]={'gold':sorted({parent[d] for d in q['evidence']}),'turns':[(d,parent[d],spans[d]) for d in q['evidence']],'answer':q['answer']}
    return groups,qmap,details

def prepare():
    corpus,questions,detail=locomo()
    oldrows=readzip(RC3/'logs/rankings.gz')
    assert sha(RC3/'logs/rankings.gz')==read(RC3/'logs/committed.json')['sha']
    old=[r for r in oldrows if r['source']=='locomo'];oldkeys={r['id'] for r in old}
    oldturns={(questions[k]['group'],t[0]) for k in oldkeys for t in detail[k]['turns']}
    oldprompts={normalized(questions[k]['query']) for k in oldkeys}
    misses=[]
    for r in old:
        if r['kind']!='undated':continue
        k=r['id'];lost=set(detail[k]['gold'])&set(r['pool16']['ids'])-set(r['token']['ids'])
        if lost:misses.append({'q':questions[k],'detail':detail[k],'lost':sorted(lost),'fixed':r['pool16']['ids'],'rc3':r['token']['ids']})
    assert sum(len(r['lost']) for r in misses)==read(RC3/'logs/audit.json')['movements']['locomo_undated']['pool16']['lost']
    save(TMP/'replay.gz',{'corpus':corpus,'misses':misses})
    samples=[];gold={};answers={};seen=set(oldprompts)
    for g in sorted(corpus):
        for kind,cap in [('undated',16),('dated',2)]:
            rows=[q for k,q in questions.items() if q['group']==g and q['kind']==kind and k not in oldkeys and
                    all((g,d[0]) not in oldturns for d in detail[k]['turns'])]
            for q in sorted(rows,key=lambda q:digest('rc4-fresh-locomo:'+q['id'])):
                if not cap:break
                norm=normalized(q['query'])
                if norm in seen:continue
                k=q['id'];seen.add(norm);samples.append(q);gold[k]=detail[k]['gold'];answers[k]=detail[k]['answer'];cap-=1
    parents=[(RC3/'logs/split.json','samples'),(RC2/'logs/split.json','samples'),(PRIOR/'logs/split.json','samples'),
             (PREV/'logs/protocol.json','sample'),(KAG/'logs/freeze.json','sample_ids')]
    used={k for p,field in parents for arr in read(p)[field].values() for k in arr}
    pair_ids=set()
    for lang in ('zh','en'):
        for phase in ('dev','test'):
            for q in read(SEAL/f'{phase}_{lang}.queries.json'):
                if q['id'] in used:seen.add(normalized(q['query']));pair_ids.add(q['pair_id'])
    life=read(SEAL/'corpora.json');life_gold=read(SEAL/'test_zh.gold.json');by=collections.defaultdict(list)
    for q in read(SEAL/'test_zh.queries.json'):
        if q['id'] in used or q['pair_id'] in pair_ids or not life_gold.get(q['id']):continue
        if len(permit(q,life[q['group']]))<1000:continue
        kind='dated' if bucket(q['query'])=='dated' else 'undated';by[q['group'],kind].append(dict(q,source='life',kind=kind))
    for (g,kind),qs in sorted(by.items()):
        cap=14 if kind=='undated' else 2
        for q in sorted(qs,key=lambda x:digest('rc4-fresh-life:'+x['id'])):
            if not cap:break
            norm=normalized(q['query'])
            if norm in seen:continue
            seen.add(norm);samples.append(q);gold[q['id']]=life_gold[q['id']];cap-=1
    assert not set(gold)&used
    dev=[{'q':questions[r['id']],'gold':detail[r['id']]['gold']} for r in old if r['kind']=='undated']
    save(TMP/'local-input.gz',{'corpus':corpus,'test':samples,'dev':dev});save(TMP/'local-gold.gz',gold);save(TMP/'answers.gz',answers)
    save(LOG/'local-split.json',{'utc':time.time(),'old_sources':{str(p):sha(p) for p,_ in parents},'locomo_url':URL,'locomo_sha':SOURCE_HASH,
        'test':[q['id'] for q in samples],'counts':dict(collections.Counter(q['source']+'_'+q['kind'] for q in samples)),
        'overlap_old_locomo_questions':0,'overlap_old_locomo_annotated_turns':0,'old_misses':sum(len(r['lost']) for r in misses),
        'hashes':{n:sha(TMP/n) for n in ['local-input.gz','local-gold.gz','replay.gz','answers.gz']}})
    print('local',read(LOG/'local-split.json')['counts'],'misses',len(misses),flush=True)

LME_URL=f'https://huggingface.co/datasets/justis-xu/memory-eval-zh/resolve/{REV}/longmemeval-s/longmemeval_s_cleaned_zh.json'
LME_HASH='94bfa0a214aa86ca901e364b8e67c327e833914a197a1012a2e1cee186b14af3'
def external():
    listing=fetch(LME_URL,LME_HASH,203747989)
    docs={};qs=[];gold={};seen=set();answers={}
    # One question per published retrieval history. Opaque session ids remove source relevance markers.
    for item in sorted(listing,key=lambda a:digest('rc4-LME-split:'+a['question_id'])):
        question=item['question'];qid=item['question_id']
        if qid.endswith('_abs') or not item['answer_session_ids'] or bucket(question)=='dated' or not re.search(r'[\u4e00-\u9fff]',question):continue
        if normalized(question) in seen:continue
        def minute(value):
            return datetime.datetime.strptime(value[:10]+' '+value[-5:],'%Y/%m/%d %H:%M')
        source_ids=item['haystack_session_ids'];g='lme-'+qid;rows=[];mapping={};cut=minute(item['question_date'])
        for sid,sess,date in zip(source_ids,item['haystack_sessions'],item['haystack_dates'],strict=True):
            if minute(date)>cut:continue
            docid=digest('rc4-session:'+g+':'+sid)[:32];mapping[sid]=docid
            text=date+'\n'+'\n'.join(t['role']+'：'+t['content'] for t in sess if isinstance(t.get('content'),str) and t['content'].strip())
            if not text.strip():continue
            rows.append({'id':docid,'text':text,'metadata':{'owner':g,'session':docid,'thread':g,'speaker':'user/assistant','turn':len(rows),'chronological':True}})
        wanted=set(item['answer_session_ids'])
        if len(rows)<20 or not wanted<=mapping.keys():continue
        docs[g]=rows;qs.append({'id':g,'group':g,'source':'longmem','kind':'undated','query':question,'cutoff':len(rows),'question_date':item['question_date']})
        gold[g]=sorted(mapping[i] for i in wanted);seen.add(normalized(question));answers[g]=item['answer']
        if len(qs)==48:break
    assert len(qs)==48,('insufficient Chinese long memory questions',len(qs))
    save(TMP/'external.gz',{'corpus':docs,'test':qs});save(TMP/'external-gold.gz',gold)
    save(LOG/'external-split.json',{'utc':time.time(),'url':LME_URL,'sha':LME_HASH,'n':len(qs),'ids':[q['id'] for q in qs],
        'hashes':{n:sha(TMP/n) for n in ('external.gz','external-gold.gz')}})
    print('new LongMemEval Chinese histories',len(qs),flush=True)
if __name__=='__main__':
    (external if 'external' in sys.argv else prepare)()
