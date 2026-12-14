"""Freeze independent Chinese worlds, old-world date regression and development inputs."""
import collections
import json
import urllib.request
from shared_eval import LOG,TMP,PREV,KAG,SEAL,digest,read,sha,write
from moyuan_chinese import query_parts
REV='447b195344a2feaf995176446379e60632831f94'
ORIGIN=f'https://raw.githubusercontent.com/lyirs/TimlMemBench/{REV}/data/timlmembench/zh/canonical/'
def fetch(name):
    with urllib.request.urlopen(ORIGIN+name,timeout=70) as response:
        blob=response.read(16_000_001)
    if len(blob)>16_000_000:raise ValueError('input size')
    import hashlib
    checks[name]=hashlib.sha256(blob).hexdigest()
    return [json.loads(line) for line in blob.splitlines() if line.strip()] if name.endswith('jsonl') else json.loads(blob)
def main():
    global checks
    checks={}
    sessions=fetch('sessions.jsonl');splits=fetch('splits.json');qrows=fetch('questions.jsonl')
    corpora=collections.defaultdict(list);ends={}
    for s in sessions:
        group=s['world_id'];sid=s['session_id'];end=s['ended_at']
        ends[sid]=(group,end,s['thread_id'])
        for t in s['turns']:
            corpora[group].append({'id':t['turn_id'],'text':f"{t['timestamp'][:10]}\n{t['speaker_id']}: {t['text']}",
                'metadata':{'turn':t['timestamp'],'speaker':t['speaker_id'],'session':sid,'thread':s['thread_id'],'owner':group,'chronological':True}})
    for docs in corpora.values():docs.sort(key=lambda d:(d['metadata']['turn'],d['id']))
    out={};gold={};answers={};rejected={};worlds={}
    eligible={'information_extraction','knowledge_update','temporal_reasoning','multi_session_reasoning','current_state'}
    for part,split_name in [('dev','dev'),('blind','holdout'),('transfer','train')]:
        groups=collections.defaultdict(list);n=collections.Counter()
        ids=set(splits[split_name])
        for q in qrows:
            if q['question_id'] not in ids:continue
            if q['question_type'] not in eligible or q['unanswerable'] or q['answer_policy'] not in {'semantic','timeline_consistent','evidence_based','current_state_only','supersede_latest_only'}:n['other_task']+=1;continue
            group=q['world_id'];sid=q['source_session_window']['end_session_id']
            if sid not in ends:n['missing_window']+=1;continue
            world,cutoff,thread=ends[sid]
            assert world==group
            allowed={d['id'] for d in corpora[group] if d['metadata']['thread']==thread and d['metadata']['turn']<=cutoff}
            evidence=set(q['evidence_turn_ids'])
            if not evidence or not evidence<=allowed or len(allowed)<10:n['ineligible_evidence_or_scope']+=1;continue
            key=q['question_id'];query=q['prompt']
            groups[group].append({'id':key,'query':query,'group':group,'cutoff':cutoff,'thread':thread})
            gold[key]=sorted(evidence);answers[key]={'answer':q['expected_answer'],'aliases':q.get('acceptable_answers',[]),'forbidden':q.get('forbidden_answers',[])}
        if part=='transfer':
            frozen=sorted(set(groups)-worlds['dev']-worlds['blind'],key=lambda g:digest('unused-worlds-route3:'+g))[:45]
            groups={g:groups[g] for g in frozen}
        out[part]=[q for g,rows in sorted(groups.items()) for q in sorted(rows,key=lambda x:digest('zh-route3:'+x['id']))[:8]]
        rejected[part]=dict(n);worlds[part]=set(groups)
    assert not worlds['dev']&worlds['blind'] and out['dev'] and out['blind']
    assert not worlds['transfer']&(worlds['dev']|worlds['blind'])
    old=read(PREV/'logs/protocol.json');excluded=set(sum(old['sample'].values(),[]))
    excluded.update(qid for ids in read(KAG/'logs/freeze.json')['sample_ids'].values() for qid in ids)
    for part,src in [('life_dev','dev'),('date_reg','test'),('undated_reg','test')]:
        groups=collections.defaultdict(list)
        for q in read(SEAL/f'{src}_zh.queries.json'):
            if q['id'] in excluded:continue
            _,targets,parts=query_parts(q['query']);dated=bool(targets) or len(parts)>=2
            if (part=='date_reg')!=dated:continue
            groups[q['group']].append(q)
        out[part]=[q for g,rows in sorted(groups.items()) for q in sorted(rows,key=lambda x:digest('zh-route3:'+x['id']))[:(24 if part=='life_dev' else 6)]]
    write(TMP/'public-inputs.json',{'groups':{g:corpora[g] for g in worlds['dev']|worlds['blind']|worlds['transfer']},'questions':out})
    for phase in ('dev','blind','transfer'):
        keys=[q['id'] for q in out[phase]]
        write(TMP/(phase+'-labels.json'),{i:gold[i] for i in keys})
    write(TMP/'reader-key.json',{q['id']:answers[q['id']] for q in out['blind']+out['transfer']})
    write(LOG/'split.json',{'source':ORIGIN,'revision':REV,'source_sha256':checks,'counts':{k:len(v) for k,v in out.items()},
        'worlds':{k:sorted(v) for k,v in worlds.items()},'samples':{k:[q['id'] for q in v] for k,v in out.items()},
        'filters':rejected,'input_hash':sha(TMP/'public-inputs.json'),'label_hashes':{n:sha(TMP/n) for n in ('blind-labels.json','transfer-labels.json','dev-labels.json','reader-key.json')},
        'task':'Authorized raw turns on factual questions; only the same thread through end of query window. Independent worlds follow official dev/holdout. Date and undated regressions use older LifeBench people with all previous sampled IDs removed.'})
    print({k:len(v) for k,v in out.items()}, {k:len(v) for k,v in worlds.items()})
if __name__=='__main__':main()

