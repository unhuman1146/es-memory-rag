"""New character-disjoint bilingual holdouts; old opened tests are not reused.

PerLTQA is generated fictional-character memory, not real human chat. Both
translations of a character remain in the same split. No answer or anchor is
part of any document. The official memory identifier is the relevance unit.
"""
import argparse,ast,hashlib,json,re
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stable(x):return hashlib.sha256(('moyuan-241-preseal|'+str(x)).encode()).hexdigest()

def records(value):
    if isinstance(value,dict):
        if 'Question' in value:yield value
        else:
            for v in value.values():yield from records(v)
    elif isinstance(value,list):
        for v in value:yield from records(v)

def flatten(value):
    if isinstance(value,dict):return '\n'.join(str(k)+': '+flatten(v) for k,v in value.items())
    if isinstance(value,list):return '\n'.join(flatten(v) for v in value)
    return str(value)

def character_id(memory):
    identifiers=list(memory['social_relationship'])+list(memory['events'])
    prefixes={x.split('_')[0] for x in identifiers}
    if len(prefixes)!=1:raise ValueError('ambiguous character ID')
    return next(iter(prefixes))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    # Historical allocation. The reserve promotion is a separate explicit step.
    root=args.root;dest=root/'runs/v241/sealed'
    if (dest/'seal.json').exists():raise ValueError('already sealed')
    source=root/'data/perltqa';manifest=read(source/'manifest.json')
    for f,h in manifest['files'].items():
        if sha(source/f)!=h['sha256']:raise ValueError('source changed')
    languages={};corpora={};exclusions=Counter()
    for lang,memfile,qfile in [('zh','Dataset/zh/perltmem.json','Dataset/zh/perltqa.json'),
                              ('en','Dataset/en_v2/perltmem_en_v2.json','Dataset/en_v2/perltqa_en_v2.json')]:
        raw=read(source/memfile);memories=raw if isinstance(raw,list) else list(raw.values())
        for memory in memories:
            for field in ('profile','social_relationship','events','dialogues'):
                if isinstance(memory[field],str):
                    try:parsed=json.loads(memory[field])
                    except json.JSONDecodeError:parsed=ast.literal_eval(memory[field])
                    if not isinstance(parsed,dict):raise ValueError('invalid serialized memory section')
                    memory[field]=parsed;exclusions[lang+'_serialized_section_normalized']+=1
        named={m['profile']['Protagonist']:m for m in memories}
        if len(named)!=len(memories):raise ValueError('duplicate character names')
        rows=[];gold={};char_ids=set()
        for person in read(source/qfile):
            name,sections=next(iter(person.items()))
            if name not in named:
                # Only the first segment of each reference is a character ID.
                prefixes={match.group(1) for q in records(sections) for match in re.finditer(r"(?<![\w_])(\d+)_\d+",q['Reference Memory'])}
                matches=[m for m in memories if {x.split('_')[0] for x in list(m['social_relationship'])+list(m['events'])}==prefixes]
                if len(prefixes)!=1 or len(matches)!=1:raise ValueError('missing/ambiguous named character')
                memory=matches[0];exclusions[lang+'_name_alias_resolved_by_unique_reference_prefix']+=1
            else:memory=named[name]
            char=character_id(memory);char_ids.add(char);group=f'PerLTQA-{lang}-{char}'
            docs=[]
            def add(identity,text,kind):
                docs.append({'id':group+':'+identity,'text':name+'\n'+text,
                    'metadata':{'turn':len(docs),'speaker':name,'kind':kind,'chronological':False,'evidence_id':group+':'+identity}})
            for key,value in memory['profile'].items():add(key,key+': '+flatten(value),'profile')
            for key,value in memory['social_relationship'].items():add(key,flatten(value),'relationship')
            for key,value in memory['events'].items():add(key,flatten({k:v for k,v in value.items() if k!='Last Accessed Time'}),'event')
            for key,value in memory['dialogues'].items():add(key,flatten(value.get('contents',value)),'dialogue')
            corpora[group]=docs;valid={d['id'].split(':',1)[1] for d in docs}
            for kind,values in sections.items():
                for n,q in enumerate(records(values)):
                    reference=q['Reference Memory']
                    try:refs=ast.literal_eval(reference) if reference.strip().startswith('[') else [reference]
                    except (ValueError,SyntaxError):exclusions[lang+'_malformed_reference']+=1;continue
                    if isinstance(refs,str):refs=[refs]
                    if not isinstance(refs,list) or not refs or any(not isinstance(x,str) or x not in valid for x in refs):
                        exclusions[lang+'_missing_memory_reference']+=1;continue
                    identity=f'{group}:{kind}:Q{n}'
                    rows.append({'id':identity,'group':group,'cluster':'PerLTQA-character-'+char,'language':lang,
                        'query':q['Question'],'cutoff':len(docs),'kind':kind,'dataset':'PerLTQA','selection_key':f'{char}:{kind}:{n}'})
                    gold[identity]=[group+':'+x for x in sorted(set(refs))]
        languages[lang]=(rows,gold,char_ids)
    if languages['zh'][2]!=languages['en'][2]:raise ValueError('translation character mismatch')
    chars=sorted(languages['zh'][2],key=stable)
    # The documentation/schema preview character is forced into training.
    preview=character_id(next(m for m in read(source/'Dataset/zh/perltmem.json') if m['profile']['Protagonist']==next(iter(read(source/'Dataset/zh/perltqa.json')[0]))))
    chars.remove(preview);chars.insert(0,preview)
    allocations={'train':chars[:10],'dev':chars[10:16],'test':chars[16:24],'reserve':chars[24:]}
    output={};golds={}
    for split,selected in allocations.items():
        for lang,(rows,gold,_) in languages.items():
            chosen=[]
            for char in selected:
                candidates=[r for r in rows if r['cluster']=='PerLTQA-character-'+char]
                # Fixed query-ID sampling before any model run, never metric-based.
                chosen.extend(sorted(candidates,key=lambda x:stable(x['selection_key']))[:96 if split!='train' else 128])
            key=split+'_'+lang
            output[key]=[{k:v for k,v in r.items() if k!='selection_key'} for r in chosen]
            golds[key]={r['id']:gold[r['id']] for r in chosen}
    # Keep old development and regression roles explicit; never call these fresh.
    write(dest/'corpora.json',corpora)
    for key,rows in output.items():write(dest/(key+'.queries.json'),rows);write(dest/(key+'.gold.json'),golds[key])
    protocol={'created_utc':datetime.now(timezone.utc).isoformat(),'version_line':'2.4.x',
        'source':manifest,'source_nature':'ChatGPT-generated fictional-character memory; official translated English v2; not human chat',
        'character_allocation':allocations,'counts':{k:len(v) for k,v in output.items()},'exclusions':dict(exclusions),
        'sampling':'128 questions per training character, 96 elsewhere, smallest SHA256 of fixed selection keys',
        'translation_isolation':'same character and both languages always share split; questions/answers never enter index',
        'primary':['per-language nDCG@10 and Recall@10 on previously unseen PerLTQA characters',
                   'dynamic versus best fixed new ranker, original 2.4 student, and same-model fixed32 reranking'],
        'gate':{'routed_minus_best_fixed_ranker_ndcg10_min':.015,'paired_cluster_ci95_lower_min':0,
                'english_vs_fixed32_noninferiority_margin':.01,'chinese_vs_old_student_noninferiority_margin':.005,
                'recall_noninferiority_margin':.01,'chinese_warm_median_ms_max':80,'chinese_warm_p95_ms_max':250,
                'english_median_ratio_to_fixed32_max':.8,'english_p95_ratio_to_fixed32_max':1.1},
        'regression':'old GroupAssistBench tests remain opened regression checks; old REALTALK may be used for development, explicitly not held out',
        'rules':['freeze code, models, policy and predictions before reading test gold','never tune on an opened holdout',
                 'reserve characters stay unopened until a later explicitly recorded experiment','do not upgrade beyond 2.4.x based on one benchmark'],
        'files':{f.name:sha(f) for f in dest.glob('*.json')}}
    write(dest/'seal.json',protocol);print(json.dumps({k:protocol[k] for k in ('counts','character_allocation','exclusions')},ensure_ascii=True),flush=True)

if __name__=='__main__':main()
