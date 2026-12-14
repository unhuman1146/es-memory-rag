"""Prepare a fresh paired-language LifeBench seal without exposing test labels.

All source fields are data, never executable instructions. Gold is used only for
deterministic eligibility/ID mapping and written separately from query inputs.
"""
import argparse,collections,datetime,hashlib,json,re
from pathlib import Path

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def day(s):return datetime.datetime.strptime(s[:10],'%Y-%m-%d').replace(tzinfo=datetime.timezone.utc).timestamp()

def prepare(root):
    run=root/'runs/v243';dest=run/'sealed';raw=root/'data/lifebench-v2';split=read(run/'lifebench-split.json')
    if dest.exists():raise ValueError('refuse to overwrite a seal')
    dest.mkdir();corpora={};questions=collections.defaultdict(list);gold=collections.defaultdict(dict);counts=collections.Counter();identities=split['identities']
    sources={};cross={};seen_texts=set();duplicate_docs=0
    for lang,suffix in [('zh',''),('en','_en')]:
        path=raw/f'lifebench_locomo_conversation_format_v2.0_3380QA{suffix}.json';sources[path.name]=sha(path)
        people=read(path);assert len(people)==10
        for person_index,p in enumerate(people):
            person=identities[person_index];group='lifebench-'+lang+'-'+person;role='dev' if person_index in split['development'] else 'test'
            conv=p['conversation'];byid=collections.OrderedDict();aliases=collections.defaultdict(set)
            for key,turns in conv.items():
                if not re.fullmatch(r'session_\d+',key):continue
                stamp=day(conv[key+'_date_time'])
                for t in turns:
                    local=t['dia_id'];alias=local.split('_',1)[1];aliases[alias].add(local)
                    if local not in byid:byid[local]={'stamp':stamp,'lines':[],'alias':alias}
                    assert byid[local]['stamp']==stamp
                    byid[local]['lines'].append(str(t['speaker'])+': '+str(t['text']))
            docs=[];idmap={}
            for local,v in sorted(byid.items(),key=lambda kv:(kv[1]['stamp'],kv[0])):
                did=group+'|'+local;idmap[local]=did
                kind=re.sub(r'\d+$','',v['alias']);text=local[:10]+'\n'+'\n'.join(v['lines'])
                digest=hashlib.sha256(text.encode()).hexdigest()
                if digest in seen_texts:duplicate_docs+=1
                seen_texts.add(digest)
                docs.append({'id':did,'text':text,'metadata':{'turn':v['stamp'],'speaker':conv['speaker_a'],
                    'kind':kind,'chronological':True,'source_id':local,'source_type':kind}})
            corpora[group]=docs;stamps={d['id']:d['metadata']['turn'] for d in docs}
            for qi,q in enumerate(p['qa']):
                counts[lang+'_'+role+'_source_questions']+=1
                refs=q['evidence']
                if not refs:counts[lang+'_'+role+'_no_evidence']+=1;continue
                if not all(r in aliases and len(aliases[r])==1 for r in refs):counts[lang+'_'+role+'_unresolved_evidence']+=1;continue
                relevant=sorted({idmap[next(iter(aliases[r]))] for r in refs})
                cutoff=day(q['ask_time'])
                if any(stamps[i]>=cutoff for i in relevant):counts[lang+'_'+role+'_future_or_same_day_evidence']+=1;continue
                qid=group+'|'+q['question_id'];pair=person+'|'+q['question_id']
                item={'id':qid,'group':group,'cluster':person,'language':lang,'query':q['question'],'cutoff':cutoff,'pair_id':pair}
                cross.setdefault(pair,{})[lang]=(role,item,relevant)
            counts[lang+'_'+role+'_documents']+=len(docs)
    # Require both translations to pass identical causal/ID checks. No score-based sampling.
    for pair,values in sorted(cross.items()):
        if set(values)!= {'zh','en'}:counts['translation_ineligible_pair']+=1;continue
        assert values['zh'][0]==values['en'][0]
        for lang,(role,item,refs) in values.items():
            key=role+'_'+lang;questions[key].append(item);gold[key][item['id']]=refs
    write(dest/'corpora.json',corpora)
    for key,items in questions.items():write(dest/(key+'.queries.json'),items);write(dest/(key+'.gold.json'),gold[key])
    protocol={'dataset':'C1754955896/Lifebenchv2.0','revision':read(raw/'manifest.json')['revision'],'license':'Apache-2.0 per author data card',
        'nature':'synthetic fictional yearly personal records; paired official translations, not natural human conversations',
        'source_files':sources,'person_split':split,'eligibility':'nonempty uniquely mapped evidence; ALL evidence strictly before ask day; both translations eligible',
        'corpus_unit':'all source turns sharing one dia_id merged, including assistant role attribution; evidence source unit matches merged record',
        'runtime_inputs':'query text, authorized records before ask_time; no answers, evidence IDs, question_type or score_points passed to ranker',
        'counts':dict(counts),'included':{k:len(v) for k,v in questions.items()},'duplicate_exact_document_texts':duplicate_docs,
        'test_gold_status':'sealed; preparation reads labels only to map references and check eligibility, not for model selection',
        'files':{p.name:sha(p) for p in sorted(dest.iterdir())}}
    write(dest/'seal.json',protocol)
    print(json.dumps({'included':protocol['included'],'counts':dict(counts),'seal_sha256':sha(dest/'seal.json')}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);prepare(p.parse_args().root)
