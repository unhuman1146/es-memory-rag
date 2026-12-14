from collections import defaultdict
import sys
from shared_eval import LOG,SEAL,PREV,make_index,local_models,read,write
from moyuan_chinese import query_parts,candidates
def main():
    labels=read(SEAL/'test_zh.gold.json')
    extra={r['id']:r for r in read(PREV/'logs/ablation-rankings.json')}
    failed=defaultdict(list)
    for path in (PREV/'logs').glob('blind-*.json'):
        for r in read(path):
            a=extra[r['id']];g=set(labels[r['id']])
            if not a['explicit_time'] and not a['list_query'] and not g.intersection(r['candidate']['ids']):failed[r['group']].append(r)
    assert sum(map(len,failed.values()))==12
    models=local_models();corpus=read(SEAL/'corpora.json');qs={q['id']:q for q in read(SEAL/'test_zh.queries.json')}
    report=[]
    for group,items in sorted(failed.items()):
        docs=corpus[group];index=make_index(docs,models)
        for row in items:
            q=qs[row['id']];g=set(labels[q['id']])
            allowed=[i for i,d in enumerate(docs) if d['metadata']['turn']<q['cutoff'] and d['metadata'].get('owner',group)==group]
            text,targets,clauses=query_parts(q['query']);v=models[0].encode_queries([text])[0]
            ordered,_=candidates(index,text,v,allowed,set())
            ids=[docs[i]['id'] for i in ordered];positions=[i+1 for i,x in enumerate(ids) if x in g]
            hybrid=index.retrieve(text,allowed=allowed,query_vector=v,include_context=False)
            pools={k:[docs[i]['id'] for i in hybrid[k][:256]] for k in ('dense','lexical')}
            e=index.expert_candidates(q['query'],allowed=allowed)
            expanded={docs[i]['id'] for i in e['indices']}
            report.append({'id':q['id'],'group':group,'top10_reproduced':ids[:10]==row['candidate']['ids'],
                'best_fused_rank':min(positions,default=None),'dense_best':next((i+1 for i,x in enumerate(pools['dense']) if x in g),None),
                'lexical_best':next((i+1 for i,x in enumerate(pools['lexical']) if x in g),None),
                'expert_candidate_hit':bool(expanded&g),'fixed16_top10_hit':bool(g.intersection(row['fixed16']['ids']))})
        print(group,len(report),flush=True);index.close()
    write(LOG/'diagnosis.json',report)
if __name__=='__main__':main()

